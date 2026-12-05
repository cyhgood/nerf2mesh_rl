"""Two sparse message-passing layers for the Stage 1 shared policy."""
import math

import numpy as np
import torch
from torch import nn

from nerf.refinement_candidates import CandidatePolicy


POLICY_VERSION = 'face_gnn_two_layer_v1'
TEXTURE_POLICY_VERSION = 'face_gnn_two_layer_texture_v2'
RANK_POLICY_VERSION = 'face_gnn_texture_categorical_v3'
GRAPH_KEYS = ('node_features', 'edge_index', 'edge_features', 'edge_feature_valid', 'face_to_node', 'node_to_face')


def policy_graph_state(graph):
    """Copy the sampling graph into the trajectory; paths to NPZs are not required."""
    state = {key: np.asarray(graph[key]).copy() for key in GRAPH_KEYS}
    for key in ('texture_raw', 'texture_valid', 'texture_pixel_count',
                'detail_raw', 'detail_valid', 'detail_pixel_count', 'detail_pair_count', 'uv_capacity_raw', 'uv_capacity_valid',
                'uv_capacity_visible_pixels', 'uv_capacity_visible_views'):
        if key in graph:
            state[key] = np.asarray(graph[key]).copy()
    state['edge_length_scale'] = float(np.sqrt(graph['metadata']['candidate_info']['normalization_scales'][0]))
    state['texture_feature_version'] = graph['metadata'].get('texture_feature_version')
    if 'node_feature_names' in graph['metadata']:
        state['node_feature_names'] = list(graph['metadata']['node_feature_names'])
    return state


class SparseFacePolicy(CandidatePolicy):
    """Shared policy. Budget is deliberately excluded from both graph layers."""
    def __init__(self):
        nn.Module.__init__(self)
        self.node_encoder = nn.Linear(9, 32)  # ten graph features minus budget
        self.message = nn.ModuleList([nn.Linear(36, 32), nn.Linear(36, 32)])
        self.update = nn.ModuleList([nn.Linear(64, 32), nn.Linear(64, 32)])
        self.action = nn.Sequential(nn.Linear(33, 32), nn.Tanh(), nn.Linear(32, 1))

    def encode(self, graph):
        x = torch.as_tensor(graph['node_features'], dtype=torch.float32)
        # index 6 is the current budget and cannot enter cached embeddings.
        x = torch.cat((x[:, :6], x[:, 7:]), dim=1)
        h = torch.tanh(self.node_encoder(x))
        edges = torch.as_tensor(graph['edge_index'], dtype=torch.long)
        values = torch.as_tensor(graph['edge_features'], dtype=torch.float32)
        valid = torch.as_tensor(graph['edge_feature_valid'], dtype=torch.bool)
        scale = max(float(graph['edge_length_scale']), 1e-12)
        attr = torch.stack((torch.log1p(values[:, 0].clamp(min=0) / scale).clamp(max=5),
                            values[:, 1] / math.pi, valid[:, 0].float(), valid[:, 1].float()), dim=1)
        for message, update in zip(self.message, self.update):
            source, dest = edges[0], edges[1]
            edge_messages = torch.tanh(message(torch.cat((h[source], attr), dim=1)))
            total = torch.zeros_like(h).index_add(0, dest, edge_messages)
            counts = torch.zeros((len(h), 1), dtype=h.dtype).index_add(
                0, dest, torch.ones((len(dest), 1), dtype=h.dtype))
            h = torch.tanh(update(torch.cat((h, total / counts.clamp(min=1)), dim=1)))
        return h

    def score(self, embeddings, budget):
        budget = torch.as_tensor(budget, dtype=embeddings.dtype).reshape(-1, 1)
        return self.action(torch.cat((embeddings, budget), dim=1)).squeeze(-1)

    def logits(self, graph, face_ids, budgets):
        ids = np.asarray(face_ids, dtype=np.int64)
        mapping = np.asarray(graph['face_to_node'], dtype=np.int64)
        if np.any(ids < 0) or np.any(ids >= len(mapping)) or np.any(mapping[ids] < 0):
            raise ValueError('Policy face IDs do not belong to this graph snapshot')
        nodes = mapping[ids]
        inverse = np.asarray(graph['node_to_face'], dtype=np.int64)
        if np.any(nodes >= len(inverse)) or not np.array_equal(inverse[nodes], ids):
            raise ValueError('Policy graph snapshot has inconsistent face/node mapping')
        return self.score(self.encode(graph)[torch.as_tensor(nodes, dtype=torch.long)], budgets)


class TextureFacePolicy(SparseFacePolicy):
    def __init__(self):
        super().__init__()
        self.node_encoder = nn.Linear(12, 32)

    def encode(self, graph):
        from nerf.refinement_texture import TEXTURE_FEATURE_VERSION
        if graph.get('texture_feature_version') != TEXTURE_FEATURE_VERSION or graph['node_features'].shape[1] != 13:
            raise ValueError('Texture GNN requires the matching Sobel graph feature version; retrain incompatible policies')
        return super().encode(graph)


class RankedTextureFacePolicy(TextureFacePolicy):
    def __init__(self, stateful_stop=False):
        super().__init__()
        self.stateful_stop = stateful_stop
        self.stop_head = nn.Linear(67 if stateful_stop else 1, 1)
        if stateful_stop:
            self.stop_value_head = nn.Linear(67, 1)
        nn.init.zeros_(self.stop_head.weight)
        nn.init.constant_(self.stop_head.bias, -2.)

    def stop_state(self, budget, hidden):
        if hidden is None or hidden.ndim != 2 or hidden.shape[1] != 32:
            raise ValueError('Stop state requires candidate embeddings with width 32')
        n = len(hidden)
        mean = hidden.mean(0) if n else hidden.new_zeros(32)
        maximum = hidden.max(0).values if n else hidden.new_zeros(32)
        extra = hidden.new_tensor([math.log1p(n), float(n == 0), float(budget)])
        return torch.cat((mean, maximum, extra))

    def stop_score(self, budget, hidden=None):
        if self.stateful_stop:
            return self.stop_head(self.stop_state(budget, hidden)).reshape(())
        return self.stop_head(torch.as_tensor(budget, dtype=torch.float32).reshape(1, 1)).reshape(())

    def stop_value(self, budget, hidden):
        if not self.stateful_stop:
            raise ValueError('Legacy stop policy has no stop value head')
        return self.stop_value_head(self.stop_state(budget, hidden)).reshape(())

class RankedFFTFacePolicy(RankedTextureFacePolicy):
    """Same sparse actor architecture with explicitly incompatible FFT semantics."""
    def __init__(self, detail=False, detail_window='same_face', stateful_stop=False):
        super().__init__(stateful_stop=stateful_stop)
        self.fft_detail = detail
        self.detail_window = detail_window
        if detail:
            self.node_encoder = nn.Linear(fft_detail_width(detail_window) - 1, 32)

    def encode(self, graph):
        validate_fft_graph(graph, self.fft_detail, self.detail_window)
        return SparseFacePolicy.encode(self, graph)


def fft_detail_width(window):
    from nerf.refinement_fft import CAPACITY_WINDOW

    return 21 if window == CAPACITY_WINDOW else 16


def validate_fft_graph(graph, detail, detail_window='same_face'):
    from nerf.refinement_fft import FFT_FEATURE_VERSION, detail_versions

    version, width = (detail_versions(detail_window)[0], fft_detail_width(detail_window)) if detail else (FFT_FEATURE_VERSION, 13)
    if graph.get('texture_feature_version') != version or graph['node_features'].shape[1] != width:
        raise ValueError('FFT GNN requires matching graph feature version and width: ' + version)
