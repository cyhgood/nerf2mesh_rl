"""Fixed categorical policy for full Stage 1 training (training views only)."""
import copy
import os

import numpy as np
import torch

from nerf.refinement_candidates import CategoricalFaceDecisions, remap_vertex_ema, update_vertex_ema, visibility_counts
from nerf.refinement_experiment import _observe
from nerf.refinement_gnn import RankedTextureFacePolicy, policy_graph_state
from nerf.refinement_graph import add_texture_features, build_face_graph
from nerf.refinement_multibranch import load_trajectory_policy
from nerf.refinement_multiround import _observe_silhouette
from nerf.refinement_texture import texture_face_sums
from nerf.stage0_initialization import sha256_file


class FixedStage1Policy:
    def __init__(self, model, path, views, round_budget, total_budget, saved=None, training_context=None,
                 allow_early_mesh=False):
        if round_budget <= 0 or total_budget <= 0:
            raise ValueError('Fixed policy budgets must be positive')
        trajectory = torch.load(path, map_location='cpu')
        config = trajectory.get('config', {})
        if not config.get('checkpoint_sha256') or not config.get('mesh_sha256'):
            raise ValueError('Policy trajectory lacks Stage 1 checkpoint and mesh provenance')
        self.policy = load_trajectory_policy(path, config['checkpoint_sha256'], config['mesh_sha256'])
        if not isinstance(self.policy, RankedTextureFacePolicy):
            raise ValueError('Full Stage 1 policy mode requires a categorical texture GNN trajectory')
        from nerf.refinement_gnn import RankedFFTFacePolicy
        self.fft_mode = isinstance(self.policy, RankedFFTFacePolicy)
        if self.fft_mode and self.policy.fft_detail:
            raise ValueError('UV detail actors require joint UV training or --refine_uv_short_eval')
        options = getattr(model, 'opt', None)
        if self.fft_mode and (getattr(options, 'lambda_image_grad', 0.) != 0 or
                              getattr(options, 'lambda_texture_weighted_grad', 0.) != 0):
            raise ValueError('FFT fixed-policy training requires zero image-gradient losses')
        expected_mode = 'area' if self.fft_mode else 'hybrid'
        if self.policy.candidate_settings['mode'] != expected_mode or (self.fft_mode and self.policy.candidate_settings['fraction'] != .5):
            raise ValueError('Fixed policy candidate rule does not match its feature version')
        records = trajectory.get('history', []) + trajectory.get('transitions', [])
        if not records:
            raise ValueError('Policy trajectory lacks mesh/step history; cannot validate early mesh compatibility')
        first = min(records, key=lambda r: r['round'])
        if 'faces_before' not in first or 'global_step' not in first or 'steps' not in config:
            raise ValueError('Policy trajectory lacks first training mesh or step; cannot validate early mesh compatibility')
        self.minimum_faces = int(first['faces_before'])
        self.minimum_step = max(0, int(first['global_step']) - int(config['steps']))
        self.allow_early_mesh = bool(allow_early_mesh)
        self.identity = {'policy_path': os.path.abspath(path), 'policy_sha256': sha256_file(path),
                         'policy_training_checkpoint_sha256': config['checkpoint_sha256'],
                         'policy_training_mesh_sha256': config['mesh_sha256'],
                         'views': list(views), 'round_budget': int(round_budget), 'total_budget': int(total_budget),
                         'minimum_faces': self.minimum_faces, 'minimum_step': self.minimum_step,
                         'candidate_settings': self.policy.candidate_settings, 'training_context': training_context,
                         'early_mesh_experiment': self.allow_early_mesh}
        self.ema = {'ema': np.zeros(len(model.vertices), dtype=np.float64),
                    'seen': np.zeros(len(model.vertices), dtype=bool)}
        self.cumulative = 0
        self.events = []
        if saved is not None:
            saved_identity = dict(saved.get('identity', {}))
            saved_identity.setdefault('early_mesh_experiment', False)
            if saved_identity != self.identity:
                raise ValueError('Resumed fixed policy, budgets, views, or trajectory provenance do not match')
            self.ema = {'ema': np.asarray(saved['ema'], dtype=np.float64),
                        'seen': np.asarray(saved['seen'], dtype=bool)}
            if self.ema['ema'].shape != (len(model.vertices),) or self.ema['seen'].shape != (len(model.vertices),):
                raise ValueError('Resumed policy vertex EMA does not match restored mesh')
            self.cumulative = int(saved['cumulative'])
            self.events = copy.deepcopy(saved['events'])
            if self.cumulative < 0 or self.cumulative > total_budget:
                raise ValueError('Invalid resumed fixed-policy budget')

    def snapshot(self):
        return {'identity': copy.deepcopy(self.identity), 'ema': self.ema['ema'].copy(), 'seen': self.ema['seen'].copy(),
                'cumulative': self.cumulative, 'events': copy.deepcopy(self.events)}

    def update_ema(self, norms, step_succeeded):
        update_vertex_ema(self.ema, norms, self.policy.candidate_settings['ema_beta'], step_succeeded)

    def refine(self, trainer, dataset):
        model = trainer.model
        count, vertex_count = len(model.triangles), len(model.vertices)
        below_training_range = trainer.global_step < self.minimum_step or count < self.minimum_faces
        if below_training_range and not self.allow_early_mesh:
            raise ValueError('Policy cannot safely be applied to this early mesh: step {} / faces {}; '
                             'training trajectory starts at step {} / {} faces. Adjust refinement schedule '
                             'or train an early-mesh policy.'.format(trainer.global_step, count, self.minimum_step, self.minimum_faces))
        if any(v < 0 or v >= len(dataset.poses) for v in self.identity['views']):
            raise ValueError('Fixed-policy selection views must index the training dataset')
        budget = min(self.identity['round_budget'], self.identity['total_budget'] - self.cumulative)
        if budget <= 0:
            return None
        if self.events and trainer.global_step <= max(event['global_step'] for event in self.events):
            raise ValueError('Refusing to repeat or reorder a committed fixed-policy refinement event')
        observations = _observe_silhouette(trainer, dataset, self.identity['views'], training_dataset=True,
                                           texture=not self.fft_mode,
                                           fft_cutoff=self.policy.fft_cutoff if self.fft_mode else None)
        trainer.model.train()
        sums, pixels, views = visibility_counts(observations, count)
        if self.fft_mode:
            texture_errors = texture_pixels = None
        else:
            _, texture_errors, texture_pixels = texture_face_sums(observations, count)
        vertices = (model.vertices + model.vertices_offsets.detach()).cpu().numpy()
        faces = model.triangles.cpu().numpy()
        settings = self.policy.candidate_settings
        graph, candidates, features, info = build_face_graph(
            vertices, faces, sums, pixels, views, len(self.identity['views']),
            self.ema['ema'], self.ema['seen'], budget, budget, settings['fraction'], settings['min_area'],
            settings['self_loops'], candidate_mode=settings['mode'], area_fraction=settings['area_fraction'],
            texture_fraction=settings['texture_fraction'], texture_error_sum=texture_errors, texture_pixels=texture_pixels)
        if self.fft_mode:
            from nerf.refinement_fft import add_fft_features
            add_fft_features(graph, observations, self.policy.fft_cutoff)
        else:
            add_texture_features(graph, observations)
        decisions = CategoricalFaceDecisions(self.policy, candidates, features, budget, policy_graph_state(graph),
                                             deterministic=True, allow_stop=self.policy.allow_stop)
        model.triangles_errors = torch.as_tensor(sums, dtype=torch.float32, device=model.vertices.device)
        model.triangles_errors_cnt = torch.as_tensor(pixels, dtype=torch.float32, device=model.vertices.device)
        model.refine_and_decimate(export_mesh=False, candidate_order=candidates, max_added_faces=budget, decision_fn=decisions)
        event = copy.deepcopy(model.refinement_event)
        added = len(model.triangles) - count
        if event['added_faces'] != added or added > budget:
            raise RuntimeError('Fixed policy topology result violates its actual added-face budget')
        self.ema['ema'], self.ema['seen'], mapping = remap_vertex_ema(self.ema['ema'], self.ema['seen'], event, len(model.vertices))
        self.cumulative += added
        record = {'global_step': trainer.global_step, 'vertices_before': vertex_count, 'vertices_after': len(model.vertices),
                  'faces_before': count, 'faces_after': len(model.triangles), 'budget': budget,
                  'early_mesh_experiment': self.allow_early_mesh, 'below_policy_training_range': below_training_range,
                  'policy_training_step': self.minimum_step, 'policy_training_faces': self.minimum_faces,
                  'application_step': trainer.global_step, 'application_faces': count,
                  'actual_added_faces': added, 'cumulative_added_faces': self.cumulative,
                  'requested_count': len(decisions.decision_order), 'candidate_count': len(candidates),
                  'ema_seen_vertices': int(self.ema['seen'].sum()), 'ema_initialization': 'zero values with unseen mask; updated from unscaled training gradients',
                  'candidate_info': info, 'event': event, 'parent_face_id': model.parent_face_id.cpu().tolist(),
                  'vertex_mapping': mapping.tolist()}
        self.events.append(record)
        return record
