"""Print a verified manifest entry for an existing provenance-enabled UV bootstrap."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nerf.refinement_rl import file_sha256
from nerf.refinement_scaler import checkpoint_precision
from nerf.refinement_uv_sources import dataset_provenance, validate_bootstrap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('id', 'dataset', 'bootstrap', 'stage0-checkpoint', 'mesh'):
        parser.add_argument('--' + name, required=True)
    for name in ('selection-views', 'reward-views', 'evaluation-views'):
        parser.add_argument('--' + name, type=int, nargs='+', required=True)
    args = parser.parse_args()
    bootstrap = str(Path(args.bootstrap).resolve())
    state = torch.load(bootstrap, map_location='cpu')
    provenance = state.get('dataset_provenance')
    if not isinstance(provenance, dict) or not isinstance(provenance.get('settings'), dict):
        raise ValueError('Bootstrap has no embedded dataset provenance; create a new provenance-enabled bootstrap')
    options = SimpleNamespace(**provenance['settings'])
    options.refine_ppo_bootstrap_steps = state['bootstrap_steps']
    options.stage1_uv_atlas_size = state['uv_state']['appearance']['base_logits'].shape[-1]
    precision = checkpoint_precision(state)
    options.fp16 = precision['requested_fp16']
    scaler = SimpleNamespace(is_enabled=lambda: precision['grad_scaler_enabled'])
    trainer = SimpleNamespace(opt=options, fp16=precision['requested_fp16'], scaler=scaler)
    root = str(Path(args.dataset).resolve())
    actual = dataset_provenance(options, root)
    source = {'id': args.id, 'dataset': root, 'bootstrap': bootstrap,
              'stage0_checkpoint': str(Path(args.stage0_checkpoint).resolve()), 'mesh': str(Path(args.mesh).resolve()),
              'bootstrap_sha256': file_sha256(bootstrap), 'stage0_sha256': file_sha256(args.stage0_checkpoint),
              'mesh_sha256': file_sha256(args.mesh), 'dataset_sha256': actual['sha256'],
              'selection_views': args.selection_views, 'reward_views': args.reward_views,
              'evaluation_views': args.evaluation_views}
    validate_bootstrap(trainer, state, dict(source, dataset_provenance=actual))
    for key in ('selection_views', 'reward_views', 'evaluation_views'):
        values = source[key]
        if any(v < 0 for v in values) or len(set(values)) != len(values):
            raise ValueError(key + ' must be unique nonnegative integers')
        split = 'val' if key == 'evaluation_views' else 'train'
        if any(v >= actual['frame_counts'][split] for v in values):
            raise ValueError(key + ' contains an out-of-range view')
    print(json.dumps(source, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
