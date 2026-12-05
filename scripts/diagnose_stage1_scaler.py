"""Read-only Stage 1 bootstrap/trajectory precision and GradScaler diagnosis."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nerf.refinement_scaler import checkpoint_precision
from nerf.refinement_rl import file_sha256
from scripts.compare_uv_resume import load


def diagnose(bootstrap_path, trajectory_paths):
    bootstrap_path = Path(bootstrap_path)
    bootstrap = load(str(bootstrap_path))
    checksum = file_sha256(str(bootstrap_path))
    def describe(state, path):
        try:
            info, error = checkpoint_precision(state), None
        except ValueError as exc:
            info, error = None, str(exc)
        config = state.get('config', {})
        return {'path': str(path.resolve()), 'sha256': file_sha256(str(path)),
                'precision': info, 'precision_error': error,
                'recorded_bootstrap_path': config.get('checkpoint'),
                'recorded_bootstrap_sha256': config.get('checkpoint_sha256'),
                'recorded_bootstrap_hash_matches': (config.get('checkpoint_sha256') == checksum
                                                    if config.get('checkpoint_sha256') else None),
                'completed': state.get('completed'), 'global_step': state.get('global_step')}
    source = describe(bootstrap, bootstrap_path)
    source['stage0_sha256'] = bootstrap.get('stage0_sha256')
    source['initial_mesh_sha256'] = bootstrap.get('initial_mesh_sha256')
    source['repair_original_bootstrap_sha256'] = (bootstrap.get('uv_initial_repair') or {}).get('original_bootstrap_sha256')
    rows = []
    for path in map(Path, trajectory_paths):
        trajectory = load(str(path))
        row = describe(trajectory, path)
        row['scaler_matches_bootstrap'] = (trajectory.get('scaler') == bootstrap.get('scaler')
                                           if 'scaler' in trajectory and 'scaler' in bootstrap else None)
        row['comparison_note'] = ('A round-zero audit scaler should equal the bootstrap exactly; later scaler values can change during training.')
        rows.append(row)
    return {'bootstrap': source, 'trajectories': rows,
            'limitations': 'Legacy bootstrap files lack requested fp16 metadata; scaler enabled state is inferred from empty versus complete nonempty state. No current runtime configuration is inferred.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bootstrap', type=Path)
    parser.add_argument('trajectories', type=Path, nargs='+', help='round-zero audit snapshots or other trajectories')
    args = parser.parse_args()
    print(json.dumps(diagnose(args.bootstrap, args.trajectories), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
