"""Compare three completed validation-only 6000-step Stage 1 reports."""
import argparse
import json
import os

from nerf.stage1_short_comparison import INSPIRATION, REFINEMENT_STEPS, PER_ROUND_BUDGET, TOTAL_BUDGET


COMPARABLE_OPTIONS = ('path', 'seed', 'iters', 'data_format', 'train_split', 'downscale', 'ssaa',
                      'fp16', 'color_space', 'background', 'bound', 'scale', 'offset', 'contract',
                      'lr', 'lambda_sil', 'lambda_image_grad', 'lambda_texture_weighted_grad',
                      'texture_gradient_gain', 'texture_gradient_weight_cap', 'lambda_lap',
                      'lambda_normal', 'lambda_edgelen', 'lambda_offsets', 'lambda_tv', 'lambda_lpips',
                      'lambda_stage1_depth', 'stage1_depth_manifest', 'enable_offset_nerf_grad')


def compare_reports(reports):
    if [r.get('method') for r in reports] != ['original', 'fixed_gnn', 'ppo']:
        raise ValueError('Provide original, fixed_gnn and PPO reports in that order')
    first = reports[0]
    for report in reports:
        if report.get('training_steps') != 6000:
            raise ValueError('All branches must complete 6000 training steps')
        if (report.get('stage0_sha256') != first.get('stage0_sha256') or
                report.get('initial_mesh_sha256') != first.get('initial_mesh_sha256')):
            raise ValueError('Stage 0 checkpoint and initial mesh hashes must match')
        if report.get('validation_image_count') != first.get('validation_image_count'):
            raise ValueError('Validation image counts differ')
        if report.get('metric_definition') != first.get('metric_definition'):
            raise ValueError('Validation metric definitions differ')
        if report.get('training_sample_order') != first.get('training_sample_order'):
            raise ValueError('Training sample order definitions differ')
        config, first_config = report['configuration'], first['configuration']
        different = [key for key in COMPARABLE_OPTIONS if config.get(key) != first_config.get(key)]
        if different:
            raise ValueError('Training/evaluation settings differ: ' + ', '.join(different))
        events = report['refinement_events']
        if [item['global_step'] for item in events] != list(REFINEMENT_STEPS):
            raise ValueError('Refinement schedule differs from the requested eight steps')
        if report['method'] != 'original':
            added = [item['actual_added_faces'] for item in events]
            if any(value < 0 or value > PER_ROUND_BUDGET for value in added) or sum(added) > TOTAL_BUDGET:
                raise ValueError('Policy branch exceeded the added-face budget')
        if not all(key in report['validation_metrics'] for key in ('PSNRMeter', 'SSIMMeter', 'LPIPSMeter')):
            raise ValueError('A validation metric is missing')
    fixed_actor = (reports[1].get('fixed_policy') or {}).get('policy_sha256')
    ppo_actor = (reports[2].get('policy_initialization') or {}).get('actor_init_sha256')
    fixed_views = (reports[1].get('fixed_policy') or {}).get('views')
    ppo_views = reports[2]['configuration'].get('refine_selection_views')
    if fixed_views is not None and ppo_views is not None and fixed_views != ppo_views:
        raise ValueError('Fixed-policy and PPO selection views differ')
    return {'description': INSPIRATION, 'training_sample_order': first['training_sample_order'],
            'fixed_and_ppo_actor_initialization_matches': fixed_actor == ppo_actor if fixed_actor and ppo_actor else None,
            'metric_definition': first['metric_definition'], 'comparison_note':
            'Original refinement includes coarsening and is not constrained to the policy added-face budget.',
            'branches': [{key: report.get(key) for key in ('method', 'checkpoint', 'validation_metrics',
                         'validation_image_count', 'faces', 'vertices', 'training_seconds', 'policy_seconds',
                         'refinement_seconds', 'policy_timing_definition', 'refinement_events', 'ppo_trajectory_rounds', 'ppo_batch_count',
                         'ppo_actual_epoch_count', 'ppo_batches_with_actor_samples')} for report in reports]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--original', required=True)
    parser.add_argument('--fixed', required=True)
    parser.add_argument('--ppo', required=True)
    parser.add_argument('--output', required=True, help='new JSON file; existing files are never overwritten')
    args = parser.parse_args()
    reports = []
    for path in (args.original, args.fixed, args.ppo):
        with open(path) as source:
            reports.append(json.load(source))
    result = compare_reports(reports)
    with open(args.output, 'x') as destination:
        json.dump(result, destination, indent=2, allow_nan=False)
    print('Wrote comparison:', os.path.abspath(args.output))


if __name__ == '__main__':
    main()
