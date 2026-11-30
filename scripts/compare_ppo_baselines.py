"""Validate and compare two completed 6000-step PPO reports without overwriting results."""
import argparse
import json
from scripts.compare_short_stage1 import COMPARABLE_OPTIONS

PPO_OPTIONS = ('refine_policy', 'refine_action_mode', 'refine_candidate_mode', 'refine_candidate_fraction',
               'refine_area_fraction', 'refine_texture_fraction', 'refine_min_face_area',
               'refine_graph_self_loops', 'refine_rank_stop', 'refine_gradient_ema_beta',
               'refine_selection_views', 'refine_rl_reward_views', 'refine_evaluation_views',
               'refine_face_budget', 'refine_experiment_steps', 'refine_multiround_horizon',
               'refine_multiround_gamma', 'refine_multiround_sil_weight', 'refine_multiround_rgb_weight',
               'refine_multiround_grad_weight', 'refine_multiround_face_cost', 'refine_silhouette_radius',
               'refine_rl_lr', 'refine_ppo_clip', 'refine_ppo_epochs', 'refine_ppo_value_coef',
               'refine_ppo_entropy_coef', 'refine_ppo_bootstrap_steps')


def compare(critic, loo):
    for r, mode in ((critic, 'critic'), (loo, 'leave_one_out')):
        if r.get('method') != 'ppo' or r.get('training_steps') != 6000 or r.get('ppo_baseline', 'critic') != mode:
            raise ValueError('Expected completed critic and leave-one-out PPO reports')
    for key in ('stage0_sha256', 'initial_mesh_sha256', 'metric_definition', 'validation_image_count', 'training_sample_order'):
        if critic.get(key) is None or critic.get(key) != loo.get(key):
            raise ValueError('Missing or mismatched comparison field: ' + key)
    a, b = critic['configuration'], loo['configuration']
    different = [k for k in COMPARABLE_OPTIONS + PPO_OPTIONS if a.get(k) != b.get(k)]
    if different:
        raise ValueError('Training or PPO settings differ: ' + ', '.join(different))
    ai, bi = critic['policy_initialization'], loo['policy_initialization']
    if not ai.get('actor_init_sha256') or ai.get('actor_init_sha256') != bi.get('actor_init_sha256'):
        raise ValueError('Initial actor hashes differ or are missing')
    if [x['global_step'] for x in critic['refinement_events']] != [x['global_step'] for x in loo['refinement_events']]:
        raise ValueError('Refinement schedules differ')
    keys = ('checkpoint', 'validation_metrics', 'faces', 'vertices', 'training_seconds', 'policy_seconds',
            'refinement_events', 'ppo_batch_count', 'ppo_actual_epoch_count', 'ppo_batches')
    return {'note': 'Leave-one-out baseline does not guarantee unbiased gradients and does not reproduce LeGS advantage calculation.',
            'actor_init_sha256': ai['actor_init_sha256'],
            'critic': {k: critic.get(k) for k in keys}, 'leave_one_out': {k: loo.get(k) for k in keys}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--critic', required=True); parser.add_argument('--leave-one-out', required=True)
    parser.add_argument('--output', required=True, help='new JSON file; never overwritten')
    args = parser.parse_args()
    with open(args.critic) as f: a = json.load(f)
    with open(args.leave_one_out) as f: b = json.load(f)
    result = compare(a, b)
    with open(args.output, 'x') as f: json.dump(result, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
