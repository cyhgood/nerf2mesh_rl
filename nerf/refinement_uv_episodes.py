"""Collect independent UV episodes before committing a shared PPO update."""
from pathlib import Path

import torch

from nerf.refinement_fft import CAPACITY_WINDOW
from nerf.refinement_multiround import _configuration_differences, _save, lineage_returns, run_multiround
from nerf.refinement_ppo import prepare_ppo_batch, ppo_update
from nerf.refinement_rl import file_sha256
from nerf.uv_refinement import restore_uv_bootstrap, validate_uv_checkpoint

EPISODE_VERSION = 'uv_ppo_episode_batch_v1'


def _policy_state(state):
    return {key: state[key] for key in ('policy', 'ppo_critic', 'policy_optimizer') if key in state}


def _episode_record(active):
    config = active['config']
    return {'episode_id': config['episode_id'], 'seed': config['seed'],
            'selection_views': config['selection_views'], 'reward_views': config['reward_views'],
            'evaluation_views': config['evaluation_views'], 'transitions': active['transitions'],
            'training_seeds': [(config['seed'] + i) % 2**32 for i in range(len(active['transitions']))],
            'generator_state': active['generator_state'], 'ppo_rng_state': active['ppo_rng_state'],
            'final_global_step': active['global_step'], 'bootstrap_sha256': config['checkpoint_sha256']}


def run_uv_episodes(trainer, train_data, val_data, selection, evaluation):
    opt = trainer.opt
    per_update = opt.refine_ppo_episodes_per_update
    updates = getattr(opt, 'refine_ppo_episode_updates', 1)
    horizon = opt.refine_multiround_horizon
    if (per_update < 2 or updates < 1 or horizon < 1 or opt.refine_multiround_rounds != horizon or
            not getattr(opt, 'stage1_uv_joint', False) or not getattr(opt, 'refine_fft_detail', False) or
            getattr(opt, 'refine_fft_detail_window', None) != CAPACITY_WINDOW or
            getattr(opt, 'refine_texture_observation', None) != 'fft' or
            getattr(opt, 'refine_uv_resume_audit', False) or getattr(opt, 'refine_stop_after_round', 0) or
            not opt.refine_multiround_resume):
        raise ValueError('Multi-episode PPO requires paired_capacity UV, rounds equal to horizon and an input checkpoint')

    output = Path(opt.refine_experiment_output).resolve()
    destination = output / 'episodes.pt'
    supplied = Path(opt.refine_multiround_resume).resolve()
    loaded = torch.load(supplied, map_location='cpu')
    resuming = loaded.get('version') == EPISODE_VERSION
    if resuming and supplied != destination:
        raise ValueError('Resume episodes.pt in its original output directory')
    bootstrap_path = Path(loaded['config']['bootstrap']).resolve() if resuming else supplied
    bootstrap_hash = file_sha256(bootstrap_path)
    bootstrap = torch.load(bootstrap_path, map_location='cpu') if resuming else loaded
    mesh_hash, stage0_hash = file_sha256(opt.mesh), file_sha256(opt.stage0_checkpoint)
    if (bootstrap.get('stage') != 1 or bootstrap.get('bootstrap_steps') != opt.refine_ppo_bootstrap_steps or
            bootstrap.get('initial_mesh_sha256') != mesh_hash or bootstrap.get('stage0_sha256') != stage0_hash):
        raise ValueError('Episode bootstrap, original mesh, Stage 0 or warmup does not match')
    validate_uv_checkpoint(bootstrap, opt.stage1_uv_atlas_size)
    from nerf.refinement_scaler import validate_scaler_compatibility
    validate_scaler_compatibility(trainer, bootstrap, 'Episode UV bootstrap')
    if resuming and loaded.get('active') is not None:
        validate_scaler_compatibility(trainer, loaded['active'], 'Active PPO episode')
    config = {'bootstrap': str(bootstrap_path), 'bootstrap_sha256': bootstrap_hash,
              'mesh_sha256': mesh_hash, 'stage0_sha256': stage0_hash, 'selection_views': selection,
              'evaluation_views': evaluation, 'episodes_per_update': per_update, 'updates': updates,
              'options': {key: value for key, value in vars(opt).items()
                          if key not in ('refine_multiround_resume', 'refine_experiment_output', 'ckpt')}}
    for name in ('refine_ppo_init_actor', 'refine_ppo_init_critic'):
        path = getattr(opt, name, '')
        if path:
            config[name + '_sha256'] = file_sha256(path)
    if resuming:
        differences = list(_configuration_differences(loaded['config'], config))
        if differences:
            raise ValueError('Episode checkpoint configuration or source hashes differ: ' + ', '.join(differences))
        progress = loaded
    else:
        output.mkdir(parents=True, exist_ok=False)
        progress = {'version': EPISODE_VERSION, 'config': config, 'active': None, 'pending': [], 'policy_state': None,
                    'updates': [], 'next_episode': 1}
        _save(str(destination), progress)

    def save_episode(state):
        if state['config']['checkpoint_sha256'] != bootstrap_hash or state['config']['mesh_sha256'] != mesh_hash:
            raise ValueError('UV bootstrap or mesh changed during episode collection')
        progress['active'] = state
        _save(str(destination), progress)

    original = {key: getattr(opt, key) for key in ('seed', 'ckpt', 'refine_multiround_resume',
                                                    'refine_experiment_output', 'refine')}
    try:
        while len(progress['updates']) < updates:
            episode_id = progress['next_episode']
            episode_dir = output / 'episode_{:04d}'.format(episode_id)
            if getattr(opt, 'refine_observation_graph', False):
                episode_dir.mkdir(exist_ok=True)
            active = progress['active']
            if active is None:
                restore_uv_bootstrap(trainer, bootstrap, opt.stage1_uv_atlas_size)
            opt.seed = (original['seed'] + (episode_id - 1) * (horizon + 1)) % 2**32
            opt.ckpt = str(bootstrap_path)
            opt.refine = original['refine']
            opt.refine_experiment_output = str(episode_dir)
            opt.refine_multiround_resume = str(destination) if active is not None else ''
            actor, critic, optimizer = run_multiround(
                trainer, train_data, val_data, selection, evaluation,
                episode={'id': episode_id, 'active': active,
                         'policy': progress['policy_state'], 'save': save_episode})
            active = progress['active']
            record = _episode_record(active)
            collection = progress['pending'] + [record]
            episode_ids = [item['episode_id'] for item in collection]
            if episode_ids != list(range(episode_id - len(collection) + 1, episode_id + 1)):
                raise ValueError('Pending episode IDs do not match the current progress')
            if len(collection) == per_update:
                # Compute lineage before concatenating. Each transition keeps its
                # own graph, sampled probabilities, local face IDs and episode.
                returns = [lineage_returns(item['transitions'], opt.refine_multiround_gamma)
                           for item in collection]
                transitions = [dict(t, episode_id=item['episode_id'])
                               for item in collection for t in item['transitions']]
                batch, stats = prepare_ppo_batch(actor, critic, transitions,
                                                 [value for values in returns for value in values])
                ppo = active['config']['ppo']
                epochs = ppo_update(actor, critic, optimizer, batch, ppo['clip'], ppo['epochs'],
                                    ppo['value_coef'], ppo['entropy_coef'])
                for item, values in zip(collection, returns):
                    item['lineage_returns'] = values
                number = len(progress['updates']) + 1
                archive = 'batch_{:04d}.pt'.format(number)
                update = {'batch': stats, 'epochs': epochs, 'episode_ids': episode_ids,
                          'archive': archive}
                _save(str(output / archive), {'episodes': collection, 'update': update, 'config': config})
                policy = {'policy': actor.state_dict(), 'policy_optimizer': optimizer.state_dict()}
                if critic is not None:
                    policy['ppo_critic'] = critic.state_dict()
                progress['updates'].append(update)
                progress['pending'] = []
            else:
                policy = _policy_state(active)
                progress['pending'] = collection
            progress.update(active=None, policy_state=policy, next_episode=episode_id + 1,
                            last_generator_state=active['generator_state'], last_rng_state=active['ppo_rng_state'])
            _save(str(destination), progress)
            trainer.log('[INFO] UV episode {} collected; {} updates committed'.format(episode_id, len(progress['updates'])))
    finally:
        for key, value in original.items():
            setattr(opt, key, value)
    return progress
