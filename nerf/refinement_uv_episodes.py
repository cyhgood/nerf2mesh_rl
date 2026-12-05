"""Collect independent UV episodes before committing a shared PPO update."""
from pathlib import Path
import copy
import random

import numpy as np
import torch

from nerf.refinement_fft import CAPACITY_WINDOW
from nerf.refinement_multiround import _configuration_differences, _save, lineage_returns, run_multiround
from nerf.refinement_ppo import prepare_ppo_batch, ppo_update, paired_credit_breakdown
from nerf.refinement_rl import file_sha256
from nerf.uv_refinement import restore_uv_bootstrap, validate_uv_checkpoint

EPISODE_VERSION = 'uv_ppo_episode_batch_v1'


def _policy_state(state):
    return {key: state[key] for key in ('policy', 'ppo_critic', 'policy_optimizer') if key in state}


def _episode_record(active):
    config = active['config']
    from nerf.refinement_uv_evaluation import _state_hash
    sampled_actor = _state_hash(active['policy'])
    sampled_critic = _state_hash(active.get('ppo_critic'))
    initialization = active.get('policy_initialization')
    if initialization and initialization.get('version') == 'ppo_policy_initialization_v1':
        if (initialization['actor']['weights_sha256'] != sampled_actor or
                (active.get('ppo_critic') is not None and initialization['critic']['weights_sha256'] != sampled_critic)):
            raise ValueError('Actor or critic changed during episode collection')
    rounds = []
    for transition in active['transitions']:
        uv = (transition.get('training_losses') or {}).get('uv') or {}
        paired = transition.get('paired_reward_diagnostics') or {}
        control = paired.get('control') or {}
        rewards = np.asarray(transition['reward'])
        rounds.append({'round': transition['round'], 'faces_before': transition['faces_before'],
                       'faces_after': transition['faces_after'], 'added_faces': transition['event']['added_faces'],
                       'training_indices': list(transition['training_indices']),
                       'uv': {key: uv.get(key) for key in ('solver', 'attempted', 'accepted', 'rejected', 'reasons', 'skipped')},
                       'valid_reward_faces': int(np.isfinite(rewards).sum()),
                       'paired_valid_face_counts': paired.get('valid_face_counts'),
                       'control_seconds': control.get('seconds'), 'control_cuda_peak_extra_bytes': control.get('cuda_peak_extra_bytes'),
                       'control_live_state_isolation': control.get('live_state_isolation')})
    return {'episode_id': config['episode_id'], 'seed': config['seed'],
            'selection_views': config['selection_views'], 'reward_views': config['reward_views'],
            'evaluation_views': config['evaluation_views'], 'transitions': active['transitions'],
            'training_seeds': [(config['seed'] + i) % 2**32 for i in range(len(active['transitions']))],
            'generator_state': active['generator_state'], 'ppo_rng_state': active['ppo_rng_state'],
            'final_global_step': active['global_step'], 'bootstrap_sha256': config['checkpoint_sha256'],
            'source': active.get('episode_source'),
            'bootstrap_start': active.get('episode_start'), 'policy_initialization': initialization,
            'sampled_policy_sha256': sampled_actor,
            'sampled_critic_sha256': sampled_critic,
            'sampled_optimizer_sha256': _state_hash(active['policy_optimizer']),
            'rounds': rounds, 'valid_actor_samples': None, 'valid_critic_samples': None}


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
    registry = None
    manifest_path = getattr(opt, 'refine_ppo_source_manifest', '')
    if manifest_path:
        from nerf.refinement_uv_sources import load_sources
        registry = load_sources(trainer, manifest_path)
        first = registry['sources'][0]
        if (Path(opt.mesh).resolve() != Path(first['mesh']) or
                Path(opt.stage0_checkpoint).resolve() != Path(first['stage0_checkpoint']) or
                Path(opt.path).resolve() != Path(first['dataset'])):
            raise ValueError('CLI dataset, mesh and Stage 0 must match the first training source')
        if (list(selection) != first['selection_views'] or list(evaluation) != first['evaluation_views'] or
                list(opt.refine_rl_reward_views or selection) != first['reward_views']):
            raise ValueError('CLI selection, reward and validation views must match the first training source')
        if not resuming and supplied != Path(first['bootstrap']):
            raise ValueError('A new multi-source campaign must start with the first manifest bootstrap')
    bootstrap_path = Path(loaded['config']['bootstrap']).resolve() if resuming else supplied
    bootstrap_hash = file_sha256(bootstrap_path)
    bootstrap = torch.load(bootstrap_path, map_location='cpu') if resuming else loaded
    mesh_hash, stage0_hash = file_sha256(opt.mesh), file_sha256(opt.stage0_checkpoint)
    if (bootstrap.get('stage') != 1 or bootstrap.get('bootstrap_steps') != opt.refine_ppo_bootstrap_steps or
            bootstrap.get('initial_mesh_sha256') != mesh_hash or bootstrap.get('stage0_sha256') != stage0_hash):
        raise ValueError('Episode bootstrap, original mesh, Stage 0 or warmup does not match')
    validate_uv_checkpoint(bootstrap, opt.stage1_uv_atlas_size)
    from nerf.refinement_scaler import validate_scaler_compatibility, precision_info
    validate_scaler_compatibility(trainer, bootstrap, 'Episode UV bootstrap')
    if resuming and loaded.get('active') is not None:
        validate_scaler_compatibility(trainer, loaded['active'], 'Active PPO episode')
    if resuming and 'scaler' in loaded:
        validate_scaler_compatibility(trainer, loaded, 'PPO episode progress')
    config = {'bootstrap': str(bootstrap_path), 'bootstrap_sha256': bootstrap_hash,
              'mesh_sha256': mesh_hash, 'stage0_sha256': stage0_hash, 'selection_views': selection,
              'evaluation_views': evaluation, 'episodes_per_update': per_update, 'updates': updates,
              'options': {key: value for key, value in vars(opt).items()
                          if key not in ('refine_multiround_resume', 'refine_experiment_output', 'ckpt',
                                         'refine_ppo_source_manifest', 'refine_record_dataset_provenance')
                          and not (key == 'refine_rank_stop_state' and not value)}}
    if registry is not None:
        config['source_registry'] = registry
    for name in ('refine_ppo_init_actor', 'refine_ppo_init_critic'):
        path = getattr(opt, name, '')
        if path:
            config[name + '_sha256'] = file_sha256(path)
    if resuming:
        differences = list(_configuration_differences(loaded['config'], config))
        if differences:
            raise ValueError('Episode checkpoint configuration or source hashes differ: ' + ', '.join(differences))
        from nerf.refinement_fft import FFT_CAPACITY_FEATURE_VERSION
        from nerf.refinement_gnn import validate_fft_graph
        from nerf.refinement_uv_evaluation import _state_hash
        saved_policy = loaded.get('policy_state')
        active_state = loaded.get('active')
        for label, state in (('shared policy', saved_policy), ('active episode', active_state)):
            if state is None:
                continue
            for key in (('policy', 'ppo_critic') if getattr(opt, 'refine_ppo_baseline', 'critic') == 'critic' else ('policy',)):
                encoder = state.get(key, {}).get('node_encoder.weight')
                if not torch.is_tensor(encoder) or tuple(encoder.shape) != (32, 20):
                    raise ValueError('{} {} weights do not match paired_capacity feature dimensions'.format(label, key))
            if 'policy_optimizer' not in state:
                raise ValueError(label + ' is missing PPO optimizer state')
        if active_state is not None and saved_policy is not None:
            for key in ('policy', 'ppo_critic', 'policy_optimizer'):
                if _state_hash(active_state.get(key)) != _state_hash(saved_policy.get(key)):
                    raise ValueError('Active episode {} differs from saved shared state'.format(key))
        def matches_source(item):
            if registry is None:
                return item.get('bootstrap_sha256') == bootstrap_hash
            source = item.get('source') or {}
            return any(source == entry and item.get('bootstrap_sha256') == entry['bootstrap_sha256']
                       for entry in registry['sources'])
        for item in loaded.get('pending', []):
            if not matches_source(item):
                raise ValueError('Pending episode bootstrap provenance differs')
            for key in ('sampled_policy_sha256', 'sampled_critic_sha256', 'sampled_optimizer_sha256'):
                if key not in item:
                    raise ValueError('Pending legacy episode lacks {}: cannot verify a common sampling policy; start a new batch'.format(key))
            if saved_policy is None or any(item[field] != _state_hash(value) for field, value in (
                    ('sampled_policy_sha256', saved_policy['policy']),
                    ('sampled_critic_sha256', saved_policy.get('ppo_critic')),
                    ('sampled_optimizer_sha256', saved_policy['policy_optimizer']))):
                raise ValueError('Pending episode sampling policy, critic or optimizer differs from saved shared state')
        completed = loaded.get('completed_episodes', [])
        if any(not matches_source(item) for item in completed):
            raise ValueError('Completed episode bootstrap provenance differs')
        collections = [item['transitions'] for item in loaded.get('pending', []) + completed]
        if active_state is not None:
            collections.append(active_state['transitions'])
        for transitions in collections:
            for transition in transitions:
                graph = transition.get('policy_graph') or {}
                if graph.get('texture_feature_version') != FFT_CAPACITY_FEATURE_VERSION:
                    raise ValueError('Texture feature version mismatch in saved episode trajectory')
                validate_fft_graph(graph, True, CAPACITY_WINDOW)
        progress = loaded
        if 'completed_episodes' not in progress:
            progress['completed_episodes'] = []
            progress['legacy_completed_episode_archives'] = [item.get('archive') for item in progress.get('updates', [])]
        if active_state is not None and active_state.get('episode_start') is None:
            trainer.log('[WARN] Legacy active episode lacks bootstrap start-state evidence; source hash is checked but start-state equality cannot be established')
    else:
        output.mkdir(parents=True, exist_ok=False)
        progress = {'version': EPISODE_VERSION, 'config': config, 'active': None, 'pending': [], 'policy_state': None,
                    'completed_episodes': [], 'updates': [], 'next_episode': 1,
                    'precision': precision_info(trainer), 'scaler': trainer.scaler.state_dict(),
                    'recovery_boundary': 'initialization, completed rounds, completed episodes and committed PPO batches; interrupted round or PPO update is replayed from its last saved boundary'}
        _save(str(destination), progress)

    def save_episode(state):
        if state['config']['checkpoint_sha256'] != bootstrap_hash or state['config']['mesh_sha256'] != mesh_hash:
            raise ValueError('UV bootstrap or mesh changed during episode collection')
        progress['active'] = state
        _save(str(destination), progress)

    original = {key: getattr(opt, key) for key in ('seed', 'ckpt', 'refine_multiround_resume',
                                                    'refine_experiment_output', 'refine')}
    if registry is not None:
        original.update({key: getattr(opt, key) for key in ('path', 'mesh', 'stage0_checkpoint', 'refine_rl_reward_views')})
    try:
        if resuming and progress.get('active') is None and progress.get('last_rng_state') is not None:
            rng = progress['last_rng_state']
            random.setstate(rng['python']); np.random.set_state(rng['numpy']); torch.set_rng_state(rng['torch'].cpu())
            if rng['cuda'] is not None:
                torch.cuda.set_rng_state_all([value.cpu() for value in rng['cuda']])
        while len(progress['updates']) < updates:
            episode_id = progress['next_episode']
            episode_source = None
            episode_train, episode_val = train_data, val_data
            episode_selection, episode_evaluation = selection, evaluation
            if registry is not None:
                from nerf.refinement_uv_sources import load_sources, load_scene_datasets
                if load_sources(trainer, manifest_path) != registry:
                    raise ValueError('Training source registry changed during the campaign')
                episode_source = copy.deepcopy(registry['sources'][(episode_id - 1) % len(registry['sources'])])
                bootstrap_path = Path(episode_source['bootstrap'])
                bootstrap_hash = episode_source['bootstrap_sha256']
                mesh_hash = episode_source['mesh_sha256']
                bootstrap = torch.load(bootstrap_path, map_location='cpu')
                opt.path, opt.mesh, opt.stage0_checkpoint = (episode_source['dataset'], episode_source['mesh'], episode_source['stage0_checkpoint'])
                opt.refine_rl_reward_views = episode_source['reward_views']
                episode_train, episode_val = load_scene_datasets(trainer, episode_source)
                episode_selection, episode_evaluation = episode_source['selection_views'], episode_source['evaluation_views']
            episode_dir = output / 'episode_{:04d}'.format(episode_id)
            if getattr(opt, 'refine_observation_graph', False):
                episode_dir.mkdir(exist_ok=True)
            active = progress['active']
            if active is not None and registry is not None and active.get('episode_source') != episode_source:
                raise ValueError('Active episode source does not match its deterministic schedule')
            if active is None:
                restore_uv_bootstrap(trainer, bootstrap, opt.stage1_uv_atlas_size)
                from nerf.refinement_uv_evaluation import _live_state, _state_hash
                live = _live_state(trainer)
                actual = {key: _state_hash(value) for key, value in live.items()}
                expected = {key: _state_hash(bootstrap[key]) for key in live}
                changed = [key for key in expected if expected[key] != actual[key]]
                if changed:
                    raise RuntimeError('Episode bootstrap restore differs in: ' + ', '.join(changed))
                start_evidence = {'bootstrap_sha256': bootstrap_hash, 'bootstrap_state_sha256': expected,
                                  'restored_state_sha256': actual, 'exact_match': True}
            else:
                start_evidence = active.get('episode_start')
                if start_evidence is not None:
                    from nerf.refinement_uv_evaluation import _state_hash
                    keys = ('model', 'stage1_topology', 'uv_state', 'mesh_optimizer', 'mesh_scheduler', 'scaler', 'global_step')
                    expected = {key: _state_hash(bootstrap[key]) for key in keys}
                    if (start_evidence.get('bootstrap_sha256') != bootstrap_hash or
                            start_evidence.get('bootstrap_state_sha256') != expected or
                            start_evidence.get('restored_state_sha256') != expected or
                            start_evidence.get('exact_match') is not True):
                        raise ValueError('Active episode bootstrap provenance differs')
            opt.seed = (original['seed'] + (episode_id - 1) * (horizon + 1)) % 2**32
            opt.ckpt = str(bootstrap_path)
            opt.refine = original['refine']
            opt.refine_experiment_output = str(episode_dir)
            opt.refine_multiround_resume = str(destination) if active is not None else ''
            actor, critic, optimizer = run_multiround(
                trainer, episode_train, episode_val, episode_selection, episode_evaluation,
                episode={'id': episode_id, 'active': active, 'start_evidence': start_evidence,
                         'source': episode_source, 'policy': progress['policy_state'], 'save': save_episode})
            active = progress['active']
            record = _episode_record(active)
            collection = progress['pending'] + [record]
            episode_ids = [item['episode_id'] for item in collection]
            if episode_ids != list(range(episode_id - len(collection) + 1, episode_id + 1)):
                raise ValueError('Pending episode IDs do not match the current progress')
            for field in ('sampled_policy_sha256', 'sampled_critic_sha256', 'sampled_optimizer_sha256'):
                if any(field not in item for item in collection):
                    raise ValueError('Pending legacy episode lacks {}: cannot verify a common sampling policy; start a new batch'.format(field))
                if len({item[field] for item in collection}) != 1:
                    raise ValueError('Episodes in a PPO batch used different ' + field)
            if len(collection) == per_update:
                # Compute lineage before concatenating. Each transition keeps its
                # own graph, sampled probabilities, local face IDs and episode.
                returns = [lineage_returns(item['transitions'], opt.refine_multiround_gamma)
                           for item in collection]
                transitions = [dict(t, episode_id=item['episode_id'])
                               for item in collection for t in item['transitions']]
                batch, stats = prepare_ppo_batch(actor, critic, transitions,
                                                 [value for values in returns for value in values])
                if stats['valid_actor_samples'] == 0:
                    raise ValueError('PPO episode batch has no valid actor samples; update was not committed')
                offset = 0
                for item, values in zip(collection, returns):
                    items = batch[offset:offset + len(item['transitions'])]
                    item['valid_actor_samples'] = sum(step['advantage'] is not None for row in items for step in row['steps'])
                    item['valid_critic_samples'] = sum(len(row['critic_nodes']) for row in items)
                    for transition, row, value in zip(item['transitions'], items, values):
                        transition['ppo_decisions'] = [{key: step[key] for key in
                            ('face', 'budget', 'old_logp', 'status', 'target', 'old_value', 'baseline', 'raw_advantage', 'advantage')}
                            for step in row['steps']]
                        if transition.get('paired_reward_diagnostics') is not None:
                            for decision, step in zip(transition['ppo_decisions'], row['steps']):
                                decision['credit_breakdown'] = paired_credit_breakdown(transition, value, step)
                    offset += len(items)
                ppo = active['config']['ppo']
                epochs = ppo_update(actor, critic, optimizer, batch, ppo['clip'], ppo['epochs'],
                                    ppo['value_coef'], ppo['entropy_coef'])
                for item, values in zip(collection, returns):
                    item['lineage_returns'] = values
                number = len(progress['updates']) + 1
                archive = 'batch_{:04d}.pt'.format(number)
                retry = 0
                while (output / archive).exists():
                    retry += 1
                    archive = 'batch_{:04d}_retry_{:04d}.pt'.format(number, retry)
                update = {'batch': stats, 'epochs': epochs, 'episode_ids': episode_ids,
                          'archive': archive, 'episode_actor_samples': [item['valid_actor_samples'] for item in collection],
                          'episode_critic_samples': [item['valid_critic_samples'] for item in collection]}
                _save(str(output / archive), {'episodes': collection, 'update': update, 'config': config})
                policy = {'policy': actor.state_dict(), 'policy_optimizer': optimizer.state_dict()}
                if critic is not None:
                    policy['ppo_critic'] = critic.state_dict()
                progress['updates'].append(update)
                progress.setdefault('completed_episodes', []).extend(collection)
                progress['pending'] = []
            else:
                policy = _policy_state(active)
                progress['pending'] = collection
            progress.update(active=None, policy_state=policy, next_episode=episode_id + 1,
                            last_generator_state=active['generator_state'],
                            last_rng_state={'python': random.getstate(), 'numpy': np.random.get_state(),
                                            'torch': torch.get_rng_state(),
                                            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
                            precision=precision_info(trainer), scaler=trainer.scaler.state_dict())
            _save(str(destination), progress)
            trainer.log('[INFO] UV episode {} collected; {} updates committed'.format(episode_id, len(progress['updates'])))
    finally:
        for key, value in original.items():
            setattr(opt, key, value)
    return progress
