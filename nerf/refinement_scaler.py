"""Validate and restore Stage 1 AMP scaler state without silent mode changes."""
import copy


_REQUIRED_SCALER_KEYS = frozenset(('scale', 'growth_factor', 'backoff_factor', 'growth_interval', '_growth_tracker'))


def precision_info(trainer):
    requested = getattr(trainer, 'fp16', None)
    opt_requested = getattr(trainer.opt, 'fp16', None)
    if requested is not None and opt_requested is not None and bool(requested) != bool(opt_requested):
        raise ValueError('Runtime fp16 configuration disagrees with Trainer.fp16')
    if requested is None:
        requested = opt_requested
    return {'version': 'stage1_precision_v1',
            'requested_fp16': None if requested is None else bool(requested),
            'grad_scaler_enabled': bool(trainer.scaler.is_enabled())}


def checkpoint_precision(checkpoint):
    if 'scaler' not in checkpoint or not isinstance(checkpoint['scaler'], dict):
        raise ValueError('Checkpoint is missing its GradScaler state dictionary')
    state = checkpoint['scaler']
    if state and not _REQUIRED_SCALER_KEYS.issubset(state):
        raise ValueError('Checkpoint GradScaler state is incomplete: missing ' + ', '.join(sorted(_REQUIRED_SCALER_KEYS - state.keys())))
    enabled = bool(state)
    meta = checkpoint.get('precision')
    requested = None
    source = 'legacy_scaler_state'
    if meta is not None:
        if not isinstance(meta, dict) or meta.get('version') != 'stage1_precision_v1' or not isinstance(meta.get('grad_scaler_enabled'), bool):
            raise ValueError('Checkpoint precision metadata is invalid or unsupported')
        if meta['grad_scaler_enabled'] != enabled:
            raise ValueError('Checkpoint precision metadata disagrees with the saved GradScaler state')
        requested = meta.get('requested_fp16')
        if requested is not None and not isinstance(requested, bool):
            raise ValueError('Checkpoint requested_fp16 must be boolean or null')
        source = 'precision_metadata'
    options = checkpoint.get('config', {}).get('options', {})
    if isinstance(options, dict) and 'fp16' in options:
        configured = options['fp16']
        if not isinstance(configured, bool):
            raise ValueError('Checkpoint config.options.fp16 must be boolean')
        if requested is not None and requested != configured:
            raise ValueError('Checkpoint precision metadata disagrees with config.options.fp16')
        if requested is None:
            requested = configured
            source = 'trajectory_config_and_scaler_state'
    return {'requested_fp16': requested, 'grad_scaler_enabled': enabled,
            'inference_source': source, 'scaler_keys': sorted(state),
            'scaler_values': dict(state)}


def validate_scaler_compatibility(trainer, checkpoint, context):
    saved = checkpoint_precision(checkpoint)
    runtime = precision_info(trainer)
    mismatches = []
    if saved['grad_scaler_enabled'] != runtime['grad_scaler_enabled']:
        mismatches.append('grad_scaler_enabled')
    if (saved['requested_fp16'] is not None and runtime['requested_fp16'] is not None and
            saved['requested_fp16'] != runtime['requested_fp16']):
        mismatches.append('requested_fp16')
    if mismatches:
        raise ValueError('{} precision/GradScaler mismatch ({}): checkpoint requested_fp16={}, scaler_enabled={} ({}); runtime requested_fp16={}, scaler_enabled={}. Use a matching fp16/GradScaler configuration; checkpoint state was not loaded.'.format(
            context, ', '.join(mismatches), saved['requested_fp16'], saved['grad_scaler_enabled'], saved['inference_source'],
            runtime['requested_fp16'], runtime['grad_scaler_enabled']))
    return saved


def restore_scaler(trainer, checkpoint, context):
    validate_scaler_compatibility(trainer, checkpoint, context)
    expected = checkpoint['scaler']
    trainer.scaler.load_state_dict(copy.deepcopy(expected))
    if trainer.scaler.state_dict() != expected:
        raise ValueError('{} GradScaler state did not restore exactly'.format(context))
