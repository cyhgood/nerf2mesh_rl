"""Validate explicit Stage 0 initialization before starting a Stage 1 run."""
import hashlib
import os

import torch


NETWORK_PREFIXES = ('encoder.', 'encoder_color.', 'sigma_net.', 'color_net.', 'specular_net.')


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def normalize_compiled_state(state):
    result = {}
    for key, value in state.items():
        # torch.compile and DDP can each wrap the model or a submodule.
        parts = [part for part in key.split('.') if part not in ('_orig_mod', 'module')]
        name = '.'.join(parts)
        if name in result:
            raise ValueError('Ambiguous checkpoint keys after wrapper normalization: ' + name)
        result[name] = value
    return result


def load_stage0_network(model, path, device='cpu'):
    if not os.path.isfile(path):
        raise ValueError('Explicit Stage 0 checkpoint does not exist: ' + path)
    checkpoint = torch.load(path, map_location=device)
    if not isinstance(checkpoint, dict):
        raise ValueError('Stage 0 checkpoint must be a state dictionary or contain model')
    if 'stage' in checkpoint and checkpoint['stage'] != 0:
        raise ValueError('Explicit initialization checkpoint is not Stage 0')
    state = checkpoint.get('model', checkpoint)
    if not isinstance(state, dict):
        raise ValueError('Stage 0 checkpoint model is not a state dictionary')
    state = normalize_compiled_state(state)
    target = model.state_dict()
    target_names = {name: name for name in target}
    canonical = normalize_compiled_state(target_names)
    parameter_names = {name for name, _ in model.named_parameters()}
    required = [name for name in canonical if name.startswith(NETWORK_PREFIXES) and canonical[name] in parameter_names]
    absent_families = [prefix for prefix in NETWORK_PREFIXES if not any(name.startswith(prefix) for name in required)]
    if absent_families:
        raise ValueError('Current model is missing critical Stage 0 network groups: ' + ', '.join(absent_families))
    for name in required:
        if name not in state:
            raise ValueError('Stage 0 checkpoint missing critical network weight: ' + name)
        value, dest = state[name], target[canonical[name]]
        if not torch.is_tensor(value) or value.shape != dest.shape:
            raise ValueError('Stage 0 checkpoint shape mismatch: ' + name)
        if not torch.isfinite(value).all().item():
            raise ValueError('Stage 0 checkpoint has nonfinite network weight: ' + name)
    compatible = {}
    for name, value in state.items():
        if name in canonical and name != 'vertices_offsets' and torch.is_tensor(value):
            dest = target[canonical[name]]
            if value.shape == dest.shape:
                compatible[canonical[name]] = value
    model.load_state_dict(compatible, strict=False)
    loaded = model.state_dict()
    for name in required:
        expected = state[name].to(device=loaded[canonical[name]].device, dtype=loaded[canonical[name]].dtype)
        if not torch.equal(loaded[canonical[name]], expected):
            raise RuntimeError('Stage 0 network weight verification failed: ' + name)
    return {'path': os.path.abspath(path), 'sha256': sha256_file(path),
            'verified_network_keys': sorted(required)}
