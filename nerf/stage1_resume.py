"""Restore an interrupted full Stage 1 run with its saved command configuration."""
import copy
import glob
import json
import os

import torch


def fixed_policy_resume_options(opt, path):
    if not os.path.isfile(path):
        raise ValueError('Stage 1 resume checkpoint not found: ' + path)
    checkpoint = torch.load(path, map_location='cpu')
    required = ('model', 'stage1_topology', 'stage1_run_identity', 'stage1_fixed_policy',
                'optimizer', 'lr_scheduler', 'scaler', 'stage1_training_rng', 'epoch', 'global_step', 'stats')
    if not isinstance(checkpoint, dict) or checkpoint.get('stage') != 1 or any(key not in checkpoint for key in required):
        raise ValueError('Resume requires a full Stage 1 fixed-policy checkpoint with topology, optimizer and RNG state')
    options = checkpoint['stage1_run_identity'].get('options')
    if not isinstance(options, dict) or not options.get('stage1_fixed_policy') or not options.get('stage1_full_report'):
        raise ValueError('Checkpoint does not contain the original full fixed-policy training configuration')
    if os.path.abspath(opt.path) != os.path.abspath(options['path']):
        raise ValueError('Resume dataset path differs from the saved training configuration')
    step = int(checkpoint['global_step'])
    policy_state = checkpoint['stage1_fixed_policy']
    events = policy_state.get('events', [])
    event_steps = [int(event['global_step']) for event in events]
    if (event_steps != sorted(set(event_steps)) or any(event_step > step for event_step in event_steps) or
            sum(int(event['actual_added_faces']) for event in events) != int(policy_state.get('cumulative', -1))):
        raise ValueError('Checkpoint contains inconsistent or duplicated fixed-policy events')
    event_directory = os.path.join(options['workspace'], 'policy_refinement_events')
    events_by_step = {int(event['global_step']): event for event in events}
    for event_path in glob.glob(os.path.join(event_directory, 'step_*.json')):
        with open(event_path) as source:
            disk_event = json.load(source)
        event_step = int(disk_event['global_step'])
        if event_step > step or event_step not in event_steps:
            raise ValueError('Uncommitted refinement event file {} is not represented in the selected checkpoint; '
                             'use a matching later checkpoint or archive the event file before resuming'.format(event_path))
        if json.dumps(disk_event, sort_keys=True) != json.dumps(events_by_step[event_step], sort_keys=True):
            raise ValueError('Refinement event file {} differs from the event in the checkpoint'.format(event_path))
    for key, value in copy.deepcopy(options).items():
        setattr(opt, key, value)
    opt.ckpt = os.path.abspath(path)
    opt.stage1_resume_checkpoint = os.path.abspath(path)
    return opt, checkpoint
