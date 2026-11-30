"""Read-only recovery of a completed Stage 1 checkpoint for test and export."""
import copy
import json
import os
from types import SimpleNamespace

import torch

from nerf.stage0_initialization import sha256_file
from nerf.stage1_topology_checkpoint import restore_topology


def read_recovery_checkpoint(path):
    if not os.path.isfile(path):
        raise ValueError('Stage 1 recovery checkpoint does not exist: ' + path)
    checkpoint = torch.load(path, map_location='cpu')
    if not isinstance(checkpoint, dict) or checkpoint.get('stage') != 1:
        raise ValueError('Recovery requires a Stage 1 training checkpoint')
    if 'model' not in checkpoint or 'stage1_topology' not in checkpoint:
        raise ValueError('Checkpoint lacks the saved Stage 1 model or topology; refusing to guess a mesh')
    config = checkpoint.get('stage1_run_identity', {}).get('options')
    if not isinstance(config, dict) or 'iters' not in config:
        raise ValueError('Checkpoint lacks the original Stage 1 run configuration; cannot verify evaluation settings')
    if int(checkpoint.get('global_step', -1)) < int(config['iters']):
        raise ValueError('Checkpoint training is not complete: step {} < {}'.format(checkpoint.get('global_step'), config['iters']))
    if not isinstance(checkpoint['model'], dict) or 'vertices_offsets' not in checkpoint['model']:
        raise ValueError('Stage 1 recovery checkpoint lacks vertex offsets')
    try:
        restore_topology(SimpleNamespace(), checkpoint['stage1_topology'], checkpoint['model']['vertices_offsets'], 'cpu')
    except (KeyError, TypeError, AttributeError, IndexError) as error:
        raise ValueError('Stage 1 recovery checkpoint has malformed mesh topology') from error
    return checkpoint


def recovery_options(opt, checkpoint, checkpoint_path, output_path):
    """Use saved training/render options, overriding only the dataset and output destination."""
    dataset = opt.path
    config = copy.deepcopy(checkpoint['stage1_run_identity']['options'])
    for key, value in config.items():
        setattr(opt, key, value)
    opt.path = dataset
    opt.workspace = os.path.abspath(output_path)
    opt.stage1_recovery_checkpoint = os.path.abspath(checkpoint_path)
    opt.stage1_recovery_output = os.path.abspath(output_path)
    opt.stage1_full_report = False
    opt.stage1_short_compare = False
    opt.stage1_fixed_policy = ''
    opt.stage0_checkpoint = ''
    opt.ckpt = 'scratch'
    opt.mesh = ''
    opt.test = False
    opt.gui = False
    opt.O = False
    return opt


def restore_recovery_checkpoint(trainer, checkpoint, path):
    state = checkpoint['model']
    restore_topology(trainer.model, checkpoint['stage1_topology'], state['vertices_offsets'], trainer.device)
    trainer.model.load_state_dict(state, strict=True)
    trainer.epoch = int(checkpoint['epoch'])
    trainer.global_step = int(checkpoint['global_step'])
    trainer.training_seconds = float(checkpoint.get('training_seconds', 0.))
    trainer.model.eval()
    metadata = {'checkpoint': os.path.abspath(path), 'checkpoint_sha256': sha256_file(path),
                'checkpoint_global_step': trainer.global_step, 'checkpoint_epoch': trainer.epoch,
                'training_seconds': trainer.training_seconds,
                'faces': len(trainer.model.triangles), 'vertices': len(trainer.model.vertices),
                'source_run_identity': checkpoint.get('stage1_run_identity'),
                'fixed_policy': checkpoint.get('stage1_fixed_policy', {}).get('identity'),
                'early_mesh_experiment': checkpoint.get('stage1_fixed_policy', {}).get('identity', {}).get('early_mesh_experiment', False)}
    trainer.log('[INFO] Recovered completed Stage 1 checkpoint: {}'.format(metadata['checkpoint']))
    return metadata


def run_recovery_evaluation(trainer, checkpoint, path, test_loader):
    report = restore_recovery_checkpoint(trainer, checkpoint, path)
    if not test_loader.has_gt:
        raise ValueError('Recovery evaluation requires ground-truth test images')
    trainer.log('[INFO] Evaluating recovered checkpoint on the test split; no training will be performed')
    trainer.evaluate(test_loader)
    report.update({'dataset': os.path.abspath(trainer.opt.path), 'test_image_count': len(test_loader._data.poses),
                   'test_metrics': trainer.last_evaluation_metrics,
                   'metric_definition': 'mean per-image PSNR, torchmetrics SSIM, VGG LPIPS; model render on white background, saved color_space',
                   'output_directory': trainer.workspace, 'export_status': 'pending'})
    report_path = os.path.join(trainer.workspace, 'stage1_recovery_report.json')
    def write_report():
        temporary = report_path + '.tmp'
        with open(temporary, 'w') as output:
            json.dump(report, output, indent=2, allow_nan=False)
        os.replace(temporary, report_path)
    write_report()
    trainer.export_stage1(resolution=trainer.opt.texture_size)
    report.update(export_status='complete',
                  mesh=os.path.join(trainer.workspace, 'mesh_stage1', 'mesh_0.obj'),
                  textures=[os.path.join(trainer.workspace, 'mesh_stage1', 'feat{}_0.png'.format(i)) for i in (0, 1)])
    write_report()
    trainer.log('[INFO] Recovery report written to {}'.format(report_path))
    return report
