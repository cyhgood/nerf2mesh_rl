"""Print a shell-quoted new short PPO command using a prior critic report."""
import argparse
import ast
import hashlib
import json
import os
import shlex


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def argument_definitions(path):
    with open(path) as stream:
        tree = ast.parse(stream.read())
    result = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument'):
            continue
        names = [x.value for x in node.args if isinstance(x, ast.Constant) and isinstance(x.value, str)]
        if not names or not names[0].startswith('-'):
            continue
        name = next((n for n in names if n.startswith('--')), names[0])
        kwargs = {k.arg: k.value.value for k in node.keywords if isinstance(k.value, ast.Constant)}
        result.append((name, kwargs.get('dest', name.lstrip('-').replace('-', '_')), kwargs.get('action')))
    return result


def build(report, workspace, output, resume=None):
    if report.get('method') != 'ppo' or report.get('training_steps') != 6000:
        raise ValueError('Source report must be a completed 6000-step PPO report')
    if report.get('ppo_baseline', report.get('policy_initialization', {}).get('baseline_mode', 'critic')) != 'critic':
        raise ValueError('Source report must be the learned-critic control')
    cfg = dict(report['configuration'])
    init = report['policy_initialization']
    for path, expected in [(report['stage0_checkpoint'], report['stage0_sha256']),
                           (report['initial_mesh'], report['initial_mesh_sha256']),
                           (init['actor_init'], init['actor_init_sha256'])]:
        if not path or not expected or not os.path.isfile(path) or sha256(path) != expected:
            raise ValueError('Required initialization path missing or hash mismatch: {}'.format(path))
    if os.path.realpath(workspace) == os.path.realpath(cfg.get('workspace', '')) or os.path.realpath(output) == os.path.realpath(cfg.get('refine_experiment_output', '')):
        raise ValueError('Use new workspace and output paths, not the critic run')
    if not resume and any(os.path.exists(p) for p in (workspace, output)):
        raise ValueError('New experiment workspace and output must not already exist')
    if resume and not os.path.isfile(resume):
        raise ValueError('Resume trajectory or bootstrap checkpoint does not exist')
    cfg.update(workspace=workspace, refine_experiment_output=output, stage0_checkpoint=report['stage0_checkpoint'],
               mesh=report['initial_mesh'], refine_ppo_init_actor=init['actor_init'], refine_ppo_init_critic='',
               refine_multiround_resume=resume or '', refine_ppo_baseline='leave_one_out', ckpt='scratch')
    cmd = ['python', 'main.py', cfg['path']]
    main = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'main.py')
    for name, dest, action in argument_definitions(main):
        if dest in ('refine_steps_ratio',) or dest not in cfg:
            continue
        value = cfg[dest]
        if action == 'store_true':
            if value: cmd.append(name)
        elif action == 'store_false':
            if not value: cmd.append(name)
        elif value is None or value == '' or value == []:
            continue
        elif isinstance(value, list):
            cmd.extend([name] + [str(x) for x in value])
        else:
            cmd.extend([name, str(value)])
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--critic-report', required=True)
    parser.add_argument('--workspace', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume')
    args = parser.parse_args()
    with open(args.critic_report) as f:
        report = json.load(f)
    print(shlex.join(build(report, args.workspace, args.output, args.resume)))


if __name__ == '__main__':
    main()
