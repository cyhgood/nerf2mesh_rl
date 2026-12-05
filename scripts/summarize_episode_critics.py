"""Print a concise view of an offline critic comparison JSON report."""
import argparse
import json


def number(value):
    return 'n/a' if value is None else f'{value:.6g}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report')
    args = parser.parse_args()
    with open(args.report, encoding='utf-8') as stream:
        report = json.load(stream)
    print('Two source-held-out folds; too few sources to establish generalization.')
    for fold in report['folds']:
        print(f"\ntrain={fold['train_source']} validation={fold['validation_source']}")
        for target, result in fold['targets'].items():
            print(f'  target={target}')
            for name in ('baseline', 'face', 'global'):
                for snapshot in result['curve'][name]:
                    train = snapshot['train']['all_valid_faces']
                    val = snapshot['validation']['all_valid_faces']
                    print(f"    {name} step={snapshot['step']} train_mse={number(train['mse'])} val_mse={number(val['mse'])}")
                last = result['curve'][name][-1]['validation']
                for role in ('executed_faces', 'passive_faces', 'other_faces'):
                    values = last[role]
                    print(f"      {role}: n={values['count']} mse={number(values['mse'])} "
                          f"mae={number(values['mae'])} ev={number(values['explained_variance'])} corr={number(values['correlation'])}")


if __name__ == '__main__':
    main()
