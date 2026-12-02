"""Render two honest result tables from complete unified JSON measurements."""
import argparse
import json
from pathlib import Path

METRICS = ['mAP', 'mAP50', 'mAP75', 'AP-S', 'AP-M', 'AP-L', 'Params', 'FLOPs', 'Latency', 'FPS']
HEADINGS = ['Model', 'mAP (%)', 'mAP50 (%)', 'mAP75 (%)', 'AP-S (%)', 'AP-M (%)',
            'AP-L (%)', 'Params (M)', 'FLOPs (G, estimated)', 'Latency (ms/image)', 'FPS (images/s)']


def render(reports):
    lines = []
    for dataset in ('DUO', 'UTDAC2020'):
        lines += [dataset, '', '| ' + ' | '.join(HEADINGS) + ' |',
                  '|' + '|'.join(['---'] + ['---:'] * 10) + '|']
        for experiment in ('E0', 'E1', 'E2'):
            items = [r for r in reports if r['dataset'] == dataset and r['experiment'] == experiment]
            if len(items) > 1:
                raise ValueError(f'{experiment}/{dataset}: first-round table accepts one complete report; do not silently average unpaired runs')
            metrics = items[0]['metrics'] if items else {}
            values = [metrics.get(k, '未测') for k in METRICS]
            lines.append('| ' + ' | '.join([experiment] + [f'{v:.4f}' if isinstance(v, (float, int)) else v for v in values]) + ' |')
        lines += ['', '单次结果，不代表稳定提升或统计显著性。E2 严格比较资格需独立历史协议审计。',
                  '未测 = 无测量记录；N/A = 不适用或无法解释的 FLOPs（原因见对应报告）。',
                  'FLOPs 为 calflops + Ours_6 经验补项估计；推理速度包含后处理。', '']
        selected = [r for r in reports if r['dataset'] == dataset]
        for report in selected:
            lines.append(f"{report['experiment']} conditions: " + json.dumps({k: report.get(k) for k in
                         ('checkpoint', 'checkpoint_sha256', 'weights', 'data', 'conditions', 'ablation',
                          'comparison_qualification')}, ensure_ascii=False))
        by_experiment = {r['experiment']: r for r in selected}
        if len(by_experiment) == 3:
            conditions = [r['conditions'] for r in selected]
            for key in ('torch', 'torchvision', 'cuda', 'gpu', 'precision', 'tf32', 'graph', 'input', 'scope'):
                if any(c[key] != conditions[0][key] for c in conditions[1:]):
                    raise ValueError(f'{dataset}: mixed evaluation conditions: {key}')
            if len({r['data']['annotation_sha256'] for r in selected}) != 1:
                raise ValueError(f'{dataset}: mismatched evaluation annotations')
            if len({r['weights'] for r in selected}) != 1:
                raise ValueError(f'{dataset}: mixed EMA/model selection')
            sample_lists = [[s['image_id'] for s in r.get('samples', [])] for r in selected]
            if any(ids != sample_lists[0] for ids in sample_lists[1:]):
                raise ValueError(f'{dataset}: mismatched benchmark sample order')
            for key in ('warmup', 'iterations'):
                values = [r.get('timing', {}).get(key) for r in selected]
                if any(v != values[0] for v in values[1:]):
                    raise ValueError(f'{dataset}: mismatched timing {key}')
            if by_experiment['E1'].get('samples') and by_experiment['E2'].get('samples'):
                e1_regions = [s['region_slots'] for s in by_experiment['E1']['samples']]
                e2_regions = [s['region_slots'] for s in by_experiment['E2']['samples']]
                if e1_regions != e2_regions:
                    raise ValueError(f'{dataset}: E1/E2 region counts disagree')
            params = [r['metrics']['Params'] for r in selected]
            if all(isinstance(v, (int, float)) for v in params) and len(set(params)) != 1:
                raise ValueError(f'{dataset}: parameter counts differ; investigate tensor structure')
            for a, b in (('E1', 'E0'), ('E2', 'E1'), ('E2', 'E0')):
                differences = {}
                for key in METRICS:
                    left, right = by_experiment[a]['metrics'][key], by_experiment[b]['metrics'][key]
                    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
                        differences[key] = left - right
                lines.append(f'{a}−{b} 观测差值（AP 单位为百分点；尚不作设计贡献归因）：' +
                             json.dumps(differences, ensure_ascii=False))
        lines.append('')
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reports', nargs='*')
    p.add_argument('--output')
    args = p.parse_args()
    reports = [json.loads(Path(path).read_text(encoding='utf-8-sig')) for path in args.reports]
    for report in reports:
        if report['mode'] != 'all':
            raise ValueError('Use complete --mode all reports for the final table')
    content = render(reports)
    if args.output:
        path = Path(args.output)
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')
    print(content)


if __name__ == '__main__':
    main()
