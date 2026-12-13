"""Recompute displayed table cells from aggregate records, with explicit keys."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / 'primary-protocol/archived-release/results'
METRICS = ['coverage', 'mean_set_size', 'empty_set_rate', 'singleton_rate',
           'full_set_rate', 'class_coverage_gap']
METHODS = ['source_split', 'source_weighted_split', 'target_recalibrated_split',
           'target_recalibrated_mondrian']


def cells(results, efficiency, matched):
    records = []

    def add(table, key, names, values, precision):
        for name, value, digits in zip(names, values, precision, strict=True):
            records.append((str(table), key, name, f'{value:.{digits}f}'))

    shifts = pd.read_csv(results / 'public_benchmark_shift_audit.csv').query(
        'shift_name != "pseudo_random"')
    runs = pd.read_csv(results / 'public_benchmark_conformal_results.csv').query(
        'experiment == "primary" and ablation == "none" and setting == "covariate_shift" '
        'and shift_name != "pseudo_random"')
    for x in shifts.itertuples():
        key = f'{x.dataset}/{x.shift_name}'
        add(1, key, ['source_n', 'target_n', 'source_percent', 'target_percent'],
            [x.source_n, x.target_n, 100*x.source_positive_prevalence,
             100*x.target_positive_prevalence], [0, 0, 1, 1])
    for j in [2, 3, 4, 1, 0, 6, 7, 8, 5, 9, 11, 10]:
        x = shifts.iloc[j]
        subset = runs[(runs.dataset == x.dataset) & (runs.shift_name == x.shift_name)]
        values = []
        for method in METHODS:
            g = subset[subset.workflow == method]
            if method.startswith('target'):
                g = g[g.target_cal_fraction == .1]
            if len(g) != 5 or g.seed.nunique() != 5:
                raise ValueError((x.dataset, x.shift_name, method))
            values.append(g.coverage.mean())
        add(2, f'{x.dataset}/{x.shift_name}', METHODS, values, [4]*4)
    for method in METHODS[2:]:
        for f in [.005, .01, .02, .03, .05, .1, .15, .2]:
            g = runs[(runs.workflow == method) & (runs.target_cal_fraction == f)]
            if len(g) != 60 or g.duplicated(['dataset', 'shift_name', 'seed']).any():
                raise ValueError((method, f))
            add(3, f'{method}/{f:.3f}', ['median_coverage', 'mean_shortfall',
                'below_target', 'median_class_gap', 'mean_set_size'],
                [g.coverage.median(), (.9-g.coverage).clip(lower=0).mean(),
                 sum(g.coverage < .9), g.class_coverage_gap.median(),
                 g.mean_set_size.mean()], [4, 4, 0, 4, 4])
    data = pd.read_csv(matched)
    keys = ['method', 'dataset', 'shift', 'seed']
    groups = data.groupby(keys)
    if len(data) != 2700 or not groups.size().eq(5).all() or data.duplicated(keys+['replicate']).any():
        raise ValueError('Expected 540 groups of five matched draws')
    means = groups[METRICS].mean().groupby(['method', 'dataset']).mean().groupby('method').mean()
    for method in ['source_split_full', 'source_mondrian_full', 'source_split_300',
                   'label_shift_weighted_300', 'score_covariate_weighted_300',
                   'ot_minmax_weighted_cdf_300', 'lrqr_300_300_300',
                   'target_split_300', 'target_mondrian_300']:
        add(4, method, METRICS, means.loc[method], [4]*6)
    frame = pd.read_csv(efficiency).set_index('workflow')
    names = ['coverage', 'mean_set_size', 'empty_rate', 'singleton_rate',
             'ambiguous_rate', 'class_coverage_gap']
    for method in [METHODS[0], 'source_mondrian', *METHODS[1:]]:
        add('S45', method, names, frame.loc[method, names], [4]*6)
    return pd.DataFrame(records, columns=['table', 'condition', 'metric', 'computed'])


def check(out):
    actual = cells(REFERENCE, out/'audit/primary-efficiency-equal-dataset-means.csv',
                   ROOT/'results/matched/extended_replicate_metrics.csv')
    expected = pd.read_csv(ROOT/'displayed-values.csv', dtype=str)
    report = expected.merge(actual, how='outer', validate='one_to_one')
    report.to_csv(out/'table-checks.csv', index=False)
    if len(report) != 260 or not report.expected.eq(report.computed).all():
        raise ValueError('Check table-checks.csv for discrepancies')
    plugin = ROOT/'results/plugin'
    example, builtin = [pd.read_csv(plugin/name).drop(columns='method')
                        for name in ['example.csv', 'builtin.csv']]
    if len(example) != 300 or not example.equals(builtin):
        raise ValueError('Plugin mismatch')
    ext = ROOT/'institutional/external-validation-20261017/reference/results'
    for kind, field, size in [('channel', 'regime', 48), ('budget', 'fraction', 128)]:
        keys = ['dataset', 'backbone', 'method', field]
        groups = pd.read_csv(ext/f'{kind}_by_condition.csv').groupby(keys)
        ref = pd.read_csv(ext/f'{kind}_by_dataset.csv').set_index(keys).sort_index()
        counts = groups.size()
        required = counts.index.get_level_values('dataset').map({'heart': 4, 'sepsis': 2})
        if len(ref) != size or not counts.eq(required).all() or not groups.condition.nunique().eq(counts).all():
            raise ValueError(kind)
        pd.testing.assert_frame_equal(groups[METRICS].mean().sort_index(), ref[METRICS],
                                      atol=1e-12, rtol=0)
    print('Passed 260 displayed cells, 300 plugin pairs and 176 institutional summaries.')
