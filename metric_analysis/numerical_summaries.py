"""Generate numerical summaries of metric availability and pooled associations."""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from metric_analysis.redundancy import EMPIRICAL_METRICS, METHODS, TASKS, matrix, validate, tie_aware_cells, summarize_tie_aware

METRICS = list(EMPIRICAL_METRICS)
KS = list(range(3, 11))

def pooled_correlations(patient, saved):
    """Recover available individual correlations, preserving paired patients."""
    coefficients = defaultdict(list)
    for task in TASKS:
        data = patient[patient.task == task]
        for a, b in combinations(METHODS, 2):
            index = ['patient_id', 'class', 'K']
            left = data[data.method == a].set_index(index)[METRICS].sort_index()
            right = data[data.method == b].set_index(index)[METRICS].sort_index()
            if not left.index.equals(right.index):
                raise ValueError(f'Patient pairing differs: {task}/{a}/{b}')
            delta = left - right
            for k in KS:
                names, _, _, rho = matrix(delta.xs(k, level='K').to_numpy())
                for i, j in combinations(range(len(names)), 2):
                    coefficients[task, k, names[i], names[j]].append(float(rho[i, j]))

    for row in saved.itertuples():
        values = np.asarray(coefficients[row.task, row.K, row.metric_1, row.metric_2])
        if len(values) != row.n_available:
            raise ValueError(f'Correlation availability differs: {row.task}/{row.K}/{row.metric_1}/{row.metric_2}')
        if len(values):
            actual = [np.median(values), *np.quantile(values, [.25, .75]), values.min(), values.max()]
            reference = [row.median_rho, row.Q1, row.Q3, row.minimum, row.maximum]
            if not np.allclose(actual, reference, atol=1e-12, rtol=0):
                raise ValueError('Reconstructed correlations differ from saved analysis results')
    matrices = {}
    for task in TASKS:
        result = np.eye(len(METRICS))
        for i, j in combinations(range(len(METRICS)), 2):
            values = [v for k in KS for v in coefficients[task, k, METRICS[i], METRICS[j]]]
            result[i, j] = result[j, i] = np.median(values) if values else np.nan
        matrices[task] = result
    return matrices


def pooled_coclustering(saved):
    matrices = {}
    for task in TASKS:
        result = np.eye(len(METRICS))
        for i, j in combinations(range(len(METRICS)), 2):
            rows = saved[(saved.task == task) & (saved.metric_1 == METRICS[i]) & (saved.metric_2 == METRICS[j])]
            available = int(rows.bootstrap_n_both_available.sum())
            together = int(rows.bootstrap_n_coclustered.sum())
            result[i, j] = result[j, i] = together / available if available else np.nan
        matrices[task] = result
    return matrices


def pooled_tie_aware(patient, saved):
    """Reconstruct individual cells"""
    records = []
    for task in TASKS:
        data = patient[patient.task == task]
        for a, b in combinations(METHODS, 2):
            index = ['patient_id', 'class', 'K']
            left = data[data.method == a].set_index(index)[METRICS].sort_index()
            right = data[data.method == b].set_index(index)[METRICS].sort_index()
            if not left.index.equals(right.index):
                raise ValueError(f'Patient pairing differs: {task}/{a}/{b}')
            for k in KS:
                x = (left - right).xs(k, level='K').to_numpy()
                names, _, _, _ = matrix(x)
                records.extend(tie_aware_cells(x, names, dict(task=task, K=k, method_A=a, method_B=b)))
    cells = pd.DataFrame(records)
    actual = summarize_tie_aware(cells)
    keys = ['task', 'K', 'metric_1', 'metric_2']
    if saved.duplicated(keys).any() or set(saved.columns) != set(actual.columns):
        raise ValueError('Invalid saved tie-aware summary schema/grid')
    pd.testing.assert_frame_equal(actual.set_index(keys).sort_index(),
                                  saved[actual.columns].set_index(keys).sort_index(),
                                  check_exact=False, atol=1e-12, rtol=0)
    matrices, counts = {}, {}
    for task in TASKS:
        result = np.full((len(METRICS), len(METRICS)), np.nan)
        available = np.zeros((len(METRICS), len(METRICS)), dtype=int)
        for i, j in combinations(range(len(METRICS)), 2):
            part = cells[(cells.task == task) & (cells.metric_1 == METRICS[i]) &
                         (cells.metric_2 == METRICS[j]) & cells.available]
            result[i, j] = result[j, i] = part.rho_relative.median()
            available[i, j] = available[j, i] = len(part)
        matrices[task], counts[task] = result, available
    return matrices, counts


def hit_reporting_summary(resolution, pairs):
    """Summarize saved observations only"""
    resolution = resolution[resolution.K.isin(KS)].copy()
    keys = ['task', 'method_A', 'method_B', 'K', 'metric']
    expected = {(t, a, b, k, m) for t in TASKS for a, b in combinations(METHODS, 2) for k in KS for m in METRICS}
    if resolution.duplicated(keys).any() or set(resolution[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError('Saved resolution grid is incomplete or duplicated')
    if not np.allclose(resolution.resolution_fraction,
                       resolution.n_nonzero_difference / resolution.n_patients, atol=1e-12, rtol=0):
        raise ValueError('Saved resolution fractions disagree with saved counts')
    if not resolution.n_patients.eq(937).all() or not resolution.resolution_fraction.between(0, 1).all():
        raise ValueError('Invalid finalized resolution counts/fractions')
    pair_keys = ['task', 'K', 'metric_1', 'metric_2']
    expected_pairs = {(t, k, a, b) for t in TASKS for k in KS for a, b in combinations(METRICS, 2)}
    if pairs.duplicated(pair_keys).any() or set(pairs[pair_keys].itertuples(index=False, name=None)) != expected_pairs:
        raise ValueError('Saved correlation-summary grid is incomplete or duplicated')
    nonhit = pairs[(pairs.metric_1 != 'Hit') & (pairs.metric_2 != 'Hit')]
    if not nonhit.n_available.eq(15).all():
        raise ValueError('Non-Hit pair availability is not complete')
    hit = resolution[resolution.metric == 'Hit']
    if not pd.api.types.is_bool_dtype(hit.constant_difference) or hit.constant_difference.any():
        raise ValueError('Expected no constant Hit paired-difference vectors in this dataset')
    if not pd.api.types.is_bool_dtype(hit.hit_suppressed) or not np.array_equal(hit.hit_suppressed, hit.resolution_fraction < .05):
        raise ValueError('Saved Hit suppression disagrees with the existing resolution rule')
    expected_counts = {'site': [15, 14, 12, 10, 9, 8, 4, 3], 'diagnosis': [15, 15, 14, 14, 11, 10, 6, 4]}
    rows = []
    for task in TASKS:
        for k, expected_count in zip(KS, expected_counts[task]):
            part = hit[(hit.task == task) & (hit.K == k)]
            available = int((~part.hit_suppressed).sum())
            comparisons = pairs[(pairs.task == task) & (pairs.K == k) &
                                ((pairs.metric_1 == 'Hit') | (pairs.metric_2 == 'Hit'))]
            if available != expected_count or not comparisons.n_available.eq(available).all():
                raise ValueError(f'Hit availability mismatch: {task}/K={k}')
            rho = comparisons[(comparisons.metric_1 == 'NDCG') | (comparisons.metric_2 == 'NDCG')].iloc[0]
            q1, median, q3 = part.resolution_fraction.quantile([.25, .5, .75])
            rows.append(dict(task=task, K=k, total_method_pairs=15, n_hit_available=available,
                             n_hit_suppressed=15-available, fraction_hit_available=available/15,
                             median_Hit_resolution_fraction=median, Q1_Hit_resolution_fraction=q1,
                             Q3_Hit_resolution_fraction=q3, median_Hit_NDCG_raw_rho=rho.median_rho,
                             Q1_Hit_NDCG_raw_rho=rho.Q1, Q3_Hit_NDCG_raw_rho=rho.Q3))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='Patient-level metrics CSV')
    parser.add_argument('--evidence-dir', required=True, type=Path, help='Redundancy output directory')
    parser.add_argument('--output-dir', required=True, type=Path, help='New output directory')
    args = parser.parse_args()
    try:
        if args.output_dir.exists():
            raise ValueError('Output directory already exists; choose a new directory')
        patient = pd.read_csv(args.input, dtype={k: str for k in ['task', 'method', 'patient_id', 'class']}, float_precision='round_trip')
        validate(patient)
        read = lambda name: pd.read_csv(args.evidence_dir/f'{name}.csv', float_precision='round_trip')
        resolution, pairs, tie = read('metric_resolution'), read('metric_pair_redundancy'), read('tie_aware_correlation_summary')
        hit = hit_reporting_summary(resolution, pairs)
        raw, co = pooled_correlations(patient, pairs), pooled_coclustering(pairs)
        relative, counts = pooled_tie_aware(patient, tie)
        records = [dict(task=task, metric_1=a, metric_2=b, pooled_raw_rho=raw[task][i,j],
                        pooled_bootstrap_coclustering=co[task][i,j], pooled_relative_rho=relative[task][i,j],
                        n_available_tie_cells=int(counts[task][i,j]))
                   for task in TASKS for i,a in enumerate(METRICS) for j,b in enumerate(METRICS)]
        args.output_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.metric-summaries-', dir=args.output_dir.parent) as temporary:
            stage = Path(temporary)
            hit.to_csv(stage/'hit_availability_by_K.csv', index=False)
            pd.DataFrame(records).to_csv(stage/'pooled_metric_summaries.csv', index=False)
            args.output_dir.mkdir()
            for item in stage.iterdir():
                item.rename(args.output_dir/item.name)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
