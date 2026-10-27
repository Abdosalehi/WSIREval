"""Summarize aggregate metric-ordering disagreements and reviewed metric evidence."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from metric_analysis.redundancy import EMPIRICAL_METRICS, METHODS, TASKS, TOL, CLASSES, signs, validate

METRICS = list(EMPIRICAL_METRICS)


DISPLAY_METRICS = ['Hit', 'Precision', 'mAP', 'NDCG', 'MRR', 'mMV']


KS = list(range(3, 11))


METHOD_PAIRS = list(combinations(METHODS, 2))


METRIC_PAIRS = list(combinations(METRICS, 2))


SUMMARY_STATISTIC = 'median across K=3–10 of validated per-K summary values; not pooled across individual method-pair/K matrices'


PATIENT_SHA256_REVIEWED = '7760ac582318f5f7439fe46b0b2ac3086ecf5649c0190b07bc8dac805bfa6510'


COUNTS_SHA256_REVIEWED = '7a32fd3516bac244b5a210056ea86c2afee937f07e1f25caacf9e37fb407c47f'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def classify_deltas(x, y):
    """Inclusive 1e-12 tie rule; preserve all cells, including tied decisions."""
    x, y = np.asarray(x), np.asarray(y)
    if x.shape != y.shape or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError('Aggregate deltas must be finite and identically shaped')
    sx, sy = signs(x), signs(y)
    strict = sx * sy == -1
    any_disagreement = sx != sy
    tied = any_disagreement & ~strict
    if np.any(strict & tied) or not np.array_equal(strict.astype(int) + tied, any_disagreement.astype(int)):
        raise AssertionError('Disagreement classes must be disjoint and exhaustive')
    if not np.array_equal(strict, sy * sx == -1) or not np.array_equal(any_disagreement, sy != sx):
        raise AssertionError('Metric-pair classification is not symmetric')
    labels = lambda s: np.where(s > 0, 'A', np.where(s < 0, 'B', 'tie'))
    return labels(sx), labels(sy), strict, tied, any_disagreement


def aggregate_means(patient):
    """Compute equal-patient class means and equal-class macro means."""
    data = patient[patient.K.isin(KS)]
    keys = ['task', 'class', 'K', 'method']
    class_means = data.groupby(keys, sort=True)[METRICS].mean()
    # Independent direct-array checks guard patient weighting and group alignment.
    for key, group in data.groupby(keys, sort=True):
        expected = np.mean(group[METRICS].to_numpy(dtype=float), axis=0)
        if not np.allclose(class_means.loc[key], expected, atol=TOL, rtol=0):
            raise AssertionError('Class mean differs from equal-patient mean')
    class_means = class_means.reset_index()
    macro = class_means.groupby(['task', 'K', 'method'], sort=True)[METRICS].mean()
    for key, group in class_means.groupby(['task', 'K', 'method'], sort=True):
        expected = np.sum(group[METRICS].to_numpy(dtype=float), axis=0) / len(group)
        if not np.allclose(macro.loc[key], expected, atol=TOL, rtol=0):
            raise AssertionError('Macro must weight class means equally')
    return class_means, macro.reset_index().assign(**{'class': 'macro'})


def build_disagreements(class_means, macro):
    records = []
    index = ['task', 'class', 'K']
    if len(METHOD_PAIRS) != 15:
        raise AssertionError('Expected 15 unordered method pairs')
    for level, data in [('class', class_means), ('macro', macro)]:
        for a, b in METHOD_PAIRS:
            left = data[data.method == a].set_index(index)[METRICS].sort_index()
            right = data[data.method == b].set_index(index)[METRICS].sort_index()
            if not left.index.equals(right.index):
                raise ValueError(f'Aggregate method grids differ: {level}/{a}/{b}')
            delta = left - right
            reverse = right - left
            if not np.array_equal(reverse.to_numpy(), -delta.to_numpy()):
                raise AssertionError('Swapping methods must reverse every delta')
            if not np.array_equal(signs(reverse), -signs(delta)):
                raise AssertionError('Swapping methods must reverse decision signs')
            for m1, m2 in METRIC_PAIRS:
                row = delta.reset_index()[index].copy()
                row['level'], row['method_A'], row['method_B'] = level, a, b
                row['metric_1'], row['metric_2'] = m1, m2
                row['delta_metric_1'], row['delta_metric_2'] = delta[m1].to_numpy(), delta[m2].to_numpy()
                d1, d2, strict, tied, any_disagreement = classify_deltas(row.delta_metric_1, row.delta_metric_2)
                row['decision_metric_1'], row['decision_metric_2'] = d1, d2
                row['strict_opposite_winner'], row['tie_related_disagreement'] = strict, tied
                row['any_disagreement'] = any_disagreement
                records.append(row)
    columns = ['task', 'level', 'class', 'K', 'method_A', 'method_B', 'metric_1', 'metric_2',
               'delta_metric_1', 'delta_metric_2', 'decision_metric_1', 'decision_metric_2',
               'strict_opposite_winner', 'tie_related_disagreement', 'any_disagreement']
    detail = pd.concat(records, ignore_index=True)[columns]
    if detail.duplicated(columns[:8]).any():
        raise ValueError('Duplicate aggregate comparison keys')
    return detail.sort_values(columns[:8], kind='stable').reset_index(drop=True)


def validate_detail_grid(detail):
    for task in TASKS:
        for level in ['class', 'macro']:
            classes = CLASSES[task] if level == 'class' else ['macro']
            part = detail[(detail.task == task) & (detail.level == level)]
            keys = ['class', 'K', 'method_A', 'method_B', 'metric_1', 'metric_2']
            expected = {(c, k, a, b, m1, m2) for c in classes for k in KS
                        for a, b in METHOD_PAIRS for m1, m2 in METRIC_PAIRS}
            if set(part[keys].itertuples(index=False, name=None)) != expected or len(part) != len(expected):
                raise ValueError(f'Incomplete aggregate grid: {task}/{level}')


def summarize_disagreements(detail):
    frames = []
    for scope, with_k in [('across_K', False), ('per_K', True)]:
        keys = ['task', 'level'] + (['K'] if with_k else []) + ['metric_1', 'metric_2']
        summary = detail.groupby(keys, sort=True).agg(
            n_aggregate_cells=('any_disagreement', 'size'),
            n_strict_opposite_winner=('strict_opposite_winner', 'sum'),
            n_tie_related_disagreement=('tie_related_disagreement', 'sum'),
            n_any_disagreement=('any_disagreement', 'sum')).reset_index()
        summary['n_agreement'] = summary.n_aggregate_cells - summary.n_any_disagreement
        for count, rate in [('n_agreement', 'agreement_rate'), ('n_strict_opposite_winner', 'strict_opposite_winner_rate'),
                            ('n_tie_related_disagreement', 'tie_related_disagreement_rate'), ('n_any_disagreement', 'any_disagreement_rate')]:
            summary[rate] = summary[count] / summary.n_aggregate_cells
        summary.insert(0, 'summary_scope', scope)
        if not with_k:
            summary['K'] = '3..10'
        frames.append(summary)
    columns = ['summary_scope', 'task', 'level', 'K', 'metric_1', 'metric_2', 'n_aggregate_cells',
               'n_agreement', 'agreement_rate', 'n_strict_opposite_winner', 'strict_opposite_winner_rate',
               'n_tie_related_disagreement', 'tie_related_disagreement_rate', 'n_any_disagreement', 'any_disagreement_rate']
    return pd.concat(frames, ignore_index=True)[columns]


def pair_rows(frame, task, a, b):
    return frame[(frame.task == task) & (((frame.metric_1 == a) & (frame.metric_2 == b)) |
                                      ((frame.metric_1 == b) & (frame.metric_2 == a)))]


def reviewed_roles(patient_hash, summary):
    overall = summary[summary.summary_scope == 'across_K'].sort_values(['task', 'level', 'metric_1', 'metric_2'])
    counts = [[r.task, r.level, r.metric_1, r.metric_2, int(r.n_aggregate_cells),
               int(r.n_strict_opposite_winner), int(r.n_tie_related_disagreement)] for r in overall.itertuples()]
    digest = hashlib.sha256(json.dumps(counts, separators=(',', ':')).encode()).hexdigest()
    reviewed = patient_hash == PATIENT_SHA256_REVIEWED and digest == COUNTS_SHA256_REVIEWED
    roles = {
        'NDCG': ('Retain as the high-resolution reference in the reduced family.',
                 'Highest median resolution in both tasks; near-complete raw/bootstrap redundancy with Precision, while mAP/mMV add strict aggregate disagreements.'),
        'Precision': ('Do not retain separately in the reduced primary family.',
                      'Raw/bootstrap redundancy with NDCG is strongest; strict disagreement is 8/360 Site and 17/480 Diagnosis class cells, and 0/120 macro cells in each task.'),
        'mAP': ('Retain alongside NDCG.',
                'High resolution; strict disagreement with NDCG is 41/360 Site and 31/480 Diagnosis class cells, and 15/120 and 12/120 macro cells; these are not aggregate ties.'),
        'mMV': ('Retain alongside NDCG and mAP, with its low-resolution limitation explicit.',
                'Despite low resolution and high relative association, strict disagreement with NDCG is 94/360 Site and 32/480 Diagnosis class cells, and 14/120 and 6/120 macro cells.'),
        'MRR': ('Class-level retention needs review; omit from the compact macro-focused family.',
                'Lower resolution and strong relative association with mAP; mAP/MRR strict disagreement is only 0/120 Site and 1/120 Diagnosis macro cells, but 49/360 (13.61%) Site and 19/480 (3.96%) Diagnosis class cells. Class-level incremental evidence cannot be dismissed.'),
        'Hit': ('Descriptive reporting only; do not retain for primary inference.',
                'Very low, declining patient-level resolution. Large aggregate reversals are reported, but do not remove this resolution limitation or establish statistical significance.')}
    if not reviewed:
        roles = {m: ('Requires a new qualitative evidence review.',
                     'Data or aggregate counts differ from the reviewed run; no automatic metric-selection decision.') for m in METRICS}
    return roles, reviewed, digest


def build_evidence_table(tables, summary, patient_hash):
    raw, tie = tables['metric_pair_redundancy'], tables['tie_aware_correlation_summary']
    resolution = tables['metric_resolution'].query('K >= 3 and K <= 10')
    overall = summary[summary.summary_scope == 'across_K']
    roles, reviewed, digest = reviewed_roles(patient_hash, summary)
    rows = []
    for metric in METRICS:
        row = dict(metric=metric, summary_statistic=SUMMARY_STATISTIC,
                   resolution_summary_statistic='median across all 15 method pairs × K=3–10 of validated resolution fractions',
                   relative_rho_comparison='with the task-specific closest partner; within-pair sensitivity only',
                   disagreement_reporting_level='class; macro rates provided separately',
                   structural_status='Empirical metric; Recall/F1 excluded separately as algebraically derived from Precision.')
        for task in TASKS:
            scores = {}
            for partner in METRICS:
                if partner != metric:
                    scores[partner] = pair_rows(raw, task, metric, partner).median_rho.median()
            available = {k: v for k, v in scores.items() if pd.notna(v)}
            if not available:
                raise ValueError(f'No available closest-partner evidence: {task}/{metric}')
            # Raw association nominates a partner independently within each task;
            # relative rho is never used to rank partners or select metrics.
            best = max(available.values())
            partners = sorted(p for p, score in available.items() if score == best)
            partner = partners[0]
            corr = pair_rows(raw, task, metric, partner)
            relative = pair_rows(tie, task, metric, partner)
            row[f'closest_partner_{task}'] = partner
            row[f'closest_partner_ties_{task}'] = '; '.join(partners)
            row[f'median_resolution_{task}'] = resolution[(resolution.task == task) & (resolution.metric == metric)].resolution_fraction.median()
            row[f'median_raw_rho_with_closest_partner_{task}'] = corr.median_rho.median()
            # Deliberately use the median of saved per-K conditional frequencies.
            
            row[f'bootstrap_coclustering_with_closest_partner_{task}'] = corr.bootstrap_coclustering_fraction.median()
            row[f'median_tie_aware_relative_rho_{task}'] = relative.median_rho_relative.median()
            row[f'n_available_K_with_closest_partner_{task}'] = int(corr.median_rho.notna().sum())
            row[f'n_available_method_pair_K_with_closest_partner_{task}'] = int(corr.n_available.sum())
            for level in ['class', 'macro']:
                selected = pair_rows(overall[overall.level == level], task, metric, 'NDCG')
                for name in ['strict_opposite_winner_rate', 'tie_related_disagreement_rate', 'n_aggregate_cells']:
                    col = f'{name}_vs_NDCG_{task}' if level == 'class' else f'macro_{name}_vs_NDCG_{task}'
                    row[col] = np.nan if metric == 'NDCG' else selected.iloc[0][name]
        row['proposed_role'], row['role_rationale'] = roles[metric]
        rows.append(row)
    return pd.DataFrame(rows), reviewed, digest


def load_evidence(baseline, patient_hash):
    """Read explicit self-contained numerical outputs, retaining scientific grid checks."""
    baseline = Path(baseline)
    meta_path = baseline / 'redundancy_run_metadata.json'
    metadata = json.loads(meta_path.read_text())
    if metadata['input_sha256'] != patient_hash:
        raise ValueError('Finalized patient data differ from the validated redundancy input')
    tables, hashes = {}, {str(meta_path.resolve()): sha256(meta_path)}
    for name in ['metric_resolution', 'metric_pair_redundancy', 'tie_aware_correlation_summary',
                 'redundancy_clusters', 'structural_redundancy', 'parallel_analysis_summary']:
        path = baseline / f'{name}.csv'
        hashes[str(path.resolve())] = sha256(path)
        tables[name] = pd.read_csv(path, float_precision='round_trip')
    structural = tables['structural_redundancy']
    if structural.n_violations.ne(0).any() or structural.status.ne('checked').any():
        raise ValueError('Expected passed structural validation including Recall/F1 formulas')
    if metadata['primary_threshold'] != .30 or metadata['K_range'] != [3, 10] or metadata['empirical_metrics'] != METRICS:
        raise ValueError('Unexpected validated redundancy specification')
    expected = {(task, k, a, b) for task in TASKS for k in KS for a, b in METRIC_PAIRS}
    keys = ['task', 'K', 'metric_1', 'metric_2']
    for name in ['metric_pair_redundancy', 'tie_aware_correlation_summary']:
        table = tables[name]
        if table.duplicated(keys).any() or set(table[keys].itertuples(index=False, name=None)) != expected:
            raise ValueError(f'Incomplete per-K evidence grid: {name}')
    raw = tables['metric_pair_redundancy'].set_index(keys)
    relative = tables['tie_aware_correlation_summary'].set_index(keys)
    if not raw.n_available.sort_index().equals(relative.n_available_method_pairs.sort_index()):
        raise ValueError('Raw and relative evidence availability differs')
    return tables, hashes

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='Patient-level metrics CSV')
    parser.add_argument('--evidence-dir', required=True, type=Path, help='Redundancy outputs with query structural validation')
    parser.add_argument('--output-dir', required=True, type=Path, help='New output directory')
    args = parser.parse_args()
    try:
        if args.output_dir.exists():
            raise ValueError('Output directory already exists; choose a new directory')
        patient_hash = sha256(args.input)
        patient = pd.read_csv(args.input, dtype={k: str for k in ['task', 'method', 'patient_id', 'class']}, float_precision='round_trip')
        validate(patient)
        if set(patient.loc[patient.task == 'site', 'patient_id']) != set(patient.loc[patient.task == 'diagnosis', 'patient_id']):
            raise ValueError('Tasks must use the same 937 patient identifiers')
        tables, hashes = load_evidence(args.evidence_dir, patient_hash)
        hashes[str(args.input.resolve())] = patient_hash
        classes, macro = aggregate_means(patient)
        detail = build_disagreements(classes, macro)
        validate_detail_grid(detail)
        summary = summarize_disagreements(detail)
        evidence, reviewed, counts_hash = build_evidence_table(tables, summary, patient_hash)
        if (len(detail), len(summary), len(evidence)) != (16200, 540, 6):
            raise ValueError('Unexpected output grid size')
        metadata = dict(analysis='Descriptive aggregate ordering and historical qualitative evidence; no automatic selection',
                        source_sha256=hashes, roles_reviewed=reviewed, reviewed_aggregate_counts_sha256=counts_hash,
                        redundancy_n_bootstrap=json.loads((args.evidence_dir/'redundancy_run_metadata.json').read_text())['n_bootstrap'],
                        redundancy_n_permutations=json.loads((args.evidence_dir/'redundancy_run_metadata.json').read_text())['n_permutations'])
        args.output_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.metric-evidence-', dir=args.output_dir.parent) as temporary:
            stage = Path(temporary)
            detail.to_csv(stage/'aggregate_winner_disagreement.csv', index=False)
            summary.to_csv(stage/'aggregate_winner_disagreement_summary.csv', index=False)
            evidence.to_csv(stage/'metric_selection_evidence.csv', index=False, na_rep='NA')
            (stage/'aggregate_winner_metadata.json').write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n')
            for path, digest in hashes.items():
                if sha256(path) != digest:
                    raise RuntimeError('Validated input changed during extension')
            args.output_dir.mkdir()
            for item in stage.iterdir():
                item.rename(args.output_dir/item.name)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
