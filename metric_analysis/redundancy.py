"""Analyze metric redundancy and resolution in patient-level retrieval results."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata, spearmanr
from patient_aggregation.aggregate import CLASSES

ALL_METRICS = ['Hit', 'Precision', 'Recall', 'mAP', 'MRR', 'NDCG', 'F1', 'mMV']


EMPIRICAL_METRICS = ['Hit', 'Precision', 'mAP', 'MRR', 'NDCG', 'mMV']


METHODS = ['HSHR', 'RetCCL', 'RetCCL-R', 'SISH', 'SISH-R', 'Yottixel']


TASKS = ['site', 'diagnosis']


CUTS = [0.20, 0.30, 0.40]


TOL = 1e-12


KEY = ['task', 'method_A', 'method_B', 'K']


PAIRS = list(combinations(EMPIRICAL_METRICS, 2))


RESULT_TABLES = ['structural_redundancy', 'metric_resolution', 'metric_pair_redundancy',
                 'redundancy_clusters', 'parallel_analysis_summary', 'tie_aware_correlation_summary']


def signs(x):
    return np.where(np.abs(x) <= TOL, 0, np.sign(x))


def validate(df, n_patients=937):
    """Validate the finalized patient dataset without regenerating any scores."""
    required = ['task', 'method', 'patient_id', 'class', 'K', *ALL_METRICS]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f'Missing patient columns: {sorted(missing)}')
    if df[required].isna().any().any():
        raise ValueError('Missing patient identifier or metric values')
    for column in ['task', 'method', 'patient_id', 'class']:
        if df[column].astype(str).str.strip().eq('').any():
            raise ValueError(f'Empty patient identifier: {column}')
    if not np.isfinite(df[[*ALL_METRICS, 'K']].to_numpy(dtype=float)).all():
        raise ValueError('Nonfinite patient numeric values')
    if set(df.task) != set(TASKS) or set(df.method) != set(METHODS):
        raise ValueError('Expected exactly site/diagnosis and the six specified methods')
    if df.duplicated(['task', 'method', 'patient_id', 'K']).any():
        raise ValueError('Duplicate (task, method, patient_id, K) rows')
    if (df.groupby(['task', 'patient_id'])['class'].nunique() != 1).any():
        raise ValueError('Patient has inconsistent class within task')
    for task in TASKS:
        if set(df.loc[df.task == task, 'class']) != set(CLASSES[task]):
            raise ValueError(f'{task}: expected all configured classes {CLASSES[task]}')
        reference = None
        for method in METHODS:
            group = df[(df.task == task) & (df.method == method)]
            if group.patient_id.nunique() != n_patients:
                raise ValueError(f'{task}/{method}: expected {n_patients} patients')
            if set(group.K) != set(range(1, 11)) or not (group.groupby('patient_id').K.nunique() == 10).all():
                raise ValueError(f'{task}/{method}: each patient must cover K=1..10')
            keys = set(group[['patient_id', 'class', 'K']].itertuples(index=False, name=None))
            if reference is not None and keys != reference:
                raise ValueError(f'{task}/{method}: patient/class/K sets differ')
            reference = keys


def validate_queries(df):
    required = ['task', 'method', 'query', 'patient_id', 'class', 'K',
                'eligible_relevant', *ALL_METRICS]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    if df[required].isna().any().any():
        raise ValueError('Missing identifier or metric values')
    if not np.isfinite(df[[*ALL_METRICS, 'K', 'eligible_relevant']].to_numpy()).all():
        raise ValueError('Nonfinite numeric values')
    if set(df.task) != set(TASKS) or set(df.method) != set(METHODS):
        raise ValueError('Expected exactly site/diagnosis and the six specified methods')
    if df.duplicated(['task', 'method', 'query', 'K']).any():
        raise ValueError('Duplicate (task, method, query, K) rows')
    for col in ['patient_id', 'class', 'eligible_relevant']:
        if (df.groupby(['task', 'query'])[col].nunique() != 1).any():
            raise ValueError(f'Inconsistent query {col}')
    if (df.groupby(['task', 'patient_id'])['class'].nunique() != 1).any():
        raise ValueError('Patient has inconsistent class within task')
    if (df.eligible_relevant < 0).any() or (df.eligible_relevant % 1 != 0).any():
        raise ValueError('eligible_relevant must contain nonnegative integers')
    for task in TASKS:
        reference = None
        for method in METHODS:
            group = df[(df.task == task) & (df.method == method)]
            if group['query'].nunique() != 1043:
                raise ValueError(f'{task}/{method}: expected 1,043 queries')
            if set(group.K) != set(range(1, 11)) or not (group.groupby('query').K.nunique() == 10).all():
                raise ValueError(f'{task}/{method}: each query must cover K=1..10')
            keys = set(group[['query', 'patient_id', 'K']].itertuples(index=False, name=None))
            if reference is not None and keys != reference:
                raise ValueError(f'{task}/{method}: query/patient/K sets differ')
            reference = keys


def structural(df, patient, delta):
    rows = []

    def record(task, relation, residual, disagreements=None, note='', K='1..10', status='checked'):
        residual = np.asarray(residual)
        rows.append(dict(task=task, relation=relation, K=K, status=status, n_checked=residual.size,
                         n_violations=int(np.count_nonzero(residual > TOL)),
                         n_sign_disagreements=disagreements,
                         max_numerical_violation=float(residual.max(initial=0)), note=note))

    for task in TASKS:
        p = patient[patient.task == task]
        d = delta[delta.task == task]
        raw = df[df.task == task].copy() if df is not None else None
        # Recall and F1 are not equal to Precision at K=1; record all
        # metrics via their actual formulas, not a false eight-way equality.
        first = p[p.K == 1]
        for metric in EMPIRICAL_METRICS[1:]:
            record(task, f'{metric}@1 = Hit@1', abs(first[metric] - first.Hit), K=1,
                   note='Mathematical identity retained by patient averaging; exclude K=1 from empirical redundancy.')
        wide = p.pivot(index=['method', 'patient_id'], columns='K', values='mMV')
        record(task, 'mMV@2 = mMV@1', abs(wide[2] - wide[1]), K='1,2',
               note='Mathematical identity retained by patient averaging; empirical analysis begins at K=3.')
        second = p[p.K == 2]
        record(task, 'mAP@2 = MRR@2', abs(second.mAP - second.MRR), K=2,
               note='Mathematical identity retained by patient averaging; exclude K=2 from empirical redundancy.')
        if raw is not None:
            relevant_counts = raw.groupby('patient_id').eligible_relevant.nunique()
            record(task, 'Relevant-set size is fixed within patient/task',
                   (relevant_counts - 1).clip(lower=0),
                   note='Required for patient Recall/F1 to be positive scalings of patient Precision at fixed K.')
            raw['expected_Recall'] = np.divide(
                raw.K * raw.Precision, raw.eligible_relevant,
                out=np.zeros(len(raw)), where=raw.eligible_relevant.to_numpy() > 0)
            raw['expected_F1'] = np.where(raw.eligible_relevant > 0,
                                         2 * raw.K * raw.Precision / (raw.K + raw.eligible_relevant), 0)
            expected = raw.groupby(['task', 'method', 'patient_id', 'class', 'K'])[
                ['expected_Recall', 'expected_F1']].mean().reset_index()
            merged = p.merge(expected, on=['task', 'method', 'patient_id', 'class', 'K'], validate='one_to_one')
            for metric in ['Recall', 'F1']:
                record(task, f'{metric}: patient mean of slide algebraic formula',
                       abs(merged[metric] - merged['expected_' + metric]),
                       note='Recall=K*Precision/R; F1=2*K*Precision/(K+R); R=0 gives zero. Includes K=1. '
                            'Validation only; supplied patient scores remain the inferential input. Exclude Recall/F1 from empirical redundancy.')
        else:
            for metric in ['Recall', 'F1']:
                record(task, f'{metric}: patient mean of slide algebraic formula', [],
                       status='not_checked', note='Optional --query-validation not supplied; conditional mathematical relation. '
                       'Recall=K*Precision/R; F1=2*K*Precision/(K+R), fixed patient R; R=0 gives zero. '
                       'Recall and F1 remain outside the six empirical metrics; paired signs are checked separately.')
        s = signs(d[['Precision', 'Recall', 'F1']].to_numpy())
        bad = np.any(s != s[:, :1], axis=1)
        
        # each pair's sign mismatch (ties use the nonzero member magnitude).
        violations = np.zeros(len(d))
        for a, b in combinations(['Precision', 'Recall', 'F1'], 2):
            x, y = d[a].to_numpy(), d[b].to_numpy()
            mismatch = signs(x) != signs(y)
            magnitude = np.where((signs(x) == 0) | (signs(y) == 0),
                                 np.maximum(abs(x), abs(y)), np.minimum(abs(x), abs(y)))
            violations = np.maximum(violations, np.where(mismatch, magnitude, 0))
        record(task, 'sign(delta_Precision) = sign(delta_Recall) = sign(delta_F1)',
               violations, int(bad.sum()), 'All patient/method-pair/K rows; absolute zero tolerance 1e-12.')
    return pd.DataFrame(rows)


def matrix(x):
    excluded = {}
    fraction = np.count_nonzero(signs(x[:, 0])) / len(x)
    if fraction < .05:
        excluded['Hit'] = 'nonzero_hit_fraction < 0.05'
    for j, metric in enumerate(EMPIRICAL_METRICS):
        if np.ptp(x[:, j]) <= TOL:
            excluded.setdefault(metric, 'constant within tolerance')
    included = [m for m in EMPIRICAL_METRICS if m not in excluded]
    selected = x[:, [EMPIRICAL_METRICS.index(m) for m in included]]
    if included:
        ranks = rankdata(selected, axis=0, method='average')
        ranks -= ranks.mean(axis=0)
        ranks /= np.linalg.norm(ranks, axis=0)
        rho = np.clip(ranks.T @ ranks, -1, 1)
        np.fill_diagonal(rho, 1)
    else:
        ranks, rho = np.empty((len(x), 0)), np.empty((0, 0))
    return included, excluded, ranks, rho


def attainable_spearman(x, y):
    """Exact fixed-midrank permutation extrema.

    Rank means/norms are permutation-invariant. The rearrangement inequality
    therefore makes sorted/sorted and sorted/reversed the exact extrema.
    Existing matrix() exclusions must also be applied by the caller.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or not len(x):
        raise ValueError('Expected equally sized nonempty paired vectors')
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError('Nonfinite paired differences')
    if np.ptp(x) <= TOL or np.ptp(y) <= TOL:
        return None
    r, s = rankdata(x, method='average'), rankdata(y, method='average')
    r, s = r - r.mean(), s - s.mean()
    denominator = np.linalg.norm(r) * np.linalg.norm(s)
    observed = float(np.dot(r, s) / denominator)
    sr, ss = np.sort(r), np.sort(s)
    maximum = float(np.dot(sr, ss) / denominator)
    minimum = float(np.dot(sr, ss[::-1]) / denominator)
    # Validate every available cell against ordinary Spearman. 
    reference = float(spearmanr(x, y).statistic)
    if not np.isfinite(reference) or abs(observed - reference) > TOL:
        raise ValueError('Midrank Pearson differs from ordinary Spearman')
    if not (maximum > 0 and minimum < 0):
        raise ValueError('Invalid attainable bounds for nonconstant ranks')
    if observed < minimum - TOL or observed > maximum + TOL:
        raise ValueError('Observed Spearman is outside its attainable bounds')
    relative = observed / (maximum if observed >= 0 else abs(minimum))
    if not np.isfinite(relative) or relative < -1 - TOL or relative > 1 + TOL:
        raise ValueError('Relative Spearman outside [-1, 1] beyond 1e-12')
    return dict(rho_observed=observed, rho_max_attainable=maximum,
                rho_min_attainable=minimum, rho_relative=relative)


def summarize_tie_aware(cells):
    """Include every task/K/metric pair, even when no method pair is available."""
    rows = []
    for task in TASKS:
        for k in range(3, 11):
            for m1, m2 in PAIRS:
                part = cells[(cells.task == task) & (cells.K == k) &
                             (cells.metric_1 == m1) & (cells.metric_2 == m2)]
                available = part[part.available]
                if len(part) != 15 or part.duplicated(['method_A', 'method_B']).any():
                    raise ValueError('Incomplete/duplicate tie-aware method-pair grid')
                row = dict(task=task, K=k, metric_1=m1, metric_2=m2)
                for field in ['rho_observed', 'rho_max_attainable', 'rho_relative']:
                    values = available[field]
                    row.update({f'median_{field}': values.median(),
                                f'Q1_{field}': values.quantile(.25),
                                f'Q3_{field}': values.quantile(.75)})
                row.update(minimum_rho_relative=available.rho_relative.min(),
                           maximum_rho_relative=available.rho_relative.max(),
                           n_available_method_pairs=len(available), total_method_pairs=15,
                           n_cells_rho_max_below_0_50=int((available.rho_max_attainable < .50).sum()))
                rows.append(row)
    return pd.DataFrame(rows)


def tie_aware_cells(x, names, base):
    """Keep unavailable cells explicit without changing primary matrix rules."""
    rows = []
    for m1, m2 in PAIRS:
        values = None
        if m1 in names and m2 in names:
            values = attainable_spearman(x[:, EMPIRICAL_METRICS.index(m1)],
                                        x[:, EMPIRICAL_METRICS.index(m2)])
            if values is None:
                raise ValueError('Primary matrix included a constant vector')
        rows.append(dict(**base, metric_1=m1, metric_2=m2, available=values is not None,
                         **(values if values is not None else dict.fromkeys(
                            ['rho_observed', 'rho_max_attainable', 'rho_min_attainable', 'rho_relative'], np.nan))))
    return rows


def clusters(rho, cut):
    if len(rho) < 2:
        return np.ones(len(rho), dtype=int)
    distance = np.clip(1 - rho, 0, 2)
    distance = (distance + distance.T) / 2
    np.fill_diagonal(distance, 0)
    return fcluster(linkage(squareform(distance, checks=False), method='average'),
                    t=cut, criterion='distance')


def membership(names, labels):
    return [sorted([m for m, label in zip(names, labels) if label == c])
            for c in sorted(set(labels))]


def parallel(ranks, class_indices, rng, count):
    size = ranks.shape[1]
    if size == 0:
        return [], [], 0
    observed = np.linalg.eigvalsh(ranks.T @ ranks)[::-1]
    null = np.empty((count, size))
    # Permuting globally normalized midranks within class is exactly
    # equivalent to reranking permuted raw values, including all ties.
    for b in range(count):
        permuted = ranks.copy()
        for indices in class_indices:
            for j in range(size):
                permuted[indices, j] = ranks[rng.permutation(indices), j]
        null[b] = np.linalg.eigvalsh(permuted.T @ permuted)[::-1]
    threshold = np.percentile(null, 95, axis=0)
    return observed.tolist(), threshold.tolist(), int(np.sum(observed > threshold))


def run(args):
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError('Output directory must be new or empty; existing outputs are never overwritten')
    source_hash = hashlib.sha256(args.input.read_bytes()).hexdigest()
    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    patient = pd.read_csv(args.input, dtype={c: str for c in ['task', 'method', 'patient_id', 'class']},
                          float_precision='round_trip')
    validate(patient)
    df, query_hash = None, None
    if args.query_validation is not None:
        query_hash = hashlib.sha256(args.query_validation.read_bytes()).hexdigest()
        df = pd.read_csv(args.query_validation, dtype={c: str for c in ['task', 'method', 'query', 'patient_id', 'class']},
                         float_precision='round_trip')
        validate_queries(df)
        keys = ['task', 'method', 'patient_id', 'class', 'K']
        if set(df[keys].itertuples(index=False, name=None)) != set(patient[keys].itertuples(index=False, name=None)):
            raise ValueError('Optional query validation cohort differs from the finalized patient dataset')
    differences = []
    for task in TASKS:
        for a, b in combinations(METHODS, 2):
            index = ['patient_id', 'class', 'K']
            left = patient[(patient.task == task) & (patient.method == a)].set_index(index)[ALL_METRICS].sort_index()
            right = patient[(patient.task == task) & (patient.method == b)].set_index(index)[ALL_METRICS].sort_index()
            if not left.index.equals(right.index):
                raise ValueError(f'Patient pairing failed: {task}/{a}/{b}')
            paired = (left - right).reset_index().assign(task=task, method_A=a, method_B=b)
            differences.append(paired)
    delta = pd.concat(differences, ignore_index=True)
    relations = structural(df, patient, delta)
    if (relations.n_violations > 0).any():
        failed = relations.loc[relations.n_violations > 0].to_dict('records')
        raise ValueError(f'Structural checks failed: {failed}')
    print('Patient validation and structural checks passed; starting bootstrap/permutation analysis.', flush=True)
    tables = {'structural_redundancy': relations}
    records = {name: [] for name in ['metric_resolution', 'spearman_correlations', 'clustering_results',
               'metric_decision_disagreement', 'parallel_analysis',
               'bootstrap_cluster_counts', 'bootstrap_coclustering', 'tie_aware_cells']}
    bootstrap_sample_hashes = {}
    seed_streams = np.random.SeedSequence(args.seed).spawn(4)
    for task_index, task in enumerate(TASKS):
        cohort = patient[patient.task == task][['patient_id', 'class']].drop_duplicates().sort_values('patient_id')
        ids = cohort.patient_id.to_list()
        class_indices = [np.flatnonzero(cohort['class'].to_numpy() == c) for c in sorted(cohort['class'].unique())]
        boot_rng = np.random.default_rng(seed_streams[task_index * 2])
        perm_rng = np.random.default_rng(seed_streams[task_index * 2 + 1])
        # One task-wide identity sample per replicate, reused for every pair/K.
        samples = [np.concatenate([boot_rng.choice(ix, len(ix), replace=True) for ix in class_indices])
                   for _ in range(args.n_bootstrap)]
        bootstrap_sample_hashes[task] = hashlib.sha256(np.asarray(samples, dtype='<i8').tobytes()).hexdigest()
        for (a, b, k), group in delta[delta.task == task].groupby(['method_A', 'method_B', 'K'], sort=True):
            base = dict(task=task, method_A=a, method_B=b, K=int(k))
            group = group.set_index('patient_id').loc[ids]
            x = group[EMPIRICAL_METRICS].to_numpy()
            n = len(x)
            for j, metric in enumerate(EMPIRICAL_METRICS):
                nonzero = int(np.count_nonzero(signs(x[:, j])))
                records['metric_resolution'].append(dict(**base, metric=metric, n_patients=n,
                    n_nonzero_difference=nonzero, resolution_fraction=nonzero / n,
                    n_zero_difference=n - nonzero, zero_fraction=(n - nonzero) / n,
                    hit_suppressed=(nonzero / n < .05) if metric == 'Hit' else False,
                    constant_difference=bool(np.ptp(x[:, j]) <= TOL)))
            if k < 3:
                continue
            names, excluded, ranks, rho = matrix(x)
            records['tie_aware_cells'].extend(tie_aware_cells(x, names, base))
            size = len(names)
            for i, j in combinations(range(size), 2):
                records['spearman_correlations'].append(dict(**base, metric_1=names[i], metric_2=names[j],
                    rho=float(rho[i, j]), n_patients=n, matrix_size=size))
            for m1, m2 in PAIRS:
                s1, s2 = signs(group[m1].to_numpy()), signs(group[m2].to_numpy())
                opposite = int(np.sum(s1 * s2 == -1))
                any_disagreement = int(np.sum(s1 != s2))
                records['metric_decision_disagreement'].append(dict(**base, metric_1=m1, metric_2=m2,
                    n_patients=n, n_both_nonzero=int(np.sum((s1 != 0) & (s2 != 0))),
                    n_opposite_winner=opposite, opposite_winner_rate=opposite / n,
                    n_any_disagreement=any_disagreement, any_decision_disagreement_rate=any_disagreement / n,
                    n_winner_vs_tie=any_disagreement - opposite, winner_vs_tie_rate=(any_disagreement - opposite) / n))
            for cut in CUTS:
                groups = membership(names, clusters(rho, cut))
                records['clustering_results'].append(dict(**base, threshold=cut, included_metrics=json.dumps(names),
                    excluded_metrics=json.dumps(excluded), matrix_size=size, n_clusters=len(groups),
                    clusters_per_metric=len(groups) / size if size else np.nan, cluster_membership=json.dumps(groups)))
            observed, null95, retained = parallel(ranks, class_indices, perm_rng, args.n_permutations)
            records['parallel_analysis'].append(dict(**base, matrix_size=size, observed_eigenvalues=json.dumps(observed),
                null_95pct_eigenvalues=json.dumps(null95), n_retained_components=retained))
            observed_count = len(set(clusters(rho, .30)))
            counts, sizes, available, together = [], [], Counter(), Counter()
            for sample in samples:
                bn, _, _, brho = matrix(x[sample])
                labels = clusters(brho, .30)
                label_map = dict(zip(bn, labels))
                counts.append(len(set(labels)))
                sizes.append(len(bn))
                for pair in PAIRS:
                    if all(m in label_map for m in pair):
                        available[pair] += 1
                        together[pair] += int(label_map[pair[0]] == label_map[pair[1]])
            # Stratify bootstrap cluster counts by the actual resampled size.
            counts, sizes = np.asarray(counts), np.asarray(sizes)
            for bs in sorted(set(sizes)):
                subset = counts[sizes == bs]
                records['bootstrap_cluster_counts'].append(dict(**base, threshold=.30, matrix_size=int(bs),
                    observed_matrix_size=size, observed_n_clusters=observed_count, n_bootstrap=args.n_bootstrap,
                    n_replicates=int(len(subset)), matrix_size_fraction=len(subset) / args.n_bootstrap,
                    median_n_clusters=float(np.median(subset)), percentile_2_5=float(np.percentile(subset, 2.5)),
                    percentile_97_5=float(np.percentile(subset, 97.5)),
                    cluster_count_stability=float(np.mean(subset == observed_count)),
                    same_size_and_count_fraction=float(np.mean((sizes == size) & (counts == observed_count))),
                    cluster_count_distribution=json.dumps(dict(sorted(Counter(map(int, subset)).items())))))
            if k == 10:
                print(f'[{task}] Completed {a} / {b}', flush=True)
            for pair in PAIRS:
                records['bootstrap_coclustering'].append(dict(**base, metric_1=pair[0], metric_2=pair[1],
                    threshold=.30, observed_matrix_size=size, n_bootstrap=args.n_bootstrap,
                    n_both_available=available[pair], n_coclustered=together[pair],
                    coclustering_fraction_all_replicates=together[pair] / args.n_bootstrap,
                    coclustering_fraction_when_available=together[pair] / available[pair] if available[pair] else np.nan))
    tables.update({name: pd.DataFrame(rows) for name, rows in records.items()})
    summarize(tables)
    tables['tie_aware_correlation_summary'] = summarize_tie_aware(tables['tie_aware_cells'])
    negative_counts = {task: int(((tables['tie_aware_cells'].task == task) &
                                  (tables['tie_aware_cells'].rho_observed < 0)).sum()) for task in TASKS}
    metadata = dict(timestamp=datetime.now(timezone.utc).isoformat(), seed=args.seed,
        n_bootstrap=args.n_bootstrap, n_permutations=args.n_permutations,
        thresholds=CUTS, primary_threshold=.30, null_eigenvalue_percentile=95,
        threshold_interpretation='Operational criteria, not universal statistical cutoffs.',
        all_metrics=ALL_METRICS, empirical_metrics=EMPIRICAL_METRICS, K_range=[3, 10],
        structural_and_resolution_K_range=[1, 10], methods=METHODS, tasks=TASKS,
        n_patients_per_task={task: int(patient.loc[patient.task == task, 'patient_id'].nunique()) for task in TASKS},
        input_role='Finalized patient-level scores are read directly and never regenerated from query data.',
        query_validation_role='Optional query data are used only for structural formula validation.',
        structural_formula_validation='checked' if df is not None else 'not_checked: optional query input omitted',
        structural_identities=['Hit=Precision=mAP=MRR=NDCG=mMV at K=1', 'mMV@2=mMV@1', 'mAP@2=MRR@2'],
        structural_formulas='Recall=K*Precision/R; F1=2*K*Precision/(K+R), fixed patient/K/R; R=0 gives zero. '
                            'Check fixed patient R and means of slide formulas only when query validation is provided.',
        structural_exclusions='Recall/F1 are derived from Precision under fixed patient R; K=1,2 excluded from empirical analysis.',
        sign_rule='abs(delta)<=1e-12 is a tie; verify signs of Precision, Recall, F1 across all pairs/K.',
        resolution_formula='n_nonzero=count(abs(delta)>1e-12); resolution=n_nonzero/n_patients; zero_fraction=1-resolution.',
        hit_suppression_rule='Per matrix: Hit resolution_fraction < 0.05; other metrics are not suppressed by this rule.',
        constant_exclusion='All metrics: max(delta)-min(delta)<=1e-12; recomputed in each bootstrap sample.',
        tolerance=TOL, input=str(args.input.resolve()), input_sha256=source_hash,
        query_validation_input=str(args.query_validation.resolve()) if args.query_validation else None,
        query_validation_sha256=query_hash, script_sha256=script_hash, validation='passed',
        versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__),
        difference_direction='method_A minus method_B, paired on patient_id/class/K; all 15 method pairs.',
        decision_scope='All 15 empirical metric pairs at K=3..10, including suppressed metrics; no p-values.',
        correlation_summary='Unweighted median, quartiles, min/max across method-pair matrices where both metrics are available.',
        coclustering_denominators='Observed: matrices with both metrics available. Bootstrap: pooled method-pair/replicate '
                                 'events with both metrics available. Explicit availability counts accompany both fractions.',
        bootstrap_policy='Resample patients within class once per task/replicate; reuse across all methods/K/metrics. '
                         'Recompute exclusions. Count distributions stratified by resampled matrix size.',
        bootstrap_sample_sha256=bootstrap_sample_hashes,
        cluster_count_stability='Conditional on bootstrap matrix size equaling its observed size: fraction matching observed '
                                'cluster count. Also report unconditional joint same-size-and-count fraction.',
        cluster_pattern_rule='Canonical sorted memberships; exclude size-zero matrices. If modes tie, report lexical first and number of tied modes.',
        matrix_distribution_interpretation='Descriptive distributions across dependent method-pair matrices; not confidence intervals.',
        bootstrap_interpretation='Patient-resampling stability only; internal percentile ranges are not reported as confidence intervals.',
        clustering_interpretation='Signed distance 1-rho, never 1-abs(rho); average linkage. Not every within-cluster pair must exceed 1-cut.',
        parallel_interpretation='SECONDARY dimensionality check only: within-class independent metric permutations; '
                                'observed eigenvalues exceeding the 95th-percentile null eigenvalues. Does not select metrics.',
        representative_selection='Disabled. Redundant groups only; a later choice requires statistical evidence and conceptual meaning.',
        interpretation_notes=['No claims about the best retrieval method, statistical significance, or power.',
                              'Low raw rho for coarse Hit/mMV can reflect tie-limited attainable association; it alone does not establish complementarity.',
                              'Separate opposite-winner disagreement from winner-versus-tie disagreement; no automatic metric selection.'],
        tie_aware_sensitivity=dict(
            availability='Both vectors nonconstant and included by existing matrix exclusions; unavailable cells retained in denominators.',
            bounds='Average midranks: corr(sort(R),sort(S)) maximum; corr(sort(R),sort(S)[::-1]) minimum. Exact rearrangement extrema.',
            relative='rho_observed/rho_max_attainable if nonnegative; rho_observed/abs(rho_min_attainable) otherwise.',
            validation='Every available cell checked against scipy.stats.spearmanr statistic and attainable/relative bounds at 1e-12.',
            n_available_cells=int(tables['tie_aware_cells'].available.sum()),
            any_negative_observed_rho=bool(sum(negative_counts.values())),
            negative_observed_counts_by_task=negative_counts,
            role='Within-pair tie sensitivity only; not comparable across pairs as absolute shared information. Never used in clustering.'),
        output_tables=RESULT_TABLES)
    if hashlib.sha256(args.input.read_bytes()).hexdigest() != source_hash:
        raise RuntimeError('Patient input changed during analysis')
    if args.query_validation is not None and hashlib.sha256(args.query_validation.read_bytes()).hexdigest() != query_hash:
        raise RuntimeError('Query validation input changed during analysis')
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != script_hash:
        raise RuntimeError('Script changed during analysis')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata['saved_output_tables'], metadata['reused_result_tables'] = save_result_tables(
        tables, args.output_dir)
    with (args.output_dir / 'redundancy_run_metadata.json').open('x') as handle:
        json.dump(metadata, handle, indent=2, allow_nan=False)
        handle.write('\n')
    return tables


def summarize(tables):
    """Compact results; detailed records remain internal and are never exported."""
    corr = tables['spearman_correlations']
    decisions = tables['metric_decision_disagreement']
    primary = tables['clustering_results'].query('threshold == 0.30')
    boot_co = tables['bootstrap_coclustering']
    summary = []
    for task in TASKS:
        for k in range(3, 11):
            matrices = primary[(primary.task == task) & (primary.K == k)]
            memberships = [json.loads(v) for v in matrices.cluster_membership]
            for m1, m2 in PAIRS:
                values = pd.Series(dtype=float) if corr.empty else corr.loc[
                    (corr.task == task) & (corr.K == k) & (corr.metric_1 == m1) & (corr.metric_2 == m2), 'rho']
                dec = decisions[(decisions.task == task) & (decisions.K == k) &
                                (decisions.metric_1 == m1) & (decisions.metric_2 == m2)]
                available = sum(all(any(m in c for c in groups) for m in [m1, m2]) for groups in memberships)
                together = sum(any(m1 in c and m2 in c for c in groups) for groups in memberships)
                boot = boot_co[(boot_co.task == task) & (boot_co.K == k) &
                               (boot_co.metric_1 == m1) & (boot_co.metric_2 == m2)]
                bn, bt = int(boot.n_both_available.sum()), int(boot.n_coclustered.sum())
                if available != len(values):
                    raise ValueError('Correlation/co-clustering availability mismatch')
                summary.append(dict(task=task, K=k, metric_1=m1, metric_2=m2,
                    median_rho=values.median(), Q1=values.quantile(.25), Q3=values.quantile(.75),
                    minimum=values.min(), maximum=values.max(), n_available=len(values),
                    median_opposite_winner_rate=dec.opposite_winner_rate.median(),
                    median_winner_vs_tie_rate=dec.winner_vs_tie_rate.median(),
                    median_overall_decision_disagreement_rate=dec.any_decision_disagreement_rate.median(),
                    observed_n_coclustered=together,
                    observed_coclustering_fraction=together / available if available else np.nan,
                    bootstrap_n_both_available=bn, bootstrap_n_coclustered=bt,
                    bootstrap_coclustering_fraction=bt / bn if bn else np.nan))
    tables['metric_pair_redundancy'] = pd.DataFrame(summary)
    rows = []
    bootstrap = tables['bootstrap_cluster_counts']
    for (task, k, cut), all_matrices in tables['clustering_results'].groupby(['task', 'K', 'threshold'], sort=True):
        group = all_matrices[all_matrices.matrix_size > 0]
        patterns = Counter(json.dumps(sorted(json.loads(v))) for v in group.cluster_membership)
        mode_count = max(patterns.values(), default=0)
        modes = sorted(p for p, count in patterns.items() if count == mode_count)
        record = dict(task=task, K=int(k), threshold=float(cut), is_primary=bool(cut == .30),
            n_available_matrices=len(group), n_unavailable_matrices=len(all_matrices) - len(group),
            matrix_size_distribution=json.dumps(dict(sorted(Counter(map(int, group.matrix_size)).items()))),
            cluster_count_distribution=json.dumps(dict(sorted(Counter(map(int, group.n_clusters)).items()))),
            median_n_clusters=float(group.n_clusters.median()) if len(group) else np.nan,
            most_frequent_cluster_pattern=modes[0] if modes else '[]',
            n_tied_most_frequent_patterns=len(modes), most_frequent_pattern_count=mode_count,
            most_frequent_pattern_frequency=mode_count / len(group) if len(group) else np.nan,
            bootstrap_n_replicates=0, bootstrap_n_same_size=0,
            bootstrap_cluster_count_stability_same_size=np.nan,
            bootstrap_same_size_and_count_fraction=np.nan,
            bootstrap_cluster_count_distribution_by_matrix_size='')
        if cut == .30:
            boot = bootstrap[(bootstrap.task == task) & (bootstrap.K == k)]
            same = boot[boot.matrix_size == boot.observed_matrix_size]
            n_same = int(same.n_replicates.sum())
            pooled = {}
            for row in boot.itertuples():
                size_counts = pooled.setdefault(int(row.matrix_size), Counter())
                size_counts.update({int(n): count for n, count in json.loads(row.cluster_count_distribution).items()})
            record.update(bootstrap_n_replicates=int(boot.n_replicates.sum()), bootstrap_n_same_size=n_same,
                bootstrap_cluster_count_stability_same_size=float(np.average(same.cluster_count_stability, weights=same.n_replicates)) if n_same else np.nan,
                bootstrap_same_size_and_count_fraction=float(boot.groupby(KEY).same_size_and_count_fraction.first().mean()),
                bootstrap_cluster_count_distribution_by_matrix_size=json.dumps({str(size): dict(sorted(counts.items())) for size, counts in sorted(pooled.items())}))
        rows.append(record)
    tables['redundancy_clusters'] = pd.DataFrame(rows)
    pa = tables['parallel_analysis'].groupby(['task', 'K', 'matrix_size', 'n_retained_components']).size().rename('n_matrices').reset_index()
    pa['frequency_across_method_pairs'] = pa.n_matrices / len(list(combinations(METHODS, 2)))
    pa['frequency_within_matrix_size'] = pa.n_matrices / pa.groupby(['task', 'K', 'matrix_size']).n_matrices.transform('sum')
    tables['parallel_analysis_summary'] = pa


def save_result_tables(tables, output_dir):
    """Save the six numerical result tables."""
    for name in RESULT_TABLES:
        with (output_dir / f'{name}.csv').open('x') as handle:
            handle.write(tables[name].to_csv(index=False))
    return list(RESULT_TABLES), {}


def tie_aware_console(tables):
    cells = tables['tie_aware_cells']
    decisions = tables['metric_decision_disagreement']
    print('Tie-aware sensitivity: pooled individual cells across 15 method pairs x K=3..10; '
          'relative rho is within-pair only, not a cross-pair shared-information scale.')
    for task in TASKS:
        print(f'{task}: raw median | attainable median | relative median [IQR] | availability | '
              'ceiling<0.50 count | opposite-winner / winner-vs-tie rates (all 120 matrices)')
        relative_medians = {}
        for m1, m2 in PAIRS:
            part = cells[(cells.task == task) & (cells.metric_1 == m1) & (cells.metric_2 == m2) & cells.available]
            dec = decisions[(decisions.task == task) & (decisions.metric_1 == m1) & (decisions.metric_2 == m2)]
            q1, median, q3 = part.rho_relative.quantile([.25, .5, .75])
            relative_medians[m1, m2] = median
            opposite, tied = dec.n_opposite_winner.sum(), dec.n_winner_vs_tie.sum()
            denominator = dec.n_patients.sum()
            dominant = 'winner-vs-tie' if tied > opposite else 'opposite-winner' if opposite > tied else 'equal'
            print(f'  {m1}–{m2}: {part.rho_observed.median():.4f} | {part.rho_max_attainable.median():.4f} | '
                  f'{median:.4f} [{q1:.4f}, {q3:.4f}] | {len(part)}/120 | '
                  f'{int((part.rho_max_attainable < .50).sum())} | '
                  f'{opposite / denominator:.2%} / {tied / denominator:.2%} ({dominant} predominates)')
        value = relative_medians['Hit', 'mMV']
        lower = sum(v < value - TOL for v in relative_medians.values())
        print(f'  Hit–mMV: relative median {value:.4f}; {lower} of the other 14 relationships have '
              'a lower normalized median. This describes residual ordering consistency, '
              'not a ranking of absolute shared information.')
        hit = tables['metric_resolution'].query('task == @task and metric == "Hit" and K >= 3')
        print(f'  Hit median resolution={hit.resolution_fraction.median():.2%}. '
              'The raw/relative values above show how much the tie ceiling limits each association; '
              'no low/high threshold is imposed.')
    print('Low raw Hit/mMV rho alone is not evidence of independent or complementary information. '
          'Hit has little detailed ordering resolution; a high fraction of its attainable rho indicates '
          'a coarsened, directionally consistent measure. Residual low relative rho is stronger evidence '
          'of ordering disagreement. Winner-versus-tie disagreement is distinct from opposite winners. '
          'Relative rho neither replaces raw rho nor selects metrics; clustering remains raw-only.')

def console_report(tables):
    print('Validation: PASS (2 tasks, 6 methods, 937 patients/task, K=1..10; patient CSV used directly).')
    print('Structural exclusions: Recall/F1; empirical analysis uses six metrics at K=3..10 only.')
    structural_rows = tables['structural_redundancy']
    print('Structural violations:', int(structural_rows.n_violations.sum()),
          '; formula checks skipped:', int((structural_rows.status == 'not_checked').sum()))
    resolution = tables['metric_resolution'].query('K >= 3')
    print('Resolution ranges (K=3..10):', resolution.groupby(['task', 'metric']).resolution_fraction.agg(['min', 'max']).to_json(orient='index'))
    print('Hit-suppressed empirical matrices:', resolution[resolution.metric == 'Hit'].groupby('task').hit_suppressed.sum().to_dict())
    pairs = tables['metric_pair_redundancy']
    strongest = pairs.groupby(['task', 'metric_1', 'metric_2']).agg(
        median_rho=('median_rho', 'median'), observed_coclustering=('observed_coclustering_fraction', 'median'),
        bootstrap_coclustering=('bootstrap_coclustering_fraction', 'median')).reset_index()
    print('Strongest redundant pairs (median across K; no automatic metric selection):',
          strongest.dropna(subset=['median_rho']).sort_values('median_rho', ascending=False).groupby('task').head(3).to_json(orient='records'))
    primary = tables['redundancy_clusters'].query('is_primary')
    for task, group in primary.groupby('task', sort=True):
        print(f'{task}: primary d=0.30 patterns and bootstrap stability:')
        for row in group.itertuples():
            print(f'  K={row.K}: {row.most_frequent_cluster_pattern}; mode={row.most_frequent_pattern_count}/{row.n_available_matrices}; '
                  f'bootstrap same-size count stability={row.bootstrap_cluster_count_stability_same_size:.4f}; '
                  f'joint same-size/count={row.bootstrap_same_size_and_count_fraction:.4f}')
    print('Secondary parallel-analysis component counts:',
          tables['parallel_analysis_summary'].groupby(['task', 'matrix_size', 'n_retained_components']).n_matrices.sum().to_dict())
    print('Operational thresholds; descriptive redundancy and stability only. No final metric subset selected.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='Patient-level metrics CSV')
    parser.add_argument('--query-validation', type=Path, help='Per-query metrics CSV for structural validation')
    parser.add_argument('--output-dir', required=True, type=Path, help='New or empty output directory')
    parser.add_argument('--n-permutations', type=int, default=1000, help='Number of permutations (default: 1000)')
    parser.add_argument('--n-bootstrap', type=int, default=1000, help='Number of bootstrap replicates (default: 1000)')
    args = parser.parse_args()
    if min(args.n_permutations, args.n_bootstrap) < 1:
        parser.error('Permutation and bootstrap counts must be positive')
    args.seed = 42
    
    try:
        run(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
