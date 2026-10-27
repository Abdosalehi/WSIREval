#!/usr/bin/env python3
"""Aggregate retrieval metrics by patient and summarize aggregation effects."""
import argparse
from pathlib import Path
import tempfile

import math
import numpy as np
import pandas as pd

CLASSES = {'site': ['Cervix', 'Ovary', 'Uterus'], 'diagnosis': ['CESC', 'OV', 'UCEC', 'UCS']}


METRICS = ['Hit', 'Precision', 'Recall', 'mAP', 'MRR', 'NDCG', 'F1', 'mMV']


IDENTIFIERS = ['task', 'method', 'query', 'patient_id', 'class']


REQUIRED = [*IDENTIFIERS, 'K', 'eligible_relevant', *METRICS]


PATIENT_KEYS = ['task', 'method', 'patient_id', 'class', 'K']


CLASS_KEYS = ['task', 'class', 'method', 'K']


RANK_KEYS = ['task', 'level', 'class', 'metric', 'K']


IMPACT_COLUMNS = ['task', 'level', 'class', 'method', 'metric', 'K',
                  'query_score', 'patient_score', 'weighting_difference',
                  'absolute_difference', 'query_rank', 'patient_rank', 'rank_changed']


class ValidationError(ValueError):
    pass


def mean(values):
    """Compute a numerically stable arithmetic mean."""
    return math.fsum(values) / len(values)


def validate(frame, k_max):
    """Validate the whole cohort before computing any patient means."""
    missing = sorted(set(REQUIRED) - set(frame.columns))
    if missing:
        raise ValidationError(f'Missing required columns: {missing}')
    if frame.empty:
        raise ValidationError('Input is empty')
    if k_max < 1:
        raise ValidationError('k_max must be positive')
    frame = frame.copy()
    for column in IDENTIFIERS:
        if frame[column].isna().any() or frame[column].astype(str).str.strip().eq('').any():
            raise ValidationError(f'Missing or empty identifier: {column}')
    if set(frame.task) != set(CLASSES):
        raise ValidationError(f'Expected tasks {sorted(CLASSES)}; found {sorted(frame.task.unique())}')
    for task, part in frame.groupby('task', sort=True):
        unknown = set(part['class']) - set(CLASSES[task])
        if unknown:
            raise ValidationError(f'{task}: unknown classes {sorted(unknown)}')
    for column in ['K', *METRICS]:
        frame[column] = pd.to_numeric(frame[column], errors='coerce')
    ks = frame.K.to_numpy(dtype=float)
    if not (np.isfinite(ks) & (ks >= 1) & (ks <= k_max) & (ks == np.floor(ks))).all():
        raise ValidationError(f'K must be an integer in 1..{k_max}')
    frame['K'] = frame.K.astype(int)
    duplicates = frame.duplicated(['task', 'method', 'query', 'K'], keep=False)
    if duplicates.any():
        raise ValidationError(f'Duplicate task/method/query/K rows: {int(duplicates.sum())}')
    if not np.isfinite(frame[METRICS].to_numpy(dtype=float)).all():
        raise ValidationError('All metric values must be finite')
    conflicts = frame.groupby('query', sort=True).patient_id.nunique()
    if (conflicts != 1).any():
        raise ValidationError(f'Query maps to multiple patients: {conflicts[conflicts != 1].index.tolist()[:10]}')
    conflicts = frame.groupby(['task', 'patient_id'], sort=True)['class'].nunique()
    if (conflicts != 1).any():
        raise ValidationError(f'Patient has multiple classes within a task: {conflicts[conflicts != 1].index.tolist()[:10]}')
    expected_ks = set(range(1, k_max + 1))
    for task, part in frame.groupby('task', sort=True):
        reference, reference_method = None, None
        for method, group in part.groupby('method', sort=True):
            current = set(group[['query', 'patient_id', 'K']].itertuples(index=False, name=None))
            if reference is None:
                reference, reference_method = current, method
            elif current != reference:
                raise ValidationError(
                    f'{task}/{method}: query/patient/K set differs from {reference_method}; '
                    f'missing={len(reference - current)}, extra={len(current - reference)}. '
                    'No intersection is taken.')
            for query, query_rows in group.groupby('query', sort=True):
                if set(query_rows.K) != expected_ks:
                    raise ValidationError(f'{task}/{method}/{query}: incomplete K grid; expected 1..{k_max}')
    return frame.sort_values(['task', 'method', 'query', 'K']).reset_index(drop=True)


def aggregate(frame, k_max):
    patients = frame.groupby(PATIENT_KEYS, sort=True, as_index=False)[METRICS].agg(mean)
    query_classes = frame.groupby(CLASS_KEYS, sort=True)[METRICS].agg(mean)
    patient_classes = patients.groupby(CLASS_KEYS, sort=True)[METRICS].agg(mean)
    # Reindex to manuscript classes. An absent class and its macro remain NaN.
    grid = pd.MultiIndex.from_tuples(
        [(task, label, method, k) for task in sorted(CLASSES)
         for label in CLASSES[task] for method in sorted(frame.loc[frame.task == task, 'method'].unique())
         for k in range(1, k_max + 1)], names=CLASS_KEYS)
    query_classes = query_classes.reindex(grid)
    patient_classes = patient_classes.reindex(grid)
    rows = []
    for (task, label, method, k), scores in query_classes.iterrows():
        patient_scores = patient_classes.loc[(task, label, method, k)]
        for metric in METRICS:
            rows.append(dict(task=task, level='class', **{'class': label}, method=method,
                             metric=metric, K=k, query_score=float(scores[metric]),
                             patient_score=float(patient_scores[metric])))
    for task in sorted(CLASSES):
        for method in sorted(frame.loc[frame.task == task, 'method'].unique()):
            for k in range(1, k_max + 1):
                for metric in METRICS:
                    query_values = [query_classes.loc[(task, c, method, k), metric] for c in CLASSES[task]]
                    patient_values = [patient_classes.loc[(task, c, method, k), metric] for c in CLASSES[task]]
                    rows.append(dict(task=task, level='macro', **{'class': 'macro'}, method=method,
                                     metric=metric, K=k, query_score=mean(query_values),
                                     patient_score=mean(patient_values)))
    impact = pd.DataFrame(rows)
    impact['weighting_difference'] = impact.patient_score - impact.query_score
    impact['absolute_difference'] = impact.weighting_difference.abs()
    grouped = impact.groupby(RANK_KEYS, sort=True)
    # Exact ties receive the average occupied rank. Scores are never rounded.
    impact['query_rank'] = grouped.query_score.rank(method='average', ascending=False)
    impact['patient_rank'] = grouped.patient_score.rank(method='average', ascending=False)
    impact['rank_changed'] = (impact.query_rank.notna() & impact.patient_rank.notna()
                              & impact.query_rank.ne(impact.patient_rank))
    return patients, impact[IMPACT_COLUMNS].sort_values(RANK_KEYS + ['method']).reset_index(drop=True)


def validate_impact(impact, frame, k_max, expected=None):
    """Verify full coverage, saved scores, and exact rank flags before summarizing."""
    missing = sorted(set(IMPACT_COLUMNS) - set(impact.columns))
    if missing:
        raise ValidationError(f'Missing impact columns: {missing}')
    impact = impact.copy()
    keys = RANK_KEYS + ['method']
    if impact.duplicated(keys).any():
        raise ValidationError('Duplicate aggregation-impact combinations')
    for column in ['K', 'query_score', 'patient_score', 'weighting_difference',
                   'absolute_difference', 'query_rank', 'patient_rank']:
        impact[column] = pd.to_numeric(impact[column], errors='coerce')
        if not np.isfinite(impact[column].to_numpy(dtype=float)).all():
            raise ValidationError(f'Impact {column} must be finite; cannot summarize undefined scores/ranks')
    flags = impact.rank_changed.astype(str).str.lower().map({'true': True, 'false': False})
    if flags.isna().any():
        raise ValidationError('Impact rank_changed must be True or False')
    impact['rank_changed'] = flags
    if expected is None:
        _, expected = aggregate(frame, k_max)
    observed_keys = set(impact[keys].itertuples(index=False, name=None))
    expected_keys = set(expected[keys].itertuples(index=False, name=None))
    if observed_keys != expected_keys:
        raise ValidationError(f'Impact coverage differs from per-query data: '
                              f'missing={len(expected_keys - observed_keys)}, extra={len(observed_keys - expected_keys)}')
    impact = impact.sort_values(keys).reset_index(drop=True)
    expected = expected.sort_values(keys).reset_index(drop=True)
    for column in ['query_score', 'patient_score', 'weighting_difference', 'absolute_difference']:
        # Numerical reconstruction tolerance.
        if not np.allclose(impact[column], expected[column], rtol=0, atol=1e-12):
            raise ValidationError(f'Impact {column} differs from reconstruction using the per-query data')
    grouped = impact.groupby(RANK_KEYS, sort=True)
    query_rank = grouped.query_score.rank(method='average', ascending=False)
    patient_rank = grouped.patient_score.rank(method='average', ascending=False)
    for column, recalculated in [('query_rank', query_rank), ('patient_rank', patient_rank)]:
        if not impact[column].eq(recalculated).all() or not impact[column].eq(expected[column]).all():
            raise ValidationError(f'Impact {column} does not match descending average ranks')
    if not impact.rank_changed.eq(query_rank.ne(patient_rank)).all():
        raise ValidationError('Impact rank_changed does not match query/patient ranks')
    return impact


def validate_patients(patients, expected):
    missing = sorted(set(PATIENT_KEYS + METRICS) - set(patients.columns))
    if missing:
        raise ValidationError(f'Missing patient-level columns: {missing}')
    patients = patients.copy()
    for column in ['K', *METRICS]:
        patients[column] = pd.to_numeric(patients[column], errors='coerce')
        if not np.isfinite(patients[column].to_numpy(dtype=float)).all():
            raise ValidationError(f'Patient-level {column} must be finite')
    if patients.duplicated(PATIENT_KEYS).any():
        raise ValidationError('Duplicate patient-level rows')
    observed_keys = set(patients[PATIENT_KEYS].itertuples(index=False, name=None))
    expected_keys = set(expected[PATIENT_KEYS].itertuples(index=False, name=None))
    if observed_keys != expected_keys:
        raise ValidationError(f'Patient-level coverage differs from per-query data: '
                              f'missing={len(expected_keys - observed_keys)}, extra={len(observed_keys - expected_keys)}')
    patients = patients.sort_values(PATIENT_KEYS).reset_index(drop=True)
    expected = expected.sort_values(PATIENT_KEYS).reset_index(drop=True)
    if not np.allclose(patients[METRICS], expected[METRICS], rtol=0, atol=1e-12):
        raise ValidationError('Patient-level metrics differ from means of the per-query data')
    return patients


def cohort_rows(frame, patients):
    rows = []
    for task in sorted(CLASSES):
        queries = frame.loc[frame.task == task, ['query', 'patient_id', 'class']].drop_duplicates()
        patient_cohort = patients.loc[patients.task == task, ['patient_id', 'class']].drop_duplicates()
        for label in [*CLASSES[task], 'overall']:
            subset = queries if label == 'overall' else queries[queries['class'] == label]
            selected = patient_cohort if label == 'overall' else patient_cohort[patient_cohort['class'] == label]
            sizes = subset.groupby('patient_id', sort=True).size()
            if sizes.empty:
                raise ValidationError(f'{task}/{label}: no patients to summarize')
            if set(sizes.index) != set(selected.patient_id):
                raise ValidationError(f'{task}/{label}: patient and query cohorts differ')
            multiple = int((sizes > 1).sum())
            rows.append(dict(section='A', task=task, level='overall' if label == 'overall' else 'class',
                             **{'class': label}, n_patients=len(sizes), n_queries=len(subset),
                             mean_slides_per_patient=mean(sizes.tolist()),
                             median_slides_per_patient=float(sizes.median()),
                             min_slides_per_patient=int(sizes.min()), max_slides_per_patient=int(sizes.max()),
                             n_patients_with_more_than_1_slide=multiple,
                             percent_patients_with_more_than_1_slide=100 * multiple / len(sizes)))
    return rows


def classify_rank_changes(group):
    """Classify one metric/K ordering by exact comparisons, without score gaps.

    A combination with any reversal is strict, even if other pairs change ties.
    Tie-only combinations have a changed equality relation and no reversal.
    Top switches require a strict reversal between an old and a new winner;
    all other changes to the winner set are tie-related.
    """
    group = group.sort_values('method')
    query = group.query_score.to_numpy()
    patient = group.patient_score.to_numpy()
    strict, tie = False, False
    reversal_methods = set()
    for i in range(len(group)):
        for j in range(i + 1, len(group)):
            reversal = bool((query[i] > query[j] and patient[i] < patient[j]) or
                            (query[i] < query[j] and patient[i] > patient[j]))
            if reversal:
                reversal_methods.update([i, j])
            strict |= reversal
            tie |= bool((query[i] == query[j]) != (patient[i] == patient[j]))
    old_top = set(np.flatnonzero(query == query.max()))
    new_top = set(np.flatnonzero(patient == patient.max()))
    top_changed = old_top != new_top
    strict_top = top_changed and any(query[i] > query[j] and patient[i] < patient[j]
                                    for i in old_top for j in new_top)
    query_ranks = group.query_score.rank(method='average', ascending=False).to_numpy()
    patient_ranks = group.patient_score.rank(method='average', ascending=False).to_numpy()
    strict_movement = max((abs(patient_ranks[i] - query_ranks[i]) for i in reversal_methods), default=0.0)
    return dict(strict=bool(strict), tie_related=bool(tie and not strict),
                strict_top=bool(strict_top), tie_related_top=bool(top_changed and not strict_top),
                maximum_strict_rank_movement=float(strict_movement))


def supplementary_summary(frame, patients, impact, k_max):
    rows = cohort_rows(frame, patients)
    cohort = {(r['task'], r['class']): r for r in rows}
    for task in sorted(CLASSES):
        n_methods = frame.loc[frame.task == task, 'method'].nunique()
        for label in ['macro', *CLASSES[task]]:
            level = 'macro' if label == 'macro' else 'class'
            part = impact[(impact.task == task) & (impact.level == level) & (impact['class'] == label)]
            combinations = list(part.groupby(['metric', 'K'], sort=True))
            expected_count = len(METRICS) * k_max
            if len(combinations) != expected_count or len(part) != expected_count * n_methods:
                raise ValidationError(f'{task}/{label}: incomplete method/metric/K grid')
            absolute_difference = (part.patient_score - part.query_score).abs()
            changes = [classify_rank_changes(group) for _, group in combinations]
            counts = cohort[task, 'overall' if level == 'macro' else label]
            rows.append(dict(section='B', task=task, level=level, **{'class': label},
                             n_patients=counts['n_patients'], n_queries=counts['n_queries'],
                             percent_patients_with_more_than_1_slide=counts['percent_patients_with_more_than_1_slide'],
                             median_absolute_difference=float(absolute_difference.median()),
                             maximum_absolute_difference=float(absolute_difference.max()),
                             n_strict_method_reorderings=sum(c['strict'] for c in changes),
                             n_tie_related_rank_changes=sum(c['tie_related'] for c in changes),
                             n_strict_top_method_switches=sum(c['strict_top'] for c in changes),
                             n_tie_related_top_changes=sum(c['tie_related_top'] for c in changes),
                             total_metric_K_combinations=len(combinations),
                             maximum_strict_rank_movement=max(c['maximum_strict_rank_movement'] for c in changes)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='finalized per-query CSV')
    parser.add_argument('--output-dir', required=True, type=Path, help='New directory; existing directories are refused')
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error('Output directory already exists; choose a new directory')
    try:
        frame = pd.read_csv(args.input, dtype={c: str for c in IDENTIFIERS},
                            keep_default_na=False, float_precision='round_trip')
        frame = validate(frame, 10)
        patients, impact = aggregate(frame, 10)
        summary = pd.DataFrame(supplementary_summary(frame, patients, impact, 10))
        # Serialize all tables before publishing.
        args.output_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.aggregation-', dir=args.output_dir.parent) as temporary:
            staging = Path(temporary)
            tables = {'patient_level_metrics.csv': patients,
                      'aggregation_impact.csv': impact,
                      'patient_aggregation_summary.csv': summary}
            for name, table in tables.items():
                table.to_csv(staging / name, index=False)
            args.output_dir.mkdir(exist_ok=False)
            for name in tables:
                with (args.output_dir / name).open('xb') as handle:
                    handle.write((staging / name).read_bytes())
    except (ValidationError, OSError, ValueError) as error:
        parser.error(str(error))
    print(f'Wrote {len(patients)} patient rows and {len(impact)} impact rows to {args.output_dir}')


if __name__ == '__main__':
    main()
