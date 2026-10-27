"""Evaluate retrieval ranking stability across search depths."""
import argparse
import json
import hashlib
from itertools import combinations
from pathlib import Path
import tempfile
import time
import numpy as np
import pandas as pd
from statistical_analysis.ranking_stability import stability as step2

TOL = 1e-12
METHODS = tuple(step2.METHODS)
TASKS = ('site', 'diagnosis')
CLASSES = step2.CLASSES
METRICS = ('NDCG', 'mAP', 'MRR', 'mMV')
PATIENT_METRICS = ('Hit', 'Precision', 'Recall', 'mAP', 'MRR', 'NDCG', 'F1', 'mMV')
PAIRS = tuple(combinations(range(6), 2))
CSV_A = ('depth_rankings.csv', 'depth_concordance.csv', 'pairwise_depth_patterns.csv')
average_ranks = step2.average_ranks
top_set = step2.top_set

def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [safe(v) for v in value]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(safe(value), indent=2, allow_nan=False) + '\n')


def verify_hash(path, expected):
    require(sha(path) == expected, 'Input SHA-256 mismatch: ' + str(path))


def validate_patient_frame(frame, classes=CLASSES, methods=METHODS):
    required = ['task', 'class', 'method', 'patient_id', 'K', *PATIENT_METRICS]
    require(set(required) <= set(frame), 'Patient schema missing required columns')
    require(not frame[required].isna().any().any(), 'Missing patient values')
    require(not frame.duplicated(['task', 'method', 'patient_id', 'K']).any(), 'Duplicate patient rows')
    require(set(frame.task) == set(classes) and set(frame.method) == set(methods), 'Unexpected tasks/methods')
    require((frame.groupby(['task', 'patient_id'])['class'].nunique() == 1).all(), 'Patient maps to multiple classes')
    values = frame[list(PATIENT_METRICS)].to_numpy()
    require(np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all(), 'Invalid metric values')
    first = frame[frame.K == 1]
    for metric in ('Precision', *METRICS):
        require(np.array_equal(first.Hit.to_numpy(), first[metric].to_numpy()), 'K1 structural identity failed')
    arrays, ids = {}, {}
    for task, labels in classes.items():
        task_frame = frame[frame.task == task]
        require(set(task_frame['class']) == set(labels), 'Class set differs')
        for label, n in labels.items():
            part = task_frame[task_frame['class'] == label]
            patient_ids = sorted(part.patient_id.unique())
            require(len(patient_ids) == n, 'Class patient count differs')
            expected = pd.MultiIndex.from_product([patient_ids, range(1, 11), methods], names=['patient_id', 'K', 'method'])
            indexed = part.set_index(['patient_id', 'K', 'method'])
            require(len(indexed) == len(expected) and indexed.index.difference(expected).empty and
                    expected.difference(indexed.index).empty, 'Patient IDs/method/K coverage differs')
            arrays[task, label] = indexed.reindex(expected)[list(PATIENT_METRICS)].to_numpy().reshape(n, 10, len(methods), len(PATIENT_METRICS))
            ids[task, label] = patient_ids
    return arrays, ids


def validate_boot_metadata(metadata, patient_hash, index_hash):
    require(metadata['schema_version'] == 1, 'Unsupported ranking bootstrap schema')
    require(metadata['methods'] == list(METHODS), 'Bootstrap method order differs')
    require(metadata['groups'] == step2.GROUPS, 'Bootstrap group order differs')
    require(metadata['all_depth_endpoints'] == [dict(metric=m, K=k) for m in METRICS for k in range(1, 11)], 'All-depth endpoint order differs')
    require(metadata['formal_endpoints'] == [dict(metric=m, source_metric=s, K=k) for m, s, k in step2.ENDPOINTS], 'Formal endpoint order differs')
    require(metadata['array_shapes']['all_depth_scores'] == [9, 40, 2000, 6], 'All-depth metadata dimensions differ')
    require(metadata['dimensions']['all_depth_scores'] == ['group', 'all_depth_endpoint', 'bootstrap', 'method'], 'Bootstrap axis meanings differ')
    require(metadata['n_resamples'] == 2000 and metadata['bootstrap_replicate_ids'] == list(range(2000)), 'Incomplete/reordered saved bootstrap replicates')
    require(metadata['bootstrap_seed'] == step2.BOOT_SEED, 'Saved bootstrap seed differs')
    require(metadata['patient_input_sha256'] == patient_hash and metadata['step1_bootstrap_index_sha256'] == index_hash, 'Bootstrap provenance differs')
    require(metadata['TOL'] == TOL == step2.TOL and metadata['relative_tolerance'] == 0, 'Rank tolerance differs')
    require(metadata['rank_tie_rule'] == step2.RANK_RULE, 'Rank tie rule differs from Ranking Stability')


def tau_paired(ranks, reference_ranks):
    """Coefficient only; pair EACH rank vector with its same-index reference.

    Shapes must match, preventing accidental cross-replicate broadcasting.
    All-tied vectors have undefined tau-b (NA).
    """
    x, y = np.asarray(ranks), np.asarray(reference_ranks)
    require(x.shape == y.shape and x.shape[-1] == 6, 'K and K10 ranks must have identical paired shapes')
    sx = np.stack([np.sign(x[...,a]-x[...,b]) for a,b in PAIRS], axis=-1)
    sy = np.stack([np.sign(y[...,a]-y[...,b]) for a,b in PAIRS], axis=-1)
    denom = np.sqrt(np.count_nonzero(sx,axis=-1) * np.count_nonzero(sy,axis=-1))
    return np.divide(np.sum(sx*sy,axis=-1), denom, out=np.full(denom.shape,np.nan), where=denom>0)


def depth_patterns(differences):
    d = np.asarray(differences, dtype=float)
    require(d.shape == (10,) and np.isfinite(d).all(), 'Depth pattern requires K1–10')
    signs = np.where(d>TOL,1,np.where(d < -TOL,-1,0))
    nonzero = signs[signs != 0]
    positions = np.flatnonzero(signs)
    return dict(sign_sequence=json.dumps(signs.tolist(),separators=(',',':')),
                n_tied_depths=int((signs==0).sum()),
                n_direction_changes=int(np.count_nonzero(nonzero[1:] != nonzero[:-1])),
                any_direction_reversal=bool((signs>0).any() and (signs<0).any()),
                first_nonzero_K=int(positions[0]+1) if len(positions) else None,
                last_nonzero_K=int(positions[-1]+1) if len(positions) else None)


def analyze_depth(observed, bootstrap, tasks=TASKS, metrics=METRICS):
    require(observed.shape == (len(tasks),len(metrics),10,6), 'Observed depth dimensions differ')
    require(bootstrap.shape[:3] == observed.shape[:3] and bootstrap.shape[-1] == 6, 'Bootstrap depth dimensions differ')
    require(np.isfinite(observed).all() and np.isfinite(bootstrap).all(), 'Nonfinite depth scores')
    obs_rank, boot_rank = average_ranks(observed), average_ranks(bootstrap)
    rankings, concordance, patterns = [], [], []
    for ti, task in enumerate(tasks):
        for mi, metric in enumerate(metrics):
            reference = boot_rank[ti,mi,9]
            for ki in range(10):
                ranks = boot_rank[ti,mi,ki]
                tau = tau_paired(ranks,reference)
                valid = np.isfinite(tau)
                observed_tau = float(tau_paired(obs_rank[ti,mi,ki],obs_rank[ti,mi,9]))
                # Conditional on defined rank comparisons; defined fraction and
                # denominator are reported so all-tied replicates are not hidden.
                match = float(np.all(ranks[valid] == reference[valid],axis=-1).mean()) if valid.any() else np.nan
                quantiles = np.quantile(tau[valid],[.5,.025,.25,.75,.975],method='linear') if valid.any() else np.full(5,np.nan)
                if ki == 9:
                    require(not np.isfinite(observed_tau) or observed_tau == 1, 'K10 observed self-concordance failed')
                    require(not valid.any() or (match == 1 and np.all(tau[valid] == 1)), 'K10 bootstrap self-concordance failed')
                concordance.append(dict(task=task,metric=metric,K=ki+1,observed_tau_vs_K10=observed_tau,
                    **dict(zip(('bootstrap_tau_median','bootstrap_tau_q025','bootstrap_tau_q25','bootstrap_tau_q75','bootstrap_tau_q975'),quantiles)),
                    exact_order_match_frequency_vs_K10=match,kendall_defined_fraction=float(valid.mean()),
                    n_kendall_defined=int(valid.sum()),n_bootstrap=len(valid),observed_kendall_defined=np.isfinite(observed_tau)))
                q = np.quantile(ranks,[.5,.025,.975],axis=0,method='linear')
                tops = top_set(bootstrap[ti,mi,ki]).mean(axis=0)
                for j, method in enumerate(METHODS):
                    rankings.append(dict(task=task,metric=metric,K=ki+1,method=method,
                        observed_score=observed[ti,mi,ki,j],observed_rank=obs_rank[ti,mi,ki,j],
                        bootstrap_median_rank=q[0,j],bootstrap_rank_q025=q[1,j],bootstrap_rank_q975=q[2,j],
                        bootstrap_top_set_frequency=tops[j]))
            for a,b in PAIRS:
                patterns.append(dict(task=task,metric=metric,method_A=METHODS[a],method_B=METHODS[b],
                                     **depth_patterns(observed[ti,mi,:,a]-observed[ti,mi,:,b])))
    return tuple(pd.DataFrame(rows) for rows in (rankings,concordance,patterns))


def no_inference_columns(tables):
    prohibited = {'p_value','pvalue','p_values','p_BH','significant_BH','p_permutation','significance'}
    require(all(not (set(table.columns)&prohibited) for table in tables), 'Inferential output appeared in descriptive depth analysis')



def require_unstarted(output):
    require(not Path(output).exists(), 'Depth sensitivity output already exists; choose a new directory')


def validate_saved_arrays(saved, patient_hash, class_means, macro):
    """Validate saved depth arrays and their sampling provenance."""
    names = ('metadata_json', 'all_depth_scores', 'observed_scores', 'observed_ranks', 'formal_scores')
    require(set(names) <= set(saved), 'Missing required ranking depth arrays')
    raw_metadata = saved['metadata_json']
    require(raw_metadata.shape == (), 'Ranking metadata must be a scalar JSON string')
    metadata = json.loads(str(raw_metadata))
    index_hash = metadata['step1_bootstrap_index_sha256']
    require(isinstance(index_hash, str) and len(index_hash) == 64 and
            all(c in '0123456789abcdef' for c in index_hash), 'Invalid primary bootstrap index fingerprint')
    # Fingerprint the supplied ranking archive directly. Its primary index hash
    # records inherited provenance; the separate index file is not read or rehashed.
    validate_boot_metadata(metadata, patient_hash, index_hash)
    shapes = {'all_depth_scores': (9,40,2000,6), 'observed_scores': (9,13,6),
              'observed_ranks': (9,13,6), 'formal_scores': (9,13,2000,6)}
    arrays = {}
    for name, shape in shapes.items():
        value = saved[name]
        require(value.shape == shape and np.issubdtype(value.dtype, np.floating), 'Invalid ranking array dimensions/dtype: '+name)
        require(np.isfinite(value).all(), 'Nonfinite ranking array: '+name)
        if name != 'observed_ranks':
            require(((value >= 0) & (value <= 1)).all(), 'Out-of-range saved scores: '+name)
        require(metadata['array_shapes'][name] == list(shape), 'Ranking declared array shape differs: '+name)
        arrays[name] = value
    for name, axes in {
        'observed_scores': ['group','formal_endpoint','method'],
        'observed_ranks': ['group','formal_endpoint','method'],
        'formal_scores': ['group','formal_endpoint','bootstrap','method'],
    }.items():
        require(metadata['dimensions'][name] == axes, 'Ranking axis meanings differ: '+name)
    all_depth = arrays['all_depth_scores']
    stored_observed, stored_ranks = arrays['observed_scores'], arrays['observed_ranks']
    require(np.array_equal(average_ranks(stored_observed), stored_ranks), 'Saved formal ranks differ from the shared ranking rule')
    reps = np.arange(2000)
    bootstrap = all_depth[:2, :, reps, :].copy().reshape(2, 4, 10, len(reps), 6)
    formal = arrays['formal_scores']
    for mi, metric in enumerate(METRICS):
        require(np.array_equal(bootstrap[:, mi, 0], bootstrap[:, 0, 0]), 'Bootstrap K1 structural identity differs')
        for k in (1, 3, 5, 10):
            ei = 0 if k == 1 else [(m, kk) for m, _, kk in step2.ENDPOINTS].index((metric, k))
            require(np.array_equal(bootstrap[:, mi, k-1], formal[:2, ei]), 'All-depth/formal same-replicate values differ')
    errors = []
    for gi, group in enumerate(step2.GROUPS):
        values = macro[group['task']] if group['level'] == 'macro' else class_means[group['task'],group['class']]
        for ei, (metric, source, k) in enumerate(step2.ENDPOINTS):
            scores = values[k-1, :, PATIENT_METRICS.index(source)]
            errors.append(float(np.max(np.abs(scores-stored_observed[gi,ei]))))
            require(np.allclose(scores, stored_observed[gi,ei], atol=TOL, rtol=0), 'NPZ observed score differs')
            require(np.array_equal(average_ranks(scores), stored_ranks[gi,ei]), 'NPZ observed rank differs')
    checks = dict(all_depth_full_shape=list(all_depth.shape), n_saved_replicates=2000,
                  formal_observed_cells_checked=9*13*6, max_observed_ranking_score_error=max(errors),
                  equal_class_macro=True, K1_structural_identity=True, shared_ranking_rank_function=True,
                  same_replicate_all_depth_formal_alignment=True, null_calibration_arrays_consumed=False,
                  patient_input_sha256=patient_hash, recorded_primary_bootstrap_index_sha256=index_hash,
                  index_file_independently_rehashed=False)
    return bootstrap, metadata, checks


def load_inputs(patient_path, bootstrap_path):
    patient_path, bootstrap_path = Path(patient_path), Path(bootstrap_path)
    watched = {str(p): sha(p) for p in (patient_path, bootstrap_path, Path(__file__), Path(step2.__file__))}
    arrays, ids = validate_patient_frame(pd.read_csv(patient_path, dtype={'patient_id': str}, float_precision='round_trip'))
    for site, diagnosis in (('Cervix','CESC'), ('Ovary','OV')):
        require(ids['site',site] == ids['diagnosis',diagnosis], 'Cross-task alias patient IDs differ')
    require(set(ids['site','Uterus']) == set(ids['diagnosis','UCEC']) | set(ids['diagnosis','UCS']) and
            not (set(ids['diagnosis','UCEC']) & set(ids['diagnosis','UCS'])), 'Uterus/diagnosis patient nesting differs')
    class_means = {key: cube.mean(axis=0) for key, cube in arrays.items()}
    macro = {task: np.mean([class_means[task, c] for c in CLASSES[task]], axis=0) for task in TASKS}
    observed = np.stack([np.stack([macro[t][:, :, PATIENT_METRICS.index(m)] for m in METRICS]) for t in TASKS])
    with np.load(bootstrap_path, allow_pickle=False) as saved:
        bootstrap, metadata, checks = validate_saved_arrays(saved, watched[str(patient_path)], class_means, macro)
    checks['ranking_archive_sha256'] = watched[str(bootstrap_path)]
    return observed, bootstrap, metadata, watched, checks


def run(patient_path, bootstrap_path, output_dir):
    """Evaluate depth trajectories using all 2,000 saved bootstrap draws."""
    from statistical_analysis.depth_sensitivity.depth_summaries import kendall_summary, reversal_summary
    from statistical_analysis.depth_sensitivity import depth_summaries as reporting
    output_dir = Path(output_dir)
    require_unstarted(output_dir)
    started = time.perf_counter()
    observed, bootstrap, metadata, watched, checks = load_inputs(patient_path, bootstrap_path)
    watched[str(Path(reporting.__file__))] = sha(reporting.__file__)
    tables = analyze_depth(observed, bootstrap)
    require(tuple(map(len, tables)) == (480,80,120), 'Depth sensitivity output grid mismatch')
    no_inference_columns(tables)
    kendall = kendall_summary(tables[1])
    reversal, groups = reversal_summary(tables[2])
    outputs = dict(zip(CSV_A, tables))
    outputs['depth_reversal_summary.csv'] = reversal
    report = dict(verdict='PASS', mode='full-depth-only',
        n_saved_replicates=2000, TOL=TOL, relative_tolerance=0, rank_rule=step2.RANK_RULE,
        checks=checks, prior_file_sha256=watched,
        scope='Descriptive task-level macro depth rankings, concordance and pairwise direction reversals.',
        K1_note='The four metric trajectories share one structural K1 result; not four independent findings.',
        concordance_denominator='Tau quantiles and exact-order-match frequency use replicates with defined tau-b; kendall_defined_fraction and n_kendall_defined report exclusions. All-undefined comparisons are NA.',
        undefined_observed_rows=int((~tables[1].observed_kendall_defined).sum()),
        undefined_bootstrap_replicates=int((tables[1].n_bootstrap-tables[1].n_kendall_defined).sum()))
    numerical_report = dict(kendall=kendall, depth_reversals_by_task_metric=groups,
        total_pair_depth_comparisons=sum(g['total_pairs_examined'] for g in groups),
        total_with_reversal=len(reversal))
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.depth-', dir=output_dir.parent) as tmp:
        stage = Path(tmp)
        for name, table in outputs.items():
            table.to_csv(stage/name, index=False, sep=',')
            restored = pd.read_csv(stage/name, float_precision='round_trip')
            pd.testing.assert_frame_equal(table.reset_index(drop=True), restored, check_exact=True, check_dtype=False)
        write_json(stage/'depth_numerical_summary.json', numerical_report)
        report['output_sha256'] = {name:sha(stage/name) for name in (*outputs, 'depth_numerical_summary.json')}
        for path, digest in watched.items():
            verify_hash(path, digest)
        report.update(prior_files_unchanged=True, runtime_seconds=time.perf_counter()-started)
        write_json(stage/'depth_sensitivity_validation.json', report)
        write_json(stage/'depth_sensitivity_run.log', report)
        output_dir.mkdir(exist_ok=False)
        for path in stage.iterdir():
            path.rename(output_dir/path.name)
    return outputs, numerical_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Patient-level metrics CSV')
    parser.add_argument('--bootstrap-replicates', type=Path, required=True, help='Saved ranking_bootstrap_replicates.npz')
    parser.add_argument('--output-dir', type=Path, required=True, help='New depth-sensitivity output directory')
    args = parser.parse_args()
    try:
        run(args.input, args.bootstrap_replicates, args.output_dir)
    except (ValueError, KeyError, OSError, TypeError) as error:
        parser.exit(2, str(error)+'\n')


if __name__ == '__main__':
    main()
