"""Evaluate finalized ranked slide IDs; never retrieve, filter or rerank."""
import argparse
from collections import Counter
import csv
import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

from evaluation import metrics

TASKS = ('site', 'diagnosis')
K_MAX = 10
METADATA_COLUMNS = ('slide_id', 'patient_id', 'site', 'diagnosis', 'is_query', 'is_gallery')
RANK_COLUMNS = ('task', 'method', 'query_id', 'retrieved_id', 'rank')
COLUMNS = ['task', 'method', 'query', 'patient_id', 'class', 'K', 'eligible_relevant', *metrics.METRICS]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def unchanged(watched):
    for path, digest in watched.items():
        if sha(path) != digest:
            raise ValueError(f'Input or source changed during evaluation: {path}')


def read_csv(path, columns):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames
        if not header or len(header) != len(set(header)) or set(header) != set(columns):
            raise ValueError(f'{path}: expected unique columns {list(columns)}')
        for line, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f'{path}:{line}: malformed CSV row')
            yield line, row


def identifier(value, context):
    if not value or value != value.strip():
        raise ValueError(f'{context}: missing identifier or surrounding whitespace')
    return value


def load_metadata(path):
    slides = {}
    query_labels = {}
    for line, row in read_csv(path, METADATA_COLUMNS):
        context = f'{path}:{line}'
        sid = identifier(row['slide_id'], context + '/slide_id')
        patient = identifier(row['patient_id'], context + '/patient_id')
        if sid in slides:
            raise ValueError(f'{context}: duplicate slide_id {sid!r}')
        for flag in ('is_query', 'is_gallery'):
            if row[flag] not in ('0', '1'):
                raise ValueError(f'{context}: {flag} must be 0 or 1')
        if row['is_query'] == '1' and row['is_gallery'] != '1':
            raise ValueError(f'{context}: query must belong to gallery')
        if row['is_query'] == '1' or row['is_gallery'] == '1':
            for task in TASKS:
                row[task] = metrics.canonical(row[task], task)
        if row['is_query'] == '1':
            labels = (row['site'], row['diagnosis'])
            if patient in query_labels and query_labels[patient] != labels:
                raise ValueError(f'{context}: patient has conflicting selected-query labels')
            query_labels[patient] = labels
        slides[sid] = row
    if not any(row['is_query'] == '1' for row in slides.values()):
        raise ValueError('Metadata must declare at least one query')
    return slides


def load_rankings(path, slides):
    groups, seen, empty = {}, {}, set()
    for line, row in read_csv(path, RANK_COLUMNS):
        context = f'{path}:{line}'
        task = identifier(row['task'], context + '/task')
        method = identifier(row['method'], context + '/method')
        query = identifier(row['query_id'], context + '/query_id')
        key = (task, method, query)
        context += f' {key!r}'
        if task not in TASKS:
            raise ValueError(f'{context}: unknown task')
        if query not in slides or slides[query]['is_query'] != '1':
            raise ValueError(f'{context}: unknown or unselected query')
        sid, raw_rank = row['retrieved_id'], row['rank']
        if sid == '' and raw_rank == '':
            if key in groups:
                raise ValueError(f'{context}: empty declaration must be the only group row')
            groups[key] = {}
            empty.add(key)
            continue
        if key in empty:
            raise ValueError(f'{context}: candidates mixed with empty declaration')
        identifier(sid, context + '/retrieved_id')
        if re.fullmatch(r'[0-9]+', raw_rank) is None or int(raw_rank) < 1:
            raise ValueError(f'{context}: rank must be a positive integer')
        rank = int(raw_rank)
        if sid not in slides or slides[sid]['is_gallery'] != '1':
            raise ValueError(f'{context}/rank{rank}: unknown or nongallery retrieved ID {sid!r}')
        if slides[sid]['patient_id'] == slides[query]['patient_id']:
            raise ValueError(f'{context}/rank{rank}: same-patient retrieval {sid!r}')
        group = groups.setdefault(key, {})
        ids = seen.setdefault(key, set())
        if rank in group:
            raise ValueError(f'{context}: duplicate rank {rank}')
        if sid in ids:
            raise ValueError(f'{context}: duplicate retrieved ID {sid!r}')
        ids.add(sid)
        group[rank] = sid
    if not groups:
        raise ValueError('Results must represent at least one method')
    methods = {key[1] for key in groups}
    queries = {sid for sid, row in slides.items() if row['is_query'] == '1'}
    expected = {(task, method, query) for task in TASKS for method in methods for query in queries}
    missing = expected - groups.keys()
    if missing:
        raise ValueError(f'Incomplete task/method/query grid: missing {len(missing)} groups; first {min(missing)!r}')
    rankings = {}
    for key, group in groups.items():
        if sorted(group) != list(range(1, len(group) + 1)):
            raise ValueError(f'{key!r}: ranks must be consecutive 1..n')
        rankings[key] = [group[rank] for rank in range(1, len(group) + 1)]
    return rankings


def metric_rows(slides, rankings):
    totals = {task: Counter(row[task] for row in slides.values() if row['is_gallery'] == '1') for task in TASKS}
    patient_counts = {task: Counter((row[task], row['patient_id']) for row in slides.values()
                                  if row['is_gallery'] == '1') for task in TASKS}
    for (task, method, query), ids in sorted(rankings.items()):
        metadata = slides[query]
        truth, patient = metadata[task], metadata['patient_id']
        relevant = totals[task][truth] - patient_counts[task][truth, patient]
        labels = [slides[sid][task] for sid in ids[:K_MAX]]
        curves = metrics.metric_curves(labels, truth, relevant, K_MAX)
        for k in range(1, K_MAX + 1):
            yield dict(task=task, method=method, query=query, patient_id=patient,
                       **{'class': truth}, K=k, eligible_relevant=relevant,
                       **{name: curves[name][k - 1] for name in metrics.METRICS})


def publish(stage, output):
    """Atomically publish a whole directory without replacing a concurrent target."""
    if os.name == 'nt':
        os.rename(stage, output)  # Windows rename refuses an existing destination.
        return
    if not sys.platform.startswith('linux'):
        raise OSError('Atomic nonoverwriting directory publication requires Linux or Windows')
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, 'renameat2', None)
    if rename is None:
        raise OSError('renameat2 is required for nonoverwriting directory publication')
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(stage), -100, os.fsencode(output), 1) != 0:
        error = ctypes.get_errno()
        if error in (errno.EEXIST, errno.ENOTEMPTY):
            raise FileExistsError(error, 'Output directory already exists', str(output))
        raise OSError(error, os.strerror(error), str(output))


def run(retrieval_results, slide_metadata, output_dir):
    output = Path(output_dir).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Output directory already exists: {output}')
    output = output.resolve()
    repository = Path(__file__).resolve().parents[1]
    results = repository / 'results'
    if output.is_relative_to(repository) and (output == results or not output.is_relative_to(results)):
        raise ValueError('Output directory must be external to the code repository or a dedicated subdirectory of results/')
    inputs = [Path(retrieval_results).resolve(), Path(slide_metadata).resolve()]
    sources = [Path(__file__).resolve(), Path(metrics.__file__).resolve()]
    watched = {str(path): sha(path) for path in [*inputs, *sources]}
    slides = load_metadata(inputs[1])
    rankings = load_rankings(inputs[0], slides)
    unchanged(watched)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.evaluation-', dir=output.parent) as temporary:
        stage = Path(temporary) / 'result'
        stage.mkdir()
        csv_path = stage / 'per_query_metrics.csv'
        count = zero = 0
        with csv_path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS)
            writer.writeheader()
            for row in metric_rows(slides, rankings):
                writer.writerow(row)
                count += 1
                zero += int(row['eligible_relevant'] == 0)
        report = dict(status='PASS', input_sha256={str(p): watched[str(p)] for p in inputs},
                      source_sha256={str(p): watched[str(p)] for p in sources},
                      output_sha256={'per_query_metrics.csv': sha(csv_path)},
                      tasks=list(TASKS), methods=sorted({key[1] for key in rankings}),
                      n_queries=sum(row['is_query'] == '1' for row in slides.values()),
                      n_gallery=sum(row['is_gallery'] == '1' for row in slides.values()),
                      n_rankings=len(rankings), n_output_rows=count,
                      n_short_rankings=sum(len(ids) < K_MAX for ids in rankings.values()),
                      n_empty_rankings=sum(not ids for ids in rankings.values()),
                      n_zero_relevant_rows=zero, K=list(range(1, K_MAX + 1)), metrics=metrics.METRICS,
                      normalization='Original canonical task-label aliases; identifiers preserved exactly.',
                      ap_denominator='Number of correct items retrieved within top-K; zero when none.',
                      mmv_ties='First label appearance among available explicit ranks.',
                      eligible_relevant='Complete declared gallery label count minus same-patient label count.',
                      supplied_rankings_filtered=False, tests_executed_by_cli=False)
        (stage / 'evaluation_validation.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        unchanged(watched)
        publish(stage, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retrieval-results', type=Path, required=True)
    parser.add_argument('--slide-metadata', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    try:
        report = run(args.retrieval_results, args.slide_metadata, args.output_dir)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f'Evaluation failed: {error}\n')
    print(f"Exported {report['n_output_rows']} rows to {args.output_dir / 'per_query_metrics.csv'}")


if __name__ == '__main__':
    main()
