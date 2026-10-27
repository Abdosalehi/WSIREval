"""Summarize BH-supported macro/class directional discordance."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

TOL = 1e-12
OUTPUT_NAMES = ('supplementary_macro_class_directional_discordance.csv',
                'supplementary_macro_class_directional_discordance_validation.json')
REQUIRED = ('family', 'level', 'class', 'task', 'metric', 'K', 'method_A', 'method_B', 'mean_diff', 'significant_BH')

def sign_tol(x):
    x = np.asarray(x, dtype=float)
    return np.where(
        np.abs(x) <= TOL,
        0,
        np.where(x > 0, 1, -1)
    )


def validate_input(df):
    """Validate the complete saved primary-inference input."""
    missing = set(REQUIRED) - set(df)
    if missing:
        raise ValueError('Missing required columns: ' + ', '.join(sorted(missing)))
    if df[list(REQUIRED)].isna().any().any():
        raise ValueError('Missing primary-inference values')
    if not pd.api.types.is_bool_dtype(df.significant_BH):
        raise ValueError('BH decisions must parse as Boolean values')
    if not pd.api.types.is_numeric_dtype(df.mean_diff) or not np.isfinite(df.mean_diff).all():
        raise ValueError('Nonfinite or nonnumeric mean differences')
    if not pd.api.types.is_numeric_dtype(df.K) or pd.api.types.is_bool_dtype(df.K):
        raise ValueError('Retrieval depth must be numeric')
    for field in ('family', 'level', 'class', 'task', 'metric', 'method_A', 'method_B'):
        if not df[field].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError('Invalid hypothesis identifier: ' + field)
    family = df.family.str.lower().str.replace('-', '_', regex=False)
    level = df.level.str.lower()
    if len(df) != 1755 or family.value_counts().to_dict() != {'per_class': 1365, 'macro': 390}:
        raise ValueError('Complete separate macro/per-class inference families required')
    if not (level.eq('macro') == family.eq('macro')).all() or not level.isin(['macro', 'class']).all():
        raise ValueError('Family and level disagree')
    if not df.loc[family.eq('macro'), 'class'].eq('Macro').all():
        raise ValueError('Macro class label must be Macro')


def calculate(df):
    """Calculate BH-supported directional discordance and return matched class evidence."""
    validate_input(df)
    if not pd.api.types.is_bool_dtype(df['significant_BH']):
        raise ValueError('BH decisions must parse as Boolean values')

    if not np.isfinite(df['mean_diff']).all():
        raise ValueError('Nonfinite mean differences')

    required = {
        "family", "level", "class", "task", "metric", "K",
        "method_A", "method_B", "mean_diff", "significant_BH"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    macro = df[df["family"].astype(str).str.lower().eq("macro")].copy()

    per_class = df[df["family"].astype(str).str.lower().eq("per-class")].copy()

    if macro.empty:
        macro = df[df["level"].astype(str).str.lower().eq("macro")].copy()

    if per_class.empty:
        per_class = df[
            ~df["level"].astype(str).str.lower().eq("macro")
            & df["class"].notna()
        ].copy()

    keys = ["task", "metric", "K", "method_A", "method_B"]

    if macro.duplicated(keys).any():
        raise ValueError("Duplicate macro comparison keys found.")

    macro_keep = macro[
        keys + ["mean_diff", "significant_BH"]
    ].rename(columns={
        "mean_diff": "macro_mean_diff",
        "significant_BH": "macro_BH"
    })

    cls = per_class.merge(
        macro_keep,
        on=keys,
        how="left",
        validate="many_to_one"
    )

    if cls["macro_mean_diff"].isna().any():
        bad = cls.loc[cls["macro_mean_diff"].isna(), keys + ["class"]]
        raise ValueError(
            "Some class comparisons have no corresponding macro comparison:\n"
            + bad.head().to_string(index=False)
        )

    cls = cls.rename(columns={
        "mean_diff": "class_mean_diff",
        "significant_BH": "class_BH"
    })

    cls["macro_sign"] = sign_tol(cls["macro_mean_diff"])

    cls["class_sign"] = sign_tol(cls["class_mean_diff"])

    cls["both_nonzero"] = (
        (cls["macro_sign"] != 0)
        & (cls["class_sign"] != 0)
    )

    cls["both_BH_supported"] = (
        cls["macro_BH"].astype(bool)
        & cls["class_BH"].astype(bool)
    )

    cls["opposite_direction"] = (
        cls["both_nonzero"]
        & (cls["macro_sign"] != cls["class_sign"])
    )

    cls["supported_directional_discordance"] = (
        cls["both_BH_supported"]
        & cls["opposite_direction"]
    )

    if cls.duplicated(keys + ['class']).any():
        raise ValueError('Duplicate class comparison keys')

    expected_classes = {('site', 'Uterus'), ('site', 'Cervix'), ('site', 'Ovary'), ('diagnosis', 'UCEC'), ('diagnosis', 'UCS'), ('diagnosis', 'CESC'), ('diagnosis', 'OV')}

    if set(zip(cls.task, cls['class'])) != expected_classes:
        raise ValueError('Unexpected task/class grid')

    formal = {('Top-1 accuracy', 1)} | {(m,k) for m in ('NDCG','mAP','MRR','mMV') for k in (3,5,10)}

    methods = ['HSHR','RetCCL','RetCCL-R','SISH','SISH-R','Yottixel']

    from itertools import combinations

    expected_keys = {(t,m,k,a,b) for t in ('site','diagnosis') for m,k in formal for a,b in combinations(methods,2)}

    if set(map(tuple,macro[keys].to_numpy())) != expected_keys:
        raise ValueError('Incomplete or reoriented macro grid')

    for (task,label),group in cls.groupby(['task','class']):
        if set(map(tuple,group[keys].to_numpy())) != {key for key in expected_keys if key[0]==task}:
            raise ValueError(f'Incomplete class grid: {task}/{label}')

    counts = cls.groupby(["task", "class"]).size()

    if not (counts == 195).all():
        raise ValueError(
            "Expected exactly 195 matched comparisons per class.\n"
            + counts.to_string()
        )

    if len(cls) != 1365:
        raise ValueError(
            f"Expected 1365 per-class matched comparisons, found {len(cls)}."
        )

    summary = (
        cls.groupby(["task", "class"], as_index=False)
        .agg(
            n_matched_comparisons=("supported_directional_discordance", "size"),
            n_both_BH_supported=("both_BH_supported", "sum"),
            n_supported_opposite_direction=(
                "supported_directional_discordance", "sum"
            ),
        )
    )

    summary["pct_of_all_matched"] = (
        100
        * summary["n_supported_opposite_direction"]
        / summary["n_matched_comparisons"]
    )

    summary["pct_among_both_BH_supported"] = np.where(
        summary["n_both_BH_supported"] > 0,
        100
        * summary["n_supported_opposite_direction"]
        / summary["n_both_BH_supported"],
        np.nan,
    )

    overall_n = len(cls)

    overall_bh = int(cls["both_BH_supported"].sum())

    overall_opp = int(cls["supported_directional_discordance"].sum())

    overall = pd.DataFrame([{
        "task": "Overall",
        "class": "All classes",
        "n_matched_comparisons": overall_n,
        "n_both_BH_supported": overall_bh,
        "n_supported_opposite_direction": overall_opp,
        "pct_of_all_matched": 100 * overall_opp / overall_n,
        "pct_among_both_BH_supported":
            100 * overall_opp / overall_bh if overall_bh else np.nan,
    }])

    summary = pd.concat([summary, overall], ignore_index=True)
    return summary, cls


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def generate(input_path, output_dir):
    input_path = Path(input_path).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise ValueError('Output directory exists; refusing overwrite')
    repository = Path(__file__).resolve().parents[2]
    results = repository / 'results'
    if output_dir.is_relative_to(repository) and not (output_dir != results and output_dir.is_relative_to(results)):
        raise ValueError('Output directory must be external to the code repository or a dedicated results subdirectory')
    before = sha(input_path)
    frame = pd.read_csv(input_path, float_precision='round_trip')
    summary, matched = calculate(frame)
    other, _ = calculate(frame.iloc[::-1])
    pd.testing.assert_frame_equal(summary, other, check_exact=True)
    if sha(input_path) != before:
        raise ValueError('Primary-inference source changed')
    with tempfile.TemporaryDirectory(prefix='macro-class-bh-') as temporary:
        stage = Path(temporary)
        summary.to_csv(stage / OUTPUT_NAMES[0], index=False)
        saved = pd.read_csv(stage / OUTPUT_NAMES[0], float_precision='round_trip')
        pd.testing.assert_frame_equal(summary, saved, check_exact=True)
        observed = dict(zip(summary.loc[summary.task.ne('Overall'), 'class'],
                            summary.loc[summary.task.ne('Overall'), 'n_supported_opposite_direction'].astype(int)))
        validation = dict(verdict='PASS', source=str(input_path), source_sha256=before,
            matched_class_comparisons=len(matched), macro_comparisons=int(frame.family.str.lower().eq('macro').sum()),
            supported_directional_discordances=int(matched.supported_directional_discordance.sum()),
            class_counts=observed, tolerance=TOL, inference_rerun=False,
            code_sha256=sha(__file__), output_sha256={OUTPUT_NAMES[0]: sha(stage / OUTPUT_NAMES[0])})
        (stage / OUTPUT_NAMES[1]).write_text(json.dumps(validation, indent=2, allow_nan=False) + '\n')
        if sha(input_path) != before:
            raise ValueError('Primary-inference source changed')
        output_dir.mkdir(parents=True, exist_ok=False)
        for name in OUTPUT_NAMES:
            with (output_dir / name).open('xb') as handle:
                handle.write((stage / name).read_bytes())
    if sha(input_path) != before:
        raise ValueError('Primary-inference source changed')
    print('\nPASS')
    print(summary.to_string(index=False))
    print(f'\nSaved to: {output_dir / OUTPUT_NAMES[0]}')
    return validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Saved complete primary_inference.csv with BH support flags')
    parser.add_argument('--output-dir', type=Path, required=True, help='New supplementary-table directory under results/ or outside the repository')
    args = parser.parse_args()
    generate(args.input, args.output_dir)


if __name__ == '__main__':
    main()
