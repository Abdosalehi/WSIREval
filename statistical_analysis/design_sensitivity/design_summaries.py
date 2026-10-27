"""Summarize MDE80 and prospective sample-size results."""
import argparse
import json
from itertools import combinations
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from statistical_analysis.design_sensitivity import sensitivity as engine
require=engine.require
TASKS=('site','diagnosis')
METHODS=tuple(engine.METHODS)
PAIRS=set(combinations(METHODS,2))
ENDPOINTS=[('Top-1 accuracy',1)]+[(m,k) for m in ('NDCG','mAP','MRR','mMV') for k in (3,5,10)]
DELTAS=engine.DESIGN_DELTAS
# Preserve the defined row order and calculate percentages from saved tables.
CLASSES=[('site','Uterus',562),('site','Cervix',269),('site','Ovary',106),('diagnosis','UCEC',505),('diagnosis','CESC',269),('diagnosis','OV',106),('diagnosis','UCS',57)]

def flag(series):
    require(series.isin([True, False, 'True', 'False']).all(), 'Invalid saved Boolean flag')
    return series.astype(str).str.lower().eq('true')


def censored_summary(series):
    """All-pair order statistics retain censored thresholds.

    All groups have 15 pairs. The median is the eighth ordered value;
    an unreached value sorts above every finite value and remains NA.
    Summaries use the saved N80/MDE80 thresholds.
    """
    values = sorted(float(x) if pd.notna(x) else float('inf') for x in series)
    require(len(values) == 15, 'Censored summary requires all 15 pairs')
    return {key: (None if np.isinf(values[i]) else values[i])
            for key, i in [('median', 7), ('min', 0), ('max', 14)]}


def assert_grid(frame, label):
    require(set(zip(frame.metric, frame.K)) == set(ENDPOINTS), label + ': endpoint set mismatch')
    require(len(frame) == 195, label + ': expected 13 × 15 rows')
    require(not frame.duplicated(['metric', 'K', 'method_A', 'method_B']).any(), label + ': duplicate row')
    for key, group in frame.groupby(['metric', 'K']):
        require(set(zip(group.method_A, group.method_B)) == PAIRS, f'{label} {key}: method pairs differ')
        require(len(group) == 15 and group.endpoint.nunique() == 1, label + ': incomplete endpoint')


def tabulate(mde,prospective,summary):
    require(len(mde) == 1755 and len(prospective) == 1950 and len(summary) == 26, 'Unexpected fixed-study table dimensions')
    require(set(mde.level) == {'macro', 'class'} and set(mde.task) == set(TASKS), 'MDE groups differ')
    require(set(prospective.task) == set(TASKS) and set(prospective.delta) == set(DELTAS), 'Prospective grid differs')
    require(prospective.current_N.eq(937).all(), 'Current cohort differs')
    require(prospective.detection_at_N937.between(0, 1).all(), 'Invalid saved detection probability')
    require(flag(mde.mde80_reached).equals(mde.MDE80.notna()), 'MDE reach flags do not match saved MDE80')
    require(flag(prospective.n80_reached).equals(prospective.N80.notna()), 'N80 reach flags do not match saved N80')
    require(np.isfinite(mde.MDE80.dropna()).all() and np.isfinite(prospective.N80.dropna()).all(), 'Invalid finite saved threshold')
    require(set(zip(summary.task, summary.metric, summary.K)) ==
            {(t, m, k) for t in TASKS for m, k in ENDPOINTS}, 'Fixed-study summary grid differs')
    expected_classes = {(t, c) for t, c, _ in CLASSES}
    require(set(zip(mde.loc[mde.level.eq('class'), 'task'], mde.loc[mde.level.eq('class'), 'class'])) == expected_classes, 'Class grid differs')
    a, b, table, coverage, classes = [], [], [], [], []
    for task in TASKS:
        macro = mde[(mde.level == 'macro') & (mde.task == task)]
        assert_grid(macro, f'{task} macro')
        for metric, k in ENDPOINTS:
            part = macro[(macro.metric == metric) & (macro.K == k)]
            item = dict(task=task, metric=metric, K=k, endpoint=part.endpoint.iloc[0],
                        **censored_summary(part.MDE80), calibration_flags=int(flag(part.null_calibration_flag).sum()))
            # All current macro values are reached; do not silently omit censored ranges.
            a.append(item)
        for delta in DELTAS:
            part = prospective[(prospective.task == task) & (prospective.delta == delta)]
            assert_grid(part, f'{task} prospective δ={delta}')
            percentage = 100 * float(part.detection_at_N937.ge(.8).mean())
            coverage.append(dict(task=task, delta=delta, percentage=percentage,
                                 n_reaching=int(part.detection_at_N937.ge(.8).sum()), denominator=len(part)))
            for metric, k in ENDPOINTS:
                cells = part[(part.metric == metric) & (part.K == k)]
                stats = censored_summary(cells.N80)
                row = dict(task=task, endpoint=cells.endpoint.iloc[0], delta=delta,
                           median_N80=stats['median'], min_N80=stats['min'], max_N80=stats['max'],
                           percent_reaching_80_at_N937=100 * float(cells.detection_at_N937.ge(.8).mean()))
                for key, value in stats.items():
                    row[key + '_N80_display'] = '>3000' if value is None else f'{value:g}'
                table.append(row)
                if delta == .05:
                    b.append(dict(task=task, metric=metric, K=k, endpoint=row['endpoint'], **stats))
    for task, cls, n in CLASSES:
        part = mde[(mde.level == 'class') & (mde.task == task) & (mde['class'] == cls)]
        assert_grid(part, f'{task} {cls}')
        unresolved = ~flag(part.mde80_reached)
        percentage = 100 * float(unresolved.mean())
        require(int(unresolved.sum()) == int(part.MDE80.isna().sum()), 'Class unreached count differs')
        classes.append(dict(task=task, class_name=cls, n=n, percentage=percentage,
                            n_unreached=int(unresolved.sum()), denominator=len(part)))
    # Reconcile independent source-row and saved-summary calculations,
    # retaining right-censored values in numerical outputs.
    for rows,source,column,tag in [(a,mde[mde.level=='macro'],'MDE80','MDE80'),
                                    (b,prospective[prospective.delta==.05],'N80','N80_delta_0.05')]:
        for row in rows:
            cells=source[(source.task==row['task'])&(source.metric==row['metric'])&(source.K==row['K'])]
            ordered=sorted(float(x) if pd.notna(x) else float('inf') for x in cells[column])
            saved=summary[(summary.task==row['task'])&(summary.metric==row['metric'])&(summary.K==row['K'])].iloc[0]
            for key,index in [('median',7),('min',0),('max',14)]:
                direct=None if np.isinf(ordered[index]) else ordered[index]
                require(row[key]==direct,'Direct source-row summary differs')
                reference=saved[f'{key}_{tag}']
                require((direct is None and pd.isna(reference)) or direct==reference,'Saved summary differs')
    for row in table:
        if row['delta'] in (.02,.05,.10):
            saved=summary[(summary.task==row['task'])&(summary.endpoint==row['endpoint'])].iloc[0]
            for key in ('median','min','max'):
                value=row[key+'_N80'];reference=saved[f"{key}_N80_delta_{row['delta']:.2f}"]
                require((value is None and pd.isna(reference)) or value==reference,'Censored prospective summary differs')
    return dict(A=a,B=b,C=coverage,S=classes),table


def run(results_dir,output_dir):
    results_dir,output_dir=Path(results_dir),Path(output_dir)
    require(not output_dir.exists(),'Reporting output already exists; no overwrite')
    names=('mde80.csv','prospective_design.csv','design_sensitivity_summary.csv')
    watched={str(p):engine.sha(p) for p in [*(results_dir/n for n in names),Path(__file__),Path(engine.__file__)]}
    frames=[pd.read_csv(results_dir/n,float_precision='round_trip') for n in names]
    values,table=tabulate(*frames)
    output_dir.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.design-report-',dir=output_dir.parent) as tmp:
        stage=Path(tmp)
        frame=pd.DataFrame(table)
        frame.to_csv(stage/'prospective_supplementary.csv',index=False,sep=',')
        restored=pd.read_csv(stage/'prospective_supplementary.csv',float_precision='round_trip')
        pd.testing.assert_frame_equal(frame,restored,check_exact=True,check_dtype=False)
        engine.s1.json_write(stage/'design_numerical_values.json',values)
        require(all(engine.sha(p)==h for p,h in watched.items()),'Reporting input/source changed')
        engine.s1.json_write(stage/'design_summaries_metadata.json',dict(input_source_sha256=watched,simulation_executed=False,
            scientific_tabulations='Censor-aware MDE80/N80 summaries, current-cohort coverage and class unresolved fractions.'))
        output_dir.mkdir(exist_ok=False)
        for path in stage.iterdir():path.rename(output_dir/path.name)
    return values,frame


# Full-curve organization uses K-major order; the tabulated summary is metric-major.
CURVE_ENDPOINTS=[('Top-1 accuracy',1)]+[(m,k) for k in (3,5,10) for m in ('NDCG','mAP','MRR','mMV')]
CURVE_DELTAS=np.arange(11)/100

def display_values(curve,task):
    """Only organize saved directional probabilities; min is the specified display."""
    from itertools import combinations
    pairs=list(combinations(METHODS,2));arrays=[];warnings=[]
    for metric,k in CURVE_ENDPOINTS:
        part=curve[(curve.level=='macro')&(curve.task==task)&(curve.metric==metric)&(curve.K==k)]
        require(len(part)==330 and not part.duplicated(['method_A','method_B','delta','direction']).any(),'Macro curve coverage mismatch')
        rows=[]
        for a,b in pairs:
            p=part[(part.method_A==a)&(part.method_B==b)].pivot(index='delta',columns='direction',values='detection_probability').reindex(CURVE_DELTAS)
            require(set(p)=={'positive','negative'} and not p.isna().any().any(),'Missing saved direction/delta')
            require(((p>=0)&(p<=1)).all().all(),'Invalid saved detection probability')
            rows.append(np.minimum(p.positive,p.negative).to_numpy())
        arrays.append(np.asarray(rows))
        warnings.append(int(part.groupby(['method_A','method_B']).null_calibration_flag.any().sum()))
    return np.asarray(arrays),warnings


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir',type=Path,required=True,help='Saved MDE80, prospective-design and design-sensitivity summary tables')
    parser.add_argument('--output-dir',type=Path,required=True,help='New numerical-summary output directory')
    args=parser.parse_args()
    try:run(args.results_dir,args.output_dir)
    except (ValueError,KeyError,OSError,TypeError) as error:parser.exit(2,str(error)+'\n')


if __name__=='__main__':main()
