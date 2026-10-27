"""Summarize saved slide-selection sensitivity results."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from statistical_analysis.slide_sensitivity import sensitivity as engine
require=engine.require
sha=engine.sha
TASKS=engine.TASKS
ENDPOINTS=[('Top-1 accuracy',1)]+[(m,k) for m in ('NDCG','mAP','MRR','mMV') for k in (3,5,10)]
HEATMAP_FIELDS={'ranking':[(t,f) for f in ('top_rank_change_frequency','exact_order_change_frequency') for t in TASKS],'inference':[(t,'worst_pair_conclusion_change_frequency') for t in TASKS]}

def load_instability(root):
    names=(engine.OUTPUT_NAMES[1],engine.OUTPUT_NAMES[2],engine.OUTPUT_NAMES[0])
    ranks,summary,effects=[pd.read_csv(root/name,float_precision='round_trip') for name in names]
    require((len(ranks),len(summary),len(effects))==(26,26,1755),'Incomplete saved slide-sensitivity CSV grids')
    keys=['task','metric','K'];expected={(t,m,k) for t in TASKS for m,k in ENDPOINTS}
    for table in (ranks,summary):
        require(not table.duplicated(keys).any() and set(map(tuple,table[keys].to_numpy()))==expected,'Invalid task/endpoint grid')
    require(ranks.n_selections.eq(1000).all() and effects.n_selections.eq(1000).all(),'Expected 1000 saved selections')
    require(not effects.hypothesis_index.duplicated().any(),'Duplicate hypothesis rows')
    macro=effects[effects.family=='macro']
    require(len(macro)==390,'Expected 390 macro method rows')
    traces=[];pair_details=[];records=[]
    for task in TASKS:
        for metric,k in ENDPOINTS:
            match=lambda t:(t.task==task)&(t.metric==metric)&(t.K==k)
            r=ranks.loc[match(ranks)].iloc[0];q=summary.loc[match(summary)].iloc[0]
            pairs=macro.loc[match(macro)]
            require(len(pairs)==15 and not pairs.duplicated(['method_A','method_B']).any(),'Expected 15 unique macro pairs')
            freq=pairs.conclusion_match_frequency.to_numpy()
            require(np.isfinite(freq).all() and ((freq>=0)&(freq<=1)).all(),'Invalid pair frequencies')
            require(float(q.minimum_conclusion_match_frequency)==float(freq.min()),'Minimum differs between saved CSVs')
            require(float(q.median_conclusion_match_frequency)==float(sorted(freq)[7]),'Median differs between saved CSVs')
            record=dict(task=task,metric=metric,K=k,median_pair_conclusion_match_pct=100*float(q.median_conclusion_match_frequency))
            for source,row,field,derived in [
                (names[0],r,'frozen_top_method_retained_frequency','top_rank_change_frequency'),
                (names[0],r,'exact_order_match_frequency','exact_order_change_frequency'),
                (names[1],q,'minimum_conclusion_match_frequency','worst_pair_conclusion_change_frequency')]:
                retention=float(row[field]);value=100*(1-retention)
                require(np.isfinite(retention) and 0<=retention<=1 and 0<=value<=100,'Frequency outside range')
                record[derived]=value
                traces.append(dict(task=task,metric=metric,K=k,source_file=source,csv_line=int(row.name)+2,
                    source_column=field,source_value=retention,plotted_column=derived,plotted_percent=value))
            worst=pairs[pairs.conclusion_match_frequency==freq.min()]
            pair_details.append(dict(task=task,metric=metric,K=k,
                n_macro_pairs_changing_conclusion=int((freq<1).sum()),total_macro_pairs=15,
                worst_pairs=[f'{a} vs {b}' for a,b in zip(worst.method_A,worst.method_B)],
                minimum_conclusion_match_frequency=float(freq.min())))
            record['worst_pair_name']='; '.join(pair_details[-1]['worst_pairs'])
            records.append(record)
    require(len(traces)>=20,'Insufficient source-row traces')
    median=summary.median_conclusion_match_frequency
    if median.eq(1).all():
        median_note='The median macro pair retained its baseline Primary Inference conclusion in 100% of one-slide selections for every endpoint.'
    else:
        median_note=f'Median macro-pair conclusion retention ranged from {100*median.min():.6g}% to {100*median.max():.6g}% across endpoints.'
    opposite=effects.opposite_significant_conclusion_frequency
    require(np.isfinite(opposite).all() and opposite.between(0,1).all(),'Invalid opposite-conclusion frequencies')
    no_opposite=bool(opposite.eq(0).all())
    both_directions=bool(((macro.A_better_detected_frequency>0)&(macro.B_better_detected_frequency>0)).any())
    transition_note=('Inferential instability denotes switching between a significant baseline Primary Inference conclusion and "no statistically detected difference".'
        if no_opposite and not both_directions else
        'Inferential instability denotes a change from the baseline Primary Inference conclusion; the reporting metadata records opposite-significant outcomes.')
    opposite_note='No opposite-significant conclusion occurred.' if no_opposite else 'Opposite-significant conclusions occurred in the saved results.'
    caption=('Values are robustness frequencies under 1,000 alternative one-slide-per-patient representations of the same fixed cohort. '
        '0% indicates complete retention of the baseline result; larger values indicate greater slide-choice sensitivity. '
        'Ranking change and inferential-conclusion change are different quantities. '+transition_note+' '+median_note+' '+opposite_note+' '
        'Top-rank change means at least one baseline top-set member no longer ranks top; complete-order change includes ties. '
        'These are not posterior probabilities, power, or replication probabilities.')
    return pd.DataFrame(records),caption,dict(source_files=list(names),source_row_traces=traces,pair_details=pair_details,
        median_macro_conclusion_retention_range=[float(median.min()),float(median.max())],
        no_opposite_significant_conclusions=no_opposite,macro_cells_with_both_significant_directions=both_directions)


def heatmap_matrix(table,panel):
    indexed=table.set_index(['task','metric','K'])
    matrix=np.array([[indexed.loc[(task,metric,k),field] for task,field in HEATMAP_FIELDS[panel]]
                     for metric,k in ENDPOINTS],dtype=float)
    require(np.isfinite(matrix).all() and ((matrix>=0)&(matrix<=100)).all(),'Invalid heatmap percentages')
    return matrix


def instability_table(table):
    rename={'top_rank_change_frequency':'top_rank_change_pct','exact_order_change_frequency':'full_order_change_pct',
            'worst_pair_conclusion_change_frequency':'worst_pair_conclusion_change_pct'}
    supplementary=table.rename(columns=rename).copy()
    supplementary['endpoint']=[f'{m} K={k}' for m,k in zip(supplementary.metric,supplementary.K)]
    supplementary=supplementary[['endpoint','task','top_rank_change_pct','full_order_change_pct',
        'worst_pair_conclusion_change_pct','median_pair_conclusion_match_pct','worst_pair_name']]
    return supplementary


def run(results_dir,output_dir):
    results_dir,output_dir=Path(results_dir),Path(output_dir)
    require(not output_dir.exists(),'Reporting output already exists; choose a new output directory')
    names=engine.OUTPUT_NAMES[:3]
    watched={str(p):sha(p) for p in [*(results_dir/n for n in names),Path(__file__)]}
    table,caption,metadata=load_instability(results_dir)
    effects=pd.read_csv(results_dir/names[0],float_precision='round_trip')
    summary=pd.read_csv(results_dir/names[2],float_precision='round_trip')
    for row in summary.to_dict('records'):
        part=effects[(effects.family=='macro')&(effects.task==row['task'])&(effects.metric==row['metric'])&(effects.K==row['K'])]
        require(len(part)==15,'Summary lacks15macro pairs')
        ordered=sorted(part.p95_absolute_effect_shift)
        for name,index in [('min',0),('median',7),('max',14)]:require(row[name+'_p95_absolute_effect_shift']==ordered[index],'Saved magnitude summary differs')
    exported=instability_table(table)
    metadata.update(caption=caption,source_sha256=watched,heatmap_matrices={key:heatmap_matrix(table,key).tolist() for key in HEATMAP_FIELDS},inference_executed=False)
    require(all(sha(path)==h for path,h in watched.items()),'Reporting input/source changed')
    output_dir.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.slide-report-',dir=output_dir.parent) as tmp:
        stage=Path(tmp);exported.to_csv(stage/'instability_table.csv',index=False)
        pd.testing.assert_frame_equal(exported,pd.read_csv(stage/'instability_table.csv',float_precision='round_trip'),check_exact=True)
        engine.json_write(stage/'instability_summaries_metadata.json',metadata)
        output_dir.mkdir(exist_ok=False)
        for path in stage.iterdir():path.rename(output_dir/path.name)
    return exported,metadata


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    try:run(args.results_dir,args.output_dir)
    except (ValueError,KeyError,OSError,TypeError) as error:parser.exit(2,str(error)+'\n')


if __name__=='__main__':main()
