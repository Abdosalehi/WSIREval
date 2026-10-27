"""Generate numerical summaries of ranking stability and class-level performance."""
import argparse
from pathlib import Path
import json
import tempfile
import numpy as np
import pandas as pd
from statistical_analysis.ranking_stability.stability import require

def macro_index(data,task):
    matches=[i for i,g in enumerate(data['metadata']['groups']) if g['level']=='macro' and g['task']==task]
    require(len(matches)==1,'Task macro group missing/duplicated')
    return matches[0]


def endpoint_rows(data,task,e):
    ep=data['metadata']['formal_endpoints'][e];t=data['table']
    return t[(t.level=='macro')&(t.task==task)&(t.metric==ep['metric'])&(t.K==ep['K'])].set_index('method').reindex(data['metadata']['methods'])


def stored_rank_frequencies(data,task,e,m):
    ranks=data['arrays']['formal_ranks'][macro_index(data,task),e,:,m]
    values,counts=np.unique(ranks,return_counts=True)
    return values,counts/len(ranks)


def stored_kendall(data,task,e):
    return data['arrays']['kendall_tau'][macro_index(data,task),e]


def validate_distributions(data,task):
    gi=macro_index(data,task);a=data['arrays'];count=0
    for e in range(13):
        rows=endpoint_rows(data,task,e)
        for m in range(6):
            r=rows.iloc[m];ranks=a['formal_ranks'][gi,e,:,m]
            values,freq=stored_rank_frequencies(data,task,e,m)
            require(abs(freq.sum()-1)<1e-15,'Rank frequency mass mismatch')
            require(r.observed_rank==a['observed_ranks'][gi,e,m] and r.observed_score==a['observed_scores'][gi,e,m],'Saved rank/score differs from CSV')
            q=np.quantile(ranks,[.025,.25,.5,.75,.975],method='linear')
            expected=r[['bootstrap_rank_q025','bootstrap_rank_q25','bootstrap_median_rank','bootstrap_rank_q75','bootstrap_rank_q975']].to_numpy(dtype=float)
            require(np.array_equal(q,expected),'Saved rank quantile/CSV mismatch')
            require(abs(float(np.mean(ranks==r.observed_rank))-r.same_observed_rank_frequency)<=1e-15,'Exact rank frequency differs')
            count+=1
        tau=stored_kendall(data,task,e);finite=tau[np.isfinite(tau)];row=rows.iloc[0]
        require(abs(np.isfinite(tau).mean()-row.kendall_defined_fraction)<=1e-15,'Kendall defined fraction differs')
        values=row[['kendall_tau_q025','kendall_tau_q25','kendall_tau_median','kendall_tau_q75','kendall_tau_q975']].to_numpy(dtype=float)
        require(np.all(np.isnan(values)) if not len(finite) else np.allclose(np.quantile(finite,[.025,.25,.5,.75,.975]),values,rtol=0,atol=1e-15),'Kendall summary differs from stored distribution')
    return dict(method_endpoint_distributions_checked=count,kendall_distributions_checked=13)


CLASS_COUNTS={'site':{'Uterus':562,'Cervix':269,'Ovary':106},
              'diagnosis':{'UCEC':505,'UCS':57,'CESC':269,'OV':106}}


def class_macro_table(table):
    """Copy saved scores, ranks and frequencies; compute class-minus-macro rank differences."""
    keys=['task','metric','K','endpoint','method']
    values=['observed_score','observed_rank','top_set_frequency']
    cls=table.loc[table.level=='class',['class']+keys+values].copy()
    macro=table.loc[table.level=='macro',keys+values].copy()
    out=cls.rename(columns={c:'class_'+c for c in values}).merge(
        macro.rename(columns={c:'macro_'+c for c in values}),on=keys,how='left',validate='many_to_one')
    require(len(out)==546 and not out.isna().any().any(),'Derived table coverage mismatch')
    out['class_n']=[CLASS_COUNTS[t][c] for t,c in zip(out.task,out['class'])]
    out['rank_change_class_minus_macro']=out.class_observed_rank-out.macro_observed_rank
    # Preserve all saved rank-1 method names when the input contains a tie.
    winner_keys=['task','metric','K','endpoint']
    winners=macro[macro.observed_rank==1].groupby(winner_keys,sort=False).method.agg(lambda x:'; '.join(sorted(x))).rename('macro_rank1_method')
    out=out.merge(winners,on=winner_keys,how='left',validate='many_to_one')
    require(out.macro_rank1_method.eq('RetCCL-R').all(),'Unexpected macro rank-1 set')
    out['macro_winner_rank_5_or_6']=(out.macro_observed_rank==1)&(out.class_observed_rank>=5)
    return out[['task','class','class_n','metric','K','endpoint','method',
                'class_observed_score','class_observed_rank','class_top_set_frequency',
                'macro_observed_score','macro_observed_rank','macro_top_set_frequency',
                'rank_change_class_minus_macro','macro_rank1_method','macro_winner_rank_5_or_6']]


SCORE_METHODS=['HSHR','RetCCL','RetCCL-R','SISH','SISH-R','Yottixel']


SCORE_ENDPOINTS=[('Top-1 accuracy',1)]+[(m,k) for k in (3,5,10) for m in ('NDCG','mAP','MRR','mMV')]


SCORE_GROUPS=[(t,c) for t in ('site','diagnosis') for c in ['Macro']+list(CLASS_COUNTS[t])]


def class_score_inputs(table,label_table):
    """Read exact stored scores/ranks; derive only the explicitly requested gap."""
    keys=['task','class','metric','K','method']
    require(len(table)==702 and not table.duplicated(keys).any(),'Ranking table coverage/duplicates differ')
    require(set(table.method)==set(SCORE_METHODS),'Unexpected methods')
    require(set(zip(table.task,table['class']))==set(SCORE_GROUPS),'Unexpected macro/class groups')
    sizes=label_table[['task','class','class_n']].drop_duplicates()
    expected={(t,c,n) for t,cc in CLASS_COUNTS.items() for c,n in cc.items()}
    require(set(sizes.itertuples(index=False,name=None))==expected,'Frozen class-size labels differ')
    values={};gaps={};best={}
    for task,cls in SCORE_GROUPS:
        rows=table[(table.task==task)&(table['class']==cls)]
        require(set(rows.level)==({'macro'} if cls=='Macro' else {'class'}),'Group level mismatch')
        for metric,k in SCORE_ENDPOINTS:
            part=rows[(rows.metric==metric)&(rows.K==k)].set_index('method').reindex(SCORE_METHODS)
            require(len(part)==6 and part.observed_score.notna().all(),'Missing scores')
            score=part.observed_score.to_numpy(dtype=float)
            require(np.isfinite(score).all() and ((score>=0)&(score<=1)).all(),'Scores outside [0,1]')
            key=(task,cls,metric,k);values[key]=score
            maximum=float(score.max());gaps[key]=maximum-float(part.loc['RetCCL-R','observed_score'])
            best[key]=[m for m,v in zip(SCORE_METHODS,score) if v==maximum]
    for task in ['site','diagnosis']:
        rows=table[(table.task==task)&(table['class']=='Macro')&(table.method=='RetCCL-R')]
        require(len(rows)==13 and rows.observed_rank.eq(1).all(),'Macro rank-1 assertion failed')
        require(all(gaps[task,'Macro',m,k]==0 for m,k in SCORE_ENDPOINTS),'Macro winner has nonzero gap')
    ucec=table[(table.task=='diagnosis')&(table['class']=='UCEC')&(table.method=='RetCCL-R')]
    uterus=table[(table.task=='site')&(table['class']=='Uterus')&(table.method=='RetCCL-R')]
    require(len(ucec)==13 and ucec.observed_rank.eq(6).all(),'UCEC rank-6 assertion failed')
    require(len(uterus)==13 and int(uterus.observed_rank.eq(6).sum())==9,'Uterus nine rank-6 endpoints assertion failed')
    require(all(g>=0 for g in gaps.values()),'Negative gap')
    return dict(values=values,gaps=gaps,best=best)


def final_class_tabulation(table):
    """Summarize saved observed scores and ranks without resampling."""
    tol=1e-12
    keys=['task','class','metric','K','method']
    require(len(table)==702 and not table.duplicated(keys).any(),'Duplicate/missing task/class/endpoint/method rows')
    require(not table.duplicated(['task','class','endpoint','method']).any(),'Duplicate endpoint/method row')
    require(set(table.method)==set(SCORE_METHODS),'Six-method set differs')
    require(set(zip(table.task,table['class']))==set(SCORE_GROUPS),'Group set differs')
    require(len(table[table.level=='class'])==7*13*6,'Expected 7 × 13 × 6 class rows')
    endpoint_details=[];macro_first={}
    for task,cls in SCORE_GROUPS:
        group=table[(table.task==task)&(table['class']==cls)]
        require(len(group)==13*6,'Group endpoint coverage differs')
        require(set(group.level)==({'macro'} if cls=='Macro' else {'class'}),'Group level differs')
        first_count=0
        for metric,k in SCORE_ENDPOINTS:
            part=group[(group.metric==metric)&(group.K==k)].set_index('method').reindex(SCORE_METHODS)
            require(part.observed_score.notna().all() and part.observed_rank.notna().all(),'Incomplete endpoint')
            require(part.endpoint.nunique()==1,'Endpoint labels disagree')
            scores=part.observed_score.to_numpy(dtype=float)
            require(np.isfinite(scores).all() and ((scores>=0)&(scores<=1)).all(),'Invalid observed scores')
            r=float(part.loc['RetCCL-R','observed_score']);rank=float(part.loc['RetCCL-R','observed_rank'])
            others=part.drop(index='RetCCL-R').observed_score.to_numpy(dtype=float)
            other_ranks=part.drop(index='RetCCL-R').observed_rank.to_numpy(dtype=float)
            require(rank.is_integer() and 1<=rank<=6,'Fractional/nonfinite RetCCL-R rank')
            require(not np.any(other_ranks==rank) and not np.any(np.abs(others-r)<=tol),'Tied RetCCL-R observed class/macro rank')
            first_count+=int(rank==1)
            if cls=='Macro':continue
            lo=float(others.min());hi=float(others.max());best=float(scores.max())
            endpoint_details.append(dict(task=task,**{'class':cls},metric=metric,K=k,endpoint=part.endpoint.iloc[0],
                retcclr_score=r,retcclr_rank=int(rank),other_min=lo,other_max=hi,
                gap_from_best=best-r,gap_to_next_worst=lo-r,spread_other_five=hi-lo,
                best_method='; '.join(m for m,score in zip(SCORE_METHODS,scores) if abs(score-best)<=tol)))
        if cls=='Macro':
            require(first_count==13,f'{task} macro rank-1 assertion failed')
            macro_first[task]=first_count
    details=pd.DataFrame(endpoint_details)
    u=details[(details.task=='site')&(details['class']=='Uterus')]
    c=details[(details.task=='diagnosis')&(details['class']=='UCEC')]
    require(len(c)==13 and c.retcclr_rank.eq(6).all(),'UCEC 13/13 last-place assertion failed')
    require(len(u)==13 and int(u.retcclr_rank.eq(6).sum())==9,'Uterus 9/13 last-place assertion failed')
    nonlast=u[u.retcclr_rank!=6]
    require(dict(zip(zip(nonlast.metric,nonlast.K),nonlast.retcclr_rank))=={('NDCG',3):3,('NDCG',5):3,('NDCG',10):2,('mAP',10):3},'Remaining Uterus ranks differ')
    summaries=[]
    for task,counts in CLASS_COUNTS.items():
        require(sum(counts.values())==937,'Frozen patient total differs')
        for cls,n in counts.items():
            part=details[(details.task==task)&(details['class']==cls)]
            last=part[part.retcclr_rank==6]
            require((last.gap_to_next_worst>tol).all(),'Last-place rank inconsistent with strict score separation')
            delta=last.gap_to_next_worst-last.spread_other_five
            # TOL is used only to treat numerically equal quantities as tied.
            greater=(last.gap_to_next_worst>last.spread_other_five)&(delta.abs()>tol)
            summaries.append(dict(task=task,**{'class':cls},n_patients=n,cohort_share=n/937,
                equal_class_macro_weight=1/len(counts),
                n_endpoints_retcclr_first=int(part.retcclr_rank.eq(1).sum()),
                n_endpoints_retcclr_last=len(last),median_gap_from_best=float(part.gap_from_best.median()),
                median_gap_below_next_worst_when_last=float(last.gap_to_next_worst.median()) if len(last) else np.nan,
                median_spread_other_five_when_last=float(last.spread_other_five.median()) if len(last) else np.nan,
                median_spread_other_five_all_endpoints=float(part.spread_other_five.median()),
                n_last_endpoints_gap_next_worst_gt_other_spread=int(greater.sum())))
    return pd.DataFrame(summaries),details,macro_first


def independent_class_reconstruction(source,details):
    """Independent scalar reconstructions from csv.DictReader, no statistical rerun."""
    import csv
    with source.open(newline='') as handle:raw=list(csv.DictReader(handle))
    indexed={(r['task'],r['class'],r['metric'],int(r['K']),r['method']):float(r['observed_score']) for r in raw}
    checked=0
    # Check every endpoint, exceeding the requested 20 selected values.
    for row in details.to_dict('records'):
        key=(row['task'],row['class'],row['metric'],row['K'])
        r=indexed[key+('RetCCL-R',)]
        others=[indexed[key+(m,)] for m in SCORE_METHODS if m!='RetCCL-R']
        expected={'retcclr_score':r,'other_min':min(others),'other_max':max(others),
                  'gap_from_best':max(others+[r])-r,'gap_to_next_worst':min(others)-r,
                  'spread_other_five':max(others)-min(others)}
        for name,value in expected.items():
            require(row[name]==value,f'Independent scalar reconstruction differs: {key} {name}')
            checked+=1
    return indexed,checked

def focused_relative_scores(table,raw_scores):
    focus=[('site','Uterus'),('diagnosis','UCEC')]
    methods=[m for m in SCORE_METHODS if m!='RetCCL-R']
    arrays={}
    for task,cls in focus:
        rel=[]
        for metric,k in SCORE_ENDPOINTS:
            source=table[(table.task==task)&(table['class']==cls)&(table.metric==metric)&(table.K==k)].set_index('method')
            reference=float(source.loc['RetCCL-R','observed_score'])
            require(reference==raw_scores[task,cls,metric,k,'RetCCL-R'],'Frozen reference score mismatch')
            row=[]
            for method in methods:
                score=float(source.loc[method,'observed_score'])
                require(score==raw_scores[task,cls,metric,k,method],'Frozen other-method score mismatch')
                row.append(score-reference)
            rel.append(row)
        arrays[task,cls]=np.asarray(rel)
    return arrays

def kendall_categories(data):
    a=data['arrays']['kendall_tau']
    require(a.shape==(9,13,2000),'Expected stored kendall_tau shape 9 × 13 × 2000')
    shown=np.stack([a[macro_index(data,t)] for t in ['site','diagnosis']])
    require(np.isfinite(shown).all(),'Nonfinite stored macro tau; cannot summarize categories totaling 2000 replicates')
    require(((shown>=-1)&(shown<=1)).all(),'Stored tau outside [-1,1]')
    attained=np.unique(shown)
    categories=list(sorted(attained[attained>=.6],reverse=True))
    if (attained<.6).any():categories.append(None)
    labels=[]
    special={1.0:'τ = 1.000: identical six-method order',
             13/15:'τ = 0.867: one discordant pair',
             11/15:'τ = 0.733: two discordant pairs',
             .6:'τ = 0.600: three discordant pairs'}
    for value in categories:
        labels.append('τ < 0.600: all lower attained values' if value is None else special.get(value,f'τ = {value:.6g}'))
    # Exact comparisons to attained array values; rounding is for labels only.
    counts={}
    for task in ['site','diagnosis']:
        arr=a[macro_index(data,task)]
        c=np.stack([(arr<.6).sum(axis=1) if v is None else (arr==v).sum(axis=1) for v in categories],axis=1)
        require(np.array_equal(c.sum(axis=1),np.full(13,2000)),'Stack category counts do not total 2000 per endpoint')
        counts[task]=c
    return dict(categories=categories,labels=labels,counts=counts,minimum=float(shown.min()),maximum=float(shown.max()),distinct=len(attained))

def run(ranking_path,archive_path,output_dir):
    from statistical_analysis.ranking_stability.stability import sha, unchanged
    ranking_path,archive_path,output_dir=map(Path,[ranking_path,archive_path,output_dir])
    require(not output_dir.exists(),'Reporting output directory already exists')
    watched={str(x):sha(x) for x in [ranking_path,archive_path,Path(__file__)]}
    table=pd.read_csv(ranking_path,float_precision='round_trip')
    with np.load(archive_path,allow_pickle=False) as z:
        meta=json.loads(str(z['metadata_json']))
        arrays={k:z[k] for k in ['formal_ranks','kendall_tau','observed_ranks','observed_scores']}
    require(meta['n_resamples']==2000,'Reporting requires all2000 saved real replicates')
    data=dict(table=table,metadata=meta,arrays=arrays)
    for task in ['site','diagnosis']:validate_distributions(data,task)
    discordance=class_macro_table(table)
    scores=class_score_inputs(table,discordance)
    summary,details,macro_first=final_class_tabulation(table)
    raw,checked=independent_class_reconstruction(ranking_path,details)
    relative=focused_relative_scores(table,raw)
    categories=kendall_categories(data)
    rankrows=[];taurows=[];scorerows=[];relrows=[]
    for task in ['site','diagnosis']:
        for e,ep in enumerate(meta['formal_endpoints']):
            for m,method in enumerate(meta['methods']):
                values,freq=stored_rank_frequencies(data,task,e,m)
                rankrows.extend(dict(task=task,metric=ep['metric'],K=ep['K'],method=method,rank=float(v),frequency=float(f)) for v,f in zip(values,freq))
            for j,(value,label) in enumerate(zip(categories['categories'],categories['labels'])):
                count=int(categories['counts'][task][e,j])
                taurows.append(dict(task=task,metric=ep['metric'],K=ep['K'],category_tau=value,category_label=label,count=count,frequency=count/2000))
    for (task,cls,metric,k),values in scores['values'].items():
        for i,method in enumerate(SCORE_METHODS):
            scorerows.append(dict(task=task,**{'class':cls},metric=metric,K=k,method=method,observed_score=values[i],gap_from_best_to_retcclr=scores['gaps'][task,cls,metric,k],best_methods='; '.join(scores['best'][task,cls,metric,k])))
    for (task,cls),values in relative.items():
        for e,(metric,k) in enumerate(SCORE_ENDPOINTS):
            for m,method in enumerate(x for x in SCORE_METHODS if x!='RetCCL-R'):
                relrows.append(dict(task=task,**{'class':cls},metric=metric,K=k,method=method,other_minus_retcclr=values[e,m]))
    outputs={'class_macro_rank_discordance.csv':discordance,
             'class_discordance_summary.csv':summary,
             'class_endpoint_separation.csv':details,
             'class_macro_score_context.csv':pd.DataFrame(scorerows),
             'focused_relative_scores.csv':pd.DataFrame(relrows),
             'macro_rank_frequencies.csv':pd.DataFrame(rankrows),
             'macro_kendall_categories.csv':pd.DataFrame(taurows)}
    require(all(sha(Path(x))==h for x,h in watched.items()),'Reporting inputs changed')
    output_dir.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.rank-report-',dir=output_dir.parent) as tmp:
        stage=Path(tmp)
        for name,frame in outputs.items():frame.to_csv(stage/name,index=False,na_rep='NA')
        output_dir.mkdir()
        for file in stage.iterdir():file.rename(output_dir/file.name)
    return outputs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ranking',required=True,type=Path,help='Saved ranking_stability.csv')
    parser.add_argument('--bootstrap-replicates',required=True,type=Path,help='Saved ranking_bootstrap_replicates.npz')
    parser.add_argument('--output-dir',required=True,type=Path)
    args=parser.parse_args()
    try:run(args.ranking,args.bootstrap_replicates,args.output_dir)
    except (ValueError,OSError) as error:parser.error(str(error))


if __name__=='__main__':main()
