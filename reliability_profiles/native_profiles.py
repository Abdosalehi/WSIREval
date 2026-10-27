"""Construct reliability-oriented profiles from validated retrieval evidence."""
import argparse
from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
import sys
import tempfile
import numpy as np
import pandas as pd

TOL=1e-12

TASKS=('site','diagnosis')

METHODS=('HSHR','RetCCL','RetCCL-R','SISH','SISH-R','Yottixel')

METRICS=('NDCG','mAP','MRR','mMV')

CLASSES={'site':('Uterus','Cervix','Ovary'),'diagnosis':('UCEC','UCS','CESC','OV')}

ENDPOINTS=[('Top-1 accuracy',1)]+[(m,k) for m in METRICS for k in (3,5,10)]

P10_ENDPOINTS=ENDPOINTS.copy()

P1='primary_inference.csv';RANK='ranking_stability.csv';PAIR='pairwise_bootstrap_stability.csv';BOOT='ranking_bootstrap_replicates.npz'

DEPTH='pairwise_depth_patterns.csv';DC='depth_concordance.csv';DR='depth_rankings.csv'

P10='patient_profiles_formal_set.csv';P10_PAIR='pairwise_patient_comparisons_formal_set.csv';PATIENT='patient_level_metrics.csv'

SLIDE='effect_conclusion_sensitivity.csv';SLIDE_RANK='ranking_sensitivity.csv';SLIDE_SUM='slide_sensitivity_summary.csv'

PAIRKEY=['task','metric','K','method_A','method_B']

SCHEMA={
 P1:['hypothesis_index','family','level','class',*PAIRKEY,'mean_diff'],
 RANK:['level','task','class','metric','K','method','observed_score','observed_rank','rank_IQR','bootstrap_rank_q025','bootstrap_rank_q975','same_observed_rank_frequency','top_set_frequency'],
 PAIR:['level','class',*PAIRKEY,'observed_difference','p_A_win','p_tie','p_B_win'],
 DEPTH:['task','metric','method_A','method_B','sign_sequence','any_direction_reversal','n_direction_changes'],
 DC:['task','metric','K','observed_tau_vs_K10'],DR:['task','metric','K','method','observed_score','observed_rank'],
 P10:['task','metric','K','method','P10','Q25','median','IQR','retrieval_failure_rate','effective_task_classes','n_patients'],
 P10_PAIR:[*PAIRKEY,'mean_difference','P10_difference'],
 PATIENT:['task','method','patient_id','class','K','Hit',*METRICS],
 SLIDE:['hypothesis_index','family','class',*PAIRKEY,'full_effect','same_direction_frequency','tie_frequency','opposite_direction_frequency','p95_absolute_effect_shift','conclusion_match_frequency','n_selections'],
 SLIDE_RANK:['task','metric','K','n_selections','frozen_top_method_retained_frequency','exact_order_match_frequency'],
 SLIDE_SUM:['task','metric','K','minimum_conclusion_match_frequency','median_conclusion_match_frequency']}

LOGICALS=[P1,RANK,PAIR,BOOT,DEPTH,DC,DR,P10,P10_PAIR,PATIENT,SLIDE,SLIDE_RANK,SLIDE_SUM]


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def json_value(x):
    if isinstance(x,dict):return {str(k):json_value(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):return [json_value(v) for v in x]
    if isinstance(x,np.generic):return json_value(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    if isinstance(x,Path):return str(x)
    return x


def encode(x):return json.dumps(json_value(x),separators=(',',':'),allow_nan=False)


def json_write(path,obj):Path(path).write_text(json.dumps(json_value(obj),indent=2,allow_nan=False)+'\n')


def validate_npz(path,expected_patient_hash):
    with np.load(path,allow_pickle=False) as z:
        required={'formal_ranks','observed_ranks','observed_scores','metadata_json'}
        require(required<=set(z.files),'Bootstrap archive missing required arrays')
        metadata=json.loads(str(z['metadata_json']))
        require(z['formal_ranks'].shape==(9,13,2000,6),'formal_ranks dimensions differ')
        require(z['observed_ranks'].shape==z['observed_scores'].shape==(9,13,6),'Observed array dimensions differ')
        require(metadata['dimensions']['formal_ranks']==['group','formal_endpoint','bootstrap','method'],'Bootstrap axis names differ')
        require(metadata['methods']==list(METHODS),'Bootstrap method order differs')
        require(len(metadata['formal_endpoints'])==13 and {(e['metric'],int(e['K'])) for e in metadata['formal_endpoints']}==set(ENDPOINTS),'Bootstrap endpoints differ')
        require(metadata['bootstrap_replicate_ids']==list(range(2000)),'Must use all 2000 stored bootstrap replicates')
        require(metadata['TOL']==TOL and metadata['relative_tolerance']==0,'Study tolerance differs')
        require(metadata['patient_input_sha256']==expected_patient_hash,'Bootstrap patient provenance differs')
        groups=metadata['groups'];expected=[('macro',t,'Macro') for t in TASKS]+[('class',t,c) for t in TASKS for c in CLASSES[t]]
        require(len(groups)==9 and {(g['level'],g['task'],g['class']) for g in groups}==set(expected),'Bootstrap groups differ')
    return dict(formal_ranks_shape=[9,13,2000,6],bootstrap_replicates=2000,method_order=metadata['methods'],
        formal_endpoint_order=metadata['formal_endpoints'],group_order=groups,tie_rule=metadata['rank_tie_rule'])


def unchanged(resolved):
    for path,h in resolved.watched.items():require(Path(path).is_file() and sha(path)==h,f'Input/source changed or missing: {path}')


def sign(value):return int(value>TOL)-int(value<-TOL)


def tie_ranks(values,higher=True):
    """Bounded-span groups with average positions and no tolerance chaining."""
    x=np.asarray(values,dtype=float);require(x.ndim==1 and len(x)>0 and np.isfinite(x).all(),'Invalid rank vector')
    score=x if higher else -x;order=np.argsort(-score,kind='stable');ranks=np.empty(len(x));start=0
    while start<len(x):
        end=start+1
        while end<len(x) and score[order[start]]-score[order[end]]<=TOL:end+=1
        ranks[order[start:end]]=(start+1+end)/2;start=end
    return ranks


def mard(observed,stored_ranks):
    ranks=np.asarray(stored_ranks,dtype=float)
    require(ranks.ndim==1 and len(ranks)==2000 and np.isfinite(ranks).all(),'MARD requires exactly 2000 stored ranks')
    return float(np.mean(np.abs(ranks-float(observed))))


def opposite(macro,class_effect):return sign(macro)*sign(class_effect)==-1


def focal_deviation(macro,class_effect,focal_is_A):
    orientation=1 if focal_is_A else -1
    return abs(orientation*class_effect-orientation*macro)


def has_reversal(signs):
    values=set(map(int,signs));require(values<=set((-1,0,1)),'Invalid direction sequence')
    return 1 in values and -1 in values


def slide_retention(full_effect,opposite_frequency):
    require(np.isfinite(full_effect) and np.isfinite(opposite_frequency) and 0<=opposite_frequency<=1,'Invalid slide values')
    return 1-float(opposite_frequency) if sign(full_effect)!=0 else np.nan


def unique_grid(table,keys,expected,name):
    require(not table.duplicated(keys).any(),f'Duplicate rows in {name}')
    require(set(map(tuple,table[keys].to_numpy()))==set(expected),f'Missing or extra rows in {name}')


def load_tables(resolved):
    # Load numerical evidence and its validation descriptors.
    # The patient CSV supplies provenance/schema; P10 comes from the Formal13 table.
    return {name:pd.read_csv(resolved.paths[name],usecols=SCHEMA[name],float_precision='round_trip')
            for name in SCHEMA if name!=PATIENT}


def validate_metric_choice(primary, metric_rows=None):
    """Align four-metric Primary groups with focal metric-choice output rows."""
    columns=['task','K','method_A','method_B']
    expected={(task,k,a,b) for task in TASKS for k in (3,5,10)
              for a,b in itertools.combinations(METHODS,2)}
    macro=primary[primary.family.eq('macro') & primary.K.isin((3,5,10))]
    require(macro['class'].eq('Macro').all(), 'Metric-choice Primary macro class differs')
    require(not macro.duplicated([*columns,'metric']).any(), 'Duplicate Primary metric-choice cells')
    require(not macro.hypothesis_index.duplicated().any(), 'Duplicate Primary metric-choice hypothesis indices')
    require(np.isfinite(macro.mean_diff).all(), 'Nonfinite Primary metric-choice effects')
    groups={key:part for key,part in macro.groupby(columns,sort=False)}
    require(set(groups)==expected, 'Primary metric-choice task/pair/depth coverage differs')
    reference={}
    for key,part in groups.items():
        require(len(part)==4 and set(part.metric)==set(METRICS), 'Primary metric-choice group requires four metrics')
        ordered=part.set_index('metric').loc[list(METRICS)]
        directions=ordered.mean_diff.map(sign)
        reference[key]=(ordered, bool(directions.gt(0).any() and directions.lt(0).any()))
    checks=dict(primary_metric_groups_verified=len(reference))
    if metric_rows is None:return checks
    focal_keys=['task','K','method','opponent']
    focal_expected={(task,k,focal,opponent) for task,k,a,b in expected
                    for focal,opponent in ((a,b),(b,a))}
    unique_grid(metric_rows,focal_keys,focal_expected,'metric-choice focal rows')
    for row in metric_rows.itertuples():
        a,b=sorted((row.method,row.opponent),key=METHODS.index)
        ordered,reversal=reference[row.task,row.K,a,b]
        orientation=1 if row.method==a else -1
        require(row.metric=='retained metrics' and row.row_grain=='focal_method_opponent_depth',
                'Metric-choice row scope differs')
        require(isinstance(row.eligible,(bool,np.bool_)) and row.eligible, 'Metric-choice eligibility differs')
        require(isinstance(row.reversal,(bool,np.bool_)) and bool(row.reversal)==reversal,
                'Metric-choice reversal differs from Primary group')
        require(row.raw_value==1-int(reversal), 'Metric-choice value differs from Primary group')
        filt=json.loads(row.source_row_filter)
        require(filt==dict(hypothesis_indices=[int(x) for x in ordered.hypothesis_index],
                          metrics=list(METRICS),task=row.task,K=row.K),
                'Metric-choice Primary hypothesis alignment differs')
        effects=json.loads(row.focal_effects);directions=json.loads(row.sign_sequence)
        expected_effects={metric:orientation*float(ordered.loc[metric,'mean_diff']) for metric in METRICS}
        require(effects==expected_effects, 'Metric-choice focal effect orientation differs')
        require(directions=={metric:sign(value) for metric,value in expected_effects.items()},
                'Metric-choice sign alignment differs')
    checks['metric_choice_rows_verified']=len(metric_rows)
    return checks


def calculate_profiles(resolved,tables=None):
    t=load_tables(resolved) if tables is None else tables
    p=t[P1];require(len(p)==1755 and p.hypothesis_index.nunique()==1755,'Primary Inference hypotheses incomplete')
    require(p.family.value_counts().to_dict()=={'per_class':1365,'macro':390},'Primary Inference families differ')
    pair_expected={(task,m,k,a,b) for task in TASKS for m,k in ENDPOINTS for a,b in itertools.combinations(METHODS,2)}
    macro=p[p.family.eq('macro')];unique_grid(macro,PAIRKEY,pair_expected,'Primary Inference macro')
    for task in TASKS:
        for c in CLASSES[task]:
            part=p[p.task.eq(task)&p.family.eq('per_class')&p['class'].eq(c)]
            unique_grid(part,PAIRKEY,{x for x in pair_expected if x[0]==task},'Primary Inference class '+c)
    pidx=p.set_index(['family','class',*PAIRKEY]);r=t[RANK];r=r[r.level.eq('macro')]
    endpoint_expected={(task,m,k,method) for task in TASKS for m,k in ENDPOINTS for method in METHODS}
    unique_grid(r,['task','metric','K','method'],endpoint_expected,'macro observed ranks')
    ri=r.set_index(['task','metric','K','method']);p10=t[P10]
    unique_grid(p10,['task','metric','K','method'],{(task,m,k,method) for task in TASKS for m,k in P10_ENDPOINTS for method in METHODS},'Formal13 patient P10')
    require(len(p10)==156 and all(p10[p10.task.eq(task)].effective_task_classes.eq(len(CLASSES[task])).all() for task in TASKS),'P10 class-balanced provenance differs')
    require(p10.n_patients.eq(937).all(),'P10 patient cohort differs')
    p10i=p10.set_index(['task','metric','K','method'])
    s=t[SLIDE];s=s[s.family.eq('macro')];unique_grid(s,PAIRKEY,pair_expected,'Slide sensitivity macro')
    si=s.set_index(PAIRKEY);require(s.n_selections.eq(1000).all(),'Slide sensitivity requires all 1000 saved selections')
    for c in ['same_direction_frequency','opposite_direction_frequency','tie_frequency','conclusion_match_frequency']:
        require(s[c].between(0,1).all() and np.isfinite(s[c]).all(),'Invalid saved slide frequency: '+c)
    require(np.max(np.abs(s[['same_direction_frequency','opposite_direction_frequency','tie_frequency']].sum(axis=1)-1))<=TOL,'Saved slide sign frequencies do not partition selections')
    d=t[DEPTH];unique_grid(d,['task','metric','method_A','method_B'],{(task,m,a,b) for task in TASKS for m in METRICS for a,b in itertools.combinations(METHODS,2)},'Depth sensitivity trajectories')
    di=d.set_index(['task','metric','method_A','method_B'])
    dr=t[DR];unique_grid(dr,['task','metric','K','method'],{(task,m,k,method) for task in TASKS for m in METRICS for k in range(1,11) for method in METHODS},'Depth sensitivity all-depth scores')
    dri=dr.set_index(['task','metric','K','method'])
    pair=t[PAIR];pair=pair[pair.level.eq('macro')];unique_grid(pair,PAIRKEY,pair_expected,'Ranking Stability macro pair orientation');pairi=pair.set_index(PAIRKEY)
    max_effect_error=0.
    for row in macro.to_dict('records'):
        key=tuple(row[c] for c in PAIRKEY);task,m,k,A,B=key
        err=abs(float(pairi.loc[key,'observed_difference'])-row['mean_diff']);max_effect_error=max(max_effect_error,err)
        require(err<=TOL,'Ranking/Primary pair effect orientation differs')
        require(si.loc[key,'full_effect']==row['mean_diff'] and si.loc[key,'hypothesis_index']==row['hypothesis_index'],'Slide/Primary orientation or baseline effect differs')
        require(abs(ri.loc[(task,m,k,A),'observed_score']-ri.loc[(task,m,k,B),'observed_score']-row['mean_diff'])<=TOL,'Observed-score orientation differs')
    # Auxiliary saved sources validate scope and orientation.
    epkeys=['task','metric','K'];ep_expected={(task,m,k) for task in TASKS for m,k in ENDPOINTS}
    for name in (SLIDE_RANK,SLIDE_SUM):unique_grid(t[name],epkeys,ep_expected,name)
    unique_grid(t[DC],epkeys,{(task,m,k) for task in TASKS for m in METRICS for k in range(1,11)},DC)
    for row in t[P10_PAIR].to_dict('records'):
        key=tuple(row[c] for c in PAIRKEY);require(abs(pidx.loc[('macro','Macro',*key),'mean_diff']-row['mean_difference'])<=TOL,'Formal13 patient pair orientation differs')
    unique_grid(t[P10_PAIR],PAIRKEY,{(task,m,k,A,B) for task in TASKS for m,k in P10_ENDPOINTS for A,B in itertools.combinations(METHODS,2)},P10_PAIR)
    with np.load(resolved.paths[BOOT],allow_pickle=False) as z:
        metadata=json.loads(str(z['metadata_json']));boot=z['formal_ranks'];obs=z['observed_ranks'];obs_scores=z['observed_scores']
    require(boot.shape==(9,13,2000,6),'Stored bootstrap rank shape changed')
    ei={(e['metric'],int(e['K'])):i for i,e in enumerate(metadata['formal_endpoints'])}
    gi={g['task']:i for i,g in enumerate(metadata['groups']) if g['level']=='macro'}
    raw=[]
    def emit(task,dimension,subcomponent,method,metric,k,value,direction,source,filter_spec,**extra):
        record=dict(task=task,dimension=dimension,subcomponent=subcomponent,endpoint=f'{metric}@K={k}' if metric and k else '',
            metric=metric,K=k,method=method,opponent='',**{'class':''},raw_value=value,direction=direction,
            source_file=encode([str(resolved.paths[n]) for n in source]),source_row_filter=encode(filter_spec))
        record.update(extra);raw.append(record)
    for task in TASKS:
        for m,k in ENDPOINTS:
            group=r[r.task.eq(task)&r.metric.eq(m)&r.K.eq(k)].set_index('method').loc[list(METHODS)]
            require(np.array_equal(tie_ranks(group.observed_score),group.observed_rank.to_numpy()),'Observed tie-aware ranks do not reproduce')
            for j,method in enumerate(METHODS):
                row=group.loc[method];g,e=gi[task],ei[m,k]
                require(obs[g,e,j]==row.observed_rank and obs_scores[g,e,j]==row.observed_score,'NPZ observed values differ from Ranking Stability CSV')
                require(np.isfinite(boot[g,e,:,j]).all() and ((boot[g,e,:,j]>=1)&(boot[g,e,:,j]<=6)).all(),'Invalid saved bootstrap ranks')
                filt=dict(task=task,metric=m,K=k,method=method,level='macro')
                emit(task,'benchmark_performance','observed_score',method,m,k,float(row.observed_score),'higher_is_better',[RANK],filt,
                    row_grain='method_endpoint',endpoint_rank=float(row.observed_rank))
                value=mard(row.observed_rank,boot[g,e,:,j])
                emit(task,'patient_resampling_stability','MARD',method,m,k,value,'lower_is_more_stable',[BOOT,RANK],
                    dict(csv_filter=filt,npz_array='formal_ranks',npz_indices=[g,e,'all 0:2000',j],observed_array='observed_ranks'),
                    row_grain='method_endpoint',n_bootstrap=2000,observed_rank=float(row.observed_rank),rank_IQR=float(row.rank_IQR),
                    saved_rank_q025=float(row.bootstrap_rank_q025),saved_rank_q975=float(row.bootstrap_rank_q975),
                    same_observed_rank_frequency=float(row.same_observed_rank_frequency),top_set_frequency=float(row.top_set_frequency))
                require(abs(float(np.mean(boot[g,e,:,j]==row.observed_rank))-row.same_observed_rank_frequency)<=TOL,'Saved same-rank frequency differs')
        for m,k in P10_ENDPOINTS:
            values=[float(p10i.loc[(task,m,k,method),'P10']) for method in METHODS];ranks=tie_ranks(values)
            for method,value,rank in zip(METHODS,values,ranks):
                row=p10i.loc[(task,m,k,method)]
                emit(task,'patient_performance_distribution','weighted_P10',method,m,k,value,'higher_is_better',[P10],
                    dict(task=task,metric=m,K=k,method=method),row_grain='method_endpoint',endpoint_rank=float(rank),
                    Q25=float(row.Q25),median=float(row['median']),IQR=float(row.IQR),retrieval_failure_rate=float(row.retrieval_failure_rate))
        for m,k in ENDPOINTS:
            endpoint_values=[];aggregates=[]
            for method in METHODS:
                deviations=[];reversed_count=0;ties=0;both_nonzero=0
                for opponent in METHODS:
                    if opponent==method:continue
                    A,B=sorted((method,opponent),key=METHODS.index);orientation=1 if method==A else -1
                    base=pidx.loc[('macro','Macro',task,m,k,A,B)];delta=float(base.mean_diff)
                    for c in CLASSES[task]:
                        cls=pidx.loc[('per_class',c,task,m,k,A,B)];dc=float(cls.mean_diff)
                        value=focal_deviation(delta,dc,method==A);is_reversal=opposite(delta,dc);is_tie=sign(delta)==0 or sign(dc)==0
                        deviations.append(value);reversed_count+=int(is_reversal);ties+=int(is_tie);both_nonzero+=int(not is_tie)
                        emit(task,'macro_class_representativeness','absolute_class_deviation',method,m,k,value,'lower_is_better',[P1],
                            dict(macro_hypothesis_index=int(base.hypothesis_index),class_hypothesis_index=int(cls.hypothesis_index)),
                            row_grain='focal_method_opponent_class_endpoint',opponent=opponent,**{'class':c},
                            focal_macro_effect=orientation*delta,focal_class_effect=orientation*dc,
                            opposite_direction=is_reversal,neutral_or_tie=is_tie)
                require(len(deviations)==5*len(CLASSES[task]),'Class-deviation denominator differs')
                value=float(np.mean(deviations));endpoint_values.append(value)
                aggregates.append(dict(method=method,value=value,n=len(deviations),reversals=reversed_count,ties=ties,both_nonzero=both_nonzero))
            ranks=tie_ranks(endpoint_values,higher=False)
            for entry,rank in zip(aggregates,ranks):
                emit(task,'macro_class_representativeness','mean_absolute_class_deviation',entry['method'],m,k,entry['value'],'lower_is_better',[P1],
                    dict(task=task,metric=m,K=k,focal_method=entry['method'],families=['macro','per_class'],classes=CLASSES[task]),
                    row_grain='method_endpoint',endpoint_rank=float(rank),comparison_class_count=entry['n'],
                    opposite_direction_count=entry['reversals'],neutral_or_tie_count=entry['ties'],both_nonzero_count=entry['both_nonzero'])
        for method in METHODS:
            for opponent in METHODS:
                if opponent==method:continue
                A,B=sorted((method,opponent),key=METHODS.index);orientation=1 if method==A else -1
                for k in (3,5,10):
                    rows=[pidx.loc[('macro','Macro',task,m,k,A,B)] for m in METRICS]
                    effects=[orientation*float(row.mean_diff) for row in rows];signs=list(map(sign,effects));reversal=has_reversal(signs)
                    emit(task,'evaluation_condition_robustness','metric_choice',method,'retained metrics',k,1-int(reversal),'higher_is_more_robust',[P1],
                        dict(hypothesis_indices=[int(row.hypothesis_index) for row in rows],metrics=METRICS,task=task,K=k),
                        row_grain='focal_method_opponent_depth',opponent=opponent,eligible=True,reversal=reversal,
                        focal_effects=encode(dict(zip(METRICS,effects))),sign_sequence=encode(dict(zip(METRICS,signs))))
                for m in METRICS:
                    row=di.loc[(task,m,A,B)];signs=json.loads(row.sign_sequence)
                    require(len(signs)==10,'All-depth sequence must include K1..10')
                    require(isinstance(row.any_direction_reversal,(bool,np.bool_)),'Invalid saved depth reversal flag')
                    reversal=has_reversal(signs);require(reversal==bool(row.any_direction_reversal),'Saved depth reversal does not reproduce')
                    for k,v in enumerate(signs,1):
                        require(sign(float(dri.loc[(task,m,k,A),'observed_score'])-float(dri.loc[(task,m,k,B),'observed_score']))==v,'Depth trajectory orientation differs')
                    emit(task,'evaluation_condition_robustness','retrieval_depth',method,m,None,1-int(reversal),'higher_is_more_robust',[DEPTH,DR],
                        dict(task=task,metric=m,method_A=A,method_B=B,K='all 1..10'),row_grain='focal_method_opponent_metric',
                        opponent=opponent,eligible=True,reversal=reversal,sign_sequence=encode([orientation*v for v in signs]))
                for m,k in ENDPOINTS:
                    row=si.loc[(task,m,k,A,B)];full=orientation*float(row.full_effect);eligible=sign(full)!=0
                    emit(task,'evaluation_condition_robustness','slide_representation',method,m,k,slide_retention(full,float(row.opposite_direction_frequency)),
                        'higher_is_more_robust',[SLIDE],dict(hypothesis_index=int(row.hypothesis_index),family='macro'),
                        row_grain='focal_method_opponent_endpoint',opponent=opponent,eligible=eligible,focal_full_effect=full,
                        same_direction_frequency=float(row.same_direction_frequency),tie_frequency=float(row.tie_frequency),
                        opposite_direction_frequency=float(row.opposite_direction_frequency),p95_absolute_effect_shift=float(row.p95_absolute_effect_shift),
                        conclusion_match_frequency=float(row.conclusion_match_frequency))
    raw=pd.DataFrame(raw)
    metric_checks=validate_metric_choice(p,raw[raw.subcomponent.eq('metric_choice')])
    summary=summarize_profile(raw)
    checks=dict(dimensions={name:'PASS' for name in ('benchmark_performance','patient_resampling_stability','patient_performance_distribution','macro_class_representativeness','metric_robustness','depth_robustness','slide_robustness')},
        formal_endpoint_count=13,P10_endpoint_count=13,macro_observed_rows=156,bootstrap_shape=list(boot.shape),bootstrap_replicates_used=2000,
        P10_values_reused_exactly=True,P10_recomputed=False,observed_ranks_reproduced=True,**metric_checks,
        all_depth_reversal_crosscheck=True,maximum_primary_ranking_pair_effect_difference=max_effect_error,
        frozen_zero_macro_pair_endpoints=int(s.full_effect.map(sign).eq(0).sum()),
        frozen_zero_focal_entries=int(summary.slide_frozen_zero_excluded.sum()),
        missing_required_cells=0,duplicate_primary_cells=0,task_coverage=list(TASKS),method_coverage=list(METHODS),
        raw_row_counts=raw.groupby(['dimension','subcomponent'],sort=False).size().rename('rows').reset_index().to_dict('records'))
    return raw,summary,checks


def summarize_profile(raw):
    rows=[]
    for task in TASKS:
        for method in METHODS:
            group=raw[raw.task.eq(task)&raw.method.eq(method)]
            select=lambda name:group[group.subcomponent.eq(name)]
            performance=select('observed_score');sampling=select('MARD');patient=select('weighted_P10');represent=select('mean_absolute_class_deviation')
            metric=select('metric_choice');depth=select('retrieval_depth');slide=select('slide_representation')
            require(tuple(map(len,(performance,sampling,patient,represent,metric,depth,slide)))==(13,13,13,13,15,20,65),'Task/method component denominators differ')
            eligible=slide[slide.eligible.eq(True)]
            total_classes=int(represent.comparison_class_count.sum());opposite_count=int(represent.opposite_direction_count.sum());ties=int(represent.neutral_or_tie_count.sum())
            rows.append(dict(task=task,method=method,
                performance_mean_rank=float(performance.endpoint_rank.mean()),performance_n_endpoints=len(performance),
                sampling_mean_abs_rank_displacement=float(sampling.raw_value.mean()),sampling_n_endpoints=len(sampling),sampling_n_bootstrap=2000,
                patient_P10_mean_rank=float(patient.endpoint_rank.mean()),patient_P10_n_endpoints=len(patient),
                macro_class_repr_mean_rank=float(represent.endpoint_rank.mean()),macro_class_repr_n_endpoints=len(represent),
                macro_class_comparison_class_denominator=total_classes,macro_class_reversal_count=opposite_count,macro_class_tie_count=ties,
                macro_class_both_nonzero_count=int(represent.both_nonzero_count.sum()),
                macro_to_class_reversal_proportion=opposite_count/total_classes,
                metric_robustness=1-int(metric.reversal.sum())/len(metric),metric_reversal_count=int(metric.reversal.sum()),metric_group_denominator=len(metric),
                depth_robustness=1-int(depth.reversal.sum())/len(depth),depth_reversal_count=int(depth.reversal.sum()),depth_trajectory_denominator=len(depth),
                slide_robustness=float(eligible.raw_value.mean()) if len(eligible) else np.nan,slide_eligible_denominator=len(eligible),
                slide_nominal_comparisons=len(slide),slide_frozen_zero_excluded=int(slide.eligible.eq(False).sum())))
    table=pd.DataFrame(rows)
    require(len(table)==12 and not table.duplicated(['task','method']).any(),'Task summary grid differs')
    for column in ('performance_mean_rank','patient_P10_mean_rank','macro_class_repr_mean_rank'):require(table[column].between(1,6).all(),'Invalid mean rank')
    require(table.sampling_mean_abs_rank_displacement.between(0,5).all(),'Invalid MARD')
    for column in ('metric_robustness','depth_robustness','slide_robustness'):require(table[column].dropna().between(0,1).all(),'Invalid robustness fraction')
    require((table.slide_eligible_denominator+table.slide_frozen_zero_excluded).eq(65).all(),'Slide exclusions not exhaustive')
    return table


def profile_definitions(resolved,raw,summary):
    """Data dictionary for every table field and component formula."""
    tie='TOL=1e-12, relative tolerance=0. Sorted bounded-span groups, no chaining, average positions; sign(x)=0 when abs(x)<=TOL.'
    limitation='Descriptive profile conditional on the fixed cohort and finalized retrieval outputs; not universal reliability, external-domain robustness, or inferential evidence.'
    def definition(construct,formula,sources,direction='not ordered',denominator='not applicable',exclusions='none',interpretation=None):
        return dict(scientific_construct=construct,exact_formula=formula,source_files=[str(resolved.paths[n]) for n in sources],
            directionality=direction,denominator=denominator,tie_rule=tie,exclusions=exclusions,
            interpretation=interpretation or construct,limitations=limitation)
    components={
        'observed_score':definition('Observed equal-class macro performance','Copy observed_score and observed_rank from the saved macro row.',[RANK],'higher score / lower rank is better'),
        'MARD':definition('Patient-resampling rank stability','sum_b abs(formal_ranks[b] - observed_rank) / 2000',[BOOT,RANK],'lower is more stable','all 2000 stored replicates'),
        'weighted_P10':definition('Poorer-patient performance','Copy P10 from the Formal13 patient profile; its inverse weighted empirical CDF uses patient weight 1/(C*n_c). Rank higher P10 first.',[P10],'higher P10 / lower rank is better','study class-balanced patient weights','none of the 13 formal metric-depth combinations'),
        'absolute_class_deviation':definition('Class-versus-macro comparative magnitude deviation','abs(focal_class_effect - focal_macro_effect); multiply BOTH mean_diff values by -1 when focal method is stored as B.',[P1],'lower is more representative'),
        'mean_absolute_class_deviation':definition('Method endpoint macro-to-class representativeness','mean absolute_class_deviation across five opponents and all task classes',[P1],'lower value / lower rank is more representative','5*C = 15 site, 20 diagnosis'),
        'metric_choice':definition('Direction retention across metrics','1 - I(at least one positive AND one negative focal effect among NDCG,mAP,MRR,mMV at fixed K)',[P1],'higher is more robust','four retained metrics per opponent/K group','K=1; ties are not reversals'),
        'retrieval_depth':definition('Direction retention across retrieval depths','1 - saved any_direction_reversal; validate both signs in saved K=1..10 sign_sequence',[DEPTH,DR],'higher is more robust','ten depths per opponent/metric trajectory','ties are not reversals'),
        'slide_representation':definition('Direction retention across slide representations','1 - opposite_direction_frequency when abs(full_effect)>TOL; otherwise missing',[SLIDE],'higher is more robust','1000 saved selections per pair/endpoint','frozen-zero effects excluded and counted separately'),
    }
    primary={
        'performance_mean_rank':definition('Benchmark performance','mean saved observed_rank over 13 endpoints',[RANK],'lower is better','13 formal endpoints'),
        'sampling_mean_abs_rank_displacement':definition('Patient-resampling stability','mean endpoint MARD over 13 endpoints',[BOOT,RANK],'lower is more stable','13 endpoints, each using all 2000 stored replicates'),
        'patient_P10_mean_rank':definition('Patient-level lower-tail performance','mean bounded-span average rank of saved P10 across 13 formal combinations',[P10],'lower is better','13 formal metric-depth combinations'),
        'macro_class_repr_mean_rank':definition('Macro-to-class representativeness','mean ascending bounded-span rank of mean_absolute_class_deviation over 13 endpoints',[P1],'lower is more representative','13 endpoints'),
        'metric_robustness':definition('Metric-choice robustness','1 - metric_reversal_count / metric_group_denominator',[P1],'higher is more robust','5 opponents * 3 depths = 15','K=1 excluded; neutral groups remain eligible'),
        'depth_robustness':definition('Retrieval-depth robustness','1 - depth_reversal_count / depth_trajectory_denominator',[DEPTH,DR],'higher is more robust','5 opponents * 4 metrics = 20','neutral trajectories remain eligible'),
        'slide_robustness':definition('Slide-representation robustness','mean(1 - opposite_direction_frequency) over eligible focal-method macro pair/endpoints',[SLIDE],'higher is more robust','slide_eligible_denominator = 65 - slide_frozen_zero_excluded','abs(full_effect)<=TOL; result missing if denominator is zero'),
        'macro_to_class_reversal_proportion':definition('Secondary macro-to-class directional discordance','macro_class_reversal_count / macro_class_comparison_class_denominator',[P1],'higher indicates more opposite-direction cases','FULL fixed 13*5*C = 195 site, 260 diagnosis','none: ties/neutral cases stay in denominator; zero-versus-nonzero is not reversal'),
    }
    summary_fields={**primary}
    count_specs={
        'performance_n_endpoints':('13 formal endpoints',[RANK]),
        'sampling_n_endpoints':('13 formal endpoints',[BOOT,RANK]),
        'sampling_n_bootstrap':('2000 stored replicates per endpoint',[BOOT]),
        'patient_P10_n_endpoints':('13 formal P10 combinations',[P10]),
        'macro_class_repr_n_endpoints':('13 formal endpoints',[P1]),
        'macro_class_comparison_class_denominator':('13 * 5 * C, including ties/neutral cases',[P1]),
        'macro_class_reversal_count':('sum I(sign(focal_macro_effect)*sign(focal_class_effect)==-1) over 13*5*C cells',[P1]),
        'macro_class_tie_count':('sum I(macro sign==0 OR class sign==0) over 13*5*C cells; includes both-zero and zero-versus-nonzero',[P1]),
        'macro_class_both_nonzero_count':('full comparison-class denominator - macro_class_tie_count; audit only, never reversal denominator',[P1]),
        'metric_reversal_count':('sum I(metric-choice group has both nonzero signs)',[P1]),
        'metric_group_denominator':('5 opponents * 3 depths = 15',[P1]),
        'depth_reversal_count':('sum saved any_direction_reversal over 5 opponents * 4 metrics',[DEPTH]),
        'depth_trajectory_denominator':('5 opponents * 4 metrics = 20',[DEPTH]),
        'slide_eligible_denominator':('sum I(abs(full_effect)>TOL) over 65 focal pair/endpoints',[SLIDE]),
        'slide_nominal_comparisons':('5 opponents * 13 endpoints = 65',[SLIDE]),
        'slide_frozen_zero_excluded':('sum I(abs(full_effect)<=TOL) over 65 focal pair/endpoints',[SLIDE]),
    }
    for field,(formula,sources) in count_specs.items():summary_fields[field]=definition('Coverage or audit count: '+field,formula,sources)
    identifiers={
        'task':'Task name: site or diagnosis; each task is summarized separately.',
        'method':'Focal method, one of the six study method identifiers.',
        'dimension':'Scientific construct identifier; no combined score.',
        'subcomponent':'Formula identifier in component_definitions.',
        'endpoint':'metric@K=depth; blank for all-depth trajectories.',
        'metric':'Study endpoint metric, or retained metrics for cross-metric groups.',
        'K':'Retrieval depth; blank for all-depth trajectories.',
        'opponent':'Other method in focal-minus-opponent comparison, when applicable.',
        'class':'Task-specific class, present only on individual class-deviation rows.',
        'direction':'Interpretation of raw_value direction; see component definition.',
        'source_file':'JSON array of resolved, hash-verified absolute input paths.',
        'source_row_filter':'JSON row keys/hypothesis identifiers or stored NPZ array indices needed to reproduce the value.',
        'row_grain':'Explicit observational unit for this row; mixed component grains must not be averaged together.',
    }
    for field in ('task','method'):summary_fields[field]=definition('Row identifier',identifiers[field],LOGICALS)
    raw_fields={field:definition('Traceability / row identifier',formula,LOGICALS) for field,formula in identifiers.items()}
    raw_fields['raw_value']=definition('Component-specific raw statistic','Apply component_definitions[subcomponent].exact_formula; missing only for excluded frozen-zero slide baselines.',LOGICALS,'defined by component','defined by component','defined by component')
    raw_fields['endpoint_rank']=definition('Within-task endpoint method rank','observed_score: copy saved observed_rank; weighted_P10: descending bounded-span rank; mean_absolute_class_deviation: ascending bounded-span rank.',[RANK,P10,P1],'lower is better','six methods within the same task/endpoint/component')
    copied={
        'observed_rank':(RANK,'observed_rank'), 'rank_IQR':(RANK,'rank_IQR'),
        'saved_rank_q025':(RANK,'bootstrap_rank_q025'), 'saved_rank_q975':(RANK,'bootstrap_rank_q975'),
        'same_observed_rank_frequency':(RANK,'same_observed_rank_frequency'), 'top_set_frequency':(RANK,'top_set_frequency'),
        'Q25':(P10,'Q25'), 'median':(P10,'median'), 'IQR':(P10,'IQR'), 'retrieval_failure_rate':(P10,'retrieval_failure_rate'),
        **{f:(SLIDE,f) for f in ('same_direction_frequency','tie_frequency','opposite_direction_frequency','p95_absolute_effect_shift','conclusion_match_frequency')},
    }
    for field,(source,col) in copied.items():
        raw_fields[field]=definition('Saved audit descriptor: '+field,'Copy saved '+col+' from source_row_filter.',[source],
            interpretation='Saved descriptive value; does not redefine the primary component. Observed rank anchors MARD; opposite_direction_frequency defines slide retention. All other listed descriptors are secondary.')
    derived={
        'n_bootstrap':('2000 stored replicates, all used',[BOOT]),
        'focal_macro_effect':('Primary Inference macro mean_diff multiplied by +1 if focal=A, otherwise -1',[P1]),
        'focal_class_effect':('Primary Inference class mean_diff multiplied by +1 if focal=A, otherwise -1',[P1]),
        'opposite_direction':('sign(focal_macro_effect)*sign(focal_class_effect)==-1',[P1]),
        'neutral_or_tie':('macro sign==0 OR class sign==0; zero-versus-nonzero is neutral, not reversal',[P1]),
        'comparison_class_count':('5*C for this focal method/endpoint',[P1]),
        'opposite_direction_count':('sum opposite_direction over the 5*C focal comparison-class rows',[P1]),
        'neutral_or_tie_count':('sum neutral_or_tie over the 5*C focal comparison-class rows',[P1]),
        'both_nonzero_count':('comparison_class_count - neutral_or_tie_count; audit only',[P1]),
        'eligible':('metric/depth: True; slide: abs(full_effect)>TOL',[P1,DEPTH,SLIDE]),
        'reversal':('metric/depth group contains both a positive and a negative nonzero direction',[P1,DEPTH]),
        'focal_effects':('JSON of four retained-metric Primary Inference effects, explicitly focal minus opponent',[P1]),
        'sign_sequence':('JSON of focal-effect signs in retained-metric order or K=1..10 order',[P1,DEPTH]),
        'focal_full_effect':('Saved slide-sensitivity full_effect multiplied by +1 if focal=A, otherwise -1',[SLIDE]),
    }
    for field,(formula,sources) in derived.items():raw_fields[field]=definition('Raw component audit: '+field,formula,sources)
    require(set(raw_fields)==set(raw.columns),'Raw data dictionary must cover every field exactly')
    require(set(summary_fields)==set(summary.columns),'Summary data dictionary must cover every field exactly')
    return dict(scope=limitation,TOL=TOL,tie_rule=tie,formal_endpoints=ENDPOINTS,P10_endpoints=P10_ENDPOINTS,
        classes=CLASSES,component_definitions=components,endpoint_raw_fields=raw_fields,task_summary_fields=summary_fields,
        summary_statistic_policy='Seven separate primary fields. No across-task average or overall/combined robustness scalar.',
        secondary_reversal_denominator='Full fixed comparison-class denominator, including ties/neutral cases, per user clarification.',
        missing_values='Blank CSV cells indicate structurally inapplicable fields or excluded frozen-zero slide raw values; neither is imputed.')


def write_csv_checked(frame,path):
    # Python/pandas shortest-round-trip floats, without decimal rounding.
    frame.to_csv(path,index=False,sep=',',lineterminator='\n')
    restored=pd.read_csv(path,float_precision='round_trip',keep_default_na=False)
    require(list(restored.columns)==list(frame.columns) and len(restored)==len(frame),'CSV shape/delimiter differs')
    numeric=pd.read_csv(path,float_precision='round_trip')
    for col in frame:
        if pd.api.types.is_numeric_dtype(frame[col]):
            actual=numeric[col]
            np.testing.assert_array_equal(actual.to_numpy(),frame[col].to_numpy(),err_msg='CSV precision lost: '+col)
        else:
            require(restored[col].astype(str).tolist()==frame[col].fillna('').astype(str).tolist(),'CSV text round-trip differs: '+col)


OUTPUT_NAMES=('resolved_inputs.json','reliability_profile_endpoint_raw.csv','reliability_profile_task_summary.csv',
              'reliability_profile_definitions.json','reliability_profile_validation.json','reliability_profile_run.log')


@dataclass
class Resolved:
    records:list
    watched:dict
    schemas:dict
    bootstrap:dict

    @property
    def paths(self):return {r['logical_name']:Path(r['canonical_path']) for r in self.records}

    def document(self):
        return dict(preflight_status='PASS',inputs=self.records,schemas=self.schemas,bootstrap=self.bootstrap,
            protected_sha256=self.watched,input_resolution='Explicit external manifest; relative paths resolve against its directory.',
            patient_scope='Formal13: 156 patient profile rows and 390 patient pairwise rows.')


def canonical_hypotheses():
    endpoints=[('Top-1 accuracy',1)]+[(m,k) for k in (3,5,10) for m in METRICS]
    return [(family,level,task,label,m,k,a,b)
        for family,level in [('macro','macro'),('per_class','class')]
        for task in TASKS for label in (('Macro',) if family=='macro' else CLASSES[task])
        for m,k in endpoints for a,b in itertools.combinations(METHODS,2)]


def validate_tables(t):
    """Validate Formal13 input grids before profile construction."""
    p=t[P1];keys=['family','level','task','class','metric','K','method_A','method_B']
    require(len(p)==1755 and not p.hypothesis_index.duplicated().any(),'Incomplete or duplicated primary hypotheses')
    require(set(p.hypothesis_index)==set(range(1755)),'Invalid canonical hypothesis indices')
    ordered=p.sort_values('hypothesis_index')
    require(list(map(tuple,ordered[keys].to_numpy()))==canonical_hypotheses(),'Canonical primary keys or pair orientation differ')
    require(np.isfinite(p.mean_diff).all(),'Nonfinite primary effects')
    endpoints={(task,m,k,method) for task in TASKS for m,k in ENDPOINTS for method in METHODS}
    pairkeys={(task,m,k,a,b) for task in TASKS for m,k in ENDPOINTS for a,b in itertools.combinations(METHODS,2)}
    unique_grid(t[P10],['task','metric','K','method'],endpoints,'Formal13 patient profiles (156 required; five-combination tables are invalid)')
    require(len(t[P10])==156,'Formal13 patient profile row count differs')
    require(np.isfinite(t[P10].P10).all(),'Nonfinite patient P10')
    unique_grid(t[P10_PAIR],PAIRKEY,pairkeys,'Formal13 patient pairs (390 required; five-combination tables are invalid)')
    require(np.isfinite(t[P10_PAIR][['mean_difference','P10_difference']]).all().all(),'Nonfinite Formal13 patient pair evidence')
    unique_grid(t[RANK][t[RANK].level.eq('macro')],['task','metric','K','method'],endpoints,'macro ranking')
    unique_grid(t[PAIR][t[PAIR].level.eq('macro')],PAIRKEY,pairkeys,'macro bootstrap pairs')
    unique_grid(t[SLIDE][t[SLIDE].family.eq('macro')],PAIRKEY,pairkeys,'macro slide evidence')
    validate_metric_choice(p)
    for name in (SLIDE_RANK,SLIDE_SUM):
        unique_grid(t[name],['task','metric','K'],{(task,m,k) for task in TASKS for m,k in ENDPOINTS},name)
    unique_grid(t[DC],['task','metric','K'],{(task,m,k) for task in TASKS for m in METRICS for k in range(1,11)},DC)
    unique_grid(t[DR],['task','metric','K','method'],{(task,m,k,method) for task in TASKS for m in METRICS for k in range(1,11) for method in METHODS},DR)
    unique_grid(t[DEPTH],['task','metric','method_A','method_B'],{(task,m,A,B) for task in TASKS for m in METRICS for A,B in itertools.combinations(METHODS,2)},DEPTH)
    for row in t[DEPTH].to_dict('records'):
        seq=json.loads(row['sign_sequence'])
        require(len(seq)==10 and set(seq)<={-1,0,1},'Invalid all-depth signs')
        require(isinstance(row['any_direction_reversal'],(bool,np.bool_)),'Invalid depth reversal flag')
        require(has_reversal(seq)==bool(row['any_direction_reversal']),'Depth reversal mismatch')


def preflight(manifest):
    """Resolve the thirteen required inputs for corrected Formal13 profiles."""
    manifest=Path(manifest).resolve();mapping=json.loads(manifest.read_text())
    require(isinstance(mapping,dict) and set(mapping)==set(LOGICALS),'Manifest must map exactly the thirteen Native Profile input names to paths')
    require(all(isinstance(v,str) and v for v in mapping.values()),'Input paths must be nonempty strings')
    paths={n:(manifest.parent/Path(mapping[n])).resolve() for n in LOGICALS}
    require(all(p.is_file() for p in paths.values()),'Required numerical input file is missing')
    watched={str(manifest):sha(manifest)};records=[];schemas={}
    for name,path in paths.items():
        digest=sha(path);watched[str(path)]=digest
        records.append(dict(logical_name=name,canonical_path=str(path),SHA256=digest))
        if name in SCHEMA:
            columns=list(pd.read_csv(path,nrows=0).columns)
            require(set(SCHEMA[name])<=set(columns),'Missing required columns: '+name)
            schemas[name]=dict(required_columns=SCHEMA[name],available_columns=columns)
    bootstrap=validate_npz(paths[BOOT],watched[str(paths[PATIENT])])
    resolved=Resolved(records,watched,schemas,bootstrap)
    validate_tables(load_tables(resolved));unchanged(resolved)
    return resolved


def generate(resolved,output):
    """Stage all six validated outputs, then publish into an absent directory."""
    output=Path(output).resolve();require(not output.exists(),'Output directory exists; refusing overwrite')
    tables=load_tables(resolved);validate_tables(tables)
    raw,summary,checks=calculate_profiles(resolved,tables)
    definitions=profile_definitions(resolved,raw,summary)
    again,summary_again,checks_again=calculate_profiles(resolved,tables)
    pd.testing.assert_frame_equal(raw,again,check_exact=True);pd.testing.assert_frame_equal(summary,summary_again,check_exact=True)
    require(checks==checks_again,'Deterministic repeat differs');unchanged(resolved)
    with tempfile.TemporaryDirectory(prefix='native-profiles-') as temporary:
        stage=Path(temporary)
        json_write(stage/OUTPUT_NAMES[0],resolved.document())
        write_csv_checked(raw,stage/OUTPUT_NAMES[1]);write_csv_checked(summary,stage/OUTPUT_NAMES[2])
        json_write(stage/OUTPUT_NAMES[3],definitions)
        log=['NATIVE RELIABILITY PROFILES: PASS','Five conceptual dimensions; seven separate native indicators; no composite score.',
            'Thirteen patient P10 endpoints; all 2000 saved bootstrap ranks; no upstream rerun or new resampling.',
            'Secondary macro/class reversal denominator includes neutral/tied cases.',summary.to_string(index=False)]
        (stage/OUTPUT_NAMES[5]).write_text('\n'.join(log)+'\n')
        audit=dict(status='PASS',**checks,output_rows=dict(endpoint_raw=len(raw),task_summary=len(summary)),
            deterministic_repeat_exact='PASS',full_precision_comma_delimited_CSV_round_trip='PASS',
            protected_sha256=resolved.watched,source_sha256={r['canonical_path']:r['SHA256'] for r in resolved.records},
            code_sha256=sha(__file__),input_sources_unchanged=True,
            output_sha256={n:sha(stage/n) for n in OUTPUT_NAMES if (stage/n).exists()})
        json_write(stage/OUTPUT_NAMES[4],audit);unchanged(resolved)
        output.mkdir(parents=True,exist_ok=False)
        for name in OUTPUT_NAMES:
            with (output/name).open('xb') as handle:handle.write((stage/name).read_bytes())
    unchanged(resolved)
    print('NATIVE RELIABILITY PROFILES PASS:',len(raw),'raw rows;',len(summary),'task/method rows;',output)
    return audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs-json',type=Path,required=True);parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();output=args.output_dir.resolve()
    require(not output.exists(),'Output directory exists; refusing overwrite')
    generate(preflight(args.inputs_json),output)


if __name__=='__main__':main()
