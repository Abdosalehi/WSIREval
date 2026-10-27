"""Analyze patient-resampling ranking stability and null calibration."""
import argparse
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import sys
import time
for _option in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_option]='1'
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from statistical_analysis.primary_inference.inference import load_design, DEFAULT_DESIGN

METHODS=['HSHR','RetCCL','RetCCL-R','SISH','SISH-R','Yottixel']


PAIRS=list(combinations(range(6),2))


CLASSES={'site':{'Uterus':562,'Cervix':269,'Ovary':106},'diagnosis':{'UCEC':505,'UCS':57,'CESC':269,'OV':106}}


STRATA=['Uterus','Cervix/CESC','Ovary/OV','UCEC','UCS']


CANONICAL={'Uterus':'Uterus','Cervix':'Cervix/CESC','CESC':'Cervix/CESC','Ovary':'Ovary/OV','OV':'Ovary/OV','UCEC':'UCEC','UCS':'UCS'}


ENDPOINTS=[('Top-1 accuracy','Hit',1)]+[(m,m,k) for k in [3,5,10] for m in ['NDCG','mAP','MRR','mMV']]


ALL_DEPTH=[(m,k) for m in ['NDCG','mAP','MRR','mMV'] for k in range(1,11)]


SOURCES=ALL_DEPTH+[('Hit',1)]


FORMAL_INDICES=[SOURCES.index((s,k)) for _,s,k in ENDPOINTS]


GROUPS=[dict(level='macro',task=t,**{'class':'Macro'}) for t in CLASSES]+[dict(level='class',task=t,**{'class':c}) for t,cs in CLASSES.items() for c in cs]


TOL=1e-12


B=2000


BOOT_SEED=2026091702


N_NULL=500


SYNTHETIC_SEED=2026091902


SMOKE_NULL_PER_TASK=5


SMOKE_B=32


CHECK_REPLICATES=np.array([0,1,2,7,31,99,999,1999])


MODEL={'sigma_patient':1.0,'sigma_method':0.65,
       'mu':{'Uterus':.3,'Cervix':-.2,'Ovary':.1,'UCEC':.35,'UCS':-.3,'CESC':-.2,'OV':.1},
       'transformation':'logistic(mu_class + shared patient Normal(0,1.0) + method Normal(0,0.65))',
       'meaning':'Normal parameters are standard deviations. All methods use identical population parameters. Procedural exchangeable null, not fitted to real scores.'}


RANK_RULE='Sort scores descending; start each tie group at its highest score and include subsequent scores only while group_max-score<=1e-12 (rtol=0); assign average positions. Avoids nontransitive tolerance chaining; independent of names/input order. Pairwise tolerance remains applied directly, so near-boundary cross-group pairs can still be pairwise ties.'


OUTPUT_NAMES=['ranking_stability.csv','pairwise_bootstrap_stability.csv','ranking_bootstrap_replicates.npz','ranking_stability_validation.json','ranking_stability_run.log']


def require(condition,message):
    if not condition:raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def json_safe(obj):
    if isinstance(obj,dict):return {str(k):json_safe(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [json_safe(v) for v in obj]
    if isinstance(obj,np.ndarray):return json_safe(obj.tolist())
    if isinstance(obj,np.generic):return json_safe(obj.item())
    if isinstance(obj,float) and not np.isfinite(obj):return None
    return obj


def write_json(path,obj):
    Path(path).write_text(json.dumps(json_safe(obj),indent=2,allow_nan=False)+'\n')


@dataclass
class Frozen:
    arrays: dict
    patient_ids: dict
    indices: dict
    primary_inference_table: pd.DataFrame
    watched: dict
    patient_hash: str
    index_hash: str
    index_metadata: dict


def load_patient_arrays(path):
    d=pd.read_csv(path,float_precision='round_trip',dtype={'patient_id':str})
    metrics=['Hit','Precision','Recall','mAP','MRR','NDCG','F1','mMV']
    required=['task','class','method','patient_id','K',*metrics]
    require(set(required)<=set(d),'Patient schema missing')
    require(not d[required].isna().any().any(),'Missing patient values')
    require(not d.duplicated(['task','method','patient_id','K']).any(),'Duplicate patient rows')
    require(set(d.task)==set(CLASSES) and set(d.method)==set(METHODS),'Unexpected tasks/methods')
    require((d.groupby(['task','patient_id'])['class'].nunique()==1).all(),'Multiple classes per patient')
    v=d[metrics].to_numpy()
    require(np.isfinite(v).all() and ((v>=0)&(v<=1)).all(),'Invalid scores')
    k1=d[d.K==1]
    require(all(np.array_equal(k1.Hit.to_numpy().view('uint64'),k1[m].to_numpy().view('uint64')) for m in ['Precision','mAP','MRR','NDCG','mMV']),'K1 structural identity failed')
    arrays,ids={},{}
    for task,classes in CLASSES.items():
        task_data=d[d.task==task]
        require(task_data.patient_id.nunique()==937 and set(task_data['class'])==set(classes),'Task cohort mismatch')
        for label,n in classes.items():
            part=task_data[task_data['class']==label]
            patient_ids=sorted(part.patient_id.unique())
            require(len(patient_ids)==n,'Class patient count mismatch')
            expected=pd.MultiIndex.from_product([patient_ids,range(1,11),METHODS],names=['patient_id','K','method'])
            indexed=part.set_index(['patient_id','K','method'])
            require(len(indexed)==len(expected) and indexed.index.difference(expected).empty and expected.difference(indexed.index).empty,'Patient/method/K coverage mismatch')
            aligned=indexed.reindex(expected)
            cube=aligned[metrics].to_numpy().reshape(n,10,6,len(metrics))
            arrays[task,label]=np.stack([cube[:,k-1,:,metrics.index(m)] for m,k in SOURCES],axis=1)
            ids[task,label]=np.asarray(patient_ids)
    require(len(d)==112440,'Unexpected patient row count')
    return arrays,ids


def validate_indices(metadata,index_arrays,saved_ids,expected_ids):
    require(metadata['seed']==BOOT_SEED and metadata['n_resamples']==B and metadata['bit_generator']=='PCG64','Bootstrap seed/count/generator mismatch')
    require([s['stratum'] for s in metadata['strata']]==STRATA,'Wrong canonical strata')
    require(set(index_arrays)==set(STRATA) and set(saved_ids)==set(STRATA),'Five canonical arrays required')
    for i,stratum in enumerate(STRATA):
        keys=[key for key in expected_ids if CANONICAL[key[1]]==stratum]
        require(bool(keys),'Unknown stratum')
        reference=expected_ids[keys[0]]
        require(np.array_equal(reference,np.sort(reference)) and len(np.unique(reference))==len(reference),'Expected patient IDs not unique/sorted')
        require(all(np.array_equal(expected_ids[k],reference) for k in keys),'Shared alias indices require identical sorted patient IDs')
        require(np.array_equal(saved_ids[stratum],reference),'NPZ patient IDs/order mismatch')
        item=metadata['strata'][i]
        require(item['stratum_index']==i and item['n_patients']==len(reference),'Stratum index/count mismatch')
        require(item['ordered_patient_ids']==reference.tolist(),'Metadata patient order mismatch')
        require({(v['task'],v['class']) for v in item['task_classes']}==set(keys),'Task/class mapping mismatch')
        a=index_arrays[stratum]
        require(a.shape==(B,len(reference)) and a.dtype.kind in 'iu','Bootstrap shape/dtype mismatch')
        require((a>=0).all() and (a<len(reference)).all(),'Out-of-range bootstrap index')
    require(set(expected_ids['site','Uterus'])==set(expected_ids['diagnosis','UCEC'])|set(expected_ids['diagnosis','UCS']),'Uterine membership mismatch')
    require(not set(expected_ids['diagnosis','UCEC'])&set(expected_ids['diagnosis','UCS']),'UCEC/UCS overlap')
    # Explicit class-to-array mapping.
    require([CANONICAL[c] for c in CLASSES['site']]==['Uterus','Cervix/CESC','Ovary/OV'],'Site bootstrap mapping mismatch')
    require([CANONICAL[c] for c in CLASSES['diagnosis']]==['UCEC','UCS','Cervix/CESC','Ovary/OV'],'Diagnosis bootstrap mapping mismatch')


def unchanged(frozen):
    require(all(sha(p)==h for p,h in frozen.watched.items()),'Patient input or Primary Inference file changed')


def count_weights(indices,normalize=True):
    """Convert existing sampled indices to frequencies."""
    n=indices.shape[1]
    result=np.zeros(indices.shape,dtype=np.float64)
    np.add.at(result,(np.arange(len(indices))[:,None],indices),1)
    return result/n if normalize else result


def bootstrap_class(values,indices):
    
    result=(count_weights(indices,normalize=False)@values.reshape(len(values),-1))/len(values)
    return result.reshape(len(indices),*values.shape[1:])


def group_scores(classes):
    result=[]
    for group in GROUPS:
        keys=[(group['task'],c) for c in CLASSES[group['task']]] if group['level']=='macro' else [(group['task'],group['class'])]
        result.append(np.mean([classes[key] for key in keys],axis=0))
    return np.stack(result)


def method_scores(frozen,replicates):
    replicates=np.asarray(replicates,dtype=int)
    require(replicates.ndim==1 and len(replicates)>0 and ((replicates>=0)&(replicates<B)).all(),'Invalid selected replicate rows')
    observed=group_scores({k:v.mean(axis=0) for k,v in frozen.arrays.items()})
    classes={k:bootstrap_class(v,frozen.indices[CANONICAL[k[1]]][replicates]) for k,v in frozen.arrays.items()}
    boot=group_scores(classes).transpose(0,2,1,3) # group, source endpoint, replicate, method
    return observed,boot


def verify_primary_inference(observed,frozen):
    positions={(g['level'],g['task'],g['class']):i for i,g in enumerate(GROUPS)}
    endpoints={(m,k):i for i,(m,_,k) in enumerate(ENDPOINTS)}
    max_error=0.;counts={'macro':0,'class':0}
    # Named tuple would rename the reserved 'class' column; use explicit records.
    for r in frozen.primary_inference_table.to_dict('records'):
        level='macro' if r['family']=='macro' else 'class'
        g=positions[level,r['task'],r['class']];e=endpoints[r['metric'],r['K']]
        x=observed[g,e,METHODS.index(r['method_A'])]-observed[g,e,METHODS.index(r['method_B'])]
        err=abs(float(x)-r['mean_diff']);max_error=max(max_error,err)
        require(err<=2e-15,'Observed method scores disagree with Primary Inference mean_diff')
        counts[level]+=1
    require(counts=={'macro':390,'class':1365},'Incomplete Primary Inference observed-score check')
    return dict(cells_checked=counts,maximum_absolute_error=max_error,tolerance=2e-15)


def average_ranks(scores):
    """Higher is better; bounded-span tolerance groups receive average ranks."""
    a=np.asarray(scores,dtype=float)
    require(a.ndim>=1 and np.isfinite(a).all(),'Ranks require finite score vectors')
    n=a.shape[-1];flat=a.reshape(-1,n)
    order=np.argsort(-flat,axis=1,kind='stable');sorted_scores=np.take_along_axis(flat,order,axis=1)
    labels=np.zeros_like(order);anchor=sorted_scores[:,0].copy();current=np.zeros(len(flat),dtype=int)
    for j in range(1,n):
        starts=anchor-sorted_scores[:,j]>TOL
        current+=starts;anchor=np.where(starts,sorted_scores[:,j],anchor);labels[:,j]=current
    ranked=np.zeros_like(sorted_scores)
    for group in range(n):
        mask=labels==group;count=mask.sum(axis=1)
        value=np.divide((mask*np.arange(1,n+1)).sum(axis=1),count,out=np.zeros(len(flat)),where=count>0)
        ranked+=mask*value[:,None]
    out=np.empty_like(ranked);np.put_along_axis(out,order,ranked,axis=1)
    return out.reshape(a.shape)


def top_set(scores):
    a=np.asarray(scores)
    return a>=np.max(a,axis=-1,keepdims=True)-TOL


def kendall_replicates(observed_ranks,bootstrap_ranks):
    """Tau-b coefficient only, vectorized over saved rank vectors. No p-value."""
    obs=np.asarray(observed_ranks);boot=np.asarray(bootstrap_ranks)
    pairs=list(combinations(range(len(obs)),2))
    x=np.array([np.sign(obs[a]-obs[b]) for a,b in pairs])
    y=np.stack([np.sign(boot[...,a]-boot[...,b]) for a,b in pairs],axis=-1)
    denominator=np.sqrt(np.count_nonzero(x)*np.count_nonzero(y,axis=-1))
    return np.divide(np.sum(x*y,axis=-1),denominator,out=np.full(denominator.shape,np.nan),where=denominator>0)


def distribution(values):
    a=np.asarray(values,dtype=float);a=a[np.isfinite(a)]
    if not len(a):return dict(mean=None,median=None,q025=None,q25=None,q75=None,q975=None)
    q=np.quantile(a,[.025,.25,.5,.75,.975],method='linear')
    return dict(mean=float(a.mean()),median=float(q[2]),q025=float(q[0]),q25=float(q[1]),q75=float(q[3]),q975=float(q[4]))


def pairwise_frequencies(observed,bootstrap,a,b):
    d=bootstrap[:,a]-bootstrap[:,b]
    win=float(np.mean(d>TOL));tie=float(np.mean(np.abs(d)<=TOL));loss=float(np.mean(d<-TOL))
    require(abs(win+tie+loss-1)<=1e-15,'Win/tie/loss partition failed')
    delta=float(observed[a]-observed[b])
    direction='A_win' if delta>TOL else 'B_win' if delta<-TOL else 'tie'
    return dict(observed_difference=delta,observed_direction=direction,p_A_win=win,p_tie=tie,p_B_win=loss,
                observed_direction_frequency={'A_win':win,'B_win':loss,'tie':tie}[direction])


def tolerance_bands(differences):
    a=np.abs(np.asarray(differences,dtype=float))
    require(a.size>0 and np.isfinite(a).all(),'Invalid tolerance diagnostic values')
    bands={'abs_le_1e12':a<=TOL,'gt_1e12_le_1e9':(a>TOL)&(a<=1e-9),
           'gt_1e9_le_1e6':(a>1e-9)&(a<=1e-6),'abs_lt_1e6':a<1e-6,'exact_zero':a==0}
    positive=a[(a>0)&(a<1e-6)]
    small=distribution(positive);small.update(minimum=float(positive.min()) if len(positive) else None,maximum=float(positive.max()) if len(positive) else None)
    return dict(total_differences=a.size,counts={k:int(mask.sum()) for k,mask in bands.items()},
                proportions={k:float(mask.mean()) for k,mask in bands.items()},positive_below_1e6=small)


def stability(observed,bootstrap):
    """Summarize formal endpoints only; retain every replicate rank and tau."""
    require(observed.shape==(9,13,6) and bootstrap.shape[:2]==(9,13) and bootstrap.shape[-1]==6,'Formal score dimensions mismatch')
    ranks=average_ranks(bootstrap);obs_ranks=average_ranks(observed)
    taus=np.empty(bootstrap.shape[:3]);rank_rows=[];pair_rows=[];diagnostics=[]
    for gi,g in enumerate(GROUPS):
        for e,(metric,_,k) in enumerate(ENDPOINTS):
            key=dict(**g,metric=metric,K=k,endpoint=f'{metric}@K={k}')
            scores=bootstrap[gi,e];br=ranks[gi,e];obs=observed[gi,e];orr=obs_ranks[gi,e]
            tau=kendall_replicates(orr,br);taus[gi,e]=tau;td=distribution(tau)
            global_fields={f'kendall_tau_{q}':td[q] for q in ['median','q025','q25','q75','q975']}
            global_fields.update(kendall_defined_fraction=float(np.isfinite(tau).mean()),exact_full_ranking_match_frequency=float(np.all(br==orr,axis=1).mean()))
            tops=top_set(scores).mean(axis=0)
            for m,method in enumerate(METHODS):
                rd=distribution(br[:,m])
                rank_rows.append(dict(**key,method=method,observed_score=float(obs[m]),observed_rank=float(orr[m]),
                    bootstrap_mean_rank=rd['mean'],bootstrap_median_rank=rd['median'],
                    **{f'bootstrap_rank_{q}':rd[q] for q in ['q025','q25','q75','q975']},rank_IQR=rd['q75']-rd['q25'],
                    top_set_frequency=float(tops[m]),same_observed_rank_frequency=float((br[:,m]==orr[m]).mean()),**global_fields))
            differences=np.stack([scores[:,a]-scores[:,b] for a,b in PAIRS],axis=1)
            for a,b in PAIRS:
                pair_rows.append(dict(**key,method_A=METHODS[a],method_B=METHODS[b],**pairwise_frequencies(obs,scores,a,b)))
            near=((np.abs(differences)>TOL)&(np.abs(differences)<=1e-9)).sum(axis=0)
            mx=int(near.max());leaders=[dict(method_A=METHODS[a],method_B=METHODS[b],count=int(near[i]),fraction_of_pair_replicates=float(near[i]/len(scores))) for i,(a,b) in enumerate(PAIRS) if near[i]==mx] if mx else []
            diagnostics.append(dict(**key,**tolerance_bands(differences),largest_near_zero_contributors=leaders))
    return pd.DataFrame(rank_rows),pd.DataFrame(pair_rows),obs_ranks,ranks,taus,diagnostics


def synthetic_task(task,rng):
    """All methods exchangeable; patient difficulty shared across the six scores."""
    result={}
    for c,n in CLASSES[task].items():
        u=rng.normal(0,MODEL['sigma_patient'],size=(n,1))
        eps=rng.normal(0,MODEL['sigma_method'],size=(n,6))
        result[c]=expit(MODEL['mu'][c]+u+eps)
    return result


def winner_statistics(observed,bootstrap,selection_rng):
    # Continuous null makes ties negligible; uniform tie selection preserves exchangeability.
    candidates=np.flatnonzero(top_set(observed));winner=int(selection_rng.choice(candidates))
    remaining=np.array([m for m in range(6) if m!=winner])
    runner_candidates=remaining[top_set(observed[remaining])]
    runner=int(selection_rng.choice(runner_candidates))
    competitors=np.array([m for m in range(6) if m!=winner])
    wins=np.array([np.mean(bootstrap[:,winner]-bootstrap[:,m]>TOL) for m in competitors])
    tops=top_set(bootstrap)
    return dict(winner=winner,runnerup=runner,competitors=competitors,selected_winner_top_frequency=float(tops[:,winner].mean()),
                fixed_method_top_frequency=float(tops[:,0].mean()),pairwise_win_frequencies=wins,
                runnerup_win_frequency=float(wins[np.flatnonzero(competitors==runner)[0]]),
                exceeds_80_runnerup=bool(wins[np.flatnonzero(competitors==runner)[0]]>.80),
                exceeds_80_all=bool(np.all(wins>.80)),exceeds_80_competitor_fraction=float(np.mean(wins>.80)),
                observed_top_tie=len(candidates)>1,bootstrap_top_tie_fraction=float((tops.sum(axis=1)>1).mean()))


def null_calibration(indices,n_null,replicates,log=lambda message:None):
    """Synthetic data RNG only."""
    weights={s:count_weights(a[np.asarray(replicates)]) for s,a in indices.items()}
    output={};replicate_arrays={};started=time.perf_counter()
    for ti,task in enumerate(CLASSES):
        records=[];obs_scores=[]
        for i in range(n_null):
            rng=np.random.default_rng(np.random.SeedSequence([SYNTHETIC_SEED,ti,i,0]))
            selector=np.random.default_rng(np.random.SeedSequence([SYNTHETIC_SEED,ti,i,1]))
            synthetic=synthetic_task(task,rng)
            observed=np.mean([a.mean(axis=0) for a in synthetic.values()],axis=0)
            boot=np.mean([weights[CANONICAL[c]]@a for c,a in synthetic.items()],axis=0)
            record=winner_statistics(observed,boot,selector);records.append(record);obs_scores.append(observed)
            if (i+1)%100==0:log(f'Null calibration {task}: {i+1}/{n_null} synthetic datasets')
        def arr(name):return np.array([r[name] for r in records])
        selected=arr('selected_winner_top_frequency');fixed=arr('fixed_method_top_frequency');wins=arr('pairwise_win_frequencies');runner=arr('runnerup_win_frequency')
        output[task]=dict(fixed_method_top_frequency_summary=distribution(fixed),fixed_method_mean_top_frequency=float(fixed.mean()),fixed_method_gap_from_1_over_6=float(fixed.mean()-1/6),
            selected_winner_top_frequency_summary=distribution(selected),selected_winner_optimism_gap_summary=distribution(selected-1/6),
            selected_winner_pairwise_summary=distribution(wins),selected_winner_runnerup_summary=distribution(runner),
            null_selected_winner_exceeds_80_runnerup_rate=float(arr('exceeds_80_runnerup').mean()),
            null_selected_winner_exceeds_80_all_competitors_rate=float(arr('exceeds_80_all').mean()),
            null_selected_winner_exceeds_80_competitor_comparison_rate=float(arr('exceeds_80_competitor_fraction').mean()),
            observed_top_tie_count=int(arr('observed_top_tie').sum()),bootstrap_top_tie_fraction=float(arr('bootstrap_top_tie_fraction').mean()),
            fixed_method_identity=METHODS[0],fixed_method_sanity='Compare descriptively with 1/6 across independent synthetic datasets.',
            selected_winner_id_counts=np.bincount(arr('winner'),minlength=6).tolist())
        for name in ['winner','runnerup','competitors','selected_winner_top_frequency','fixed_method_top_frequency','pairwise_win_frequencies','runnerup_win_frequency']:
            replicate_arrays[f'null_{task}_{name}']=arr(name)
        replicate_arrays[f'null_{task}_observed_scores']=np.asarray(obs_scores)
    return dict(N_NULL=n_null,N_NULL_scope='per task, analyzed separately',synthetic_seed=SYNTHETIC_SEED,model_parameters=MODEL,
        n_bootstrap_replicates=len(replicates),fixed_method_reference=1/6,
        seed_strategy='PCG64 SeedSequence([2026091902,task_index,dataset_index,0]) for synthetic data; final component 1 for uniform observed top/runner-up tie selection',
        selection_rule='Select full-sample empirical winner before measuring bootstrap stability; in numerical ties select uniformly using the separate frozen synthetic selector stream',
        tasks=output,interpretation='Descriptive calibration of post-selection bootstrap optimism.',
        reference_interpretation='1/6 is the fixed-prespecified-method symmetry reference under a continuous exchangeable null.',
        exceedance_interpretation='Strict >0.80 descriptive exceedances after winner selection.',
        runtime_seconds=time.perf_counter()-started),replicate_arrays


def make_payload(observed,boot,obs_ranks,ranks,taus,frozen,replicates,null_arrays=None):
    metadata=dict(schema_version=1,methods=METHODS,groups=GROUPS,
        formal_endpoints=[dict(metric=m,source_metric=s,K=k) for m,s,k in ENDPOINTS],
        all_depth_endpoints=[dict(metric=m,K=k) for m,k in ALL_DEPTH],
        dimensions={'formal_scores':['group','formal_endpoint','bootstrap','method'],'formal_ranks':['group','formal_endpoint','bootstrap','method'],
            'kendall_tau':['group','formal_endpoint','bootstrap'],'all_depth_scores':['group','all_depth_endpoint','bootstrap','method'],
            'observed_scores':['group','formal_endpoint','method'],'observed_ranks':['group','formal_endpoint','method']},
        TOL=TOL,relative_tolerance=0,rank_tie_rule=RANK_RULE,patient_input_sha256=frozen.patient_hash,
        step1_bootstrap_index_sha256=frozen.index_hash,bootstrap_seed=BOOT_SEED,bootstrap_replicate_ids=np.asarray(replicates).tolist(),n_resamples=len(replicates),
        task_macro_strata={t:[CANONICAL[c] for c in cs] for t,cs in CLASSES.items()},canonical_strata=STRATA,
        all_depth_scope='Preparation only for later experiments.',
        calibration_array_dimensions={'observed_scores':['synthetic_dataset','method'],'pairwise_win_frequencies':['synthetic_dataset','five_competitors'],'competitors':['synthetic_dataset','five_competitors'],'scalar_frequencies_and_ids':['synthetic_dataset']})
    payload=dict(observed_scores=observed[:,FORMAL_INDICES],observed_ranks=obs_ranks,
                 formal_scores=boot[:,FORMAL_INDICES],formal_ranks=ranks,kendall_tau=taus,all_depth_scores=boot[:,:40])
    payload.update(null_arrays or {})
    metadata['array_shapes']={k:list(v.shape) for k,v in payload.items()}
    payload['metadata_json']=np.asarray(json.dumps(json_safe(metadata)))
    return payload


def check_selected_references(frozen,observed,boot,replicates):
    # fsum avoids sequential NumPy axis-0 accumulation error at the 2e-15 bound.
    # This is a direct mean of sampled raw patient values.
    reference_classes={}
    for key,values in frozen.arrays.items():
        reference_classes[key]=[]
        for rep in replicates:
            selected=values[frozen.indices[CANONICAL[key[1]]][rep]]
            flat=selected.reshape(len(selected),-1)
            reference_classes[key].append(np.array([math.fsum(flat[:,j])/len(flat) for j in range(flat.shape[1])]).reshape(values.shape[1:]))
    maximum=0.
    for gi,group in enumerate(GROUPS):
        keys=[(group['task'],c) for c in CLASSES[group['task']]] if group['level']=='macro' else [(group['task'],group['class'])]
        for j,rep in enumerate(replicates):
            expected=np.mean([reference_classes[key][j] for key in keys],axis=0)
            err=float(np.max(np.abs(expected-boot[gi,:,j])))
            maximum=max(maximum,err);require(err<=2e-15,'Direct class/stratified macro bootstrap reconstruction failed')
    return dict(n_replicates=len(replicates),replicate_ids=np.asarray(replicates).tolist(),maximum_absolute_error=maximum,tolerance=2e-15,
                reference_arithmetic='math.fsum of the directly indexed patient scores, divided by class size; equal-class average for macro.')


def validate_only(frozen,tests_run,log=print):
    start=time.perf_counter()
    observed,boot=method_scores(frozen,CHECK_REPLICATES)
    references=check_selected_references(frozen,observed,boot,CHECK_REPLICATES)
    consistency=verify_primary_inference(observed[:,FORMAL_INDICES],frozen)
    rank_table,pair_table,obs_ranks,ranks,taus,diagnostic=stability(observed[:,FORMAL_INDICES],boot[:,FORMAL_INDICES])
    require(len(rank_table)==702 and len(pair_table)==1755,'Main endpoint row schema/counts failed')
    require(set(rank_table.K)=={1,3,5,10} and set(rank_table.loc[rank_table.K==1,'metric'])=={'Top-1 accuracy'},'Unexpected main endpoints')
    require(not rank_table.duplicated(['level','task','class','metric','K','method']).any(),'Duplicate ranking row')
    real_seconds=time.perf_counter()-start
    calibration,_=null_calibration(frozen.indices,SMOKE_NULL_PER_TASK,np.arange(SMOKE_B))
    require(calibration['N_NULL']==5 and calibration['n_bootstrap_replicates']==32,'Smoke limit exceeded')
    unchanged(frozen)
    real_est=real_seconds*B/len(CHECK_REPLICATES)
    null_est=calibration['runtime_seconds']*(N_NULL/SMOKE_NULL_PER_TASK)*(B/SMOKE_B)
    report=dict(mode='validate-only',real_replicates_evaluated=len(CHECK_REPLICATES),
        full_analysis_executed=False,final_outputs_written=False,reference_checks=references,primary_inference_consistency=consistency,
        smoke_calibration=calibration,runtime_estimates=dict(real_analysis_seconds=real_est,calibration_seconds=null_est,
            caveat='Linear extrapolation of bounded smoke work; small-matrix/Python overhead and full BLAS efficiency can materially change runtime.'))
    log(f'Bounded real-data checks: {len(CHECK_REPLICATES)} of 2000 saved replicate rows; all 390 macro and 1365 class observed differences match Primary Inference.')
    log(f'Synthetic smoke: {2*SMOKE_NULL_PER_TASK} task datasets total, {SMOKE_B} existing index rows each; final 500-per-task calibration NOT run.')
    log(f'Rough full-run estimates: real calculation {real_est/60:.1f} min; calibration {null_est/60:.1f} min (linear smoke extrapolation).')
    log('VALIDATION PASS')
    return report


def full_run(frozen,output,tests_run):
    """Compute stability for all saved resamples and exchangeable null datasets."""
    require(not Path(output).exists(),'Output directory exists; choose a new --output-dir')
    output=Path(output);output.mkdir(parents=True)
    def log(message):
        print(message,flush=True)
        with (output/'ranking_stability_run.log').open('a') as f:f.write(message+'\n')
    started=time.perf_counter();log('stability')
    try:
        # Bounded reference checks before full computation.
        o,b=method_scores(frozen,CHECK_REPLICATES)
        references=check_selected_references(frozen,o,b,CHECK_REPLICATES)
        consistency=verify_primary_inference(o[:,FORMAL_INDICES],frozen)
        observed,boot=method_scores(frozen,np.arange(B))
        rank_table,pair_table,obs_ranks,ranks,taus,diagnostics=stability(observed[:,FORMAL_INDICES],boot[:,FORMAL_INDICES])
        require(len(rank_table)==702 and len(pair_table)==1755,'Final row counts mismatch')
        require(np.allclose(pair_table[['p_A_win','p_tie','p_B_win']].sum(axis=1),1,rtol=0,atol=1e-15),'Pairwise frequencies not normalized')
        log('Real-data scores and stability complete; computing synthetic selected-winner calibration.')
        calibration,null_arrays=null_calibration(frozen.indices,N_NULL,np.arange(B),log)
        payload=make_payload(observed,boot,obs_ranks,ranks,taus,frozen,np.arange(B),null_arrays)
        unchanged(frozen)
        rank_table.to_csv(output/'ranking_stability.csv',index=False,na_rep='NA')
        pair_table.to_csv(output/'pairwise_bootstrap_stability.csv',index=False,na_rep='NA')
        np.savez_compressed(output/'ranking_bootstrap_replicates.npz',**payload)
        # Verify full persisted arrays, including all 2000 tau values per endpoint.
        with np.load(output/'ranking_bootstrap_replicates.npz',allow_pickle=False) as z:
            require(z['formal_scores'].shape==(9,13,2000,6) and z['formal_ranks'].shape==(9,13,2000,6),'Incomplete formal arrays')
            require(z['kendall_tau'].shape==(9,13,2000) and z['all_depth_scores'].shape==(9,40,2000,6),'Incomplete tau/all-depth arrays')
            require(all(np.array_equal(z[k],v,equal_nan=True) for k,v in payload.items() if k!='metadata_json'),'NPZ arrays changed on write')
        checks={name:True for name in ['primary_inference_input_verified','patient_input_hash','bootstrap_hash_unchanged','five_canonical_strata','exact_ordered_patient_IDs','separate_Uterus_UCEC_UCS_indices','same_patients_across_methods','direct_class_bootstrap_reference','equal_class_macro_reference','primary_inference_observed_effect_consistency','thirteen_formal_endpoints','all_depth_scores_persisted','full_rank_and_tau_arrays_persisted','tie_aware_average_ranks','pairwise_partition','no_new_bootstrap_indices','no_cross_task_leaderboard','inputs_and_primary_inference_unchanged']}
        report=dict(verdict='PASS',mode='full',checks=checks,
            input_sha256=frozen.patient_hash,bootstrap_index_sha256=frozen.index_hash,bootstrap_seed=BOOT_SEED,n_resamples=B,
            frozen_input_files=frozen.watched,groups=GROUPS,formal_endpoint_count=13,ranking_rows=len(rank_table),pairwise_rows=len(pair_table),
            reference_checks=references,primary_inference_consistency=consistency,null_calibration=calibration,
            tolerance_diagnostic=dict(TOL=TOL,rtol=0,endpoints=diagnostics,
                band_labels={'abs_le_1e12':'abs_d <= 1e-12','gt_1e12_le_1e9':'1e-12 < abs_d <= 1e-9','gt_1e9_le_1e6':'1e-9 < abs_d <= 1e-6','abs_lt_1e6':'abs_d < 1e-6','exact_zero':'abs_d == 0'},
                interpretation='Near-zero concentrations indicate possible sensitivity to numerical tie tolerance, not proof of genuine ties. Review reported band sizes.'),
            definitions=dict(rank_ties=RANK_RULE,top_set='score >= max(scores)-1e-12.',
                rank_range='Descriptive 95% bootstrap rank range.',
                same_observed_rank='Exact equality of average rank values; 1.5 versus 1.0 is different. Tie-size changes can lower this frequency while top-set membership/relative position persists.',
                pairwise='Bootstrap win/tie/loss frequencies, not p-values, posterior probabilities or confidence levels.',
                kendall='Vectorized Kendall tau-b coefficient on complete tied ranks; undefined if either ranking is constant, stored NA.',
                full_ranking_match='Exact equality of all six observed and bootstrap average ranks, preserving order and tie groups',
                all_depth='Saved all-depth scores support depth sensitivity'),
            source_sha256={str(Path(__file__).resolve()):sha(__file__)},
            output_sha256={name:sha(output/name) for name in OUTPUT_NAMES[:3]},runtime_seconds=time.perf_counter()-started)
        write_json(output/'ranking_stability_validation.json',report)
        log(f'Ranking stability PASS: 702 method rows, 1755 pairwise rows; full replicate arrays saved. Runtime {report["runtime_seconds"]/60:.2f} min.')
    except Exception as error:
        write_json(output/'ranking_stability_validation.json',dict(verdict='FAIL',error=str(error)))
        log('Ranking stability failed: '+str(error));raise

def load_inputs(patient,index_path,primary_path,design_path=DEFAULT_DESIGN):
    patient,index_path,primary_path,design_path=map(Path,[patient,index_path,primary_path,design_path])
    config=load_design(design_path)
    require(config['methods']==METHODS and config['class_counts']==CLASSES and config['endpoints']==[dict(metric=m,source_metric=s,K=k) for m,s,k in ENDPOINTS], 'Ranking/primary frozen design differs')
    require(config['bootstrap']['n_resamples']==B and config['bootstrap']['seed']==BOOT_SEED and config['bootstrap']['canonical_strata']==STRATA, 'Frozen bootstrap design differs')
    watched={str(path.resolve()):sha(path) for path in [patient,index_path,primary_path,design_path,Path(__file__)]}
    ph=watched[str(patient.resolve())];ih=watched[str(index_path.resolve())]
    arrays,ids=load_patient_arrays(patient)
    with np.load(index_path,allow_pickle=False) as z:
        expected={'metadata_json'}|{f'{prefix}_{i}' for i in range(5) for prefix in ['indices','patient_ids']}
        require(set(z.files)==expected,'Unexpected bootstrap archive schema')
        meta=json.loads(str(z['metadata_json']))
        indices={s:z[f'indices_{i}'].copy() for i,s in enumerate(STRATA)}
        saved_ids={s:z[f'patient_ids_{i}'].copy() for i,s in enumerate(STRATA)}
    require(meta['input_sha256']==ph,'Bootstrap metadata input hash mismatch')
    validate_indices(meta,indices,saved_ids,ids)
    table=pd.read_csv(primary_path,float_precision='round_trip',dtype={'n_sign_patterns':str})
    keys=['family','task','class','metric','K','method_A','method_B']
    require(set(keys+['mean_diff'])<=set(table),'Primary table schema missing')
    require(not table.duplicated(keys).any() and np.isfinite(table.mean_diff.to_numpy()).all(),'Duplicate/invalid primary effects')
    require(table.family.value_counts().to_dict()=={'per_class':1365,'macro':390},'Primary Inference family sizes mismatch')
    expected={(family,task,label,m,k,METHODS[a],METHODS[b])
              for family in ('macro','per_class') for task,classes in CLASSES.items()
              for label in (['Macro'] if family=='macro' else classes)
              for m,_,k in ENDPOINTS for a,b in PAIRS}
    require(set(table[keys].itertuples(index=False,name=None))==expected,'Primary effect key coverage differs')
    return Frozen(arrays,ids,indices,table,watched,ph,ih,meta)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True,type=Path,help='patient_level_metrics.csv')
    parser.add_argument('--bootstrap-indices',required=True,type=Path,help='Existing primary_bootstrap_indices.npz')
    parser.add_argument('--primary-inference',required=True,type=Path,help='Primary Inference CSV; observed effects checked, p-values unused')
    parser.add_argument('--design',type=Path,default=DEFAULT_DESIGN)
    parser.add_argument('--output-dir',required=True,type=Path,help='New output directory, for example results/ranking_stability_results')
    args=parser.parse_args()
    try:
        require(not args.output_dir.exists(),'Output directory exists; choose a new directory')
        frozen=load_inputs(args.input,args.bootstrap_indices,args.primary_inference,args.design)
        with threadpool_limits(limits=1):full_run(frozen,args.output_dir,0)
    except (ValueError,OSError) as error:parser.error(str(error))


if __name__=='__main__':main()
