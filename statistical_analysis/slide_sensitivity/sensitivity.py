"""Evaluate retrieval sensitivity to one-slide-per-patient selection."""
import os
for _thread_option in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_thread_option]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from statistical_analysis.primary_inference import inference as s1
from statistical_analysis.ranking_stability import stability as s2

METHODS=tuple(s1.METHODS)
TASKS=tuple(s1.CLASSES)
CLASSES=s1.CLASSES
ENDPOINTS=tuple(s1.ENDPOINTS)
TOL=1e-12
N_SELECTIONS=1000
STEP5_SELECTION_SEED=2026092005
PERMUTATIONS=100000
FAMILY_SIZES={'macro':390,'per_class':1365}
MAX_HOURS=24.
DEFAULT_WORKERS=min(4,os.cpu_count() or 1)
OUTPUT_NAMES=('effect_conclusion_sensitivity.csv','ranking_sensitivity.csv','slide_sensitivity_summary.csv',
              'selection_replicates.npz','slide_sensitivity_validation.json','slide_sensitivity_run.log')
require=s1.require
sha=s1.sha
average_ranks=s2.average_ranks
permutation=s1.permutation
bh=s1.bh


def safe(value):
    if isinstance(value,dict):return {str(k):safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)):return [safe(v) for v in value]
    if isinstance(value,np.integer):return int(value)
    if isinstance(value,np.bool_):return bool(value)
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else None
    return value


def json_write(path,value):Path(path).write_text(json.dumps(safe(value),indent=2,allow_nan=False)+'\n')


def verify_hash(path,expected):require(sha(path)==expected,'Input/source hash mismatch: '+str(path))


def query_structure(frame,expected_totals=True):
    required=['task','method','query','patient_id','class','K',*s1.METRICS]
    require(set(required)<=set(frame),'Missing query columns')
    require(not frame[required].isna().any().any(),'Missing query data')
    require(not frame.duplicated(['task','method','query','K']).any(),'Duplicate task/method/query/K rows')
    require(set(frame.task)==set(TASKS) and set(frame.method)==set(METHODS) and set(frame.K)==set(range(1,11)),'Query task/method/depth grid differs')
    require(frame.groupby('query').patient_id.nunique().eq(1).all(),'Query maps to more than one patient')
    require(frame.groupby(['task','patient_id'])['class'].nunique().eq(1).all(),'Patient has multiple classes within task')
    values=frame[s1.METRICS].to_numpy();require(np.isfinite(values).all() and ((values>=0)&(values<=1)).all(),'Invalid query metric scores')
    query_map=frame[['query','patient_id']].drop_duplicates().sort_values('query')
    queries=query_map['query'].to_numpy(str);patients=np.asarray(sorted(query_map.patient_id.unique()),dtype=str)
    expected=set(zip(query_map['query'],query_map.patient_id))
    # Stronger than per-patient checks: exact global query/patient sets in every
    # task × method × K cell imply identical per-patient slide choices everywhere.
    for task in TASKS:
        for method in METHODS:
            for k in range(1,11):
                part=frame[(frame.task==task)&(frame.method==method)&(frame.K==k)]
                require(len(part)==len(queries) and set(zip(part['query'],part.patient_id))==expected,
                        f'Query identity differs: {task}/{method}/K{k}; complete query/patient sets must match')
    first=frame[frame.K==1]
    for metric in ('Precision','NDCG','mAP','MRR','mMV'):
        require(np.array_equal(first.Hit.to_numpy(),first[metric].to_numpy()),'K1 structural identity failed')
    q_to_p=query_map.patient_id.to_numpy(str)
    choices=[np.flatnonzero(q_to_p==p) for p in patients]
    counts=np.array(list(map(len,choices)))
    totals=dict(total_patients=len(patients),total_queries=len(queries),single_slide_patients=int((counts==1).sum()),
                multi_slide_patients=int((counts>1).sum()),maximum_slides_per_patient=int(counts.max()))
    if expected_totals:
        require(totals==dict(total_patients=937,total_queries=1043,single_slide_patients=872,multi_slide_patients=65,maximum_slides_per_patient=8),'Study cohort multiplicities differ')
    labels={};class_audit=[]
    for task in TASKS:
        patient_classes=frame[frame.task==task][['patient_id','class']].drop_duplicates().set_index('patient_id')['class']
        labels[task]=patient_classes.reindex(patients).to_numpy(str)
        require(set(labels[task])==set(CLASSES[task]),'Class labels differ')
        for cls,n in CLASSES[task].items():
            mask=labels[task]==cls;ns=counts[mask]
            if expected_totals:require(len(ns)==n,'Class patient count differs')
            class_audit.append(dict(task=task,**{'class':cls},patients=len(ns),queries_slides=int(ns.sum()),
                n_patients_more_than_one_slide=int((ns>1).sum()),percent_patients_more_than_one_slide=100*float((ns>1).mean()),maximum_slides_per_patient=int(ns.max())))
    indexed=frame.set_index(['task','method','K','query'])
    scores=np.empty((2,len(queries),13,6))
    for ti,task in enumerate(TASKS):
        for e,(_,source,k) in enumerate(ENDPOINTS):
            for j,method in enumerate(METHODS):
                keys=pd.MultiIndex.from_product([[task],[method],[k],queries],names=indexed.index.names)
                scores[ti,:,e,j]=indexed.reindex(keys)[source].to_numpy()
    require(np.isfinite(scores).all(),'Query tensor alignment failed')
    return queries,patients,choices,labels,scores,dict(totals=totals,classes=class_audit,query_sets_identical=True,K1_structural_identity=True)


def selections(choices,count=N_SELECTIONS,seed=STEP5_SELECTION_SEED):
    require(count>0 and all(len(c)>0 for c in choices),'Empty selection design')
    matrix=np.empty((count,len(choices)),dtype=np.int32)
    for p,available in enumerate(choices):
        available=np.asarray(available,dtype=np.int32)
        if len(available)==1:matrix[:,p]=available[0]
        else:
            rng=np.random.default_rng(np.random.SeedSequence([seed,p]))
            matrix[:,p]=available[rng.integers(0,len(available),size=count)]
        require(np.isin(matrix[:,p],available).all(),'Selected query not owned by patient')
    return matrix


@dataclass
class Design:
    queries: np.ndarray
    patients: np.ndarray
    choices: list
    labels: dict
    scores: np.ndarray
    groups: list
    weights: list
    hypothesis: pd.DataFrame
    hyp_group: np.ndarray
    hyp_endpoint: np.ndarray
    hyp_A: np.ndarray
    hyp_B: np.ndarray
    full_macro_scores: np.ndarray
    full_macro_ranks: np.ndarray
    watched: dict
    audit: dict
    identity: dict
    query_path: str


def unchanged(design):
    for p,h in design.watched.items():verify_hash(p,h)


def selected_scores(design,selection_rows,batch_size=8):
    require(batch_size>0,'Invalid selection batch size')
    out=np.empty((len(selection_rows),len(design.groups),13,6))
    for start in range(0,len(selection_rows),batch_size):
        take=selection_rows[start:start+batch_size]
        for gi,((ti,pos),w) in enumerate(zip(design.groups,design.weights)):
            # One shared query-index matrix drives all tasks/methods/endpoints.
            x=design.scores[ti,take[:,pos],:,:]
            # Fixed per-selection contraction keeps outer batching bit-invariant.
            for r,values in enumerate(x):out[start+r,gi]=np.einsum('p,pem->em',w,values)
    return out


def effect_array(design,scores):return scores[:,design.hyp_group,design.hyp_endpoint,design.hyp_A]-scores[:,design.hyp_group,design.hyp_endpoint,design.hyp_B]


def direction(effect):return np.where(np.asarray(effect)>TOL,1,np.where(np.asarray(effect)<-TOL,-1,0))


def conclusion_states(effect,q):
    require(np.asarray(effect).shape==np.asarray(q).shape,'Effect/q shapes differ')
    return np.where(np.asarray(q)<=.05,direction(effect),0).astype(np.int8)


def state_name(code):return {1:'A_better_detected',-1:'B_better_detected',0:'no_statistically_detected_difference'}[int(code)]


def adjust_families(pvalues,families,expected=FAMILY_SIZES):
    p=np.asarray(pvalues,dtype=float);families=np.asarray(families)
    require(p.ndim==2 and p.shape[1]==len(families) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'Invalid selection p-value matrix')
    require({f:int((families==f).sum()) for f in np.unique(families)}==expected,'BH family sizes must be 390/1365')
    q=np.empty_like(p)
    for row in range(len(p)):
        for family in expected:
            mask=families==family;q[row,mask]=bh(p[row,mask])
    return q


def _inference_job(job):
    index,d,weights=job
    # Primary Inference uses 4096-row permutation batches.
    # Its sign RNG stream is independent of selection batching and worker count.
    with threadpool_limits(limits=1):
        result=permutation(d,weights,index,count=PERMUTATIONS,batch=s1.BATCH)
    return index,result['p_permutation'],result['n_extreme'],result['n_informative'],result['exact_test']


def inference_jobs(design,selected):
    for index in range(len(design.hypothesis)):
        gi=design.hyp_group[index];ti,pos=design.groups[gi]
        e,a,b=design.hyp_endpoint[index],design.hyp_A[index],design.hyp_B[index]
        q=selected[pos]
        d=design.scores[ti,q,e,a]-design.scores[ti,q,e,b]
        yield index,d,design.weights[gi]


def inference_selection(design,selected,executor=None):
    jobs=inference_jobs(design,selected)
    results=map(_inference_job,jobs) if executor is None else executor.map(_inference_job,jobs,chunksize=4)
    p=np.empty(1755);extreme=np.empty(1755,dtype=np.int32);informative=np.empty(1755,dtype=np.int16);exact=np.empty(1755,dtype=bool)
    for index,pv,ex,n,flag in results:p[index]=pv;extreme[index]=ex;informative[index]=n;exact[index]=flag
    return p,dict(n_extreme=extreme,n_informative=informative,exact_test=exact)


def ranking_summary(design,scores):
    # Scores are selection, group, endpoint, method; first two groups are task macro.
    macro=scores[:,:2];ranks=average_ranks(macro);records=[]
    for ti,task in enumerate(TASKS):
        for e,(metric,_,k) in enumerate(ENDPOINTS):
            full_rank=design.full_macro_ranks[ti,e];full_score=design.full_macro_scores[ti,e]
            top=s2.top_set(full_score);chosen_top=s2.top_set(macro[:,ti,e])
            tau=s2.kendall_replicates(full_rank,ranks[:,ti,e]);valid=np.isfinite(tau)
            quantiles=np.quantile(tau[valid],[.5,.025,.975]) if valid.any() else [np.nan]*3
            # A tied baseline top set is retained only when ALL its members remain top.
            retained=np.all(chosen_top[:,top],axis=1)
            order=[[METHODS[j] for j in range(6) if full_rank[j]==v] for v in sorted(set(full_rank))]
            row=dict(task=task,level='macro',metric=metric,K=k,endpoint=f'{metric}@K={k}',
                frozen_top_set=json.dumps([METHODS[j] for j in np.flatnonzero(top)]),frozen_order=json.dumps(order),
                top_set_exact_match_frequency=float(np.all(chosen_top==top,axis=1).mean()),
                frozen_top_method_retained_frequency=float(retained.mean()),exact_order_match_frequency=float(np.all(ranks[:,ti,e]==full_rank,axis=1).mean()),
                kendall_tau_median=quantiles[0],kendall_tau_q025=quantiles[1],kendall_tau_q975=quantiles[2],
                kendall_defined_fraction=float(valid.mean()),n_kendall_defined=int(valid.sum()),n_selections=len(scores))
            for j,method in enumerate(METHODS):row[f'rank_change_frequency_{method}']=float((ranks[:,ti,e,j]!=full_rank[j]).mean())
            records.append(row)
    return pd.DataFrame(records),ranks


def effect_summary(design,effects,qvalues):
    full=design.hypothesis
    baseline=full.mean_diff.to_numpy();base_state=conclusion_states(baseline,full.p_BH.to_numpy())
    states=conclusion_states(effects,qvalues);records=[]
    for h,row in enumerate(full.to_dict('records')):
        effect=effects[:,h];shift=effect-baseline[h];sign=direction(effect);full_sign=direction(baseline[h])
        qe=np.quantile(effect,[.025,.5,.975]);qs=np.quantile(shift,[.025,.5,.975])
        record={k:row[k] for k in ('hypothesis_index','family','task','level','class','metric','K','endpoint','method_A','method_B')}
        record.update(full_effect=baseline[h],full_p_bh=row['p_BH'],full_conclusion_state=state_name(base_state[h]),
            mean_selected_effect=float(effect.mean()),median_selected_effect=qe[1],q025_selected_effect=qe[0],q975_selected_effect=qe[2],
            mean_effect_shift=float(shift.mean()),median_effect_shift=qs[1],q025_effect_shift=qs[0],q975_effect_shift=qs[2],
            p95_absolute_effect_shift=float(np.quantile(np.abs(shift),.95)),max_absolute_effect_shift=float(np.abs(shift).max()),
            same_direction_frequency=float(((sign==full_sign)&(sign!=0)).mean()),
            opposite_direction_frequency=float(((sign==-full_sign)&(sign!=0)&(full_sign!=0)).mean()),tie_frequency=float((sign==0).mean()),
            # When the baseline effect is zero, a nonzero selected effect is neither
            # same nor opposite direction. Report this case explicitly.
            nonzero_from_frozen_tie_frequency=float(((sign!=0)&(full_sign==0)).mean()),
            conclusion_match_frequency=float((states[:,h]==base_state[h]).mean()),
            A_better_detected_frequency=float((states[:,h]==1).mean()),B_better_detected_frequency=float((states[:,h]==-1).mean()),
            no_difference_frequency=float((states[:,h]==0).mean()),
            opposite_significant_conclusion_frequency=float(((states[:,h]==-base_state[h])&(base_state[h]!=0)).mean()),
            n_selections=len(effects),monte_carlo_effect_deviation=float(effect.mean()-baseline[h]))
        records.append(record)
    return pd.DataFrame(records),states


def compact_summary(effect_table,ranking):
    rows=[]
    for task in TASKS:
        for metric,_,k in ENDPOINTS:
            part=effect_table[(effect_table.family=='macro')&(effect_table.task==task)&(effect_table.metric==metric)&(effect_table.K==k)]
            require(len(part)==15,'Macro summary must contain all 15 pairs')
            rank=ranking[(ranking.task==task)&(ranking.metric==metric)&(ranking.K==k)].iloc[0]
            row=dict(task=task,metric=metric,K=k,endpoint=f'{metric}@K={k}',
                median_p95_absolute_effect_shift=float(part.p95_absolute_effect_shift.median()),
                min_p95_absolute_effect_shift=float(part.p95_absolute_effect_shift.min()),max_p95_absolute_effect_shift=float(part.p95_absolute_effect_shift.max()),
                median_conclusion_match_frequency=float(part.conclusion_match_frequency.median()),minimum_conclusion_match_frequency=float(part.conclusion_match_frequency.min()),
                n_pairs_ever_changing_effect_direction=int((part.opposite_direction_frequency>0).sum()),
                n_pairs_ever_changing_inferential_conclusion=int((part.conclusion_match_frequency<1).sum()))
            for col in ('top_set_exact_match_frequency','frozen_top_method_retained_frequency','exact_order_match_frequency','kendall_tau_median'):row[col]=rank[col]
            rows.append(row)
    return pd.DataFrame(rows)


def benchmark(design,workers,batch_size,log=print):
    require(workers>=1 and batch_size>=1,'Invalid execution options')
    start=time.perf_counter();matrix=selections(design.choices,N_SELECTIONS)
    selection_seconds=time.perf_counter()-start
    require(np.array_equal(matrix,selections(design.choices,N_SELECTIONS)),'1000-selection matrix not deterministic')
    fixture=matrix[:8]
    start=time.perf_counter();scores=selected_scores(design,fixture,batch_size);effects=effect_array(design,scores)
    ranking_summary(design,scores);effect_rank_seconds=time.perf_counter()-start
    require(np.array_equal(scores,selected_scores(design,fixture,1)),'Selection batch size changes scores')
    log('Runtime benchmark: one selected dataset, all 390 macro + 1365 class hypotheses, 100000 Monte Carlo permutations when required; conditional slide selection without patient bootstrap.',flush=True)
    start=time.perf_counter()
    if workers==1:p,details=inference_selection(design,matrix[0])
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:p,details=inference_selection(design,matrix[0],pool)
    q=adjust_families(p[None,:],design.hypothesis.family.to_numpy())
    inference_seconds=time.perf_counter()-start
    # Direct real-data agreement and worker-invariance checks for representative
    # exact and MC hypotheses, with the SAME full permutation budget.
    indices=[]
    for value in (True,False):
        where=np.flatnonzero(details['exact_test']==value)
        if len(where):indices.extend(where[[0,-1]].tolist())
    jobs={i:(i,d,w) for i,d,w in inference_jobs(design,matrix[0]) if i in indices}
    for index,job in jobs.items():
        _,d,w=job
        check=permutation(d,w,index,count=PERMUTATIONS,batch=s1.BATCH)
        require(check['p_permutation']==p[index] and check['n_extreme']==details['n_extreme'][index],'Primary Inference/worker agreement failed')
        reverse=permutation(-d,w,index,count=PERMUTATIONS,batch=s1.BATCH)
        require(reverse['p_permutation']==p[index],'A/B reversal changed two-sided p')
    # Estimate changes in cost without running more inference: differences from
    # eight fixture selections provide informative-count/exact-pattern workloads.
    workloads=[]
    for selection in fixture:
        work=0.
        for _,d,w in inference_jobs(design,selection):
            n=int((np.abs(d)>TOL).sum());work+=(2**n if n<=16 else PERMUTATIONS)*max(n,1)
        workloads.append(work)
    ratio=max(workloads)/workloads[0]
    base_projection=inference_seconds*N_SELECTIONS*ratio+effect_rank_seconds*N_SELECTIONS/len(fixture)+selection_seconds
    projected=base_projection*1.25  # runtime projection margin
    return dict(workers=workers,BLAS_threads_per_worker=1,selection_batch=batch_size,
        real_selection_inference_datasets_executed=1,real_effect_rank_fixture_selections=8,
        selection_matrix_shape=list(matrix.shape),selection_seed=STEP5_SELECTION_SEED,
        full_inference_pilot_seconds=inference_seconds,effects_rank_fixture_seconds=effect_rank_seconds,
        projected_effects_rank_1000_seconds=effect_rank_seconds*N_SELECTIONS/len(fixture),
        workload_ratio_from_eight_fixtures=ratio,projection_margin=1.25,projected_full_hours=projected/3600,
        projection_note='Linear extrapolation of one complete selected-dataset inference at requested worker count, adjusted for maximum workload in eight fixtures and 25% review margin; not a runtime guarantee.',
        computational_review='PASS' if projected<=MAX_HOURS*3600 else 'STOP',
        runtime_limit_hours=MAX_HOURS,monte_carlo_permutations=PERMUTATIONS,
        exact_hypotheses_in_pilot=int(details['exact_test'].sum()),MC_hypotheses_in_pilot=int((~details['exact_test']).sum()),
        representative_real_engine_checks=indices,primary_inference_engine_agreement=True,
        reference_workers_one_agrees=True,selection_batch_invariant=True,
        pilot_BH_family_sizes=FAMILY_SIZES,no_BH_across_selections=True,
        baseline_top_retention_tie_rule='All members of a tied baseline top set must remain in the selected top set; exact top-set match also requires the same membership.')


@dataclass
class CompactSelections:
    fixed: np.ndarray  # patient, task, endpoint, method; multi entries unused as fixed
    variable: np.ndarray  # selection, MULTI patient, task, endpoint, method
    variable_patients: np.ndarray
    variable_lookup: np.ndarray
    selection_matrix: np.ndarray


def compact_selections(design,matrix):
    multi=np.array([i for i,c in enumerate(design.choices) if len(c)>1],dtype=int)
    first=np.array([c[0] for c in design.choices])
    fixed=design.scores[:,first].transpose(1,0,2,3).copy()
    variable=design.scores[:,matrix[:,multi]].transpose(1,2,0,3,4).copy()
    lookup=np.full(len(first),-1,dtype=int);lookup[multi]=np.arange(len(multi))
    require(fixed.dtype==variable.dtype==np.float64,'Compact cache must use float64')
    return CompactSelections(fixed,variable,multi,lookup,matrix)


def selected_scores_optimized(design,cache,batch_size=8):
    # Cache weighted singleton terms, and vectorize over selections while retaining
    # the reference patient-addition order. Collapsing fixed terms to one sum would
    # alter float64 accumulation; this inexpensive stage preserves bit identity.
    result=np.zeros((len(cache.selection_matrix),len(design.groups),13,6))
    for gi,((ti,pos),weights) in enumerate(zip(design.groups,design.weights)):
        for patient,weight in zip(pos,weights):
            v=cache.variable_lookup[patient]
            if v<0:
                weighted=weight*cache.fixed[patient,ti]
                result[:,gi]+=weighted
            else:
                for start in range(0,len(result),batch_size):
                    result[start:start+batch_size,gi]+=weight*cache.variable[start:start+batch_size,v,ti]
    return result


def compact_hypothesis(design,cache,index,rows=None):
    gi=design.hyp_group[index];ti,pos=design.groups[gi]
    e,a,b=design.hyp_endpoint[index],design.hyp_A[index],design.hyp_B[index]
    fixed=cache.fixed[pos,ti,e,a]-cache.fixed[pos,ti,e,b]
    variable_positions=np.flatnonzero(cache.variable_lookup[pos]>=0)
    vi=cache.variable_lookup[pos[variable_positions]]
    variable=cache.variable[:,vi,ti,e,a]-cache.variable[:,vi,ti,e,b]
    if rows is not None:variable=variable[np.asarray(rows)]
    return index,fixed,design.weights[gi],variable_positions,variable


def mask_groups(fixed,variable_positions,variable):
    masks=np.broadcast_to(np.abs(fixed)>TOL,(len(variable),len(fixed))).copy()
    masks[:,variable_positions]=np.abs(variable)>TOL
    packed=np.packbits(masks,axis=1,bitorder='little')
    _,inverse,counts=np.unique(packed,axis=0,return_inverse=True,return_counts=True)
    groups=[np.flatnonzero(inverse==i) for i in range(len(counts))]
    return masks,groups,counts


def optimized_permutation_group(index,fixed,weights,variable_positions,variable,column_batch=64):
    require(column_batch>0,'Invalid permutation column batch')
    fixed=np.asarray(fixed,dtype=np.float64);weights=np.asarray(weights,dtype=np.float64)
    variable=np.asarray(variable,dtype=np.float64);variable_positions=np.asarray(variable_positions,dtype=int)
    require(fixed.shape==weights.shape and variable.shape[1]==len(variable_positions),'Compact hypothesis dimensions differ')
    masks,groups,counts=mask_groups(fixed,variable_positions,variable)
    r=len(variable);extreme=np.zeros(r,dtype=np.int64);informative=masks.sum(axis=1);exact=informative<=16
    fallbacks=0;singleton_groups=0;vectorized_columns=0
    for rows in groups:
        mask=masks[rows[0]];filtered=np.flatnonzero(mask);n=len(filtered)
        if len(rows)==1:
            # Use the direct reference path for a single compatible selection.
            singleton_groups+=1;row=int(rows[0]);d=fixed.copy();d[variable_positions]=variable[row]
            reference=permutation(d,weights,index,count=PERMUTATIONS,batch=s1.BATCH)
            extreme[row]=reference['n_extreme'];continue
        filtered_variable=np.isin(filtered,variable_positions)
        F=np.flatnonzero(~filtered_variable);V=np.flatnonzero(filtered_variable)
        variable_columns=np.array([int(np.flatnonzero(variable_positions==filtered[j])[0]) for j in V],dtype=int)
        fixed_weighted=fixed[filtered]*weights[filtered]
        variable_values=variable[np.ix_(rows,variable_columns)]*weights[filtered[V]]
        values=np.broadcast_to(fixed_weighted,(len(rows),n)).copy()
        values[:,V]=variable_values
        # np.sum on each reference-ordered vector reproduces T_obs exactly.
        observed=np.array([float(np.sum(v)) for v in values])
        threshold=np.abs(observed)-TOL
        # Conservative dot-product roundoff envelope covering full and split sums.
        # For a decision in this envelope, recompute the entire reference batch
        # for that column, preserving Primary Inference shape and order.
        bound=8*np.finfo(np.float64).eps*(n+3)*np.abs(values).sum(axis=1)
        used=(1<<n) if n<=16 else PERMUTATIONS
        if n<=16:
            def signs_generator():
                for lo in range(0,used,s1.BATCH):
                    patterns=np.arange(lo,min(lo+s1.BATCH,used),dtype=np.uint64)[:,None]
                    yield ((patterns>>np.arange(n,dtype=np.uint64))&1).astype(np.int8)*2-1
            batches=signs_generator()
        else:
            rng=np.random.default_rng(np.random.SeedSequence([s1.PERM_SEED,index]))
            batches=s1.sign_batches(n,PERMUTATIONS,rng,batch=s1.BATCH)
        for signs in batches:
            fixed_perm=signs[:,F]@fixed_weighted[F] if len(F) else np.zeros(len(signs))
            for start in range(0,len(rows),column_batch):
                stop=min(start+column_batch,len(rows))
                permuted=fixed_perm[:,None]+signs[:,V]@variable_values[start:stop].T
                distances=np.abs(permuted)-threshold[start:stop]
                decisions=distances>=0
                near=np.any(np.abs(distances)<=bound[start:stop],axis=0)
                for local in np.flatnonzero(near):
                    reference=signs@values[start+local]
                    decisions[:,local]=np.abs(reference)>=threshold[start+local]
                    fallbacks+=1
                extreme[rows[start:stop]]+=decisions.sum(axis=0)
        vectorized_columns+=len(rows)
    used=np.where(exact,np.left_shift(np.int64(1),np.minimum(informative,16)),PERMUTATIONS)
    p=np.where(exact,extreme/used,(extreme+1)/(PERMUTATIONS+1))
    return dict(n_informative=informative,exact_test=exact,n_extreme=extreme,p_permutation=p,
                reject=p<=.05,unique_masks=len(groups),largest_mask_group=int(counts.max()),
                singleton_groups=singleton_groups,vectorized_columns=vectorized_columns,roundoff_fallback_columns=fallbacks)


def _optimized_job(job):
    args,column_batch=job
    started=time.perf_counter()
    with threadpool_limits(limits=1):result=optimized_permutation_group(*args,column_batch=column_batch)
    result['measured_job_seconds']=time.perf_counter()-started
    return args[0],result


def optimized_hypotheses(design,cache,indices,workers=1,column_batch=64,rows=None):
    jobs=((compact_hypothesis(design,cache,index,rows),column_batch) for index in indices)
    if workers==1:return dict(map(_optimized_job,jobs))
    with ProcessPoolExecutor(max_workers=workers) as pool:return dict(pool.map(_optimized_job,jobs,chunksize=1))


def inference_matrix_optimized(design,cache,workers):
    # Restore the baseline hypothesis order explicitly; worker completion order
    # must never determine the output columns or the BH family membership.
    indices=range(len(design.hypothesis))
    results=optimized_hypotheses(design,cache,indices,workers=workers)
    return np.stack([results[i]['p_permutation'] for i in indices],axis=1)


def adjust_families_optimized(pvalues,families,expected=FAMILY_SIZES):
    p=np.asarray(pvalues,dtype=np.float64);families=np.asarray(families)
    require(p.ndim==2 and p.shape[1]==len(families) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'Invalid selection p-values')
    require({f:int((families==f).sum()) for f in np.unique(families)}==expected,'BH family size mismatch')
    q=np.empty_like(p)
    for family,n in expected.items():
        mask=families==family;values=p[:,mask]
        order=np.argsort(values,axis=1,kind='stable')
        ordered=np.take_along_axis(values,order,axis=1)
        adjusted=np.minimum.accumulate((ordered*n/np.arange(1,n+1))[:,::-1],axis=1)[:,::-1]
        out=np.empty_like(values);np.put_along_axis(out,order,np.minimum(adjusted,1),axis=1)
        q[:,mask]=out
    return q


def physical_resources():
    available=set(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else set(range(os.cpu_count() or 1))
    cores=set()
    for cpu in available:
        base=Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        if (base/'core_id').exists():cores.add(((base/'physical_package_id').read_text().strip(),(base/'core_id').read_text().strip()))
    mem={}
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):mem['available_bytes']=int(line.split()[1])*1024
    count=len(cores) or 1
    workers=[w for w in (1,2,4,6,8) if w<=count and mem.get('available_bytes',0)>w*512*1024**2]
    return dict(available_physical_cores=count,logical_CPUs_in_affinity=len(available),**mem,benchmarked_workers=workers or [1])


def profile_masks(design,cache):
    rows=[]
    for index,record in enumerate(design.hypothesis.to_dict('records')):
        args=compact_hypothesis(design,cache,index)
        _,groups,counts=mask_groups(args[1],args[3],args[4])
        rows.append(dict(hypothesis_index=index,family=record['family'],task=record['task'],metric=record['metric'],K=record['K'],
                         unique_masks=len(groups),largest_mask_fraction=float(counts.max()/len(cache.selection_matrix)),
                         singleton_selection_fraction=float(counts[counts==1].sum()/len(cache.selection_matrix))))
    table=pd.DataFrame(rows);summary=[]
    for (metric,k),part in table.groupby(['metric','K'],sort=False):
        summary.append(dict(metric=metric,K=int(k),hypotheses=len(part),median_unique_masks=float(part.unique_masks.median()),
            maximum_unique_masks=int(part.unique_masks.max()),median_most_common_mask_fraction=float(part.largest_mask_fraction.median()),
            min_most_common_mask_fraction=float(part.largest_mask_fraction.min()),max_most_common_mask_fraction=float(part.largest_mask_fraction.max())))
    return table,summary


def optimization_review(design,log=print,requested_workers=None):
    started=time.perf_counter();matrix=selections(design.choices,N_SELECTIONS);cache=compact_selections(design,matrix)
    cache_seconds=time.perf_counter()-started
    require(np.array_equal(matrix,selections(design.choices,N_SELECTIONS)),'Selection matrix reproducibility check failed')
    selection_hash=hashlib.sha256(matrix.tobytes()).hexdigest()
    profile,mask_summary=profile_masks(design,cache)
    log('Informative-mask reuse across all 1000 selections: '+json.dumps(mask_summary),flush=True)
    # Diagnose mask reuse, then compare two complete selected datasets
    # and a stratified performance fixture.
    fixture_rows=np.arange(8);small=compact_selections(design,matrix[fixture_rows])
    start=time.perf_counter();reference_scores=selected_scores(design,matrix[fixture_rows]);reference_effects=effect_array(design,reference_scores)
    reference_rank,_=ranking_summary(design,reference_scores);reference_build_seconds=time.perf_counter()-start
    start=time.perf_counter();new_scores=selected_scores_optimized(design,small);new_effects=effect_array(design,new_scores)
    new_rank,_=ranking_summary(design,new_scores);optimized_build_seconds=time.perf_counter()-start
    score_error=float(np.max(np.abs(new_scores-reference_scores)));effect_error=float(np.max(np.abs(new_effects-reference_effects)))
    require(score_error<=1e-15 and effect_error<=1e-15,'Optimized score/effect equivalence failed')
    require(np.array_equal(average_ranks(new_scores),average_ranks(reference_scores)),'Optimized ranks differ')
    pd.testing.assert_frame_equal(reference_rank,new_rank,check_exact=True)
    comparison_rows=np.array([0,7]);reference_p=[];reference_detail=[]
    log('Engine equivalence benchmark: two complete BH families for each of two deterministic selections, full 100000-permutation MC budget.',flush=True)
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=DEFAULT_WORKERS) as pool:
        for r in comparison_rows:
            p,d=inference_selection(design,matrix[r],pool);reference_p.append(p);reference_detail.append(d)
    reference_seconds=time.perf_counter()-start;reference_p=np.array(reference_p)
    optimized=optimized_hypotheses(design,cache,range(1755),workers=DEFAULT_WORKERS,rows=comparison_rows)
    comparisons=0
    for index,r in optimized.items():
        for col,d in enumerate(reference_detail):
            for field in ('n_informative','exact_test','n_extreme'):
                require(r[field][col]==d[field][index],f'Optimized {field} differs at {index}/{col}')
            require(r['p_permutation'][col]==reference_p[col,index],'Optimized raw p differs')
            require(r['reject'][col]==(reference_p[col,index]<=.05),'Optimized raw rejection differs')
            comparisons+=1
    p=np.stack([optimized[i]['p_permutation'] for i in range(1755)],axis=1)
    start=time.perf_counter();ref_q=adjust_families(reference_p,design.hypothesis.family);reference_BH_seconds=time.perf_counter()-start
    start=time.perf_counter();opt_q=adjust_families_optimized(p,design.hypothesis.family);optimized_BH_seconds=time.perf_counter()-start
    require(np.array_equal(ref_q,opt_q) and np.array_equal(ref_q<=.05,opt_q<=.05),'BH values or decisions differ')
    reference_states=conclusion_states(reference_effects[comparison_rows],ref_q)
    require(np.array_equal(reference_states,conclusion_states(new_effects[comparison_rows],opt_q)),'Conclusion states differ')
    # Stratify benchmark by family, task, endpoint metric and mask reuse. Include
    # small/large classes through extrema of mask count in each stratum.
    pilot_indices=[];strata=[]
    for key,part in profile.groupby(['family','task','metric'],sort=False):
        part=part.sort_values(['unique_masks','hypothesis_index']);positions=sorted(set([0,len(part)//2,len(part)-1]))
        ids=part.iloc[positions].hypothesis_index.tolist();pilot_indices+=ids;strata.append((key,part,ids))
    pilot_indices=sorted(set(pilot_indices));pilot_rows=np.arange(16)
    resources=physical_resources();timings=[];first=None;worker_results={}
    # Benchmark a 16-selection fixture.
    for workers in resources['benchmarked_workers']:
        log(f'Optimized performance fixture: {len(pilot_indices)} hypotheses × 16 selections, {workers} physical-core workers.',flush=True)
        start=time.perf_counter();result=optimized_hypotheses(design,cache,pilot_indices,workers=workers,rows=pilot_rows)
        elapsed=time.perf_counter()-start
        if first is None:first=result
        else:
            for i in pilot_indices:
                for key in ('n_informative','exact_test','n_extreme','p_permutation','reject'):
                    require(np.array_equal(first[i][key],result[i][key]),'Worker-count output differs')
        timings.append(dict(workers=workers,seconds=elapsed))
        worker_results[workers]=result
    fastest=min(timings,key=lambda row:row['seconds'])
    require(requested_workers is None or requested_workers in worker_results,'Requested workers must be in the physical-core benchmark set')
    best=fastest if requested_workers is None else next(row for row in timings if row['workers']==requested_workers)
    selected_workers=best['workers']
    # Independent current-engine comparison for every cell in that fixture.
    log('Checking every optimized performance-fixture cell against the current reference engine.',flush=True)
    jobs=[]
    for r in pilot_rows:
        jobs.extend((r,job) for job in inference_jobs(design,matrix[r]) if job[0] in pilot_indices)
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=DEFAULT_WORKERS) as pool:
        reference_results=list(pool.map(_inference_job,(job for _,job in jobs),chunksize=4))
    reference_pilot_seconds=time.perf_counter()-start
    for (row,job),reference in zip(jobs,reference_results):
        i,pv,ex,n,exact=reference;actual=first[i]
        require((pv,ex,n,exact)==(actual['p_permutation'][row],actual['n_extreme'][row],actual['n_informative'][row],actual['exact_test'][row]),'Performance fixture differs from reference')
        comparisons+=1
    # Check all fixture hypotheses at a second column-batch size.
    batched=optimized_hypotheses(design,cache,pilot_indices,workers=selected_workers,column_batch=7,rows=pilot_rows)
    for i in pilot_indices:
        for key in ('n_extreme','p_permutation','exact_test','n_informative'):
            require(np.array_equal(first[i][key],batched[i][key]),'Column batch output differs')
    # Project conservatively from mask growth: stream generation/fixed work scales
    # with distinct masks; variable work scales with selections. Linear scaling
    # of the measured 16-selection optimized time is conservative when reuse grows.
    best_results=worker_results[selected_workers]
    # The fixture uses equal numbers per stratum, while the full hypothesis grid
    # does not. Weight measured per-hypothesis times by actual stratum sizes.
    stratum_projection=[];weighted_cpu_seconds=0.
    for key,part,ids in strata:
        per_hypothesis=float(np.mean([best_results[i]['measured_job_seconds'] for i in ids]))
        weighted_cpu_seconds+=per_hypothesis*len(part)
        stratum_projection.append(dict(family=key[0],task=key[1],metric=key[2],population_hypotheses=len(part),
                                       pilot_hypotheses=ids,mean_job_seconds=per_hypothesis))
    total_measured_cpu_seconds=sum(best_results[i]['measured_job_seconds'] for i in pilot_indices)
    wall_per_cpu_second=best['seconds']/total_measured_cpu_seconds
    projected_permutation_seconds=weighted_cpu_seconds*wall_per_cpu_second*(1000/len(pilot_rows))
    reference_projected_permutation_seconds=reference_seconds/len(comparison_rows)*1000
    start=time.perf_counter();table,_=effect_summary(design,reference_effects[comparison_rows],ref_q);compact_summary(table,reference_rank)
    summary_seconds=time.perf_counter()-start
    reference_projected=(reference_projected_permutation_seconds+reference_build_seconds*125+reference_BH_seconds*500+summary_seconds*500)*1.25
    optimized_projected=(projected_permutation_seconds+optimized_build_seconds*125+optimized_BH_seconds*500+summary_seconds*500+cache_seconds)*1.25
    speedup=reference_projected/optimized_projected
    accepted=optimized_projected<=reference_projected*.8 and optimized_projected<=MAX_HOURS*3600
    return dict(computational_review='PASS' if (optimized_projected if accepted else reference_projected)<=MAX_HOURS*3600 else 'STOP',
      optimization_accepted=accepted,computational_optimization='PASS' if accepted else 'RETAIN REFERENCE',
      acceptance_rule='At least 20% projected runtime reduction (implementation review criterion only), zero numerical discrepancies, and projected runtime <=24 h.',
      resources=resources,fastest_candidate_workers=fastest['workers'],selected_workers=(selected_workers if accepted else DEFAULT_WORKERS),
      selected_execution_engine=('optimized' if accepted else 'reference'),worker_benchmarks=timings,reference_fixture_seconds=reference_pilot_seconds,
      runtime_projection_strata=stratum_projection,wall_seconds_per_summed_worker_second=wall_per_cpu_second,
      equivalence_comparisons=comparisons,complete_BH_family_selections=len(comparison_rows),
      maximum_score_difference=score_error,maximum_effect_difference=effect_error,n_extreme_identical=True,raw_p_identical=True,
      BH_identical=True,significant_BH_identical=True,conclusions_identical=True,ranks_identical=True,worker_count_invariant=True,column_batch_invariant=True,
      selection_matrix_sha256=selection_hash,selection_seed=STEP5_SELECTION_SEED,selection_matrix_shape=list(matrix.shape),
      mask_reuse_by_endpoint=mask_summary,mask_profile_rows=profile.to_dict('records'),
      reference_projected_hours=reference_projected/3600,
      optimized_projected_hours=optimized_projected/3600,speedup=speedup,
      projected_seconds=dict(score_effect_rank=optimized_build_seconds*125,permutation=projected_permutation_seconds,
                             BH=optimized_BH_seconds*500,output_summarization=summary_seconds*500,compact_cache=cache_seconds),
      projection_note='Stratified 16-selection fixture: per-hypothesis times weighted by actual family/task/metric stratum sizes, calibrated to measured worker wall time, then projected to 1000 selections; 25% margin. More mask reuse can improve scaling; hardware contention may worsen it. This projection describes the review fixture.',
      pilot_hypotheses=pilot_indices,pilot_selection_count=16,
      roundoff_fallback_columns=sum(first[i]['roundoff_fallback_columns'] for i in pilot_indices),
      final_analysis_executed=False)


def full_run(design,output,workers,batch_size,review):
    require(review['computational_review']=='PASS','Projected runtime exceeds the 24-hour feasibility limit')
    require(not output.exists(),'Slide sensitivity output already exists')
    matrix=selections(design.choices,N_SELECTIONS)
    started=time.perf_counter()
    if review.get('selected_execution_engine')=='optimized':
        require(review.get('optimization_accepted') is True,'Optimized engine requires passing equivalence/runtime review')
        cache=compact_selections(design,matrix)
        scores=selected_scores_optimized(design,cache,batch_size)
        pvalues=inference_matrix_optimized(design,cache,workers)
        qvalues=adjust_families_optimized(pvalues,design.hypothesis.family.to_numpy())
    else:
        scores=selected_scores(design,matrix,batch_size)
        pvalues=np.empty((N_SELECTIONS,1755))
        pool=ProcessPoolExecutor(max_workers=workers) if workers>1 else None
        try:
            for r,selected in enumerate(matrix):
                pvalues[r],_=inference_selection(design,selected,pool)
                if r%10==0:print(f'Selection {r+1}/{N_SELECTIONS}; elapsed {(time.perf_counter()-started)/3600:.2f} h',flush=True)
        finally:
            if pool:pool.shutdown()
        qvalues=adjust_families(pvalues,design.hypothesis.family.to_numpy())
    effects=effect_array(design,scores)
    ranking,ranks=ranking_summary(design,scores)
    effect_table,states=effect_summary(design,effects,qvalues);summary=compact_summary(effect_table,ranking)
    require((len(effect_table),len(ranking),len(summary))==(1755,26,26),'Slide sensitivity result grids differ')
    unchanged(design);output.mkdir(parents=True,exist_ok=False)
    for name,table in zip(OUTPUT_NAMES[:3],(effect_table,ranking,summary)):
        table.to_csv(output/name,index=False)
        reloaded=pd.read_csv(output/name,float_precision='round_trip')
        for col in table.select_dtypes(include='number'):
            require(np.array_equal(table[col].to_numpy(),reloaded[col].to_numpy(),equal_nan=True),'CSV precision changed')
    metadata=dict(selection_seed=STEP5_SELECTION_SEED,n_selections=N_SELECTIONS,patient_order='lexicographic',query_order='lexicographic global IDs',
      selection_rule='Per-patient independent PCG64 SeedSequence([2026092005,sorted_patient_index]); uniform integer query position; singleton fixed',
      endpoint_order=[dict(metric=m,source_metric=s,K=k) for m,s,k in ENDPOINTS],methods=METHODS,
      effect_axes=['selection','frozen_Step1_hypothesis_index'],macro_rank_axes=['selection','task','endpoint','method'],
      state_codes={'1':'A_better_detected','-1':'B_better_detected','0':'no_statistically_detected_difference'},
      same_selected_query_across_methods_tasks_endpoints=True,per_query_sha256=sha(design.query_path),TOL=TOL,
      permutation_seed=s1.PERM_SEED,permutations=PERMUTATIONS,permutation_inner_batch=s1.BATCH)
    np.savez_compressed(output/OUTPUT_NAMES[3],ordered_patient_ids=design.patients,ordered_query_ids=design.queries,
      query_patient_index=np.array([next(i for i,c in enumerate(design.choices) if q in c) for q in range(len(design.queries))]),
      selected_query_indices=matrix,selected_effects=effects,conclusion_states=states,macro_ranks=ranks,
      p_permutation=pvalues,p_BH=qvalues,metadata_json=np.asarray(json.dumps(safe(metadata))))
    with np.load(output/OUTPUT_NAMES[3],allow_pickle=False) as z:
        require(z['selected_query_indices'].shape==(1000,937) and np.array_equal(z['selected_query_indices'],matrix),'Selection archive roundtrip failed')
    unchanged(design)
    report=dict(verdict='PASS',final_analysis_executed=True,
      artifact_and_cohort_audit=design.audit,expectation_identity=design.identity,runtime_review=review,
      robustness_interpretation='Conditional on fixed cohort and uniform slide-selection scheme; not posterior probability, power, replication probability, or new primary inference.',
      Monte_Carlo_deviation='mean_selected_effect - baseline effect is finite-selection Monte Carlo deviation, not bias.',
      selection_metadata=metadata,no_inner_patient_bootstrap=True,alias_deduplication=False,
      output_sha256={name:sha(output/name) for name in OUTPUT_NAMES[:4]},input_sha256=design.watched,input_files_unchanged=True,
      runtime_seconds=time.perf_counter()-started)
    json_write(output/OUTPUT_NAMES[4],report);json_write(output/OUTPUT_NAMES[5],report)
    print('Slide sensitivity completed: PASS:',output)


def read_primary(path):
    table=pd.read_csv(path,float_precision='round_trip',dtype={'n_sign_patterns':str})
    required=['hypothesis_index','family','task','level','class','metric','source_metric','K','method_A','method_B','n_patients','mean_diff','p_permutation','p_BH','endpoint']
    require(set(required)<=set(table) and not table[required].isna().any().any(),'Missing baseline primary columns/values')
    require(len(table)==1755 and table.family.value_counts().to_dict()==FAMILY_SIZES and table.hypothesis_index.tolist()==list(range(1755)),'Baseline primary order/families differ')
    require(np.isfinite(table[['mean_diff','p_permutation','p_BH']]).all().all(),'Nonfinite baseline primary values')
    require(table[['p_permutation','p_BH']].ge(0).all().all() and table[['p_permutation','p_BH']].le(1).all().all(),'Invalid baseline probabilities')
    for family in FAMILY_SIZES:
        part=table.family==family
        require(np.allclose(bh(table.loc[part,'p_permutation']),table.loc[part,'p_BH'],atol=2e-15,rtol=0),'Baseline complete-family BH differs')
    if 'significant_BH' in table:
        require(table.significant_BH.isin([True,False]).all() and np.array_equal(table.significant_BH,table.p_BH<=.05),'Baseline significance flags differ')
    return table


def read_ranking(path):
    table=pd.read_csv(path,float_precision='round_trip')
    keys=['level','task','class','metric','K','method'];required=keys+['observed_score','observed_rank']
    require(set(required)<=set(table) and not table[required].isna().any().any(),'Missing baseline ranking columns/values')
    expected={(g['level'],g['task'],g['class'],metric,k,method) for g in s2.GROUPS for metric,_,k in ENDPOINTS for method in METHODS}
    require(len(table)==702 and not table.duplicated(keys).any() and set(map(tuple,table[keys].to_numpy()))==expected,'Baseline ranking grid differs')
    require(np.isfinite(table[['observed_score','observed_rank']]).all().all() and table.observed_score.between(0,1).all(),'Invalid baseline ranking values')
    for _,part in table.groupby(keys[:-1],sort=False):
        part=part.set_index('method').loc[list(METHODS)]
        require(np.array_equal(average_ranks(part.observed_score.to_numpy()),part.observed_rank.to_numpy()),'Baseline rank tie rule differs')
    return table


def load_design(query,patient,primary,ranking_path,output,design=s1.DEFAULT_DESIGN):
    query,patient,primary,ranking_path,output,design=map(Path,(query,patient,primary,ranking_path,output,design))
    require(not output.exists(),'Slide sensitivity output already exists; choose a new output directory')
    config=s1.load_design(design)
    require(N_SELECTIONS==1000 and STEP5_SELECTION_SEED==2026092005 and PERMUTATIONS==s1.PERMUTATIONS==100000 and TOL==s1.TOL,'Study selection/inference settings differ')
    watched={str(p):sha(p) for p in (query,patient,primary,ranking_path,design,Path(__file__),Path(s1.__file__),Path(s2.__file__))}
    audit=dict(scientific_inputs_explicit=True)
    frame=pd.read_csv(query,float_precision='round_trip',dtype={'query':str,'patient_id':str})
    queries,patients,choices,labels,scores,cohort=query_structure(frame)
    # Compute expectations from per-query scores; patient means provide a validation reference.
    expectation=np.stack([scores[:,c].mean(axis=1) for c in choices],axis=1)
    _,baseline,ids=s1.prepare(patient)  # validation reference only
    patient_error=0.
    for ti,task in enumerate(TASKS):
        for cls in CLASSES[task]:
            pos=np.flatnonzero(labels[task]==cls)
            require(np.array_equal(patients[pos],ids[task,cls]),'Patient order differs from Primary Inference')
            err=float(np.max(np.abs(expectation[ti,pos]-baseline[task,cls])))
            patient_error=max(patient_error,err);require(err<=TOL,'Patient-mean expectation identity failed')
    groups=[];weights=[];gkeys=[]
    for family in ('macro','per_class'):
        for ti,task in enumerate(TASKS):
            for cls in (['Macro'] if family=='macro' else CLASSES[task]):
                classes=list(CLASSES[task]) if family=='macro' else [cls]
                parts=[np.flatnonzero(labels[task]==c) for c in classes]
                positions=np.concatenate(parts)
                w=np.concatenate([np.full(len(p),1/(len(parts)*len(p))) for p in parts])
                require(abs(w.sum()-1)<=TOL,'Class-balanced weights invalid')
                groups.append((ti,positions));weights.append(w);gkeys.append((family,task,cls))
    h=read_primary(primary)
    require(h.family.value_counts().to_dict()==FAMILY_SIZES and len(h)==1755,'Primary Inference BH families differ')
    require(h.hypothesis_index.tolist()==list(range(1755)),'Primary Inference hypothesis order differs')
    for row,reference in zip(h.to_dict('records'),s1.hypotheses(baseline)):
        require(all(row[k]==v for k,v in reference[0].items()),'Hypothesis metadata differs from Primary Inference')
    hg=np.array([gkeys.index((r['family'],r['task'],r['class'])) for r in h.to_dict('records')])
    he=np.array([[(m,k) for m,_,k in ENDPOINTS].index((r.metric,r.K)) for r in h.itertuples()])
    ha=np.array([METHODS.index(m) for m in h.method_A]);hb=np.array([METHODS.index(m) for m in h.method_B])
    expected_scores=np.stack([np.einsum('p,pem->em',w,expectation[ti,pos]) for (ti,pos),w in zip(groups,weights)])
    expected_effect=expected_scores[hg,he,ha]-expected_scores[hg,he,hb]
    effect_error=float(np.max(np.abs(expected_effect-h.mean_diff.to_numpy())))
    require(effect_error<=TOL,'E_one_slide[effect] differs from the Primary Inference effect')
    ranking=read_ranking(ranking_path)
    full_scores=np.empty((2,13,6));full_ranks=np.empty_like(full_scores)
    for ti,task in enumerate(TASKS):
        for e,(metric,_,k) in enumerate(ENDPOINTS):
            part=ranking[(ranking.level=='macro')&(ranking.task==task)&(ranking.metric==metric)&(ranking.K==k)].set_index('method').loc[list(METHODS)]
            full_scores[ti,e]=part.observed_score;full_ranks[ti,e]=part.observed_rank
    macro_error=float(np.max(np.abs(full_scores-expected_scores[:2])))
    require(macro_error<=TOL and np.array_equal(average_ranks(full_scores),full_ranks),'Baseline macro score/rank identity failed')
    identity=dict(patient_mean_max_error=patient_error,macro_mean_max_error=macro_error,effect_expectation_max_error=effect_error,
                  exact_expectation_definition='Uniform discrete mean over each patient’s actual query values; weighted class means then equal-class task mean. Linearity gives E(effect)=baseline mean effect.',
                  patient_mean_used_only_as_validation_reference=True,full_effect_read_directly_from_primary_inference=True)
    audit.update(cohort=cohort,actual_query_path=str(query),per_query_sha256=sha(query))
    return Design(queries,patients,choices,labels,scores,groups,weights,h,hg,he,ha,hb,full_scores,full_ranks,watched,audit,identity,str(query))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--per-query',type=Path,required=True,help='Finalized per-query metrics CSV')
    parser.add_argument('--patient',type=Path,required=True,help='Full patient-level metrics CSV')
    parser.add_argument('--primary-inference',type=Path,required=True,help='Complete baseline Primary Inference table')
    parser.add_argument('--ranking',type=Path,required=True,help='Complete baseline Ranking Stability table')
    parser.add_argument('--design',type=Path,default=s1.DEFAULT_DESIGN,help='Required Primary Inference study configuration')
    parser.add_argument('--output-dir',type=Path,required=True,help='New slide-sensitivity output directory')
    parser.add_argument('--validate-only',action='store_true',help='Run the expensive equivalence/runtime review without the final analysis')
    parser.add_argument('--optimization-review',action='store_true',help='Run the expensive optimization review without the final analysis')
    parser.add_argument('--engine',choices=('auto','reference'),default='auto')
    parser.add_argument('--workers',type=int,default=None)
    parser.add_argument('--selection-batch',type=int,default=8)
    args=parser.parse_args()
    try:
        require(args.selection_batch>0 and (args.workers is None or args.workers>=1),'Invalid execution options')
        with threadpool_limits(limits=1):
            design=load_design(args.per_query,args.patient,args.primary_inference,args.ranking,args.output_dir,args.design)
            review=optimization_review(design,requested_workers=args.workers) if args.optimization_review or args.engine=='auto' else benchmark(design,args.workers or DEFAULT_WORKERS,args.selection_batch)
            workers=review.get('selected_workers',args.workers or DEFAULT_WORKERS)
            unchanged(design)
            print('Runtime review:',json.dumps(safe(review),indent=2),flush=True)
            if args.optimization_review:return 0
            if review['computational_review']!='PASS':
                print('Computational review: projected runtime exceeds the 24-hour feasibility limit.')
                return 2
            if args.validate_only:
                require(not args.output_dir.exists(),'Validation wrote final output directory')
            else:full_run(design,args.output_dir.resolve(),workers,args.selection_batch,review)
        return 0
    except (ValueError,KeyError,OSError,TypeError) as error:
        parser.exit(2,str(error)+'\n')


if __name__=='__main__':sys.exit(main())
