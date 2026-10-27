"""Perform patient-level paired inference using the fixed study design."""
import argparse
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import sys
import time
import warnings
for _name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[_name] = '1'
import numpy as np
import pandas as pd
import scipy
from scipy import stats
from threadpoolctl import threadpool_limits

METHODS=['HSHR','RetCCL','RetCCL-R','SISH','SISH-R','Yottixel']


PAIRS=list(combinations(range(6),2))


METRICS=['Hit','Precision','Recall','mAP','MRR','NDCG','F1','mMV']


ENDPOINTS=[('Top-1 accuracy','Hit',1)]+[(m,m,k) for k in [3,5,10] for m in ['NDCG','mAP','MRR','mMV']]


CLASSES={'site':{'Uterus':562,'Cervix':269,'Ovary':106},'diagnosis':{'UCEC':505,'UCS':57,'CESC':269,'OV':106}}


STRATA=['Uterus','Cervix/CESC','Ovary/OV','UCEC','UCS']


CANONICAL={'Uterus':'Uterus','Cervix':'Cervix/CESC','CESC':'Cervix/CESC','Ovary':'Ovary/OV','OV':'Ovary/OV','UCEC':'UCEC','UCS':'UCS'}


TOL=1e-12


PERMUTATIONS=100000


BOOTSTRAPS=2000


PERM_SEED=2026091701


BOOT_SEED=2026091702


BATCH=4096


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def require(condition,message):
    if not condition:raise ValueError(message)


def json_write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\n')


def prepare(path):
    data=pd.read_csv(path,float_precision='round_trip',dtype={'patient_id':str})
    required=['task','method','patient_id','class','K',*METRICS]
    require(set(required)<=set(data),'Missing columns')
    require(not data[required].isna().any().any(),'Missing input values')
    require(not data.duplicated(['task','method','patient_id','K']).any(),'Duplicate patient row')
    require(set(data.task)==set(CLASSES) and set(data.method)==set(METHODS),'Unexpected task/method')
    values=data[METRICS].to_numpy()
    require(np.isfinite(values).all() and ((values>=0)&(values<=1)).all(),'Metric bounds or finiteness failed')
    require((data.groupby(['task','patient_id'])['class'].nunique()==1).all(),'Inconsistent patient class')
    k1=data[data.K==1]
    require(all(np.array_equal(k1.Hit.to_numpy().view('uint64'),k1[m].to_numpy().view('uint64')) for m in ['Precision','mAP','MRR','NDCG','mMV']),'K1 bit identity failed')
    arrays,ids={},{}
    for task,classes in CLASSES.items():
        task_data=data[data.task==task]
        require(task_data.patient_id.nunique()==937,'Expected 937 patients/task')
        require(set(task_data['class'])==set(classes),'Class set differs')
        for label,n in classes.items():
            part=task_data[task_data['class']==label]
            patients=sorted(part.patient_id.unique())
            require(len(patients)==n,'Class size differs')
            expected=pd.MultiIndex.from_product([METHODS,patients,range(1,11)],names=['method','patient_id','K'])
            indexed=part.set_index(['method','patient_id','K'])
            require(len(indexed)==len(expected) and indexed.index.difference(expected).empty and expected.difference(indexed.index).empty,'Incomplete patient/method/K grid')
            tensor=np.empty((n,len(ENDPOINTS),len(METHODS)))
            for e,(_,source,k) in enumerate(ENDPOINTS):
                for m,method in enumerate(METHODS):
                    tensor[:,e,m]=indexed.loc[(method,patients,k),source].reindex(pd.MultiIndex.from_product([[method],patients,[k]],names=expected.names)).to_numpy()
            require(np.isfinite(tensor).all(),'Alignment failed')
            arrays[task,label]=tensor
            ids[task,label]=np.asarray(patients)
    require(set(ids['site','Cervix'])==set(ids['diagnosis','CESC']) and set(ids['site','Ovary'])==set(ids['diagnosis','OV']),'Alias membership differs')
    require(set(ids['site','Uterus'])==set(ids['diagnosis','UCEC'])|set(ids['diagnosis','UCS']) and not set(ids['diagnosis','UCEC'])&set(ids['diagnosis','UCS']),'Nested uterine membership differs')
    require(len(data)==112440,'Unexpected total input rows')
    return data,arrays,ids


def make_indices(ids):
    indices,metadata={},[]
    for i,stratum in enumerate(STRATA):
        keys=[key for key in ids if CANONICAL[key[1]]==stratum]
        patients=ids[keys[0]]
        require(all(np.array_equal(patients,ids[key]) for key in keys),'Shared stratum patient ordering differs')
        rng=np.random.default_rng(np.random.SeedSequence([BOOT_SEED,i]))
        indices[stratum]=rng.integers(0,len(patients),size=(BOOTSTRAPS,len(patients)))
        metadata.append(dict(stratum=stratum,stratum_index=i,task_classes=[dict(task=t,**{'class':c}) for t,c in keys],n_patients=len(patients),ordered_patient_ids=patients.tolist()))
    return indices,metadata


def bootstrap_means(arrays,indices):
    out={}
    for key,values in arrays.items():
        draws=indices[CANONICAL[key[1]]]
        n=len(values)
        # Counts are exactly equivalent to shared sampled index rows.
        counts=np.zeros((len(draws),n),dtype=np.float64)
        np.add.at(counts,(np.arange(len(draws))[:,None],draws),1)
        out[key]=(counts@values.reshape(n,-1)/n).reshape(len(draws),len(ENDPOINTS),len(METHODS))
    return out


def hl(d):
    d=np.asarray(d,dtype=float)
    i,j=np.triu_indices(len(d))
    return float(np.median((d[i]+d[j])/2))


def hl_direction_category(mean,location):
    """Exact sign classification; no numerical threshold and no raw-value change."""
    if np.sign(mean)==np.sign(location):return 'same_direction'
    if mean==0 or location==0:return 'zero_vs_nonzero'
    return 'opposite_direction'


def skew(d):
    d=np.asarray(d,dtype=float)
    if len(d)<3 or np.all(d==d[0]):return np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        result=float(stats.skew(d,bias=False))
    return result if np.isfinite(result) else np.nan


def sign_batches(n,count,rng,batch=BATCH):
    # Use int8 sign draws in C-order with 4096-row batches
    for start in range(0,count,batch):
        yield rng.integers(0,2,size=(min(batch,count-start),n),dtype=np.int8)*2-1


def permutation(d,weights,index,count=PERMUTATIONS,batch=BATCH,force_mc=False):
    d=np.asarray(d,dtype=float);weights=np.asarray(weights,dtype=float)
    informative=np.abs(d)>TOL
    v=d[informative]*weights[informative]
    n=len(v)
    observed=float(np.sum(v))
    exact=n<=16 and not force_mc
    extreme=0
    if exact:
        used=1<<n
        for lo in range(0,used,batch):
            patterns=np.arange(lo,min(lo+batch,used),dtype=np.uint64)[:,None]
            signs=((patterns>>np.arange(n,dtype=np.uint64))&1).astype(np.int8)*2-1
            extreme+=int(np.count_nonzero(np.abs(signs@v)>=abs(observed)-TOL))
        p=extreme/used
        floor=1.0 if n==0 else 2/used
    else:
        used=count
        rng=np.random.default_rng(np.random.SeedSequence([PERM_SEED,index]))
        for signs in sign_batches(n,count,rng,batch):
            extreme+=int(np.count_nonzero(np.abs(signs@v)>=abs(observed)-TOL))
        p=(extreme+1)/(count+1)
        floor=1/(count+1)
    return dict(n_informative=n,exact_test=exact,n_sign_patterns=str(1<<n),permutation_count_used=used,
                theoretical_p_floor=floor,p_permutation=p,n_extreme=extreme)


def reference_permutation(d,weights,index,count,batch=BATCH):
    d=np.asarray(d);weights=np.asarray(weights);keep=np.abs(d)>TOL
    v=d[keep]*weights[keep];observed=sum(float(x) for x in v)
    rng=np.random.default_rng(np.random.SeedSequence([PERM_SEED,index]))
    total=0
    for signs in sign_batches(len(v),count,rng,batch):
        for row in signs:
            value=sum(float(sign)*float(x) for sign,x in zip(row,v))
            total+=abs(value)>=abs(observed)-TOL
    return (total+1)/(count+1)


def bh(p):
    p=np.asarray(p,dtype=float);n=len(p);order=np.argsort(p,kind='stable')
    adjusted=np.minimum.accumulate((p[order]*n/np.arange(1,n+1))[::-1])[::-1]
    out=np.empty(n);out[order]=np.minimum(adjusted,1)
    return out


def hypotheses(arrays):
    index=0
    for family in ['macro','per_class']:
        for task,classes in CLASSES.items():
            for label in (['Macro'] if family=='macro' else classes):
                keys=[(task,c) for c in classes] if family=='macro' else [(task,label)]
                for e,(metric,source,k) in enumerate(ENDPOINTS):
                    for a,b in PAIRS:
                        parts=[arrays[key][:,e,a]-arrays[key][:,e,b] for key in keys]
                        d=np.concatenate(parts)
                        weights=np.concatenate([np.full(len(p),1/(len(keys)*len(p))) for p in parts])
                        yield dict(hypothesis_index=index,family=family,task=task,level='macro' if family=='macro' else 'class',
                            **{'class':label},metric=metric,source_metric=source,K=k,method_A=METHODS[a],method_B=METHODS[b]),keys,e,a,b,parts,d,weights
                        index+=1

DEFAULT_DESIGN = Path(__file__).resolve().parents[2] / 'config/primary_inference.json'
EXPECTED_DESIGN_SHA256 = 'b443e706707a6b13420b559fbe586b3bb26c66db51bb397be76981eb5d2f9169'


def load_design(path=DEFAULT_DESIGN):
    config = json.loads(Path(path).read_text())
    digest = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    require(digest == EXPECTED_DESIGN_SHA256, 'Configuration differs from the frozen scientific design')
    require(config['methods'] == METHODS and config['class_counts'] == CLASSES, 'Frozen methods/classes differ')
    require(list(config['class_counts']) == list(CLASSES) and all(list(config['class_counts'][t]) == list(CLASSES[t]) for t in CLASSES), 'Frozen task/class ordering differs')
    require(config['endpoints'] == [dict(metric=m, source_metric=s, K=k) for m,s,k in ENDPOINTS], 'Frozen endpoints differ')
    require(config['families']['macro'] == 390 and config['families']['per_class'] == 1365 and not config['families']['alias_deduplication'], 'Frozen families differ')
    require(config['sign_flip']['seed'] == PERM_SEED and config['sign_flip']['monte_carlo_permutations'] == PERMUTATIONS and config['sign_flip']['zero_tolerance'] == TOL, 'Frozen permutation parameters differ')
    require(config['bootstrap']['seed'] == BOOT_SEED and config['bootstrap']['n_resamples'] == BOOTSTRAPS and config['bootstrap']['canonical_strata'] == STRATA, 'Frozen bootstrap parameters differ')
    return config


def save_bootstrap(path,indices,index_metadata,input_sha256):
    payload={}
    for i,stratum in enumerate(STRATA):
        payload[f'indices_{i}']=indices[stratum]
        payload[f'patient_ids_{i}']=np.asarray(index_metadata[i]['ordered_patient_ids'])
    payload['metadata_json']=np.asarray(json.dumps(dict(seed=BOOT_SEED,bit_generator='PCG64',strata=index_metadata,n_resamples=BOOTSTRAPS,input_sha256=input_sha256)))
    np.savez_compressed(path,**payload)
    with np.load(path,allow_pickle=False) as saved:
        require(all(np.array_equal(saved[f'indices_{i}'],indices[s]) for i,s in enumerate(STRATA)),'Persisted bootstrap indices differ')

def calculate(arrays,ids,config,output_dir,log=print):

    started=time.perf_counter()
    with threadpool_limits(limits=1):
        indices,index_metadata=make_indices(ids)
        repeat,_=make_indices(ids)
        require(all(np.array_equal(indices[k],repeat[k]) for k in indices),'Bootstrap seeds not reproducible')
        del repeat
        boot=bootstrap_means(arrays,indices)
        direct_boot_checks=[]
        for key,values in arrays.items():
            draws=indices[CANONICAL[key[1]]]
            for rep in [0,1,1999]:
                expected=(values[draws[rep],1,0]-values[draws[rep],1,5]).mean()
                obtained=boot[key][rep,1,0]-boot[key][rep,1,5]
                require(abs(expected-obtained)<2e-15,'Bootstrap pairing/index reference mismatch')
            direct_boot_checks.append(dict(task=key[0],**{'class':key[1]},checked_replicates=[0,1,1999]))
        save_bootstrap(output_dir/'primary_bootstrap_indices.npz',indices,index_metadata,config['input']['sha256'])
        rows=[];hl_cache={};macro_checks=[]
        for row,keys,e,a,b,parts,d,w in hypotheses(arrays):
            mean=float(np.mean([p.mean() for p in parts]))
            class_hl=[]
            for key,part in zip(keys,parts):
                cache_key=(key,e,a,b)
                if cache_key not in hl_cache:hl_cache[cache_key]=hl(part)
                class_hl.append(hl_cache[cache_key])
            location=float(np.mean(class_hl))
            replicates=np.mean([boot[key][:,e,a]-boot[key][:,e,b] for key in keys],axis=0)
            ci=np.percentile(replicates,[2.5,97.5],method='linear')
            p=permutation(d,w,row['hypothesis_index'])
            if row['family']=='macro' and a==0 and b==5 and e in [0,1,6,12]:
                independent=sum(float(part.sum())/(len(part)*len(parts)) for part in parts)
                require(abs(mean-independent)<2e-15,'Macro effect reference differs')
                for rep in [0,1999]:
                    direct=np.mean([(arrays[key][indices[CANONICAL[key[1]]][rep],e,a]-arrays[key][indices[CANONICAL[key[1]]][rep],e,b]).mean() for key in keys])
                    require(abs(direct-replicates[rep])<2e-15,'Macro replicate reference differs')
                macro_checks.append(dict(task=row['task'],metric=row['metric'],K=row['K'],mean_diff=mean,independent_class_reconstruction=independent,naive_pooled_patient_mean=float(d.mean())))
            rows.append(dict(**row,n_patients=len(d),mean_diff=mean,hodges_lehmann=location,
                hodges_lehmann_equal_class=location if row['family']=='macro' else np.nan,
                mean_HL_direction_agree=bool(np.sign(mean)==np.sign(location)),
                mean_HL_direction_category=hl_direction_category(mean,location),paired_diff_skewness=skew(d),
                ci_low=float(ci[0]),ci_high=float(ci[1]),direction='favors method_A' if mean>0 else 'favors method_B' if mean<0 else 'zero mean difference',**p))
            if len(rows)%100==0:log(f'Computed {len(rows)}/1755 hypotheses; elapsed {(time.perf_counter()-started)/60:.1f} min')
    table=pd.DataFrame(rows)
    key=['family','task','class','metric','K','method_A','method_B']
    require(not table.duplicated(key).any(),'Duplicate hypothesis')
    require(table.family.value_counts().to_dict()=={'per_class':1365,'macro':390},'Hypothesis family counts failed')
    require(set(table.loc[table.K==1,'metric'])=={'Top-1 accuracy'},'Duplicate K1 endpoints')
    for family,n in [('macro',390),('per_class',1365)]:
        mask=table.family==family
        table.loc[mask,'p_BH']=bh(table.loc[mask,'p_permutation'])
        reference=stats.false_discovery_control(table.loc[mask,'p_permutation'].to_numpy(),method='bh')
        require(np.allclose(table.loc[mask,'p_BH'],reference,rtol=0,atol=2e-15),'Trusted BH reference mismatch')
    table['significant_BH']=table.p_BH<=.05
    require(np.isfinite(table[['mean_diff','ci_low','ci_high','p_permutation','p_BH']]).all().all(),'Invalid result numeric values')
    require((table.ci_low<=table.ci_high).all(),'Reversed CI')
    table['endpoint']=table.metric+'@K='+table.K.astype(str)
    summaries=[]
    for (family,task,metric,k),g in table.groupby(['family','task','metric','K'],sort=False):
        summaries.append(dict(family=family,task=task,endpoint=f'{metric}@K={k}',metric=metric,K=k,
            n_method_pairs=len(g[['method_A','method_B']].drop_duplicates()),n_hypotheses=len(g),
            n_BH_significant=int(g.significant_BH.sum()),n_positive_effects=int((g.mean_diff>0).sum()),n_negative_effects=int((g.mean_diff<0).sum()),
            n_mean_HL_direction_disagreements=int((~g.mean_HL_direction_agree).sum()),
            n_mean_HL_same_direction=int(g.mean_HL_direction_category.eq('same_direction').sum()),
            n_mean_HL_zero_vs_nonzero=int(g.mean_HL_direction_category.eq('zero_vs_nonzero').sum()),
            n_mean_HL_opposite_direction=int(g.mean_HL_direction_category.eq('opposite_direction').sum()),n_exact_tests=int(g.exact_test.sum()),
            median_n_informative=float(g.n_informative.median()),min_n_informative=int(g.n_informative.min()),max_abs_skewness=float(g.paired_diff_skewness.abs().max())))
    summary=pd.DataFrame(summaries)
    return table,summary


def summarize_table(table):
    summaries=[]
    for (family,task,metric,k),g in table.groupby(['family','task','metric','K'],sort=False):
        summaries.append(dict(family=family,task=task,endpoint=f'{metric}@K={k}',metric=metric,K=k,
            n_method_pairs=len(g[['method_A','method_B']].drop_duplicates()),n_hypotheses=len(g),
            n_BH_significant=int(g.significant_BH.sum()),n_positive_effects=int((g.mean_diff>0).sum()),n_negative_effects=int((g.mean_diff<0).sum()),
            n_mean_HL_direction_disagreements=int((~g.mean_HL_direction_agree).sum()),
            n_mean_HL_same_direction=int(g.mean_HL_direction_category.eq('same_direction').sum()),
            n_mean_HL_zero_vs_nonzero=int(g.mean_HL_direction_category.eq('zero_vs_nonzero').sum()),
            n_mean_HL_opposite_direction=int(g.mean_HL_direction_category.eq('opposite_direction').sum()),n_exact_tests=int(g.exact_test.sum()),
            median_n_informative=float(g.n_informative.median()),min_n_informative=int(g.n_informative.min()),max_abs_skewness=float(g.paired_diff_skewness.abs().max())))
    return pd.DataFrame(summaries)



def run(input_path,output_dir,design_path=DEFAULT_DESIGN):
    input_path,output_dir,design_path=map(Path,[input_path,output_dir,design_path])
    require(not output_dir.exists(), 'Output directory already exists; choose a new directory')
    config=load_design(design_path)
    input_hash=sha(input_path)
    watched={str(input_path):input_hash,str(design_path):sha(design_path),str(Path(__file__)):sha(__file__)}
    data,arrays,ids=prepare(input_path)
    config['input']={'sha256':input_hash}
    output_dir.mkdir(parents=True,exist_ok=False)
    def log(message):
        print(message,flush=True)
        with (output_dir/'primary_inference_run.log').open('a') as handle:handle.write(message+'\n')
    log('Primary inference '+datetime.now(timezone.utc).isoformat())
    table,summary=calculate(arrays,ids,config,output_dir,log)
    require(all(sha(Path(path))==digest for path,digest in watched.items()), 'Input, design or source changed during inference')
    table.to_csv(output_dir/'primary_inference.csv',index=False,na_rep='NA')
    summary.to_csv(output_dir/'primary_inference_summary.csv',index=False,na_rep='NA')
    names=['primary_inference.csv','primary_inference_summary.csv','primary_bootstrap_indices.npz']
    report=dict(verdict='PASS',input_path=str(input_path.resolve()),input_sha256=input_hash,
                source_sha256=watched,design_path=str(design_path.resolve()),design_sha256=watched[str(design_path)],
                family_sizes={'macro':390,'per_class':1365},permutation_seed=PERM_SEED,bootstrap_seed=BOOT_SEED,
                permutations=PERMUTATIONS,bootstrap_resamples=BOOTSTRAPS,zero_tolerance=TOL,
                exact_test_count=int(table.exact_test.sum()),monte_carlo_test_count=int((~table.exact_test).sum()),
                output_sha256={name:sha(output_dir/name) for name in names})
    json_write(output_dir/'primary_inference_validation.json',report)
    log('PASS: primary tables and exact shared bootstrap archive saved')
    return table,summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True,type=Path,help='Patient-level metrics CSV')
    parser.add_argument('--output-dir',required=True,type=Path,help='New output directory')
    parser.add_argument('--design',type=Path,default=DEFAULT_DESIGN,help='Frozen scientific configuration; changes are rejected')
    args=parser.parse_args()
    try:run(args.input,args.output_dir,args.design)
    except (ValueError,OSError) as error:parser.error(str(error))


if __name__=='__main__':main()
