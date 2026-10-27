"""Estimate design sensitivity using patient-level location-shift simulations."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import time
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_key]='1'
import numpy as np
import pandas as pd
from scipy.stats import beta, binom
from threadpoolctl import threadpool_limits
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from statistical_analysis.primary_inference import inference as s1

METHODS=s1.METHODS.copy()
PAIRS=s1.PAIRS.copy()
ENDPOINTS=s1.ENDPOINTS.copy()
CLASSES=s1.CLASSES.copy()
DELTA_GRID=tuple(i/100 for i in range(11))
DESIGN_DELTAS=(.01,.02,.03,.05,.10)
N_GRID=(250,500,750,937,1250,1500,2000,2500,3000)
N_SIM=1000
SEED=2026091903
ALPHA=.05
TARGET=.80
TOL=1e-12
PERM_COUNTS=(10000,50000,100000)
MAX_UNREVIEWED_HOURS=24.
OUTPUTS=('mde_curve.csv','mde80.csv','prospective_design.csv','design_sensitivity_summary.csv','design_sensitivity_validation.json','design_sensitivity_run.log')
require=s1.require
sha=s1.sha
MDE_PERMUTATIONS=10000
DEFAULT_SIMULATION_BATCH_SIZE=32
SIGN_CACHE_BYTES=384*1024**2


def seed_index(*parts):
    raw=json.dumps([SEED,*parts],separators=(',',':')).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8],'little')


def centered(parts):
    residuals=[np.asarray(p,dtype=float)-np.mean(p) for p in parts]
    require(all(np.isfinite(p).all() and abs(float(np.mean(p)))<=TOL for p in residuals),'Residuals not centered within class')
    return residuals


def weights_for(sizes):
    require(all(n>0 for n in sizes),'Every stratum requires independent patients')
    w=np.concatenate([np.full(n,1/(len(sizes)*n)) for n in sizes])
    require(abs(float(w.sum())-1)<=TOL,'Equal-class patient weights must sum to one')
    return w


@dataclass
class Cell:
    meta: dict
    labels: tuple
    residuals: list

    @property
    def key(self):
        m=self.meta
        return (m['level'],m['task'],m['class'],m['metric'],m['K'],*sorted((m['method_A'],m['method_B'])))

    @property
    def sizes(self):return tuple(len(p) for p in self.residuals)


def build_cells(arrays):
    cells=[]
    for meta,keys,e,a,b,parts,d,w in s1.hypotheses(arrays):
        keep={k:meta[k] for k in ('level','task','class','metric','K','method_A','method_B')}
        keep['endpoint']=f"{meta['metric']}@K={meta['K']}"
        cells.append(Cell(keep,tuple(k[1] for k in keys),centered(parts)))
    require(len(cells)==1755 and sum(c.meta['level']=='macro' for c in cells)==390,'Formal grid mismatch')
    return cells


def allocation(total):
    names=('UCEC','UCS','CESC','OV')
    base=np.array([505,57,269,106],dtype=np.int64)
    numer=base*int(total);counts=numer//937
    order=sorted(range(4),key=lambda j:(-(int(numer[j])%937),j))
    for j in order[:int(total-counts.sum())]:counts[j]+=1
    require(counts.sum()==total and (counts>0).all(),'Invalid prospective allocation')
    diagnosis=dict(zip(names,map(int,counts)))
    return {'diagnosis':diagnosis,'site':{'Uterus':diagnosis['UCEC']+diagnosis['UCS'],'Cervix':diagnosis['CESC'],'Ovary':diagnosis['OV']}}


def sample_residuals(cell,sizes,replicate):
    # No delta or sign appears in this key: common draws across both directions/all deltas.
    rng=np.random.default_rng(seed_index('residual',cell.key,tuple(sizes),int(replicate)))
    return np.concatenate([p[rng.integers(0,len(p),size=n)] for p,n in zip(cell.residuals,sizes)])


def paired_test(d,weights,stream,count):
    # Use the primary-inference sign-flip test, including informative-zero masking,
    # exact enumeration <=16, two-sided abs statistic, tolerance, and MC +1 correction.
    # The design-sensitivity seed enters the stream; the primary-inference prefix is retained.
    return s1.permutation(d,weights,index=stream,count=count)


def interval(successes,trials,confidence=.95):
    tail=(1-confidence)/2
    lo=0. if successes==0 else float(beta.ppf(tail,successes,trials-successes+1))
    hi=1. if successes==trials else float(beta.ppf(1-tail,successes+1,trials-successes))
    return lo,hi


def null_envelope(n):
    return tuple(int(x) for x in binom.ppf([.005,.995],n,ALPHA))


def curve_simulation_reference(cell,deltas=DELTA_GRID,n_sim=N_SIM,count=10000,sizes=None,shared_stream=False):
    sizes=tuple(sizes or cell.sizes)
    require(len(sizes)==len(cell.residuals),'Stratum allocation mismatch')
    w=weights_for(sizes);deltas=tuple(deltas)
    successes=np.zeros((len(deltas),2),dtype=np.int64)
    excursion=np.zeros_like(successes)
    for rep in range(n_sim):
        sampled=sample_residuals(cell,sizes,rep)
        stream=shared_sign_stream(sizes) if shared_stream else seed_index('sign',cell.key,sizes,rep)
        for j,delta in enumerate(deltas):
            require(delta in DELTA_GRID,'Effect not in prespecified delta grid')
            for direction,sign in enumerate((1.,-1.)):
                shifted=sampled+sign*delta
                result=paired_test(shifted,w,stream,count)
                successes[j,direction]+=result['p_permutation']<ALPHA
                excursion[j,direction]+=int(np.count_nonzero((shifted < -1)|(shifted > 1)))
    low,high=null_envelope(n_sim)
    null_index=deltas.index(0.) if 0. in deltas else None
    flag=bool(np.any((successes[null_index]<low)|(successes[null_index]>high))) if null_index is not None else False
    rows=[]
    for j,delta in enumerate(deltas):
        for k,name in enumerate(('positive','negative')):
            prob=float(successes[j,k]/n_sim);lo,hi=interval(int(successes[j,k]),n_sim)
            rows.append(dict(**cell.meta,delta=delta,direction=name,n_patients=sum(sizes),n_simulations=n_sim,
                permutation_count=count,detection_probability=prob,monte_carlo_se=float(np.sqrt(prob*(1-prob)/n_sim)),
                detection_ci_low=lo,detection_ci_high=hi,null_calibration_flag=flag,
                boundary_excursion_fraction=float(excursion[j,k]/(n_sim*sum(sizes))),
                boundary_excursion_flag=bool(excursion[j,k]>0),
                endpoint_model='location-shift sensitivity for a coarse/bounded endpoint' if cell.meta['metric'] in ('Top-1 accuracy','mMV') else 'within-class centered residual location-shift sensitivity'))
    return pd.DataFrame(rows)


class SignCache:
    def __init__(self,max_bytes=SIGN_CACHE_BYTES):
        self.max_bytes=max_bytes;self.entries=OrderedDict();self.bytes=0
        self.generations=0;self.component_matmuls=0
        self.float_key=None;self.float_signs=None

    def get(self,sizes,count):
        key=(tuple(sizes),int(count))
        if key not in self.entries:
            n=sum(sizes);weights=weights_for(sizes)
            require(abs(float(weights.sum())-1)<=TOL,'Patient weights must sum to one')
            stream=shared_sign_stream(sizes)
            rng=np.random.default_rng(np.random.SeedSequence([s1.PERM_SEED,stream]))
            signs=np.empty((count,n),dtype=np.int8)
            offset=0
            for block in s1.sign_batches(n,count,rng):
                signs[offset:offset+len(block)]=block;offset+=len(block)
            self.float_signs=None
            self.float_signs=signs.astype(np.float64);self.float_key=key
            B=self.float_signs@weights
            size=signs.nbytes+B.nbytes
            while self.entries and self.bytes+size>self.max_bytes:
                old=self.entries.popitem(last=False)[1];self.bytes-=old[0].nbytes+old[1].nbytes
            if size<=self.max_bytes:self.entries[key]=(signs,B,stream);self.bytes+=size
            self.generations+=1
            return self.float_signs,B,stream
        self.entries.move_to_end(key)
        signs,B,stream=self.entries[key]
        if self.float_key!=key:
            self.float_signs=None
            self.float_signs=signs.astype(np.float64);self.float_key=key
        return self.float_signs,B,stream


def shared_sign_stream(sizes):return seed_index('shared-weight-sign-v1',tuple(sizes))


def permutation_components(residual_batch,sizes,count,cache=None):
    cache=cache if cache is not None else _SIGN_CACHE
    signs,B,stream=cache.get(sizes,count)
    weights=weights_for(sizes)
    A=(signs@(np.asarray(residual_batch,dtype=np.float64)*weights).T).T
    cache.component_matmuls+=1
    return A,B,stream


def optimized_shift_tests(residual_batch,sizes,deltas,count=MDE_PERMUTATIONS,cache=None):
    """One A/B product broadcasts all shifts, with primary-test fallbacks.

    Excluded |d|<=TOL values change the compact sign stream and may switch
    to exact enumeration. These datasets use the explicit primary-inference test.
    Numerically ambiguous comparisons also fall back to that test.
    This preserves numerical equivalence rather than stopping Monte Carlo draws early.
    """
    r=np.asarray(residual_batch,dtype=np.float64)
    sizes=tuple(sizes);w=weights_for(sizes);n=sum(sizes)
    require(r.ndim==2 and r.shape[1]==n,'Residual batch dimensions differ')
    require(abs(float(w.sum())-1)<=TOL,'Weights do not sum to one')
    shifts=(np.asarray(deltas,dtype=np.float64)[:,None]*np.array([1.,-1.])).ravel()
    shifted=r[:,:,None]+shifts[None,None,:]
    kept=np.abs(shifted)>TOL
    n_informative=kept.sum(axis=1)
    fallback=(n_informative<=16)|(~kept.all(axis=1))
    boundary=((shifted < -1)|(shifted > 1)).sum(axis=1)
    extreme=np.zeros(fallback.shape,dtype=np.int64)
    used=np.full(fallback.shape,count,dtype=np.int64)
    p=np.empty(fallback.shape,dtype=np.float64)
    ambiguity=np.zeros_like(fallback)
    A=B=None
    if (~fallback).any():
        A,B,_=permutation_components(r,sizes,count,cache)
        perm=A[:,:,None]+B[None,:,None]*shifts[None,None,:]
        observed=np.sum(r*w,axis=1)[:,None]+shifts[None,:]
        cutoff=np.abs(observed)-TOL
        distance=np.abs(perm)-cutoff[:,None,:]
        extreme[:]=np.count_nonzero(distance>=0,axis=1)
        # Conservative floating-point summation bound; explicit recomputation
        # resolves every numerically ambiguous count without changing the test.
        error_bound=8*np.finfo(np.float64).eps*n*(np.sum(np.abs(r)*w,axis=1)[:,None]+np.abs(shifts)[None,:]+np.finfo(float).tiny)
        ambiguity=np.any(np.abs(distance)<=error_bound[:,None,:],axis=1)&~fallback
        fallback|=ambiguity
        p[:]=(extreme+1)/(count+1)
    stream=shared_sign_stream(sizes)
    for b,j in np.argwhere(fallback):
        result=paired_test(shifted[b,:,j],w,stream,count)
        p[b,j]=result['p_permutation']
        extreme[b,j]=result.get('n_extreme',-1)
        used[b,j]=result.get('permutation_count_used',(1<<int(n_informative[b,j])) if n_informative[b,j]<=16 else count)
    return dict(p=p.reshape(len(r),len(deltas),2),extreme=extreme.reshape(len(r),len(deltas),2),
                used=used.reshape(len(r),len(deltas),2),boundary=boundary.reshape(len(r),len(deltas),2),
                exact=(n_informative<=16).reshape(len(r),len(deltas),2),
                fallback_count=int(fallback.sum()),rounding_fallback_count=int(ambiguity.sum()),A=A,B=B)


def curve_from_counts(cell,deltas,sizes,n_sim,count,successes,excursion):
    low,high=null_envelope(n_sim)
    null_index=deltas.index(0.) if 0. in deltas else None
    flag=bool(np.any((successes[null_index]<low)|(successes[null_index]>high))) if null_index is not None else False
    rows=[]
    for j,delta in enumerate(deltas):
        for k,name in enumerate(('positive','negative')):
            prob=float(successes[j,k]/n_sim);lo,hi=interval(int(successes[j,k]),n_sim)
            rows.append(dict(**cell.meta,delta=delta,direction=name,n_patients=sum(sizes),n_simulations=n_sim,
                permutation_count=count,detection_probability=prob,monte_carlo_se=float(np.sqrt(prob*(1-prob)/n_sim)),
                detection_ci_low=lo,detection_ci_high=hi,null_calibration_flag=flag,
                boundary_excursion_fraction=float(excursion[j,k]/(n_sim*sum(sizes))),
                boundary_excursion_flag=bool(excursion[j,k]>0),
                endpoint_model='location-shift sensitivity for a coarse/bounded endpoint' if cell.meta['metric'] in ('Top-1 accuracy','mMV') else 'within-class centered residual location-shift sensitivity'))
    return pd.DataFrame(rows)


def curve_simulation(cell,deltas=DELTA_GRID,n_sim=N_SIM,count=MDE_PERMUTATIONS,sizes=None,
                     simulation_batch_size=DEFAULT_SIMULATION_BATCH_SIZE,cache=None):
    sizes=tuple(sizes or cell.sizes);deltas=tuple(deltas)
    require(len(sizes)==len(cell.residuals),'Stratum allocation mismatch')
    require(all(d in DELTA_GRID for d in deltas),'Effect not in prespecified grid')
    require(simulation_batch_size>=1,'Simulation batch must be positive')
    successes=np.zeros((len(deltas),2),dtype=np.int64);excursion=np.zeros_like(successes)
    for lo in range(0,n_sim,simulation_batch_size):
        r=np.stack([sample_residuals(cell,sizes,i) for i in range(lo,min(lo+simulation_batch_size,n_sim))])
        result=optimized_shift_tests(r,sizes,deltas,count,cache)
        successes+=(result['p']<ALPHA).sum(axis=0)
        excursion+=result['boundary'].sum(axis=0)
    return curve_from_counts(cell,deltas,sizes,n_sim,count,successes,excursion)


def prospective_search(cell,current_curve,simulate=None,n_sim=N_SIM,count=MDE_PERMUTATIONS,simulation_batch_size=DEFAULT_SIMULATION_BATCH_SIZE):
    """Ascending grid until each target's first joint crossing; always include 937."""
    points={d:[] for d in DESIGN_DELTAS};audit={d:{} for d in DESIGN_DELTAS};active=set(DESIGN_DELTAS)
    evaluated=[]
    if simulate is None:
        simulate=lambda n,ds:curve_simulation(cell,ds,n_sim=n_sim,count=count,
            sizes=tuple(allocation(n)[cell.meta['task']][label] for label in cell.labels),simulation_batch_size=simulation_batch_size)
    for n in N_GRID:
        targets=list(DESIGN_DELTAS) if n==937 else [d for d in DESIGN_DELTAS if d in active]
        if not targets:continue
        simulated=current_curve if n==937 else simulate(n,(0.,)+tuple(targets))
        evaluated.append(n)
        for d in targets:
            rows=simulated[simulated.delta==d]
            require(len(rows)==2 and set(rows.direction)=={'positive','negative'},'Prospective direction missing')
            prob=float(rows.detection_probability.min());points[d].append((n,prob))
            audit[d][n]=rows[['direction','detection_probability','monte_carlo_se','detection_ci_low','detection_ci_high','null_calibration_flag','boundary_excursion_fraction']].to_dict('records')
            if prob>=TARGET:active.discard(d)
    require(937 in evaluated,'Current N=937 must always be evaluated')
    rows=[]
    for d in DESIGN_DELTAS:
        rows.append(dict(**{k:v for k,v in cell.meta.items() if k not in ('level','class')},delta=d,current_N=937,
            **n80_extract(points[d]),allocation_rule='current diagnosis proportions; Site derived by nesting',
            detection_by_candidate_N=json.dumps(dict(points[d]),sort_keys=True),
            directional_diagnostics_by_candidate_N=json.dumps(audit[d],sort_keys=True)))
    return rows,evaluated


def worker_limits():
    allowed=os.sched_getaffinity(0) if hasattr(os,'sched_getaffinity') else range(os.cpu_count() or 1)
    physical=set()
    for cpu in allowed:
        base=Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        try:physical.add((base.joinpath('physical_package_id').read_text().strip(),base.joinpath('core_id').read_text().strip()))
        except OSError:pass
    cores=len(physical) or max(1,len(allowed)//2)
    memory={line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.split(':')[0] in ('MemAvailable','MemTotal')}
    available=memory.get('MemAvailable',memory.get('MemTotal',2*1024**3))
    # 2 GiB/worker includes the bounded sign cache, broadcast temporaries, copies,
    # inputs, pandas and process overhead, with half available RAM reserved.
    safe=max(1,min(cores,int(available*.5)//(2*1024**3)))
    return dict(physical_cores=cores,available_memory_bytes=available,per_worker_budget_bytes=2*1024**3,max_workers=safe)


def _worker_init():
    global _SIGN_CACHE,_WORKER_THREAD_LIMIT
    _WORKER_THREAD_LIMIT=threadpool_limits(limits=1)
    _SIGN_CACHE=SignCache()


def _curve_job(job):
    cell,deltas,n_sim,count,sizes,batch=job
    with threadpool_limits(limits=1):
        return curve_simulation(cell,deltas,n_sim=n_sim,count=count,sizes=sizes,simulation_batch_size=batch)


def run_curve_jobs(jobs,workers=1):
    require(1<=workers<=worker_limits()['max_workers'],'Worker count exceeds physical-core/memory limit')
    if workers==1:return [_curve_job(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=_worker_init) as pool:
        return list(pool.map(_curve_job,jobs,chunksize=1))


def _full_cell_job(job):
    c,count,batch,ambiguity=job
    curve=curve_simulation(c,count=count,simulation_batch_size=batch)
    null=curve[curve.delta==0]
    row=dict(**c.meta,**mde_extract(curve,ambiguity),null_rejection_rate=float(null.detection_probability.max()),
        null_calibration_flag=bool(curve.null_calibration_flag.any()),
        max_boundary_excursion_fraction=float(curve.boundary_excursion_fraction.max()),
        calibration_warning='Review flagged cells before interpreting sensitivity' if curve.null_calibration_flag.any() else '',
        endpoint_model=curve.endpoint_model.iloc[0])
    design=prospective_search(c,curve,count=count,simulation_batch_size=batch)[0] if c.meta['level']=='macro' else []
    return curve,row,design


def grid_crossing(grid,values,target=TARGET):
    return next((float(x) for x,y in zip(grid,values) if y>=target),np.nan)


def mde_extract(curve,ambiguity='joint'):
    p=curve.pivot(index='delta',columns='direction',values='detection_probability').sort_index()
    positive=grid_crossing(p.index,p.positive);negative=grid_crossing(p.index,p.negative)
    joint=grid_crossing(p.index,np.minimum(p.positive,p.negative))
    candidate=max(positive,negative) if np.isfinite(positive) and np.isfinite(negative) else np.nan
    discrepancy=not ((np.isnan(joint) and np.isnan(candidate)) or joint==candidate)
    return dict(MDE80_positive=positive,MDE80_negative=negative,MDE80=joint,
                MDE80_display=f'{joint:.2f}' if np.isfinite(joint) else '>0.10',mde80_reached=bool(np.isfinite(joint)),
                mde_crossing_discrepancy=discrepancy,first_positive_crossing=positive,first_negative_crossing=negative,
                max_directional_crossing=candidate,simultaneous_both_crossing=joint,
                nonmonotone_detection_flag=bool((np.diff(p.positive)<0).any() or (np.diff(p.negative)<0).any()))


def n80_extract(points):
    ordered=sorted(points)
    hit=next(((n,p) for n,p in ordered if p>=TARGET),None)
    return dict(N80=float(hit[0]) if hit else np.nan,N80_display=str(hit[0]) if hit else '>3000',
                n80_reached=hit is not None,detection_at_N80=float(hit[1]) if hit else np.nan,
                detection_at_N937=float(dict(ordered)[937]))


def choose_permutations(agreements):
    for count in PERM_COUNTS:
        if count==100000 or agreements[count]>=.99:return count
    raise AssertionError('Unreachable')


def representative_permutation_validation(cells):
    # 100 predetermined datasets: both levels, both tasks, continuous NDCG/mMV,
    # UCS (small), Uterus/UCEC (large), null and fixed imposed shifts.
    specs=[('macro','site','Macro','NDCG'),('macro','diagnosis','Macro','mMV'),
           ('class','site','Uterus','NDCG'),('class','diagnosis','UCEC','mMV'),
           ('class','diagnosis','UCS','NDCG'),('class','diagnosis','UCS','mMV'),
           ('class','site','Cervix','mMV'),('class','diagnosis','OV','NDCG')]
    selected=[next(c for c in cells if (c.meta['level'],c.meta['task'],c.meta['class'],c.meta['metric'])==s and c.meta['K']==3 and c.meta['method_A']=='HSHR' and c.meta['method_B']=='RetCCL') for s in specs]
    datasets=[];reference=[];start=time.perf_counter()
    for i in range(100):
        c=selected[i%len(selected)];delta=(0.,.01,.02,.03,.05)[(i//len(selected))%5]
        d=sample_residuals(c,c.sizes,10000+i)+(1 if i%2 else -1)*delta
        w=weights_for(c.sizes);stream=seed_index('pilot',i)
        result=paired_test(d,w,stream,100000)
        datasets.append((d,w,stream));reference.append(result['p_permutation'])
    agreements={};records=[]
    for count in PERM_COUNTS[:-1]:
        p=[paired_test(d,w,stream,count)['p_permutation'] for d,w,stream in datasets]
        agreement=float(np.mean((np.asarray(p)<ALPHA)==(np.asarray(reference)<ALPHA)))
        agreements[count]=agreement
        records.append(dict(permutations=count,agreement=agreement,disagreements=int(round(100*(1-agreement))),p_values=p))
        if agreement>=.99:break
    agreements[100000]=1.
    selected_count=choose_permutations({n:agreements.get(n,0.) for n in PERM_COUNTS})
    return dict(selected_permutations=selected_count,n_datasets=100,reference_count=100000,
                cases=[dict(level=x[0],task=x[1],**{'class':x[2]},metric=x[3],K=3) for x in specs],
                imposed_delta_cycle=[0.,.01,.02,.03,.05],reference_p_values=reference,
                near_boundary_reference_count=int(np.count_nonzero((np.asarray(reference)>=.025)&(np.asarray(reference)<=.075))),
                attempts=records,runtime_seconds=time.perf_counter()-start,
                criterion='At least 99 of 100 rejection decisions agree with the primary-inference sign-flip test using shared streams.')


def equivalence_cases(cells):
    specs=[('macro','site','Macro','NDCG',3),('macro','diagnosis','Macro','mMV',5),
           ('class','site','Uterus','Top-1 accuracy',1),('class','diagnosis','UCEC','NDCG',10),
           ('class','diagnosis','UCS','mMV',3),('class','diagnosis','UCS','NDCG',3),
           ('class','site','Cervix','MRR',5),('class','diagnosis','OV','Top-1 accuracy',1)]
    return [next(c for c in cells if (c.meta['level'],c.meta['task'],c.meta['class'],c.meta['metric'],c.meta['K'])==spec and c.meta['method_A']=='HSHR' and c.meta['method_B']=='RetCCL') for spec in specs]


def algebraic_equivalence(cells):
    checks=0;max_stat_error=0.;fallbacks=0;rounding=0;records=[]
    for c in equivalence_cases(cells):
        r=np.stack([sample_residuals(c,c.sizes,i) for i in range(3)])
        opt=optimized_shift_tests(r,c.sizes,DELTA_GRID,MDE_PERMUTATIONS)
        w=weights_for(c.sizes);stream=shared_sign_stream(c.sizes)
        for b in range(len(r)):
            for j,delta in enumerate(DELTA_GRID):
                for k,sign in enumerate((1.,-1.)):
                    explicit=paired_test(r[b]+sign*delta,w,stream,MDE_PERMUTATIONS)
                    require(explicit['n_extreme']==opt['extreme'][b,j,k],'Explicit and optimized extreme counts differ')
                    require(explicit['p_permutation']==opt['p'][b,j,k],'Explicit and optimized p-values differ')
                    require((explicit['p_permutation']<ALPHA)==(opt['p'][b,j,k]<ALPHA),'Rejection classifications differ')
                    checks+=1
        signs,B,_=_SIGN_CACHE.get(c.sizes,MDE_PERMUTATIONS)
        A=signs[:256]@(r[0]*w)
        for delta in (0.,.03,.10):
            for sign in (1.,-1.):
                explicit=signs[:256]@((r[0]+sign*delta)*w)
                algebra=A+sign*delta*B[:256]
                error=float(np.max(np.abs(explicit-algebra)));max_stat_error=max(max_stat_error,error)
                require(np.allclose(explicit,algebra,rtol=0,atol=32*np.finfo(float).eps),'Algebraic statistics exceed justified rounding tolerance')
        fallbacks+=opt['fallback_count'];rounding+=opt['rounding_fallback_count']
        records.append(dict(**c.meta,checks=len(r)*22,fallbacks=opt['fallback_count']))
    # Small exact sets, exact zeros, within-TOL nonzero terms and shift-dependent masking.
    for sizes,r in [((4,),np.array([[0.,0.,.02,-.02]])),((20,),np.array([[0.,.5e-12,-.5e-12]+[.04]*17])),
                    ((8,12),np.array([[0.]*20]))]:
        opt=optimized_shift_tests(r,sizes,(0.,.04,.10),MDE_PERMUTATIONS)
        for j,d in enumerate((0.,.04,.10)):
            for k,sgn in enumerate((1,-1)):
                ref=paired_test(r[0]+sgn*d,weights_for(sizes),shared_sign_stream(sizes),MDE_PERMUTATIONS)
                require(ref['p_permutation']==opt['p'][0,j,k] and ref['n_extreme']==opt['extreme'][0,j,k],'Exact/masked equivalence failed')
                require(ref['exact_test']==opt['exact'][0,j,k],'Exact test was replaced with MC')
                checks+=1
    return dict(paired_tests_checked=checks,extreme_counts_identical=True,p_values_bit_identical=True,rejection_decisions_identical=True,
                max_algebraic_statistic_absolute_error=max_stat_error,real_data_fallbacks=fallbacks,rounding_fallbacks=rounding,cases=records,
                shared_stream='Stable weight-configuration key shares cached signs across cells and outer replicates; residual sampling has separate streams.')


def _explicit_cached_counts(r,sizes,deltas,count):
    signs,_,stream=_SIGN_CACHE.get(sizes,count);w=weights_for(sizes)
    counts=np.empty((len(r),len(deltas),2),dtype=np.int64)
    for b,row in enumerate(r):
        for j,delta in enumerate(deltas):
            for k,sgn in enumerate((1.,-1.)):
                d=row+sgn*delta
                if (np.abs(d)<=TOL).any() or len(d)<=16:
                    counts[b,j,k]=paired_test(d,w,stream,count)['n_extreme']
                else:
                    v=d*w;obs=float(np.sum(v))
                    counts[b,j,k]=np.count_nonzero(np.abs(signs@v)>=abs(obs)-TOL)
    return counts


def optimization_benchmark(cells,requested_workers=None,requested_batch=None):
    cases=equivalence_cases(cells);hardware=worker_limits()
    require(requested_workers is None or 1<=requested_workers<=hardware['max_workers'],'Requested workers exceed physical-core/memory bounds')
    c=cases[0];r=np.stack([sample_residuals(c,c.sizes,i) for i in range(64)])
    _SIGN_CACHE.get(c.sizes,MDE_PERMUTATIONS)
    start=time.perf_counter();reference=_explicit_cached_counts(r,c.sizes,DELTA_GRID,MDE_PERMUTATIONS);explicit_seconds=time.perf_counter()-start
    batch_timings=[];scalar_seconds=None
    for batch in (1,8,16,32,64):
        trials=[]
        for repeat in range(2):
            start=time.perf_counter();counts=[]
            for lo in range(0,len(r),batch):counts.append(optimized_shift_tests(r[lo:lo+batch],c.sizes,DELTA_GRID)['extreme'])
            trials.append(time.perf_counter()-start)
            require(np.array_equal(np.concatenate(counts),reference),'Benchmark batch size changes extreme counts')
        elapsed=float(np.median(trials));batch_timings.append(dict(simulation_batch_size=batch,seconds_for_64=elapsed))
        if batch==1:scalar_seconds=elapsed
    chosen_batch=requested_batch or min((x for x in batch_timings if x['simulation_batch_size']!=1),key=lambda x:x['seconds_for_64'])['simulation_batch_size']
    require(chosen_batch in (1,8,16,32,64),'Batch must be one of the memory-benchmarked sizes: 1,8,16,32,64')
    vector_seconds=next(x['seconds_for_64'] for x in batch_timings if x['simulation_batch_size']==chosen_batch)
    # Repeat the balanced independent-cell timing workload after process-pool warmup.
    jobs=[(cell,DELTA_GRID,64,MDE_PERMUTATIONS,None,chosen_batch) for cell in cases*2]
    worker_records=[];baseline=None
    candidates=sorted(set([w for w in (1,2,4) if w<=hardware['max_workers']]+([requested_workers] if requested_workers is not None else [])))
    for workers in candidates:
        pool=None
        if workers>1:
            pool=ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=_worker_init)
            list(pool.map(_curve_job,[(cases[0],(0.,.03),2,MDE_PERMUTATIONS,None,chosen_batch)]*workers))
        times=[]
        try:
            for repeat in range(2):
                start=time.perf_counter()
                result=[_curve_job(job) for job in jobs] if pool is None else list(pool.map(_curve_job,jobs,chunksize=1))
                times.append(time.perf_counter()-start)
                if baseline is None:baseline=result
                else:
                    for a,b in zip(baseline,result):pd.testing.assert_frame_equal(a,b,check_exact=True)
        finally:
            if pool is not None:pool.shutdown()
        worker_records.append(dict(workers=workers,elapsed_seconds=float(np.median(times)),repeat_seconds=times,cell_jobs=len(jobs),outer_replicates_per_job=64,values_bit_identical=True))
    selected=requested_workers or min(worker_records,key=lambda x:x['elapsed_seconds'])['workers']
    require(selected in [x['workers'] for x in worker_records],'Select a benchmarked, memory-safe worker count')
    time1=worker_records[0]['elapsed_seconds'];timesel=next(x['elapsed_seconds'] for x in worker_records if x['workers']==selected)
    mp_speedup=time1/timesel
    # Measure each actual current-cohort group, rather than extrapolating from one n.
    group_timings=[];mde_seconds=0.
    for group in [('macro',t,'Macro') for t in CLASSES]+[('class',t,label) for t,cs in CLASSES.items() for label in cs]:
        elapsed=[]
        for metric in ('NDCG','mMV'):
            cell=next(x for x in cells if (x.meta['level'],x.meta['task'],x.meta['class'])==group and x.meta['metric']==metric and x.meta['K']==3)
            _SIGN_CACHE.get(cell.sizes,MDE_PERMUTATIONS)
            start=time.perf_counter();curve_simulation(cell,n_sim=64,simulation_batch_size=chosen_batch);elapsed.append(time.perf_counter()-start)
        seconds=float(np.mean(elapsed))*N_SIM/64
        group_timings.append(dict(level=group[0],task=group[1],**{'class':group[2]},seconds_per_full_cell=seconds))
        mde_seconds+=195*seconds
    # Prospective fixtures span both tasks and four endpoints. Cache all fixture
    # results to compare exact early stopping with exhaustive search, without reruns.
    design_cases=[next(x for x in cells if x.meta['level']=='macro' and x.meta['task']==task and x.meta['metric']==metric and x.meta['K']==k)
                  for task in CLASSES for metric,k in [('Top-1 accuracy',1),('NDCG',3),('MRR',5),('mMV',10)]]
    prospective_records=[]
    for cell in design_cases:
        stored={};timings={}
        for n in N_GRID:
            sizes=tuple(allocation(n)[cell.meta['task']][label] for label in cell.labels)
            _SIGN_CACHE.get(sizes,MDE_PERMUTATIONS)
            start=time.perf_counter()
            stored[n]=curve_simulation(cell,(0.,)+DESIGN_DELTAS,n_sim=32,sizes=sizes,simulation_batch_size=chosen_batch)
            timings[n]=time.perf_counter()-start
        active_deltas_by_n={}
        def retrieve(n,ds):
            active_deltas_by_n[n]=list(ds)
            return stored[n][stored[n].delta.isin(ds)]
        rows,evaluated=prospective_search(cell,stored[937],simulate=retrieve,n_sim=32)
        for row in rows:
            d=row['delta'];points=[(n,float(stored[n][stored[n].delta==d].detection_probability.min())) for n in N_GRID]
            expected=n80_extract(points)
            for key,value in expected.items():
                require((pd.isna(value) and pd.isna(row[key])) or row[key]==value,'Early N stopping differs from exhaustive grid')
        full=sum(t for n,t in timings.items() if n!=937)*N_SIM/32
        early=sum(timings[n] for n in evaluated if n!=937)*N_SIM/32
        prospective_records.append(dict(**cell.meta,exhaustive_projected_seconds=full,early_projected_seconds=early,evaluated_n=evaluated,
                                       active_deltas_by_n=active_deltas_by_n,n80_matches_exhaustive=True))
    exhaustive=sum(np.mean([r['exhaustive_projected_seconds'] for r in prospective_records if r['task']==task])*195 for task in CLASSES)
    early=sum(np.mean([r['early_projected_seconds'] for r in prospective_records if r['task']==task])*195 for task in CLASSES)
    total_upper=(mde_seconds+exhaustive)/mp_speedup
    return dict(hardware=hardware,selected_workers=selected,simulation_batch_size=chosen_batch,
        batch_benchmarks=batch_timings,worker_benchmarks=worker_records,group_benchmarks=group_timings,prospective_fixture_benchmarks=prospective_records,
        algebraic_reuse_speedup=explicit_seconds/scalar_seconds,vectorization_speedup=scalar_seconds/vector_seconds,
        prospective_early_stopping_speedup=exhaustive/early,multiprocessing_speedup=mp_speedup,
        one_worker_mde_hours=mde_seconds/3600,selected_worker_mde_hours=mde_seconds/mp_speedup/3600,
        one_worker_prospective_hours=early/3600,selected_worker_prospective_hours=early/mp_speedup/3600,
        one_worker_prospective_exhaustive_upper_hours=exhaustive/3600,
        selected_worker_prospective_exhaustive_upper_hours=exhaustive/mp_speedup/3600,
        total_projected_wall_hours=(mde_seconds+early)/mp_speedup/3600,
        conservative_total_projected_wall_hours=total_upper/3600,
        runtime_review_required=bool(total_upper>24*3600),review_budget_hours=24.,
        release_basis='Exhaustive-N workload divided by measured same-machine worker speedup; the early-stopping estimate is reported separately.',
        limitations='Timing fixtures with 32 outer simulations estimate workload rather than scientific detection probabilities. Wall time varies with host load and exact-test or rounding fallbacks.')


def censored_quantile(values,q):
    """All pairs participate; unreached values are right-censored beyond the grid."""
    a=np.sort(np.where(np.isnan(np.asarray(values,dtype=float)),np.inf,np.asarray(values,dtype=float)))
    position=(len(a)-1)*q;lo=int(np.floor(position));hi=int(np.ceil(position));fraction=position-lo
    if not np.isfinite(a[lo]) or (fraction>0 and not np.isfinite(a[hi])):return np.nan
    return float(a[lo] if lo==hi else a[lo]+fraction*(a[hi]-a[lo]))


def compact_summary(mde,prospective):
    rows=[]
    for (task,metric,k,endpoint),part in mde[mde.level=='macro'].groupby(['task','metric','K','endpoint'],sort=False):
        require(len(part)==15,'Macro summary requires all 15 pairs')
        row=dict(task=task,metric=metric,K=k,endpoint=endpoint,
                 n_pairs_MDE80_not_reached_by_010=int(part.MDE80.isna().sum()),
                 summary_population='all 15 pairs; unreached values right-censored; nonidentifiable quantiles NA with beyond-grid display')
        for name,q in [('median',.5),('q25',.25),('q75',.75),('min',0),('max',1)]:
            value=censored_quantile(part.MDE80,q);row[name+'_MDE80']=value
            row[name+'_MDE80_display']=f'{value:.3f}' if np.isfinite(value) else '>0.10 (grid censored)'
        for delta in (.02,.05,.10):
            p=prospective[(prospective.task==task)&(prospective.metric==metric)&(prospective.K==k)&(prospective.delta==delta)]
            require(len(p)==15,'Prospective summary requires all 15 pairs')
            tag=f'delta_{delta:.2f}'
            for name,q in [('median',.5),('min',0),('max',1)]:
                value=censored_quantile(p.N80,q);row[f'{name}_N80_{tag}']=value
                row[f'{name}_N80_{tag}_display']=f'{value:.1f}' if np.isfinite(value) else '>3000 (grid censored)'
            row[f'n_pairs_N80_not_reached_by_3000_{tag}']=int(p.N80.isna().sum())
        rows.append(row)
    return pd.DataFrame(rows)


_SIGN_CACHE=SignCache()

DEFAULT_DESIGN=Path(__file__).resolve().parents[2]/'config/design_sensitivity.json'
EXPECTED_DESIGN_SHA256='4edd3bdcb444f14a6c4a74bb69534e15ebb4e0ec2df1091c1c6fb79f785aed3a'


def load_design(path=DEFAULT_DESIGN):
    config=json.loads(Path(path).read_text())
    digest=hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    require(digest==EXPECTED_DESIGN_SHA256,'Configuration differs from fixed design-sensitivity settings')
    require(config['delta_grid']==list(DELTA_GRID) and config['prospective_deltas']==list(DESIGN_DELTAS) and config['n_grid']==list(N_GRID),'Simulation grid differs')
    require(config['seed']==SEED and config['n_simulations']==N_SIM and config['permutations']==MDE_PERMUTATIONS,'Simulation seed/count differs')
    require(config['alpha']==ALPHA and config['target']==TARGET and config['tolerance']==TOL,'Simulation thresholds differ')
    s1.load_design()
    return config


def load_inputs(patient,output,design=DEFAULT_DESIGN):
    patient,output,design=map(Path,(patient,output,design))
    require(not output.exists(),'Design sensitivity output directory already exists; choose a new directory')
    config=load_design(design)
    watched={str(p):sha(p) for p in (patient,design,s1.DEFAULT_DESIGN,Path(__file__),Path(s1.__file__))}
    require(SEED not in (s1.PERM_SEED,s1.BOOT_SEED,2026091902),'Design sensitivity seed must differ from inference and ranking seeds')
    _,arrays,ids=s1.prepare(patient)
    cells=build_cells(arrays)
    keys=[tuple(c.meta[k] for k in ('level','task','class','metric','K','method_A','method_B')) for c in cells]
    require(len(set(keys))==1755 and sum(c.meta['level']=='class' for c in cells)==1365,'Incomplete/duplicate formal cells')
    return dict(cells=cells,watched=watched,patient_sha256=watched[str(patient)],config=config,output=output)


def verify_unchanged(frozen):
    require(all(sha(p)==h for p,h in frozen['watched'].items()),'Patient/configuration/source file changed')

def validate(frozen,workers=None,simulation_batch_size=None):
    print('Comparing primary-inference sign flips with cached A +/- delta*B...',flush=True)
    equivalence=algebraic_equivalence(frozen['cells'])
    print('Equivalence PASS:',equivalence['paired_tests_checked'],'identical extreme counts, p-values and decisions.',flush=True)
    print('Benchmarking batch sizes, worker counts and prospective early stopping using timing fixtures...',flush=True)
    runtime=optimization_benchmark(frozen['cells'],workers,simulation_batch_size)
    verify_unchanged(frozen)
    require(not frozen['output'].exists(),'Output directory appeared during validation')
    report=dict(validation_pass=True,final_simulation_executed=False,selected_permutations=MDE_PERMUTATIONS,
                optimization_equivalence=equivalence,benchmark=runtime,seed=SEED,n_simulations=N_SIM,
                null_acceptance_counts_99=null_envelope(N_SIM),input_files_unchanged=True)
    print(json.dumps(report,indent=2),flush=True)
    print('VALIDATION PASS',flush=True)
    print('COMPUTATIONAL REVIEW '+('REVIEW REQUIRED: projected runtime exceeds 24 hours; simulation blocked.' if runtime['runtime_review_required'] else 'PASS: conservative projected wall time is at most 24 hours; timing review complete.'),flush=True)
    return report


def full_run(frozen,report,output,ambiguity):
    require(not report['benchmark']['runtime_review_required'],'Projected runtime exceeds the feasibility budget; computational review required before simulation')
    require(not output.exists(),'Output directory already exists')
    output.mkdir(parents=True)
    count=report['selected_permutations'];curves=[];mde_rows=[];design_rows=[]
    with (output/'design_sensitivity_run.log').open('w') as log:
        log.write('Design sensitivity: common-class location shifts; unadjusted two-sided tests at alpha=.05.\n');log.flush()
        workers=report['benchmark']['selected_workers'];batch=report['benchmark']['simulation_batch_size']
        jobs=[(c,count,batch,ambiguity) for c in frozen['cells']]
        pool=None
        if workers>1:
            pool=ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=_worker_init)
        iterator=map(_full_cell_job,jobs) if pool is None else pool.map(_full_cell_job,jobs,chunksize=1)
        try:
            for i,(curve,row,design) in enumerate(iterator):
                curves.append(curve);mde_rows.append(row);design_rows.extend(design)
                if i%15==0:log.write(f'Completed cell {i+1}/1755\n');log.flush()
        finally:
            if pool is not None:pool.shutdown()
        mde=pd.DataFrame(mde_rows);prospective=pd.DataFrame(design_rows)
        tables={'mde_curve.csv':pd.concat(curves,ignore_index=True),'mde80.csv':mde,'prospective_design.csv':prospective,'design_sensitivity_summary.csv':compact_summary(mde,prospective)}
        require(len(tables['mde_curve.csv'])==38610 and len(mde)==1755 and len(prospective)==1950,'Final row coverage mismatch')
        for name,table in tables.items():table.to_csv(output/name,index=False,na_rep='NA')
        verify_unchanged(frozen)
        report.update(verdict='PASS',final_simulation_executed=True,
            output_sha256={name:sha(output/name) for name in tables},input_sha256=frozen['patient_sha256'],
            source_sha256={str(p):sha(p) for p in (Path(__file__),Path(s1.__file__))},
            delta_grid=DELTA_GRID,n_grid=N_GRID,common_class_shift_limitation='Same shift in every class; does not cover all heterogeneous class-effect configurations.',
            coarse_endpoint_limitation='Shift model does not reproduce exact attainable values; synthetic differences are never clipped.',
            boundary_review_rule='Flag any nonzero out-of-bounds fraction; no unprespecified materiality threshold.',
            mde_nonmonotonic_policy=ambiguity,
            rng='Residual draws use per-cell/per-replicate design-sensitivity seed keys. Cached signs share a stable weight-configuration key across outer replicates, cells, endpoints, deltas and directions. Exact-test and zero-mask rules use the primary-inference test. Worker and batch counts are excluded from RNG keys.',
            optimization='A/B algebraic reuse, bounded compact sign cache, float64 batched products, exact/rounding fallback, first-crossing N early stopping with N937 always retained.',
            prospective_saved_grid='Only evaluated candidates are recorded; no values fabricated after a first qualifying N80. Current N937 is always present.')
        (output/'design_sensitivity_validation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        log.write('PASS: design-sensitivity outputs and integrity hashes saved.\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True,help='Patient-level metrics CSV')
    parser.add_argument('--design',type=Path,default=DEFAULT_DESIGN,help='Fixed scientific configuration; changes are rejected')
    parser.add_argument('--output-dir',type=Path,required=True,help='New output directory under results/ or an external location')
    parser.add_argument('--validate-only',action='store_true',help='Run computational equivalence checks and timing benchmarks; computationally expensive')
    parser.add_argument('--workers',type=int,help='Process count within physical-core and memory bounds')
    parser.add_argument('--simulation-batch-size',type=int,choices=(1,8,16,32,64),help='Outer batch size from the supported timing-benchmark grid')
    args=parser.parse_args()
    try:
        with threadpool_limits(limits=1):
            frozen=load_inputs(args.input,args.output_dir,args.design)
            report=validate(frozen,args.workers,args.simulation_batch_size)
            if not args.validate_only:full_run(frozen,report,args.output_dir,'joint')
    except (ValueError,KeyError,OSError,TypeError) as error:
        parser.exit(2,str(error)+'\n')


if __name__=='__main__':main()
