"""Evaluate Pareto dominance across seven native profile criteria."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from reliability_profiles import indicator_relationships as phase_d, display_transforms as phase_e

TOL=1e-12

TASKS=('site','diagnosis')

METHODS=('HSHR','RetCCL','RetCCL-R','SISH','SISH-R','Yottixel')

PAIRS=tuple(itertools.combinations(range(6),2))

NATIVE=('performance_mean_rank','sampling_mean_abs_rank_displacement','patient_P10_mean_rank','macro_class_repr_mean_rank','metric_robustness','depth_robustness','slide_robustness')

DISPLAY=('performance_score','sampling_score','patient_score','class_repr_score','metric_robustness_score','depth_robustness_score','slide_robustness_score')

VALUES=('u_performance','u_sampling','u_patient','u_class','u_metric','u_depth','u_slide')

def require(ok,message):
    if not ok:raise ValueError(message)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def encode(x):return json.dumps(x,separators=(',',':'),allow_nan=False)

def write_json(path,x):Path(path).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')

def check_hashes(mapping):
    for path,h in mapping.items():require(Path(path).is_file() and sha(path)==h,'Protected source changed: '+path)

def pareto_relation(a,b):
    diff=np.asarray(a)-np.asarray(b)
    better=np.flatnonzero(diff>TOL);worse=np.flatnonzero(diff < -TOL);ties=np.flatnonzero(np.abs(diff)<=TOL)
    return len(worse)==0 and len(better)>0,len(better)==0 and len(worse)>0,len(better)>0 and len(worse)>0,better,worse,ties

def pareto_tables(inputs):
    pairs=[];front=[]
    for task in TASKS:
        group=inputs[inputs.task.eq(task)].set_index('method').loc[list(METHODS)]
        values=group[list(VALUES)].to_numpy();native=group[list(NATIVE)].to_numpy()
        wins=np.zeros(6,dtype=int);losses=np.zeros(6,dtype=int)
        for i,j in PAIRS:
            ab,ba,trade,a,b,t=pareto_relation(values[i],values[j])
            oriented_native=(native[i]-native[j])*np.array([-1,-1,-1,-1,1,1,1])
            require(np.array_equal(np.flatnonzero(oriented_native>TOL),a) and np.array_equal(np.flatnonzero(oriented_native < -TOL),b),'Native/value Pareto direction differs')
            pairs.append(dict(task=task,method_A=METHODS[i],method_B=METHODS[j],A_dominates_B=ab,B_dominates_A=ba,tradeoff_present=trade,
                quantities_A_better=encode([VALUES[k] for k in a]),quantities_B_better=encode([VALUES[k] for k in b]),quantities_tied=encode([VALUES[k] for k in t])))
            if ab:wins[i]+=1;losses[j]+=1
            if ba:wins[j]+=1;losses[i]+=1
        for i,method in enumerate(METHODS):front.append(dict(task=task,method=method,is_pareto_nondominated=bool(losses[i]==0),n_methods_dominated=int(wins[i]),n_methods_dominating_this_method=int(losses[i])))
    return pd.DataFrame(pairs),pd.DataFrame(front)

def gate_passes(front):return bool(front.groupby('task').is_pareto_nondominated.sum().ge(2).any())

def prepare_criteria(summary):
    """Apply theoretical benefit functions to validated native profile criteria."""
    phase_e.validate_native(summary)
    index=pd.MultiIndex.from_product([TASKS,METHODS],names=['task','method'])
    native=summary.set_index(['task','method']).loc[index,list(NATIVE)].reset_index()
    values=native.copy()
    for i,(q,v) in enumerate(zip(NATIVE,VALUES)):
        x=native[q].to_numpy()
        lo,hi=(1,6) if i in [0,2,3] else (0,5) if i==1 else (0,1)
        require(((x>=lo)&(x<=hi)).all(),'Native criterion outside theoretical bounds: '+q)
        values[v]=(6-x)/5 if i in [0,2,3] else 1-x/5 if i==1 else x
    require(((values[list(VALUES)]>=0)&(values[list(VALUES)]<=1)).all().all(),'Value functions outside [0,1]')
    return values


E_INPUTS=('reliability_profile_final_display.csv','reliability_profile_final_definitions.json','reliability_profile_final_validation.json')
OUTPUT_NAMES=('pareto_pairwise_dominance.csv','pareto_front_summary.csv','pareto_validation.json')


def load_inputs(phase_c_dir,phase_d_dir=None,phase_e_dir=None):
    """Native Profiles supplies criteria; optional inputs cross-validate context and provenance."""
    native,protected=phase_d.load_inputs(phase_c_dir)
    if phase_d_dir is not None:
        checked,extra,_=phase_e.load_inputs(phase_c_dir,phase_d_dir)
        pd.testing.assert_frame_equal(prepare_criteria(native),prepare_criteria(checked),check_exact=True)
        protected.update(extra)
    result=prepare_criteria(native)
    if phase_e_dir is not None:
        root=Path(phase_e_dir).resolve()
        paths=[root/n for n in E_INPUTS]
        require(all(p.is_file() for p in paths),'Required Display Transforms file is missing')
        protected.update({str(p):sha(p) for p in paths})
        record=json.loads(paths[2].read_text())
        require(isinstance(record,dict),'Display Transforms validation must be a JSON object')
        require(record.get('status')=='PASS','Display Transforms must be PASS')
        phase_e.verify_registered(root,record,E_INPUTS[:2],protected)
        claims=record.get('source_sha256',{})
        require(isinstance(claims,dict),'Display Transforms source hashes must be an object')
        for name in phase_d.INPUT_NAMES:
            hashes=[h for p,h in claims.items() if Path(p).name==name]
            require(hashes and set(hashes)=={protected[str(Path(phase_c_dir).resolve()/name)]},'Native Profiles/Display Transforms provenance differs: '+name)
        if phase_d_dir is not None:
            for name in phase_e.D_INPUTS:
                hashes=[h for p,h in claims.items() if Path(p).name==name]
                require(hashes and set(hashes)=={protected[str(Path(phase_d_dir).resolve()/name)]},'Indicator Relationships/Display Transforms provenance differs: '+name)
        definitions=json.loads(paths[1].read_text())
        require(definitions['n_conceptual_dimensions']==5 and definitions['n_plotted_spokes']==7,'Conceptual hierarchy differs')
        require([s['native_statistic'] for s in definitions['spokes']]==list(NATIVE),'Native input order differs')
        display=pd.read_csv(paths[0],float_precision='round_trip')
        phase_e.validate_native(display)
        display=display.set_index(['task','method']).loc[pd.MultiIndex.from_product([TASKS,METHODS],names=['task','method'])]
        for field,value,score in zip(NATIVE,VALUES,DISPLAY):
            require(np.array_equal(result[field].to_numpy(),display[field].to_numpy()),'Display Transforms native values differ')
            require(np.isfinite(display[score]).all() and np.max(np.abs(result[value].to_numpy()-display[score].to_numpy()/100))<=TOL,'Display Transforms value-function reproduction failed')
    check_hashes(protected)
    return result,protected


def generate(phase_c_dir,output,phase_d_dir=None,phase_e_dir=None):
    output=Path(output).resolve()
    require(not output.exists(),'Output directory exists; refusing overwrite')
    inputs,protected=load_inputs(phase_c_dir,phase_d_dir,phase_e_dir)
    dominance,front=pareto_tables(inputs)
    other_d,other_f=pareto_tables(inputs.iloc[::-1])
    pd.testing.assert_frame_equal(dominance,other_d,check_exact=True)
    pd.testing.assert_frame_equal(front,other_f,check_exact=True)
    check_hashes(protected)
    with tempfile.TemporaryDirectory(prefix='pareto-') as temporary:
        stage=Path(temporary)
        for name,frame in zip(OUTPUT_NAMES,(dominance,front)):
            frame.to_csv(stage/name,index=False)
            pd.testing.assert_frame_equal(frame,pd.read_csv(stage/name,float_precision='round_trip'),check_exact=True)
        report=dict(status='PASS',seven_quantities=True,tasks_separate=True,TOL=TOL,
            n_tasks=2,n_methods=6,n_operational_quantities=7,n_top_level_dimensions=5,
            pareto_gate_passed=gate_passes(front),source_files_unchanged=True,source_sha256=protected,
            code_sha256=sha(__file__),output_sha256={p.name:sha(p) for p in stage.iterdir()},
            indicator_relationships_validation_supplied=phase_d_dir is not None,display_transforms_validation_supplied=phase_e_dir is not None)
        write_json(stage/OUTPUT_NAMES[2],report)
        check_hashes(protected)
        output.mkdir(parents=True,exist_ok=False)
        for name in OUTPUT_NAMES:
            with (output/name).open('xb') as handle:handle.write((stage/name).read_bytes())
    check_hashes(protected)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase-c-dir',type=Path,required=True,help='Validated Native Profiles directory')
    parser.add_argument('--phase-d-dir',type=Path,help='Optional Indicator Relationships validation directory')
    parser.add_argument('--phase-e-dir',type=Path,help='Optional Display Transforms validation directory')
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    generate(args.phase_c_dir,args.output_dir,args.phase_d_dir,args.phase_e_dir)


if __name__=='__main__':main()
