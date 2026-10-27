"""Evaluate preference sensitivity using hierarchical SMAA weights."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from preference_analysis import pareto
from preference_analysis.pareto import TOL, TASKS, METHODS, PAIRS, NATIVE, VALUES, require, sha, check_hashes, write_json

N_DRAWS=200000

TOP=('performance','sampling_stability','patient_performance','class_representativeness','evaluation_robustness')

INNER=('metric_choice','retrieval_depth','slide_representation')

EFFECTIVE=('performance','sampling','patient','class','w5_v_metric','w5_v_depth','w5_v_slide')

PRIORS={'primary':dict(alpha=1,seed=2026092701),'sensitivity':dict(alpha=2,seed=2026092702)}

CAUTION='First-rank acceptability is a frequency over sampled admissible preference weights, not the probability that a method is truly best.'

UTILITY_NOTE='Temporary weighted utilities are preference-conditioned decision values, not global reliability scores.'

def array_sha(array):return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()

def sample_weights(alpha,seed,n=N_DRAWS):
    rng=np.random.Generator(np.random.PCG64(seed))
    outer=rng.dirichlet(np.full(5,alpha,dtype=float),size=n)
    inner=rng.dirichlet(np.full(3,alpha,dtype=float),size=n)
    return outer,inner

def effective_weights(outer,inner):
    require(outer.ndim==inner.ndim==2 and outer.shape[1]==5 and inner.shape==(len(outer),3),'Five outer and three nested weights required')
    require(np.isfinite(outer).all() and np.isfinite(inner).all() and (outer>=0).all() and (inner>=0).all(),'Invalid preference weights')
    require(np.max(np.abs(outer.sum(axis=1)-1))<=TOL and np.max(np.abs(inner.sum(axis=1)-1))<=TOL,'Outer/inner weights must sum to one')
    effective=np.column_stack((outer[:,:4],outer[:,4,None]*inner))
    require(np.max(np.abs(effective.sum(axis=1)-1))<=TOL,'Effective seven weights must sum to one')
    return effective

def utilities(values,effective):
    require(values.shape==(6,7),'Fixed criteria must describe six methods and seven quantities in one task')
    result=effective@values.T
    require(np.isfinite(result).all(),'Nonfinite preference-conditioned utilities')
    return result

def rank_contributions(utility):
    """Descending bounded-span tie groups; split mass across occupied positions."""
    require(utility.ndim==2 and utility.shape[1]==6 and np.isfinite(utility).all(),'Need six utility values per draw')
    n=len(utility);order=np.argsort(-utility,axis=1,kind='stable')
    sorted_u=np.take_along_axis(utility,order,axis=1)
    result=np.zeros((n,6,6),dtype=float)
    result[np.arange(n)[:,None],order,np.arange(6)[None,:]]=1
    tied_rows=np.flatnonzero(np.any(sorted_u[:,:-1]-sorted_u[:,1:]<=TOL,axis=1))
    for row in tied_rows:
        result[row]=0;start=0
        while start<6:
            end=start+1
            while end<6 and sorted_u[row,start]-sorted_u[row,end]<=TOL:end+=1
            result[row,order[row,start:end,None],np.arange(start,end)[None,:]]=1/(end-start)
            start=end
    require(np.max(np.abs(result.sum(axis=1)-1))<=TOL and np.max(np.abs(result.sum(axis=2)-1))<=TOL,'Per-draw rank allocations must be doubly stochastic')
    return result,int(len(tied_rows))

def acceptability(contributions):
    n=len(contributions);require(n>1,'Need at least two weight draws for MC variance')
    probabilities=contributions.mean(axis=0)
    # Sample empirical variance of fractional contributions, divided by N.
    se=np.sqrt(contributions.var(axis=0,ddof=1)/n)
    return probabilities,se

def central_weights(first,weights):
    mass=first.sum(axis=0)
    averages=np.full((6,weights.shape[1]),np.nan)
    positive=mass>0
    averages[positive]=(first.T@weights)[positive]/mass[positive,None]
    require(np.isfinite(averages[positive]).all() and ((averages[positive]>=0)&(averages[positive]<=1)).all(),'Invalid central weights')
    require(not positive.any() or np.max(np.abs(averages[positive].sum(axis=1)-1))<=TOL,'Central weights do not sum to one')
    return averages,mass

def validate_pareto_utility(task,prior,utility,contributions,dominance):
    records=[]
    for row in dominance[dominance.task.eq(task)].itertuples():
        A=METHODS.index(row.method_A);B=METHODS.index(row.method_B)
        if row.A_dominates_B:better,worse=A,B
        elif row.B_dominates_A:better,worse=B,A
        else:continue
        maximum=float(np.max(utility[:,worse]-utility[:,better]));unique=int(np.sum(contributions[:,worse,0]==1))
        require(maximum<=TOL,'Pareto-dominated method exceeded its dominator')
        require(unique==0,'Strictly Pareto-dominated method uniquely first')
        records.append(dict(task=task,prior=prior,dominator=METHODS[better],dominated=METHODS[worse],max_dominated_minus_dominator=maximum,unique_first_draws=unique,status='PASS'))
    return records

def prior_sensitivity(rank,first):
    rows=[]
    for task in TASKS:
        for method in METHODS:
            a=rank[rank.task.eq(task)&rank.method.eq(method)&rank.prior.eq('primary')].sort_values('rank').rank_acceptability.to_numpy()
            b=rank[rank.task.eq(task)&rank.method.eq(method)&rank.prior.eq('sensitivity')].sort_values('rank').rank_acceptability.to_numpy()
            rows.append(dict(task=task,method=method,primary_first_rank_acceptability=float(a[0]),sensitivity_first_rank_acceptability=float(b[0]),
                first_rank_acceptability_difference=float(b[0]-a[0]),absolute_first_rank_difference=float(abs(b[0]-a[0])),rank_acceptability_L1_distance=float(np.abs(b-a).sum())))
    return pd.DataFrame(rows)

def run_smaa(inputs,dominance,front):
    rows={name:[] for name in ('rank','first','top','inner','effective','pair','summary')}
    validation=dict(weight_checks={},convergence=[],pareto_consistency=[],task_weight_hashes={},tie_draws={},fixed_criterion_sha256={},max_weight_sum_error=0.,max_rank_probability_sum_error=0.)
    stored={}
    for prior,settings in PRIORS.items():
        outer,inner=sample_weights(settings['alpha'],settings['seed']);effective=effective_weights(outer,inner)
        require(len(outer)==len(inner)==N_DRAWS and (outer>0).all() and (inner>0).all(),'Expected 200000 strictly positive Dirichlet draws')
        stored[prior+'_outer_weights']=outer;stored[prior+'_inner_weights']=inner
        hashes=dict(outer=array_sha(outer),inner=array_sha(inner),effective=array_sha(effective))
        error=float(max(np.abs(outer.sum(axis=1)-1).max(),np.abs(inner.sum(axis=1)-1).max(),np.abs(effective.sum(axis=1)-1).max()))
        validation['max_weight_sum_error']=max(error,validation['max_weight_sum_error'])
        validation['weight_checks'][prior]=dict(n_draws=N_DRAWS,strictly_positive=True,outer_shape=list(outer.shape),inner_shape=list(inner.shape),sha256=hashes,status='PASS')
        for task in TASKS:
            values=inputs[inputs.task.eq(task)].set_index('method').loc[list(METHODS),list(VALUES)].to_numpy()
            before=array_sha(values);validation['fixed_criterion_sha256'][task]=before
            # The very same arrays are reused; no task-specific random call.
            validation['task_weight_hashes'][task+'_'+prior]=dict(outer=array_sha(outer),inner=array_sha(inner),effective=array_sha(effective))
            utility=utilities(values,effective);contributions,n_tied=rank_contributions(utility)
            probs,se=acceptability(contributions);first=contributions[:,:,0]
            top,mass=central_weights(first,outer);inside,_=central_weights(first,inner);eff,_=central_weights(first,effective)
            np.testing.assert_allclose(eff[:,:4],top[:,:4],rtol=0,atol=TOL,equal_nan=True)
            half=N_DRAWS//2;difference=float(np.max(np.abs(contributions[:half].mean(axis=0)-contributions[half:].mean(axis=0))))
            validation['convergence'].append(dict(task=task,prior=prior,first_half_draws=half,second_half_draws=half,maximum_absolute_difference=difference))
            validation['tie_draws'][task+'_'+prior]=n_tied
            validation['pareto_consistency']+=validate_pareto_utility(task,prior,utility,contributions,dominance)
            sumerror=float(max(np.abs(probs.sum(axis=0)-1).max(),np.abs(probs.sum(axis=1)-1).max()))
            validation['max_rank_probability_sum_error']=max(sumerror,validation['max_rank_probability_sum_error']);require(sumerror<=TOL,'Rank acceptability margins do not sum to one')
            for i,method in enumerate(METHODS):
                for r in range(6):rows['rank'].append(dict(task=task,prior=prior,method=method,rank=r+1,rank_acceptability=float(probs[i,r]),mc_standard_error=float(se[i,r])))
                rows['first'].append(dict(task=task,prior=prior,method=method,first_rank_acceptability=float(probs[i,0]),mc_standard_error=float(se[i,0]),effective_first_rank_draw_equivalent=float(mass[i])))
                for key,labels,values_c in [('top',TOP,top),('inner',INNER,inside),('effective',EFFECTIVE,eff)]:
                    row=dict(task=task,prior=prior,method=method,first_rank_weight_mass=float(mass[i]),first_rank_mass_fraction=float(probs[i,0]),
                        undefined_reason='' if mass[i]>0 else 'No sampled first-rank membership; central weights undefined')
                    row.update({label:float(v) for label,v in zip(labels,values_c[i])});rows[key].append(row)
                maximum=probs[i].max();modes=np.flatnonzero(np.abs(probs[i]-maximum)<=TOL)+1
                positive=probs[i]>0;entropy=float(-np.sum(probs[i,positive]*np.log(probs[i,positive])))
                nondominated=bool(front[front.task.eq(task)&front.method.eq(method)].iloc[0].is_pareto_nondominated)
                rows['summary'].append(dict(task=task,prior=prior,method=method,pareto_nondominated=nondominated,first_rank_acceptability=float(probs[i,0]),
                    most_frequent_rank='|'.join(map(str,modes)),expected_rank_descriptive=float(probs[i]@np.arange(1,7)),rank_acceptability_entropy=entropy,first_rank_weight_mass=float(mass[i])))
            for i,j in PAIRS:
                diff=utility[:,i]-utility[:,j];win=float(np.mean(diff>TOL));loss=float(np.mean(diff < -TOL));tie=float(np.mean(np.abs(diff)<=TOL))
                require(abs(win+loss+tie-1)<=TOL,'Pairwise preference frequencies do not partition draws')
                rows['pair'].append(dict(task=task,prior=prior,method_A=METHODS[i],method_B=METHODS[j],A_preferred_frequency=win,B_preferred_frequency=loss,utility_tie_frequency=tie))
            require(array_sha(values)==before,'Fixed criterion values changed')
        require(validation['task_weight_hashes']['site_'+prior]==validation['task_weight_hashes']['diagnosis_'+prior],'Tasks did not share exact weights')
        print(f'{prior}: {N_DRAWS} shared weight configurations; Site and Diagnosis complete.',flush=True)
    tables={key:pd.DataFrame(value) for key,value in rows.items()}
    tables['sensitivity']=prior_sensitivity(tables['rank'],tables['first'])
    reference=[];outer=np.full((1,5),.2);inner=np.full((1,3),1/3);effective=effective_weights(outer,inner)
    for task in TASKS:
        values=inputs[inputs.task.eq(task)].set_index('method').loc[list(METHODS),list(VALUES)].to_numpy();u=utilities(values,effective);alloc,_=rank_contributions(u)
        for i,method in enumerate(METHODS):reference.append(dict(task=task,method=method,preference_conditioned_reference_value=float(u[0,i]),
            tie_aware_reference_rank=float(alloc[0,i]@np.arange(1,7)),outer_weight_each=.2,inner_weight_each=1/3,reference_only=True))
    tables['equal']=pd.DataFrame(reference)
    return tables,validation,stored

def interpretation(tables,front):
    first=tables['first'];top=tables['top'];sensitivity=tables['sensitivity'];notes=[CAUTION,UTILITY_NOTE,
        'Criterion values are fixed. Linear value functions are prespecified preference-model inputs, not comparable scientific effect-size units.',
        'Central weights are conditional averages. First-rank weight mass is the sum of fractional first-place contributions (draw-equivalents), not a method-quality probability.',
        'Entropy uses natural logarithms. MC standard errors use sample variance of per-draw fractional rank contributions divided by N.']
    leader_changes=[];multiple=False
    for task in TASKS:
        nd=front[front.task.eq(task)&front.is_pareto_nondominated].method.tolist();notes += ['\n'+task.upper(),'Pareto-nondominated: '+', '.join(nd)]
        leaders=[]
        for prior in PRIORS:
            part=first[first.task.eq(task)&first.prior.eq(prior)];nonzero=part[part.first_rank_acceptability.gt(0)]
            multiple=multiple or len(nonzero)>1
            maximum=part.first_rank_acceptability.max();lead=set(part[np.abs(part.first_rank_acceptability-maximum)<=TOL].method);leaders.append(lead)
            notes.append(prior+': first-rank membership '+', '.join(f'{r.method}={r.first_rank_acceptability:.6f} (mass={r.effective_first_rank_draw_equivalent:g})' for r in nonzero.itertuples()))
            notes.append('First-rank membership is spread across '+str(len(nonzero))+' methods; largest share '+f'{maximum:.6f}'+' for '+', '.join(sorted(lead))+'.')
            for row in top[top.task.eq(task)&top.prior.eq(prior)&top.first_rank_weight_mass.gt(0)].to_dict('records'):
                above=[f'{name}={row[name]:.4f}' for name in TOP if row[name]>.2+TOL]
                notes.append(f"{prior}, {row['method']}: central top-level weights above the balanced 0.20 reference: "+', '.join(above)+f"; first-rank mass={row['first_rank_weight_mass']:g}. This is conditional on the sampled preferences.")
        changed=leaders[0]!=leaders[1];leader_changes.append(changed)
        part=sensitivity[sensitivity.task.eq(task)]
        notes.append('Dirichlet(2) minus Dirichlet(1): '+', '.join(f'{r.method}: first-rank shift={r.first_rank_acceptability_difference:+.6f}, rank-vector L1={r.rank_acceptability_L1_distance:.6f}' for r in part.itertuples()))
        notes.append('The largest first-rank membership set '+('changes' if changed else 'does not change')+' between the two priors. Magnitudes are reported without a materiality threshold; rare nonzero memberships depend on finite Monte Carlo coverage.')
    status='PRIOR_SENSITIVE' if any(leader_changes) else 'POTENTIALLY_INFORMATIVE' if multiple else 'LIMITED_INCREMENTAL_INFORMATION'
    notes += ['\nSMAA incremental-value status: '+status,
        'Decision-support rationale: '+('The identity of the largest first-rank membership set changes under the prespecified prior.' if any(leader_changes) else 'Multiple methods attain first-rank membership under different preferences; central weights describe which preferences favor those profiles.' if multiple else 'Only one method attains sampled first-rank membership; consult the lower-rank distributions for any additional detail.'),
        'SMAA adds preference-region frequencies and conditional preference descriptions to the Pareto set; these depend on the chosen prior and linear value functions. These summaries support preference-conditioned decisions without establishing universal method superiority.']
    return status,'\n'.join(notes)+'\n'

TABLE_NAMES={
    'rank':'smaa_rank_acceptability.csv','first':'smaa_first_rank_acceptability.csv',
    'top':'smaa_central_weights_top_level.csv','inner':'smaa_central_weights_robustness.csv',
    'effective':'smaa_central_weights_effective.csv','pair':'smaa_pairwise_preference_frequency.csv',
    'sensitivity':'smaa_prior_sensitivity.csv','equal':'smaa_equal_weight_reference.csv','summary':'smaa_pilot_summary.csv'}
OUTPUT_NAMES=('smaa_input_values.csv',*TABLE_NAMES.values(),'smaa_weight_draws.npz','smaa_interpretation_notes.txt','smaa_validation.json')
PAIR_COLUMNS=('task','method_A','method_B','A_dominates_B','B_dominates_A','tradeoff_present','quantities_A_better','quantities_B_better','quantities_tied')
FRONT_COLUMNS=('task','method','is_pareto_nondominated','n_methods_dominated','n_methods_dominating_this_method')


def validate_saved_pareto(inputs,dominance,front):
    """Check supplied relationships/counts against criteria; do not regenerate Pareto artifacts."""
    require(tuple(dominance)==PAIR_COLUMNS and tuple(front)==FRONT_COLUMNS,'Saved Pareto schema differs')
    pairs=[(t,METHODS[i],METHODS[j]) for t in TASKS for i,j in PAIRS]
    keys=list(zip(dominance.task,dominance.method_A,dominance.method_B))
    require(len(keys)==30 and len(set(keys))==30 and set(keys)==set(pairs),'Saved Pareto pair grid differs')
    grid=[(t,m) for t in TASKS for m in METHODS]
    require(len(front)==12 and not front.duplicated(['task','method']).any() and set(zip(front.task,front.method))==set(grid),'Saved Pareto front grid differs')
    for column in PAIR_COLUMNS[3:6]:require(dominance[column].map(lambda x:isinstance(x,(bool,np.bool_))).all(),'Invalid Pareto boolean: '+column)
    require(front.is_pareto_nondominated.map(lambda x:isinstance(x,(bool,np.bool_))).all(),'Invalid nondominated flags')
    dominance=dominance.set_index(['task','method_A','method_B']).loc[pd.MultiIndex.from_tuples(pairs,names=['task','method_A','method_B'])].reset_index()
    front=front.set_index(['task','method']).loc[pd.MultiIndex.from_tuples(grid,names=['task','method'])].reset_index()
    values=inputs.set_index(['task','method'])
    for row in dominance.itertuples():
        a=values.loc[(row.task,row.method_A)];b=values.loc[(row.task,row.method_B)]
        diff=a[list(VALUES)].to_numpy(dtype=float)-b[list(VALUES)].to_numpy(dtype=float)
        better=np.flatnonzero(diff>TOL);worse=np.flatnonzero(diff < -TOL);tied=np.flatnonzero(np.abs(diff)<=TOL)
        native=(a[list(NATIVE)].to_numpy(dtype=float)-b[list(NATIVE)].to_numpy(dtype=float))*np.array([-1,-1,-1,-1,1,1,1])
        require(np.array_equal(np.flatnonzero(native>TOL),better) and np.array_equal(np.flatnonzero(native < -TOL),worse),'Native/value Pareto direction differs')
        require((row.A_dominates_B,row.B_dominates_A,row.tradeoff_present)==(len(worse)==0 and len(better)>0,len(better)==0 and len(worse)>0,len(better)>0 and len(worse)>0),'Saved Pareto relationships differ from supplied criteria')
        for field,indices in (('quantities_A_better',better),('quantities_B_better',worse),('quantities_tied',tied)):
            require(json.loads(getattr(row,field))==[VALUES[i] for i in indices],'Saved Pareto criterion lists differ')
    for row in front.itertuples():
        group=dominance[dominance.task.eq(row.task)]
        wins=int(((group.method_A.eq(row.method)&group.A_dominates_B)|(group.method_B.eq(row.method)&group.B_dominates_A)).sum())
        losses=int(((group.method_A.eq(row.method)&group.B_dominates_A)|(group.method_B.eq(row.method)&group.A_dominates_B)).sum())
        require(row.n_methods_dominated==wins and row.n_methods_dominating_this_method==losses and row.is_pareto_nondominated==(losses==0),'Saved Pareto counts/front disagree')
    return dominance,front


def load_inputs(phase_c_dir,pareto_dir,phase_d_dir=None,phase_e_dir=None):
    inputs,protected=pareto.load_inputs(phase_c_dir,phase_d_dir,phase_e_dir)
    root=Path(pareto_dir).resolve();paths=[root/n for n in pareto.OUTPUT_NAMES]
    require(all(p.is_file() for p in paths),'Required saved Pareto file is missing')
    protected.update({str(p):sha(p) for p in paths})
    record=json.loads(paths[2].read_text())
    require(isinstance(record,dict) and record.get('status')=='PASS' and record.get('seven_quantities') is True and record.get('tasks_separate') is True,'Validated seven-quantity task-separated Pareto evidence required')
    for field,expected in (('TOL',TOL),('n_tasks',2),('n_methods',6),('n_operational_quantities',7),('n_top_level_dimensions',5)):
        if field in record:require(record[field]==expected,'Saved Pareto metadata differs: '+field)
    require(isinstance(record.get('output_sha256'),dict),'Missing Pareto output hashes')
    for path in paths[:2]:require(record['output_sha256'].get(path.name)==protected[str(path)],'Saved Pareto hash mismatch: '+path.name)
    # Historical Pareto reports can lack source hashes; supplied claims must verify Native Profiles
    # and any claimed optional validation inputs supplied for this run.
    if 'source_sha256' in record:
        claims=record['source_sha256'];require(isinstance(claims,dict),'Invalid Pareto source hashes')
        for name in pareto.phase_d.INPUT_NAMES:
            hashes=[h for path,h in claims.items() if Path(path).name==name]
            require(hashes and set(hashes)=={protected[str(Path(phase_c_dir).resolve()/name)]},'Native Profiles/Pareto provenance differs: '+name)
        for directory,names in ((phase_d_dir,pareto.phase_e.D_INPUTS),(phase_e_dir,pareto.E_INPUTS)):
            if directory is None:continue
            for name in names:
                hashes=[h for path,h in claims.items() if Path(path).name==name]
                if hashes:require(set(hashes)=={protected[str(Path(directory).resolve()/name)]},'Optional input/Pareto provenance differs: '+name)
    dominance=pd.read_csv(paths[0],float_precision='round_trip',keep_default_na=False)
    front=pd.read_csv(paths[1],float_precision='round_trip',keep_default_na=False)
    dominance,front=validate_saved_pareto(inputs,dominance,front)
    gate=pareto.gate_passes(front)
    if 'pareto_gate_passed' in record:require(record['pareto_gate_passed']==gate,'Saved Pareto gate differs')
    require(gate,'SMAA preference analysis not justified: no task has multiple nondominated configurations')
    check_hashes(protected)
    return inputs,dominance,front,protected


def save_csv_exact(frame,path):
    """Serialize undefined central weights as blank cells with exact CSV round-trip checks."""
    frame.to_csv(path,index=False)
    saved=pd.read_csv(path,float_precision='round_trip',dtype={c:str for c in frame.select_dtypes(include='object').columns if frame[c].dropna().map(lambda v:isinstance(v,str)).all()})
    pd.testing.assert_frame_equal(frame.fillna(''),saved.fillna(''),check_exact=True,check_dtype=False)


def generate(phase_c_dir,pareto_dir,output,phase_d_dir=None,phase_e_dir=None):
    output=Path(output).resolve();require(not output.exists(),'Output directory exists; refusing overwrite')
    require(N_DRAWS==200000 and PRIORS=={'primary':dict(alpha=1,seed=2026092701),'sensitivity':dict(alpha=2,seed=2026092702)},'Fixed prespecified SMAA configuration required')
    inputs,dominance,front,protected=load_inputs(phase_c_dir,pareto_dir,phase_d_dir,phase_e_dir)
    tables,checks,weights=run_smaa(inputs,dominance,front)
    status,notes=interpretation(tables,front);tables['summary']['smaa_incremental_value_status']=status
    first=tables['first'];rank1=tables['rank'][tables['rank']['rank'].eq(1)]
    for row in first.itertuples():
        match=rank1[rank1.task.eq(row.task)&rank1.prior.eq(row.prior)&rank1.method.eq(row.method)].iloc[0]
        require(row.first_rank_acceptability==match.rank_acceptability and row.mc_standard_error==match.mc_standard_error,'First-rank consistency failed')
    check_hashes(protected)
    with tempfile.TemporaryDirectory(prefix='smaa-') as temporary:
        stage=Path(temporary);save_csv_exact(inputs,stage/'smaa_input_values.csv')
        for key,name in TABLE_NAMES.items():save_csv_exact(tables[key],stage/name)
        np.savez_compressed(stage/'smaa_weight_draws.npz',**weights)
        with np.load(stage/'smaa_weight_draws.npz',allow_pickle=False) as archive:
            require(archive.files==list(weights),'Weight archive member order differs')
            for name,array in weights.items():np.testing.assert_array_equal(archive[name],array)
        (stage/'smaa_interpretation_notes.txt').write_text(notes)
        report=dict(status='PASS',n_draws=N_DRAWS,priors=PRIORS,hierarchy='5 top-level dimensions; metric/depth/slide nested',**checks,
            TOL=TOL,n_tasks=2,n_methods=6,pareto_gate_passed=True,first_rank_consistency_pass=True,
            smaa_incremental_value_status=status,random_generator='numpy Generator(PCG64); outer then inner draw per prior',
            numpy_version=np.__version__,source_files_unchanged=True,source_sha256=protected,code_sha256=sha(__file__),
            output_sha256={p.name:sha(p) for p in stage.iterdir()},
            indicator_relationships_validation_supplied=phase_d_dir is not None,display_transforms_validation_supplied=phase_e_dir is not None)
        write_json(stage/'smaa_validation.json',report);check_hashes(protected)
        output.mkdir(parents=True,exist_ok=False)
        for name in OUTPUT_NAMES:
            with (output/name).open('xb') as handle:handle.write((stage/name).read_bytes())
    check_hashes(protected)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase-c-dir',type=Path,required=True,help='Validated Native Profiles directory');parser.add_argument('--pareto-dir',type=Path,required=True,help='Saved validated Pareto directory')
    parser.add_argument('--phase-d-dir',type=Path,help='Optional Indicator Relationships validation directory');parser.add_argument('--phase-e-dir',type=Path,help='Optional Display Transforms validation directory')
    parser.add_argument('--output-dir',type=Path,required=True);args=parser.parse_args()
    generate(args.phase_c_dir,args.pareto_dir,args.output_dir,args.phase_d_dir,args.phase_e_dir)


if __name__=='__main__':main()
