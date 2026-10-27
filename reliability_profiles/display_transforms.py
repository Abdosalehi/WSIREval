"""Transform native reliability indicators into display-scale values."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

TOL=1e-12


TASKS=('site','diagnosis')


METHODS=('HSHR','RetCCL','RetCCL-R','SISH','SISH-R','Yottixel')


ROBUSTNESS='Evaluation-condition robustness'


SPOKES=(
    ('performance_mean_rank','performance_score','Performance','Benchmark performance','',1,6,
     'Observed equal-class macro benchmark position across the 13 formal endpoints.'),
    ('sampling_mean_abs_rank_displacement','sampling_score','Sampling\nstability','Patient-resampling stability','',0,5,
     'Absolute movement from observed method rank in the saved patient bootstrap, scaled against the theoretical maximum displacement of five positions.'),
    ('patient_P10_mean_rank','patient_score','Patient\nperformance','Patient-level performance distribution','',1,6,
     'Relative lower-tail patient performance, using the saved class-balanced P10 ranks across 13 formal metric-depth combinations.'),
    ('macro_class_repr_mean_rank','class_repr_score','Class\nrepresentativeness','Macro-to-class representativeness','',1,6,
     'Relative alignment of class-specific comparative-effect magnitudes with the equal-class macro comparative effect.'),
    ('metric_robustness','metric_robustness_score','Metric\nrobustness',ROBUSTNESS,'metric_choice',0,1,
     'Retention of comparative direction across retained retrieval metrics, using the existing metric-group reversal fraction.'),
    ('depth_robustness','depth_robustness_score','Depth\nrobustness',ROBUSTNESS,'retrieval_depth',0,1,
     'Retention of comparative direction across K=1–10, using the existing trajectory reversal fraction.'),
    ('slide_robustness','slide_robustness_score','Slide\nrobustness',ROBUSTNESS,'slide_representation',0,1,
     'Mean retention of comparative direction across saved one-slide patient representations, excluding frozen-zero baseline effects.'),
)


NATIVE=tuple(s[0] for s in SPOKES)


SCORES=tuple(s[1] for s in SPOKES)


AXIS_ORDER=('Benchmark performance','Patient-resampling stability','Patient-level performance',
            'Macro-to-class representativeness','Metric-choice robustness','Retrieval-depth robustness','Slide-representation robustness')


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def check_hashes(mapping):
    for path,expected in mapping.items():
        require(Path(path).is_file() and sha(path)==expected,f'Protected file changed or missing: {path}')


def validate_native(raw):
    require(len(raw)==12 and not raw.duplicated(['task','method']).any(),'Expected unique 12 task/method rows')
    require(set(zip(raw.task,raw.method))=={(t,m) for t in TASKS for m in METHODS},'Task/method coverage differs')
    for field,_,_,_,_,lower,upper,_ in SPOKES:
        values=raw[field].to_numpy(dtype=float)
        require(np.isfinite(values).all(), 'Nonfinite native values: '+field)
        require(((values>=lower-TOL)&(values<=upper+TOL)).all(), 'Native values outside theoretical bounds: '+field)


def rank_score(value):return 100*(6-np.asarray(value))/5


def mard_score(value):return 100*(1-np.asarray(value)/5)


def robustness_score(value):return 100*np.asarray(value)


def formula(spoke):
    field,score=spoke[:2]
    return f'100 * (6 - {field}) / 5' if spoke[5]==1 else f'100 * (1 - {field} / 5)' if score=='sampling_score' else f'100 * {field}'


def construct_display(raw):
    validate_native(raw)
    source=raw.set_index(['task','method'])
    ordered=source.loc[pd.MultiIndex.from_product([TASKS,METHODS],names=['task','method'])].reset_index()[['task','method',*NATIVE]]
    display=ordered[['task','method']].copy()
    adjustments=[]
    for spoke in SPOKES:
        field,score,_,_,_,lower,upper,_=spoke
        values=ordered[field].to_numpy(dtype=float)
        # Keep the native values exact; clip ONLY negligible boundary overshoot
        # in the display representation, after strict native-range validation.
        bounded=np.clip(values,lower,upper)
        for i in np.flatnonzero(bounded!=values):
            adjustments.append(dict(task=ordered.iloc[i].task,method=ordered.iloc[i].method,
                field=field,native_value=float(values[i]),display_transform_input=float(bounded[i])))
        transform=rank_score if lower==1 else mard_score if score=='sampling_score' else robustness_score
        scores=transform(bounded)
        require(np.isfinite(scores).all() and ((scores>=0)&(scores<=100)).all(),'Invalid display score')
        display[field]=values;display[score]=scores
    companion=ordered[['task','method',*NATIVE]].copy()
    return display,companion,adjustments


def definitions():
    records=[]
    for spoke in SPOKES:
        field,score,label,concept,sub,lower,upper,interpretation=spoke
        records.append(dict(display_label=label.replace('\n',' '),conceptual_dimension=concept,subcomponent_if_any=sub,
            native_statistic=field,native_direction='higher is more favorable' if sub else 'lower is more favorable',
            native_scale=[lower,upper],display_statistic=score,display_formula=formula(spoke),display_scale=[0,100],
            display_direction='outward / higher is more favorable',scientific_interpretation=interpretation,
            main_limitation='Dimension-specific display units are not comparable effect sizes, probabilities, or absolute reliability percentages. Conditional on the fixed cohort and finalized retrieval outputs.'))
    return dict(n_conceptual_dimensions=5,n_plotted_spokes=7,spokes=records,axis_order=list(AXIS_ORDER),
        final_three_spokes_share_conceptual_dimension=ROBUSTNESS,combined_robustness_scalar_exists=False,
        global_profile_score_exists=False,radar_area_interpretation='No quantitative interpretation; area is not calculated.',
        new_within_task_ranking=False,numerical_boundary_policy='Native bounds checked with TOL=1e-12; only negligible overshoot is clipped for display and logged; native values remain exact.',
        near_ceiling_policy='Sampling uses the theoretical 0–5 MARD scale; robustness uses 100 times the native fraction. Neither is reranked or expanded to the observed method range.')


def spot_checks(raw,display):
    synthetic=[]
    for name,function,value,expected in [('rank 1',rank_score,1,100),('rank 6',rank_score,6,0),
        ('MARD 0',mard_score,0,100),('MARD 1',mard_score,1,80),('MARD 2',mard_score,2,60),('MARD 5',mard_score,5,0),
        ('robustness 0.971262',robustness_score,.971262,97.1262),('robustness 1',robustness_score,1,100)]:
        actual=float(function(value));require(abs(actual-expected)<=1e-12,'Synthetic spot check failed: '+name)
        synthetic.append(dict(case=name,input=value,expected=expected,actual=actual,status='PASS'))
    source=raw.set_index(['task','method']);out=display.set_index(['task','method']);actual_checks=[]
    for task,method in [('site','RetCCL-R'),('site','RetCCL'),('diagnosis','HSHR')]:
        for field,score,_,_,_,lower,_,_ in SPOKES:
            native=float(source.loc[(task,method),field])
            expected=100*(6-native)/5 if lower==1 else 100*(1-native/5) if score=='sampling_score' else 100*native
            actual=float(out.loc[(task,method),score])
            require(expected==actual,'Actual-value spot check failed')
            actual_checks.append(dict(task=task,method=method,native_statistic=field,native_value=native,
                display_statistic=score,expected=expected,actual=actual,status='PASS'))
    return dict(synthetic=synthetic,actual_source_checks=actual_checks)


def save_csv_exact(frame,path):
    frame.to_csv(path,index=False,lineterminator='\n')
    pd.testing.assert_frame_equal(frame,pd.read_csv(path,float_precision='round_trip'),check_exact=True)


def validate_context(raw,definitions,conceptual,decisions,resolution):
    require(set(NATIVE)<=set(definitions['task_summary_fields']),'Missing native field definitions')

    require({x['quantity'] for x in conceptual['quantities']}==set(NATIVE),'Indicator Relationships quantity coverage differs')

    require(len({x['conceptual_dimension'] for x in conceptual['quantities']})==5,'Indicator Relationships conceptual hierarchy differs')

    require(set(decisions[decisions.scope.eq('quantity')].quantity_1)==set(NATIVE),'Indicator Relationships support coverage differs')

    require(not decisions.automatic_deletion.any(),'Unexpected automatic deletion recommendation')

    validate_native(raw)

    raw=raw.set_index(['task','method']).loc[pd.MultiIndex.from_product([TASKS,METHODS],names=['task','method'])].reset_index()[['task','method',*NATIVE]]

    for task in TASKS:
        for field in NATIVE:
            part=raw[raw.task.eq(task)][field]
            r=resolution[resolution.task.eq(task)&resolution.quantity.eq(field)]
            require(len(r)==1 and r.iloc[0].raw_min==part.min() and r.iloc[0].raw_max==part.max(), 'Indicator Relationships native range differs: '+field)

    return raw


C_INPUTS=('reliability_profile_task_summary.csv','reliability_profile_definitions.json','reliability_profile_validation.json')
D_INPUTS=('indicator_conceptual_map.json','indicator_decision_support.csv','indicator_resolution_audit.csv','indicator_validation.json')
OUTPUT_NAMES=('reliability_profile_final_display.csv','reliability_profile_final_companion.csv',
    'reliability_profile_final_definitions.json','reliability_profile_final_validation.json','reliability_profile_final_run.log')


def verify_registered(root,record,names,protected):
    hashes=record.get('output_sha256',{})
    require(isinstance(hashes,dict),'Validation output hashes must be an object')
    for name in names:require(hashes.get(name)==protected[str(root/name)],'Validated input hash mismatch: '+name)


def validate_metadata(c,d,definitions,conceptual,decisions,resolution,protected,croot):
    """Verify native profiles and indicator-relationship context and provenance."""
    require(isinstance(c,dict) and isinstance(d,dict),'Native Profiles/Indicator Relationships validation must be JSON objects')
    require(c.get('status')=='PASS' and d.get('status')=='PASS','Native Profiles and Indicator Relationships must both be PASS')
    require(c.get('formal_endpoint_count')==13 and c.get('P10_endpoint_count')==13,'Formal13 Native Profiles required')
    require(d.get('n_tasks')==2 and d.get('n_methods_per_task')==6 and d.get('n_quantities')==7 and d.get('TOL')==TOL,'Indicator Relationships coverage or tolerance differs')
    require(d.get('input_sha256')==protected[str(croot/C_INPUTS[0])],'Indicator Relationships is not linked to this Native Profiles summary')
    source_hashes=d.get('source_sha256',{})
    require(isinstance(source_hashes,dict),'Indicator Relationships source hashes must be an object')
    for name in C_INPUTS:
        claims=[h for path,h in source_hashes.items() if Path(path).name==name]
        require(claims and set(claims)=={protected[str(croot/name)]},'Native Profiles/Indicator Relationships provenance differs: '+name)
    require(isinstance(definitions,dict) and definitions.get('TOL')==TOL,'Incorrect Native Profiles definitions/tolerance')
    expected={('Top-1 accuracy',1)}|{(m,k) for m in ('NDCG','mAP','MRR','mMV') for k in (3,5,10)}
    for field in ('formal_endpoints','P10_endpoints'):
        endpoints=definitions.get(field,[])
        require(isinstance(endpoints,list) and len(endpoints)==13 and {tuple(x) for x in endpoints}==expected,'Incorrect Formal13 definitions: '+field)
    fields=definitions.get('task_summary_fields',{})
    require(isinstance(fields,dict) and set(NATIVE)<=set(fields),'Missing Native Profiles native definitions')
    schema={'scientific_construct','exact_formula','source_files','directionality','denominator','tie_rule','exclusions','interpretation','limitations'}
    for i,field in enumerate(NATIVE):
        record=fields[field];direction='lower' if i<4 else 'higher'
        require(isinstance(record,dict) and schema<=set(record),'Incomplete native definition: '+field)
        require(isinstance(record['directionality'],str) and record['directionality'].split()[:1]==[direction],'Incorrect native direction: '+field)
        require(isinstance(record['exact_formula'],str) and bool(record['exact_formula']),'Missing native formula: '+field)
    require(isinstance(conceptual,dict) and isinstance(conceptual.get('quantities'),list),'Invalid Indicator Relationships conceptual map')
    quantities=conceptual['quantities'];require(len(quantities)==7 and {r['quantity'] for r in quantities}==set(NATIVE),'Indicator Relationships quantity coverage differs')
    for r in quantities:
        spoke=next(s for s in SPOKES if s[0]==r['quantity'])
        require(r.get('better_direction')==('higher' if spoke[4] else 'lower') and r.get('conceptual_dimension')==spoke[3],'Indicator Relationships native direction/dimension differs')
    require(len(decisions)==28 and not decisions.duplicated(['scope','quantity_1','quantity_2']).any(),'Indicator Relationships decision grid differs')
    require(decisions.automatic_deletion.isin([True,False]).all(),'Invalid automatic-deletion flags')
    require(decisions[decisions.scope.eq('quantity')].shape[0]==7,'Indicator Relationships quantity decision coverage differs')
    pairs={frozenset((NATIVE[i],NATIVE[j])) for i in range(7) for j in range(i+1,7)}
    pairrows=decisions[decisions.scope.eq('quantity_pair')]
    require(len(pairrows)==21 and {frozenset((r.quantity_1,r.quantity_2)) for r in pairrows.itertuples()}==pairs,'Indicator Relationships decision pair coverage differs')
    require(len(resolution)==14 and not resolution.duplicated(['task','quantity']).any(),'Indicator Relationships resolution grid differs')
    require(set(zip(resolution.task,resolution.quantity))=={(t,q) for t in TASKS for q in NATIVE},'Indicator Relationships resolution coverage differs')
    require(resolution.n_methods.eq(6).all() and np.isfinite(resolution[['raw_min','raw_max']]).all().all(),'Invalid Indicator Relationships native resolution')


def load_inputs(phase_c_dir,phase_d_dir):
    """Read native profiles and indicator-relationship validation evidence from seven files."""
    croot=Path(phase_c_dir).resolve();droot=Path(phase_d_dir).resolve()
    paths=[*(croot/n for n in C_INPUTS),*(droot/n for n in D_INPUTS)]
    require(all(p.is_file() for p in paths),'Required Native Profiles/Indicator Relationships file is missing')
    protected={str(p):sha(p) for p in paths}
    c=json.loads((croot/C_INPUTS[2]).read_text());d=json.loads((droot/D_INPUTS[3]).read_text())
    require(isinstance(c,dict) and isinstance(d,dict),'Native Profiles/Indicator Relationships validation must be JSON objects')
    verify_registered(croot,c,C_INPUTS[:2],protected);verify_registered(droot,d,D_INPUTS[:3],protected)
    native_definitions=json.loads((croot/C_INPUTS[1]).read_text());conceptual=json.loads((droot/D_INPUTS[0]).read_text())
    decisions=pd.read_csv(droot/D_INPUTS[1],float_precision='round_trip',keep_default_na=False)
    resolution=pd.read_csv(droot/D_INPUTS[2],float_precision='round_trip')
    validate_metadata(c,d,native_definitions,conceptual,decisions,resolution,protected,croot)
    raw=pd.read_csv(croot/C_INPUTS[0],float_precision='round_trip',usecols=['task','method',*NATIVE])
    raw=validate_context(raw,native_definitions,conceptual,decisions,resolution)
    check_hashes(protected)
    return raw,protected,dict(native_profiles_status=c['status'],indicator_relationships_status=d['status'],
        numerical_inputs='Seven Native Profile summary indicators',indicator_relationships_role='Validation-only: coverage, orientation, no deletion, native ranges and provenance')


def generate(phase_c_dir,phase_d_dir,output):
    output=Path(output).resolve();require(not output.exists(),'Output directory exists; refusing overwrite')
    raw,protected,status=load_inputs(phase_c_dir,phase_d_dir)
    display,companion,adjustments=construct_display(raw);spot=spot_checks(raw,display)
    other,other_companion,other_adjustments=construct_display(raw.iloc[::-1])
    pd.testing.assert_frame_equal(display,other,check_exact=True);pd.testing.assert_frame_equal(companion,other_companion,check_exact=True)
    require(adjustments==other_adjustments,'Boundary-adjustment order differs')
    check_hashes(protected)
    with tempfile.TemporaryDirectory(prefix='display-transforms-') as temporary:
        stage=Path(temporary)
        save_csv_exact(display,stage/OUTPUT_NAMES[0]);save_csv_exact(companion,stage/OUTPUT_NAMES[1]);write_json(stage/OUTPUT_NAMES[2],definitions())
        log=['DISPLAY TRANSFORMS: PASS','Seven native indicators and seven theoretical display transforms; five conceptual dimensions.',
            'Indicator Relationships supplies validation evidence only; native values supply the display transforms.',
            'No composite score, reranking or observed min-max scaling.',display[['task','method',*SCORES]].to_string(index=False)]
        (stage/OUTPUT_NAMES[4]).write_text('\n'.join(log)+'\n')
        report=dict(status='PASS',**status,n_tasks=2,n_methods=6,n_input_rows=12,n_conceptual_dimensions=5,n_plotted_spokes=7,
            patient_coverage=13,formula_validation='PASS',adjustments=adjustments,axis_order=list(AXIS_ORDER),
            display_formulas={s[1]:formula(s) for s in SPOKES},display_score_min=float(display[list(SCORES)].to_numpy().min()),
            display_score_max=float(display[list(SCORES)].to_numpy().max()),site_diagnosis_kept_separate=True,
            source_files_unchanged=True,source_sha256=protected,
            numerical_spot_checks=spot,negligible_boundary_adjustments=adjustments,native_values_exact=True,
            deterministic_row_order_invariance='PASS',full_precision_csv_round_trip='PASS',code_sha256=sha(__file__),
            output_sha256={p.name:sha(p) for p in stage.iterdir() if p.is_file()})
        write_json(stage/OUTPUT_NAMES[3],report);check_hashes(protected)
        output.mkdir(parents=True,exist_ok=False)
        for name in OUTPUT_NAMES:
            with (output/name).open('xb') as handle:handle.write((stage/name).read_bytes())
    check_hashes(protected)
    print('DISPLAY TRANSFORMS PASS:',display.shape,companion.shape,output)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase-c-dir',type=Path,required=True);parser.add_argument('--phase-d-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True);args=parser.parse_args()
    generate(args.phase_c_dir,args.phase_d_dir,args.output_dir)


if __name__=='__main__':main()
