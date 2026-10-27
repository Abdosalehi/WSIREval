"""Analyze relationships among native reliability indicators."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

TOL = 1e-12


TASKS = ('site', 'diagnosis')


METHODS = ('HSHR', 'RetCCL', 'RetCCL-R', 'SISH', 'SISH-R', 'Yottixel')


PAIRS = tuple(itertools.combinations(METHODS, 2))


SPECS = (
    ('performance_mean_rank', 'Benchmark performance', 'Benchmark performance', 'lower',
     'How well does the method perform under the fixed benchmark?', 'method × fixed benchmark endpoint',
     'nothing: fixed benchmark', 'mean observed macro rank over 13 endpoints', 'unfavorable observed benchmark performance',
     'Performance level is distinct from sampling sensitivity, poorer-patient performance and class-effect representativeness.'),
    ('sampling_mean_abs_rank_displacement', 'Patient-resampling stability', 'Patient-resampling stability', 'lower',
     "How much does relative benchmark position move when the patient sample is perturbed?", 'method × saved patient-bootstrap replicate × endpoint',
     'patient sample, using existing 2000 bootstrap replicates', 'mean absolute displacement from observed rank, averaged over 13 endpoints',
     'relative-position instability under patient sampling', 'Stable position may be favorable or unfavorable; this is not performance level.'),
    ('patient_P10_mean_rank', 'Patient-level performance distribution', 'Patient-level performance distribution', 'lower',
     'Is favorable aggregate performance retained in poorer-performing individual patients in the fixed cohort?', 'class-balanced patient performance distribution',
     'nothing: inspect the lower tail of the fixed cohort', 'mean method rank of class-balanced weighted P10 across the 13 formal metric–depth combinations',
     'poor performance among lower-performing patients hidden by aggregate summaries',
     'Individual-patient lower-tail performance differs from benchmark average and class-specific comparative effects.'),
    ('macro_class_repr_mean_rank', 'Macro-to-class representativeness', 'Macro-to-class representativeness', 'lower',
     'How representative is the equal-class macro comparative result of constituent class-specific comparative effects?',
     'focal method × opponent × constituent class × endpoint', 'reporting level: compare macro and constituent classes',
     'mean method rank of mean absolute class-minus-macro comparative-effect deviation',
     'macro comparative effect obscures class-specific comparative magnitudes',
     'Class-level comparative effects are distinct from individual-patient tails and sampling sensitivity; no interaction inference.'),
    ('metric_robustness', 'Metric-choice robustness', 'Evaluation-condition robustness', 'higher',
     'Are comparative directions retained when the retained retrieval metric changes?', 'opponent × depth group, four retained metrics',
     'retained retrieval metric', 'one minus fraction of metric groups containing both nonzero effect directions',
     'opposite comparative preferences across metrics',
     'Same evaluation-condition umbrella as depth and slide robustness, but a different perturbation.'),
    ('depth_robustness', 'Retrieval-depth robustness', 'Evaluation-condition robustness', 'higher',
     'Are comparative directions retained when retrieval depth K changes?', 'opponent × metric trajectory across K=1..10',
     'retrieval depth K', 'one minus fraction of depth trajectories containing both nonzero directions',
     'opposite comparative preferences across depths',
     'Same evaluation-condition umbrella as metric and slide robustness, but a different perturbation.'),
    ('slide_robustness', 'Slide-representation robustness', 'Evaluation-condition robustness', 'higher',
     'Are comparative directions retained when the slide representing a multi-slide patient changes?', 'eligible opponent × formal endpoint × saved one-slide selection',
     'which slide represents each multi-slide patient, in the same fixed cohort',
     'mean of one minus saved opposite-direction frequency; frozen-zero baselines excluded',
     'opposite comparative preferences under slide selection',
     'Same evaluation-condition umbrella, but different from metric/depth changes and patient resampling. Near-ceiling values can be informative.'),
)


QUANTITIES = tuple(s[0] for s in SPECS)


SPEC = {s[0]:s for s in SPECS}


ROBUST = QUANTITIES[4:]


RELATIONS = {-1:'WORSE', 0:'TIED', 1:'BETTER'}


INVERSE = {v:k for k,v in RELATIONS.items()}


CATEGORIES = ('RETAIN_CONCEPTUALLY_DISTINCT', 'RETAIN_DISTINCT_WITH_HIGH_EMPIRICAL_CONCORDANCE',
              'SECONDARY_LOW_RESOLUTION', 'PRESENTATION_SIMPLIFICATION_CANDIDATE')


TABLE_NAMES = ('indicator_method_pair_relations.csv', 'indicator_pairwise_incremental_information.csv',
               'indicator_resolution_audit.csv', 'indicator_incremental_information_by_quantity.csv',
               'indicator_cross_task_overlap_summary.csv', 'indicator_decision_support.csv')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def encode(value):
    return json.dumps(value, separators=(',', ':'), allow_nan=False)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def check_hashes(protected):
    for path, expected in protected.items():
        require(Path(path).is_file() and sha(path)==expected, f'Input/source changed or missing: {path}')


def validate_input(summary):
    require(len(summary)==12 and not summary.duplicated(['task','method']).any(), 'Expected unique 12 task/method rows')
    require(set(zip(summary.task,summary.method))=={(t,m) for t in TASKS for m in METHODS}, 'Task/method grid differs')
    require(np.isfinite(summary[list(QUANTITIES)].to_numpy()).all(), 'Missing/nonfinite operational values')


def relation(a, b, direction):
    diff = float(a)-float(b)
    if direction=='lower':
        diff = -diff
    return 1 if diff>TOL else -1 if diff < -TOL else 0


def grouped_ranks(values):
    """Ascending bounded-span average ranks; TOL grouping without chaining."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind='stable')
    ranks = np.empty(len(values)); groups=[]; start=0
    while start<len(values):
        end=start+1
        while end<len(values) and values[order[end]]-values[order[start]]<=TOL:
            end+=1
        ranks[order[start:end]]=(start+1+end)/2
        groups.append(order[start:end].tolist()); start=end
    return ranks, groups


def association(x, y):
    """Coefficient formulas only. No library test routine or p-value is called.

    Kendall uses direct TOL-aware pair signs, matching the primary relation
    audit. Spearman uses bounded-span average ranks of oriented raw values.
    In rare tolerance chains, pairwise ties need not form transitive groups;
    these distinct tie conventions are disclosed in the conceptual map.
    """
    x=np.asarray(x,dtype=float); y=np.asarray(y,dtype=float)
    require(x.shape==y.shape==(6,), 'Associations require one task with six methods')
    sx=np.array([relation(x[i],x[j],'higher') for i,j in itertools.combinations(range(6),2)])
    sy=np.array([relation(y[i],y[j],'higher') for i,j in itertools.combinations(range(6),2)])
    denom=np.sqrt(float(np.count_nonzero(sx)*np.count_nonzero(sy)))
    tau=float(np.dot(sx,sy)/denom) if denom else np.nan
    rx,_=grouped_ranks(x); ry,_=grouped_ranks(y)
    cx=rx-rx.mean(); cy=ry-ry.mean()
    denom_rho=float(np.sqrt(np.dot(cx,cx)*np.dot(cy,cy)))
    rho=float(np.dot(cx,cy)/denom_rho) if denom_rho else np.nan
    reason=[]
    if not denom:reason.append('Kendall undefined: at least one quantity ties all method pairs within TOL')
    if not denom_rho:reason.append('Spearman undefined: at least one quantity has a single bounded-span rank group')
    return tau,rho,'; '.join(reason)


def pattern_counts(first, second):
    a=np.asarray(first); b=np.asarray(second)
    require(a.shape==b.shape==(15,), 'Need 15 method-pair relations')
    both=(a==0)&(b==0); opposite=a*b==-1; mismatch=(a==0)^(b==0)
    informative=(a==b)&(a!=0); agreement=a==b
    require(int(agreement.sum()+opposite.sum()+mismatch.sum())==15, 'Relation classes must partition 15 pairs')
    return dict(exact_relation_agreement_count=int(agreement.sum()), exact_relation_agreement_proportion=float(agreement.mean()),
                opposite_direction_count=int(opposite.sum()), opposite_direction_proportion=float(opposite.mean()),
                tie_mismatch_count=int(mismatch.sum()), tie_mismatch_proportion=float(mismatch.mean()),
                both_tied_count=int(both.sum()), informative_same_direction_count=int(informative.sum()))


def conceptual_map():
    entries=[]
    for q,construct,dimension,direction,question,unit,perturbed,outcome,failure,relations in SPECS:
        entries.append(dict(quantity=q, conceptual_dimension=dimension, construct=construct, scientific_question=question,
            object_unit=unit, what_is_perturbed=perturbed, outcome_being_measured=outcome, failure_mode=failure,
            relation_to_other_dimensions=relations, better_direction=direction))
    return dict(quantities=entries, TOL=TOL,
        first_four_constructs='Conceptually distinct by design; empirical concordance does not establish conceptual equivalence.',
        evaluation_robustness='One umbrella with three different perturbations; no combined scalar.',
        relation_rule='Direct pair comparison: TIED iff abs(raw_A-raw_B)<=1e-12; reverse comparison direction for lower-is-better values.',
        grouping_rule='Ascending bounded-span groups, maximum minus minimum <=1e-12; average ranks, no chaining.',
        association_rule='Orient raw values temporarily so higher is more favorable. Kendall tau-b = sum(pair_sign_x*pair_sign_y)/sqrt(nonzero_pairs_x*nonzero_pairs_y). Spearman = centered-rank dot product / product of centered-rank norms.',
        tolerance_chain_note='Direct pair ties and bounded-span rank groups are separately defined. Near-tolerance chains need not be transitive; any differences in the actual data are counted in validation.',
        decision_hierarchy=['scientific construct/perturbation/failure mode','method-pair trade-offs and unique discrimination','descriptive concordance','resolution'],
        decision_policy='Conservative sufficient conditions only: exact relation identity in BOTH tasks can flag same-umbrella presentation simplification, or distinct-construct empirical concordance. All-six-method ties in BOTH tasks can flag secondary low resolution. No numeric correlation cutoff, automatic deletion or magnitude threshold.',
        limitations='Only six methods per task; correlations describe these methods, not a population inference. Range and ceiling evidence remains in native units. No independent-dimensions claim, equivalence claim, or global ranking.')


def calculate(summary):
    validate_input(summary)
    indexed=summary.set_index(['task','method'])
    relations=[]; resolution=[]; patterns={}; oriented={}; chain_differences=0
    for task in TASKS:
        for q in QUANTITIES:
            spec=SPEC[q]; direction=spec[3]
            values=indexed.loc[task,q].reindex(METHODS).to_numpy(dtype=float)
            oriented[task,q]=values if direction=='higher' else -values
            signs=[]
            for (i,j),(A,B) in zip(itertools.combinations(range(6),2),PAIRS):
                s=relation(values[i],values[j],direction); signs.append(s)
                relations.append(dict(task=task,quantity=q,conceptual_dimension=spec[2],method_A=A,method_B=B,
                    raw_A=float(values[i]),raw_B=float(values[j]),better_direction=direction,relation_A_vs_B=RELATIONS[s]))
            patterns[task,q]=np.array(signs)
            ranks,groups=grouped_ranks(values)
            chain_differences+=sum((abs(values[i]-values[j])<=TOL)!=(ranks[i]==ranks[j]) for i,j in itertools.combinations(range(6),2))
            row=dict(task=task,quantity=q,conceptual_dimension=spec[2],n_methods=6,n_unique_values=len(groups),
                raw_min=float(values.min()),raw_max=float(values.max()),raw_range=float(values.max()-values.min()),
                pairwise_tie_count=signs.count(0),pairwise_tie_proportion=signs.count(0)/15,
                number_of_distinct_method_ranks=len(set(ranks)),method_groups=encode([[METHODS[i] for i in g] for g in groups]),
                distance_from_ceiling_by_method='',min_robustness=np.nan,max_robustness=np.nan,range_robustness=np.nan,
                count_exactly_1_within_TOL=np.nan)
            if q in ROBUST:
                require(((values>=0)&(values<=1)).all(), 'Robustness outside 0–1')
                row.update(distance_from_ceiling_by_method=encode({m:float(1-v) for m,v in zip(METHODS,values)}),
                    min_robustness=float(values.min()),max_robustness=float(values.max()),range_robustness=float(np.ptp(values)),
                    count_exactly_1_within_TOL=int((np.abs(1-values)<=TOL).sum()))
            resolution.append(row)
    comparisons=[]
    for task in TASKS:
        for q1,q2 in itertools.combinations(QUANTITIES,2):
            a,b=patterns[task,q1],patterns[task,q2]
            counts=pattern_counts(a,b)
            tradeoffs=[];unique=[]
            for i,(A,B) in enumerate(PAIRS):
                item=dict(method_A=A,method_B=B,quantity_1_relation=RELATIONS[int(a[i])],quantity_2_relation=RELATIONS[int(b[i])])
                if a[i]*b[i]==-1:tradeoffs.append(item)
                if (a[i]==0)!=(b[i]==0):
                    unique.append(dict(**item,tied_quantity=q1 if a[i]==0 else q2,distinguishing_quantity=q2 if a[i]==0 else q1))
            tau,rho,reason=association(oriented[task,q1],oriented[task,q2])
            comparisons.append(dict(task=task,quantity_1=q1,quantity_2=q2,**counts,
                discordant_method_pairs=encode(tradeoffs),uniquely_discriminated_method_pairs=encode(unique),
                kendall_tau_b=tau,spearman_rho=rho,association_undefined_reason=reason,n_methods=6,n_method_pairs=15))
    incremental=[]
    for task in TASKS:
        for q in QUANTITIES:
            tradeoffs=[];unique=[];a=patterns[task,q]
            for i,(A,B) in enumerate(PAIRS):
                other_opposite=[other for other in QUANTITIES if other!=q and a[i]*patterns[task,other][i]==-1]
                other_tied=[other for other in QUANTITIES if other!=q and a[i]!=0 and patterns[task,other][i]==0]
                if other_opposite:tradeoffs.append(dict(method_A=A,method_B=B,relation=RELATIONS[int(a[i])],opposed_by_quantities=other_opposite))
                if other_tied:unique.append(dict(method_A=A,method_B=B,relation=RELATIONS[int(a[i])],tied_on_quantities=other_tied))
            incremental.append(dict(task=task,quantity=q,conceptual_dimension=SPEC[q][2],n_method_pairs=15,
                opposite_tradeoff_method_pair_count=len(tradeoffs),uniquely_distinguished_method_pair_count=len(unique),
                opposite_tradeoff_examples=encode(tradeoffs),unique_discrimination_examples=encode(unique)))
    comparisons=pd.DataFrame(comparisons); resolution=pd.DataFrame(resolution)
    cross=[]
    for q1,q2 in itertools.combinations(QUANTITIES,2):
        row=dict(quantity_1=q1,quantity_2=q2)
        for task in TASKS:
            c=comparisons[comparisons.task.eq(task)&comparisons.quantity_1.eq(q1)&comparisons.quantity_2.eq(q2)].iloc[0]
            for name,col in [('tau_b','kendall_tau_b'),('spearman','spearman_rho'),('exact_relation_agreement','exact_relation_agreement_proportion'),
                             ('opposite_count','opposite_direction_count'),('tie_mismatch_count','tie_mismatch_count')]:row[task+'_'+name]=c[col]
        cross.append(row)
    decision=decision_support(comparisons,resolution)
    tables=[pd.DataFrame(relations),comparisons,resolution,pd.DataFrame(incremental),pd.DataFrame(cross),decision]
    require([len(t) for t in tables]==[210,42,14,14,21,28], 'Unexpected output counts')
    return dict(zip(TABLE_NAMES,tables)),dict(tolerance_chain_pair_vs_group_differences=int(chain_differences))


def decision_support(comparisons,resolution):
    """No correlation field is consulted. Recommendations concern presentation."""
    rows=[]
    for q in QUANTITIES:
        cells=resolution[resolution.quantity.eq(q)]
        constant_both=bool(cells.n_unique_values.eq(1).all())
        reason=('All six methods tie in both tasks; retain as evidence while considering secondary presentation.' if constant_both else
                'Preserve the specified construct/perturbation; method-pair distinctions remain. See pair-specific trade-offs and native-scale resolution.')
        if q=='slide_robustness':
            reason += ' Near-ceiling native values describe slide-selection robustness in this cohort; relative ordering does not imply large absolute differences.'
        rows.append(dict(scope='quantity',quantity_1=q,quantity_2='',conceptual_relationship=SPEC[q][2],
            proposed_category=CATEGORIES[2] if constant_both else CATEGORIES[0],rationale=reason,
            site_exact_count=np.nan,diagnosis_exact_count=np.nan,site_opposite_count=np.nan,diagnosis_opposite_count=np.nan,
            site_tie_mismatch_count=np.nan,diagnosis_tie_mismatch_count=np.nan,
            evidence_by_task=encode({r.task:dict(unique_values=int(r.n_unique_values),pairwise_ties=int(r.pairwise_tie_count),raw_range=float(r.raw_range)) for r in cells.itertuples()}),
            automatic_deletion=False))
    for q1,q2 in itertools.combinations(QUANTITIES,2):
        cells=comparisons[comparisons.quantity_1.eq(q1)&comparisons.quantity_2.eq(q2)].set_index('task')
        same_umbrella=SPEC[q1][2]==SPEC[q2][2]
        identical_both=bool(cells.exact_relation_agreement_count.eq(15).all())
        category=CATEGORIES[3] if same_umbrella and identical_both else CATEGORIES[1] if identical_both else CATEGORIES[0]
        relationship='Same umbrella; different perturbations' if same_umbrella else 'Distinct scientific constructs/failure modes'
        rationale=('Exact relation identity in both tasks, with no between-quantity trade-offs or tie mismatches. Consider presentation simplification only; retain both analyses.' if same_umbrella and identical_both else
                   'Exact relation identity in both tasks, but distinct scientific questions; retain both constructs.' if identical_both else
                   'Relation patterns differ in at least one task. Preserve the conceptual distinction and inspect explicit trade-offs/unique discrimination; no removal recommendation.')
        row=dict(scope='quantity_pair',quantity_1=q1,quantity_2=q2,conceptual_relationship=relationship,
            proposed_category=category,rationale=rationale,evidence_by_task='',automatic_deletion=False)
        for task in TASKS:
            for out,source in [('exact_count','exact_relation_agreement_count'),('opposite_count','opposite_direction_count'),('tie_mismatch_count','tie_mismatch_count')]:
                row[task+'_'+out]=int(cells.loc[task,source])
        rows.append(row)
    return pd.DataFrame(rows)


def validate_results(summary,tables):
    source=summary.set_index(['task','method']); rel=tables[TABLE_NAMES[0]]; comp=tables[TABLE_NAMES[1]]
    require(rel.groupby(['task','quantity']).size().eq(15).all(), '15-pair coverage failed')
    index=rel.set_index(['task','quantity','method_A','method_B'])
    for row in rel.itertuples():
        require(row.raw_A==source.loc[(row.task,row.method_A),row.quantity] and row.raw_B==source.loc[(row.task,row.method_B),row.quantity], 'Raw-value trace differs')
        require(row.relation_A_vs_B==RELATIONS[relation(row.raw_A,row.raw_B,row.better_direction)], 'Raw relation differs')
    for row in comp.itertuples():
        for field,is_opposite in [('discordant_method_pairs',True),('uniquely_discriminated_method_pairs',False)]:
            examples=json.loads(getattr(row,field))
            expected=row.opposite_direction_count if is_opposite else row.tie_mismatch_count
            require(len(examples)==expected, 'Example list count differs')
            for e in examples:
                a=index.loc[(row.task,row.quantity_1,e['method_A'],e['method_B']),'relation_A_vs_B']
                b=index.loc[(row.task,row.quantity_2,e['method_A'],e['method_B']),'relation_A_vs_B']
                require(a==e['quantity_1_relation'] and b==e['quantity_2_relation'], 'Example not reconstructible')
                require(INVERSE[a]*INVERSE[b]==-1 if is_opposite else (a=='TIED')!=(b=='TIED'), 'Example classified incorrectly')
    for table in tables.values():
        require(not any(c.lower() in ('p','pvalue','p_value','p-value','significant','significance') for c in table.columns), 'Prohibited inferential field')
    return dict(raw_values_exact=True,all_examples_reconstructed=True,method_pair_coverage='15 per task/quantity',
                no_cross_task_pooling=True,no_display_score_input=True,no_p_values_generated=True,no_bootstrap=True,no_new_inference=True)


INPUT_NAMES=('reliability_profile_task_summary.csv','reliability_profile_definitions.json','reliability_profile_validation.json')
OUTPUT_NAMES=(*TABLE_NAMES,'indicator_conceptual_map.json','indicator_run.log','indicator_validation.json')


def validate_scientific_input(summary,definitions,validation):
    """Validate native scales, Formal13 scope and source definitions."""
    validate_input(summary)
    require(isinstance(definitions,dict) and isinstance(validation,dict),'Native Profiles metadata must be JSON objects')
    require(validation.get('status')=='PASS','Native Profiles must be validated PASS')
    require(validation.get('formal_endpoint_count')==13 and validation.get('P10_endpoint_count')==13,'Formal13 Native Profiles required')
    expected={('Top-1 accuracy',1)}|{(m,k) for m in ('NDCG','mAP','MRR','mMV') for k in (3,5,10)}
    for field in ('formal_endpoints','P10_endpoints'):
        values=definitions.get(field,[])
        require(len(values)==13 and {tuple(x) for x in values}==expected,'Incorrect Formal13 endpoint definitions: '+field)
    require(definitions.get('TOL')==TOL,'Native Profiles definition tolerance differs')
    fields=definitions.get('task_summary_fields',{})
    require(set(QUANTITIES)<=set(fields),'Missing seven native field definitions')
    required={'scientific_construct','exact_formula','source_files','directionality','denominator','tie_rule','exclusions','interpretation','limitations'}
    for i,q in enumerate(QUANTITIES):
        record=fields[q];require(isinstance(record,dict) and required<=set(record),'Incomplete native definition: '+q)
        require(isinstance(record['exact_formula'],str) and bool(record['exact_formula']),'Missing native formula: '+q)
        require(isinstance(record['directionality'],str) and record['directionality'].split()[:1]==[SPEC[q][3]],'Incorrect native direction: '+q)
        require(isinstance(record['source_files'],list) and all(isinstance(x,str) for x in record['source_files']),'Incorrect definition source schema: '+q)
        lower,upper=(0,1) if q in ROBUST else (0,5) if i==1 else (1,6)
        require(summary[q].between(lower,upper).all(),'Native indicator outside scientific range: '+q)


def load_inputs(input_dir):
    """Read the three required Native Profile files and verify their hashes."""
    root=Path(input_dir).resolve();paths={n:root/n for n in INPUT_NAMES}
    require(all(p.is_file() for p in paths.values()),'Required Native Profiles input file is missing')
    protected={str(p):sha(p) for p in paths.values()}
    validation=json.loads(paths[INPUT_NAMES[2]].read_text())
    require(isinstance(validation,dict),'Native Profiles validation must be a JSON object')
    require(validation.get('status')=='PASS','Native Profiles must be validated PASS')
    expected=validation.get('output_sha256',{})
    require(isinstance(expected,dict),'Native Profiles output hashes must be an object')
    for n in INPUT_NAMES[:2]:require(expected.get(n)==protected[str(paths[n])],'Native Profiles input hash mismatch: '+n)
    definitions=json.loads(paths[INPUT_NAMES[1]].read_text())
    summary=pd.read_csv(paths[INPUT_NAMES[0]],float_precision='round_trip',usecols=['task','method',*QUANTITIES])
    validate_scientific_input(summary,definitions,validation);check_hashes(protected)
    return summary,protected


def generate(input_dir,output):
    """Validate indicator relationships before exclusive publication."""
    output=Path(output).resolve();require(not output.exists(),'Output directory exists; refusing overwrite')
    summary,protected=load_inputs(input_dir)
    tables,extra=calculate(summary);checks=validate_results(summary,tables)
    again,extra_again=calculate(summary.iloc[::-1])
    for name,table in tables.items():pd.testing.assert_frame_equal(table,again[name],check_exact=True)
    require(extra==extra_again,'Row-order diagnostic invariance differs');check_hashes(protected)
    with tempfile.TemporaryDirectory(prefix='indicator-relationships-') as temporary:
        stage=Path(temporary)
        for name,table in tables.items():
            # Serialize undefined coefficients as blank CSV cells.
            table.to_csv(stage/name,index=False,lineterminator='\n')
            loaded=pd.read_csv(stage/name,float_precision='round_trip',keep_default_na=False)
            require(list(loaded)==list(table) and len(loaded)==len(table),'CSV schema/shape differs')
            numeric=pd.read_csv(stage/name,float_precision='round_trip')
            for col in table.select_dtypes(include='number'):np.testing.assert_array_equal(table[col].to_numpy(),numeric[col].to_numpy())
            for col in table.select_dtypes(exclude='number'):require(loaded[col].astype(str).tolist()==table[col].fillna('').astype(str).tolist(),'CSV text roundtrip differs: '+col)
        write_json(stage/'indicator_conceptual_map.json',conceptual_map())
        comp=tables[TABLE_NAMES[1]]
        columns=['task','quantity_1','quantity_2','kendall_tau_b','spearman_rho','exact_relation_agreement_proportion','opposite_direction_count','tie_mismatch_count']
        log=['INDICATOR RELATIONSHIPS: PASS','Two separate tasks; six methods each; seven native indicators; no resampling or inference.',
            comp[columns].to_string(index=False),tables[TABLE_NAMES[5]][['scope','quantity_1','quantity_2','proposed_category']].to_string(index=False),
            'Decision-support categories are aids to interpretation/presentation; no automatic deletion or composite score.']
        (stage/'indicator_run.log').write_text('\n'.join(log)+'\n')
        validation=dict(status='PASS',n_tasks=2,n_methods_per_task=6,n_quantities=7,n_method_pairs=15,
            task_coverage=list(TASKS),method_order=list(METHODS),quantities=list(QUANTITIES),TOL=TOL,**checks,**extra,
            input_file=str(Path(input_dir).resolve()/INPUT_NAMES[0]),input_sha256=protected[str(Path(input_dir).resolve()/INPUT_NAMES[0])],
            source_files_unchanged=True,source_sha256=protected,output_row_counts={n:len(t) for n,t in tables.items()},
            deterministic_row_order_invariance='PASS',csv_full_precision_round_trip='PASS',
            decisions_are_aids_not_deletion_rules=True,correlation_thresholds_used=False,
            undefined_coefficients=int(comp[['kendall_tau_b','spearman_rho']].isna().sum().sum()),code_sha256=sha(__file__),
            output_sha256={p.name:sha(p) for p in stage.iterdir() if p.is_file()})
        write_json(stage/'indicator_validation.json',validation);check_hashes(protected)
        output.mkdir(parents=True,exist_ok=False)
        for name in OUTPUT_NAMES:
            with (output/name).open('xb') as handle:handle.write((stage/name).read_bytes())
    check_hashes(protected)
    print('INDICATOR RELATIONSHIPS PASS:',{n:len(t) for n,t in tables.items()},output)
    return validation


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,required=True);parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();generate(args.input_dir,args.output_dir)


if __name__=='__main__':main()
