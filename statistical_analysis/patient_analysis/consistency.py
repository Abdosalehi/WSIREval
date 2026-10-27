"""Characterize patient-level retrieval consistency across evaluation metrics."""
import argparse
import csv
from itertools import combinations
from pathlib import Path
import tempfile
import time
import numpy as np
import pandas as pd
from statistical_analysis.depth_sensitivity import depth as base
from statistical_analysis.primary_inference.inference import load_design, DEFAULT_DESIGN

METHODS = base.METHODS
TASKS = base.TASKS
CLASSES = base.CLASSES
METRICS = base.METRICS
PATIENT_METRICS = base.PATIENT_METRICS
PAIRS = base.PAIRS
TOL = base.TOL
require = base.require
sha = base.sha
write_json = base.write_json
validate_patient_frame = base.validate_patient_frame
no_inference_columns = base.no_inference_columns
ENDPOINTS_B = (('Top-1 accuracy', 'Hit', 1), ('mAP', 'mAP', 10), ('MRR', 'MRR', 10), ('mMV', 'mMV', 10))
COMBOS = [('Top-1 accuracy','Hit',1)]+[(m,m,k) for m in ('NDCG','mAP','MRR','mMV') for k in (3,5,10)]
CSV_B = ('patient_consistency_profiles.csv', 'pairwise_patient_consistency.csv', 'closest_mean_pairs.csv')
CSV_EXTENDED = tuple(name.replace('.csv', '_extended.csv') for name in CSV_B)
CSV_FORMAL = ('patient_profiles_formal_set.csv', 'pairwise_patient_comparisons_formal_set.csv', 'closest_mean_pairs_formal_set.csv')

def class_weights(labels):
    labels = np.asarray(labels)
    unique, counts = np.unique(labels,return_counts=True)
    require(len(labels)>0 and len(unique)>0, 'Empty patient/class set')
    sizes = dict(zip(unique,counts))
    w = np.array([1/(len(unique)*sizes[label]) for label in labels])
    require(abs(w.sum()-1)<=TOL, 'Weights do not sum to one')
    for label in unique:
        require(abs(w[labels==label].sum()-1/len(unique))<=TOL, 'Class contribution differs from 1/C')
    return w


def weighted_quantiles(values, weights, probabilities):
    """Equal-class weighted inverse empirical CDF, without interpolation."""
    x = np.asarray(values,dtype=float); w = np.asarray(weights,dtype=np.longdouble)
    p = np.asarray(probabilities,dtype=float)
    require(x.ndim==1 and w.shape==x.shape and len(x)>0 and np.isfinite(x).all(), 'Invalid quantile scores')
    require(np.isfinite(w).all() and (w>0).all() and ((p>=0)&(p<=1)).all(), 'Invalid quantile weights/probabilities')
    order = np.argsort(x,kind='stable')
    cumulative = np.cumsum(w[order],dtype=np.longdouble)
    cumulative /= cumulative[-1]
    idx = np.searchsorted(cumulative,p.astype(np.longdouble),side='left')
    return x[order[np.minimum(idx,len(x)-1)]]


def failure_rate(hit, weights):
    hit = np.asarray(hit)
    require(np.isfinite(hit).all() and ((hit>=0)&(hit<=1)).all(), 'Invalid patient Hit')
    return float(np.dot(weights,np.abs(hit)<=TOL))


def consistency_profile(values, hit, labels):
    w = class_weights(labels)
    x = np.asarray(values,dtype=float)
    require(x.shape==w.shape==np.asarray(hit).shape, 'Patient vectors misaligned')
    q = weighted_quantiles(x,w,[.1,.25,.5,.75,.9])
    mean = float(np.dot(w,x))
    reference = np.mean([x[np.asarray(labels)==label].mean() for label in np.unique(labels)])
    require(abs(mean-reference)<=TOL, 'Weighted mean differs from equal-class macro')
    return dict(mean=mean,P10=q[0],Q25=q[1],median=q[2],Q75=q[3],P90=q[4],IQR=q[3]-q[1],
                n_patients=len(x),effective_task_classes=len(np.unique(labels)),minimum=float(x.min()),
                maximum=float(x.max()),retrieval_failure_rate=failure_rate(hit,w))


def patient_advantage(a,b,labels):
    w = class_weights(labels)
    d = np.asarray(a)-np.asarray(b)
    require(d.shape==w.shape and np.isfinite(d).all(), 'Patient difference alignment failed')
    win,tie,loss = [float(np.dot(w,mask)) for mask in (d>TOL,np.abs(d)<=TOL,d < -TOL)]
    require(abs(win+tie+loss-1)<=TOL, 'Win/tie/loss partition failed')
    q = weighted_quantiles(d,w,[.5,.1,.9])
    return dict(p_A_win=win,p_tie=tie,p_B_win=loss,mean_difference=float(np.dot(w,d)),
                median_difference=q[0],P10_difference=q[1],P90_difference=q[2],dominant_direction_share=max(win,loss))


def closest_pair(profiles):
    lookup = {r['method']:r for r in profiles}
    # Exact equality of mean gaps invokes alphabetical pair-name tie-breaking.
    candidates = [(abs(lookup[a]['mean']-lookup[b]['mean']),a,b) for a,b in combinations(sorted(lookup),2)]
    _, a, b = min(candidates)
    return a,b


def analyze_consistency(arrays, tasks=TASKS, endpoints=ENDPOINTS_B):
    profiles, pairs, closest, all_failures = [], [], [], []
    for task in tasks:
        classes = [c for t,c in arrays if t==task]
        labels = np.concatenate([np.repeat(c,len(arrays[task,c])) for c in classes])
        cube = np.concatenate([arrays[task,c] for c in classes],axis=0)
        weights = class_weights(labels)
        for k in range(1,11):
            for j,method in enumerate(METHODS):
                all_failures.append(dict(task=task,method=method,K=k,retrieval_failure_rate=failure_rate(cube[:,k-1,j,PATIENT_METRICS.index('Hit')],weights)))
        for metric, source, k in endpoints:
            values = cube[:,k-1,:,PATIENT_METRICS.index(source)]
            hit = cube[:,k-1,:,PATIENT_METRICS.index('Hit')]
            meta = dict(task=task,metric=metric,K=k,endpoint=f'{metric}@K={k}')
            these = [dict(**meta,method=method,**consistency_profile(values[:,j],hit[:,j],labels)) for j,method in enumerate(METHODS)]
            profiles.extend(these)
            for a,b in PAIRS:
                pairs.append(dict(**meta,method_A=METHODS[a],method_B=METHODS[b],**patient_advantage(values[:,a],values[:,b],labels)))
            name_a,name_b = closest_pair(these)
            a,b = METHODS.index(name_a),METHODS.index(name_b)
            pa,pb = these[a],these[b]
            adv = patient_advantage(values[:,a],values[:,b],labels)
            closest.append(dict(**meta,method_A=name_a,method_B=name_b,mean_A=pa['mean'],mean_B=pb['mean'],
                absolute_mean_difference=abs(pa['mean']-pb['mean']),IQR_A=pa['IQR'],IQR_B=pb['IQR'],
                failure_rate_A=pa['retrieval_failure_rate'],failure_rate_B=pb['retrieval_failure_rate'],
                **{key:adv[key] for key in ('p_A_win','p_tie','p_B_win')}))
    return (*[pd.DataFrame(rows) for rows in (profiles,pairs,closest)],all_failures)


def read(path):
    return pd.read_csv(path,float_precision='round_trip')


def append_exact(source,additional,target,expected_rows):
    require(not target.exists(),'Refusing to overwrite '+str(target))
    original=read(source)
    require(set(additional.columns)==set(original.columns),'Extension schema differs')
    require(len(additional)>0 and additional.metric.eq('NDCG').all() and additional.K.eq(10).all(),'Only NDCG@10 may be added')
    additional=additional.loc[:,original.columns]
    raw=source.read_bytes()
    require(raw.endswith(b'\n'),'Source CSV requires a terminal newline for byte-prefix preservation')
    # Preserve original spelling, precision, row order, columns and delimiters.
    target.write_bytes(raw+additional.to_csv(index=False,header=False,sep=',').encode())
    extended=read(target)
    pd.testing.assert_frame_equal(extended.iloc[:len(original)].reset_index(drop=True),original,check_exact=True)
    with source.open(newline='') as f:before=list(csv.reader(f))
    with target.open(newline='') as f:after=list(csv.reader(f))
    require(after[:len(before)]==before and target.read_bytes().startswith(raw),'Original CSV text changed')
    require(len(extended)==expected_rows,'Extended row count differs')
    require(extended.iloc[len(original):].metric.eq('NDCG').all() and extended.iloc[len(original):].K.eq(10).all(),'Unexpected new endpoints')
    keys=['task','metric','K']+(['method'] if 'method' in extended else ['method_A','method_B'])
    require(not extended.duplicated(keys).any(),'Extended key duplication')
    for col in additional.select_dtypes(include='number'):
        require(np.array_equal(extended.iloc[len(original):][col].to_numpy(),additional[col].to_numpy(),equal_nan=True),'New CSV numerical precision changed')
    return extended,dict(original_rows=len(original),new_rows=len(additional),total_rows=len(extended),original_prefix_byte_identical=True,original_cells_exact=True)


def augment_formal(profiles, pairs, closest):
    means=profiles.set_index(['task','metric','K','method'])['mean']
    for frame in (pairs,closest):
        frame['macro_mean_A']=[means.loc[r.task,r.metric,r.K,r.method_A] for r in frame.itertuples()]
        frame['macro_mean_B']=[means.loc[r.task,r.metric,r.K,r.method_B] for r in frame.itertuples()]
        frame['mean_difference']=frame.macro_mean_A-frame.macro_mean_B
        frame['absolute_mean_gap']=frame.mean_difference.abs()
        frame['first_better_fraction']=frame.p_A_win
        frame['tie_fraction']=frame.p_tie
        frame['second_better_fraction']=frame.p_B_win
        frame['n_patients']=[sum(base.CLASSES[t].values()) for t in frame.task]
        frame['effective_task_classes']=[len(base.CLASSES[t]) for t in frame.task]
        require(not frame.duplicated(['task','metric','K','method_A','method_B']).any(), 'Duplicate formal patient comparison keys')
    return profiles, pairs, closest


def validate_tables(tables, endpoints):
    expected = {(task, metric, k) for task in TASKS for metric, _, k in endpoints}
    rows = len(expected)
    require(tuple(map(len, tables)) == (rows*len(METHODS),rows*len(PAIRS),rows), 'Patient result grid sizes differ')
    for table, keys, suffixes in (
        (tables[0], ['method'], [(m,) for m in METHODS]),
        (tables[1], ['method_A','method_B'], [(METHODS[a],METHODS[b]) for a,b in PAIRS]),
        (tables[2], [], [()]),
    ):
        columns = ['task','metric','K']+keys
        require(not table.duplicated(columns).any(), 'Duplicate patient output keys')
        require(set(map(tuple,table[columns].to_numpy())) == {(*e,*s) for e in expected for s in suffixes}, 'Patient output endpoint/method coverage differs')
        require(np.isfinite(table.select_dtypes(include='number').to_numpy()).all(), 'Nonfinite patient output')
    for table in tables[1:]:
        require(np.allclose(table[['p_A_win','p_tie','p_B_win']].sum(axis=1),1,atol=TOL,rtol=0), 'Patient advantage partition differs')
    no_inference_columns(tables)


def backward_errors(current, earlier):
    """Compare Formal13 results with the five-combination tables before augmentation."""
    errors = {}
    for frame, old, name, keys in zip(current, earlier, CSV_EXTENDED,
        (['task','metric','K','method'], ['task','metric','K','method_A','method_B'], ['task','metric','K'])):
        prior = old.set_index(keys)
        aligned = frame.set_index(keys).loc[prior.index,prior.columns]
        maxerr = 0
        for col in prior:
            if pd.api.types.is_numeric_dtype(prior[col]):
                err = np.abs(aligned[col].to_numpy()-prior[col].to_numpy())
                require(np.all(err<=TOL), 'Backward mismatch '+name+' '+col)
                maxerr = max(maxerr,float(err.max()))
            else:
                require(aligned[col].equals(prior[col]), 'Backward pair/schema mismatch '+name+' '+col)
        errors[name] = maxerr
    return errors


def load_inputs(patient_path):
    patient_path = Path(patient_path)
    watched = {str(p):sha(p) for p in (patient_path,Path(__file__),Path(base.__file__),DEFAULT_DESIGN)}
    # Reproduce the study cohort: 937 patients per task, fixed classes and six methods.
    config = load_design()
    require(set(COMBOS) == {(e['metric'],e['source_metric'],e['K']) for e in config['endpoints']}, 'Formal patient endpoint coverage differs from study design')
    require(list(METHODS)==config['methods'] and CLASSES==config['class_counts'], 'Patient methods/classes differ from study design')
    arrays, ids = validate_patient_frame(pd.read_csv(patient_path,dtype={'patient_id':str},float_precision='round_trip'))
    for site, diagnosis in (('Cervix','CESC'),('Ovary','OV')):
        require(ids['site',site] == ids['diagnosis',diagnosis], 'Cross-task alias patient IDs differ')
    require(set(ids['site','Uterus']) == set(ids['diagnosis','UCEC']) | set(ids['diagnosis','UCS']) and
            not (set(ids['diagnosis','UCEC']) & set(ids['diagnosis','UCS'])), 'Uterus/diagnosis patient nesting differs')
    return arrays, watched


def run(patient_path, output_dir):
    """Generate four-combination, five-combination and Formal13 tables."""
    output_dir = Path(output_dir)
    require(not output_dir.exists(), 'Patient output already exists; choose a new output directory')
    started = time.perf_counter()
    arrays, watched = load_inputs(patient_path)
    original = analyze_consistency(arrays)
    validate_tables(original[:3], ENDPOINTS_B)
    # Append NDCG@10 to the four-combination tables, preserving their CSV prefix.
    additions = analyze_consistency(arrays,endpoints=(('NDCG','NDCG',10),))[:3]
    require(tuple(map(len, additions)) == (12,30,2), 'NDCG extension grid differs')
    output_dir.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.patient-',dir=output_dir.parent) as tmp:
        stage = Path(tmp)
        for name, table in zip(CSV_B,original[:3]):
            table.to_csv(stage/name,index=False,sep=',')
            pd.testing.assert_frame_equal(table,read(stage/name),check_exact=True)
        extended, preservation = [], {}
        for name, new, count in zip(CSV_B,additions,(60,150,10)):
            table, check = append_exact(stage/name,new,stage/name.replace('.csv','_extended.csv'),count)
            extended.append(table)
            preservation[name] = check
        five_endpoints = (*ENDPOINTS_B,('NDCG','NDCG',10))
        validate_tables(extended,five_endpoints)
        formal = analyze_consistency(arrays,endpoints=tuple(COMBOS))
        validate_tables(formal[:3],COMBOS)
        errors = backward_errors(formal[:3],extended)
        # Verify equal class contributions to patient weights.
        for task in TASKS:
            classes = [c for t,c in arrays if t==task]
            labels = np.concatenate([np.repeat(c,len(arrays[task,c])) for c in classes])
            weights = class_weights(labels)
            require(abs(weights.sum()-1)<=TOL and all(abs(weights[labels==c].sum()-1/len(classes))<=TOL for c in classes), 'Patient class weights differ')
        profiles, pairs, closest = augment_formal(*formal[:3])
        validate_tables((profiles,pairs,closest),COMBOS)
        for name, table in zip(CSV_FORMAL,(profiles,pairs,closest)):
            table.to_csv(stage/name,index=False)
            pd.testing.assert_frame_equal(table,read(stage/name),check_exact=True)
        report = dict(verdict='PASS',mode='patient-only-three-scopes',
            input_path=str(Path(patient_path)),input_sha256=watched[str(Path(patient_path))],
            prior_file_sha256=watched,TOL=TOL,
            scope_rows={'original':list(map(len,original[:3])),'extended_five':list(map(len,extended)),
                        'formal13':[len(profiles),len(pairs),len(closest)]},
            original_endpoints=[dict(metric=m,source_metric=s,K=k) for m,s,k in ENDPOINTS_B],
            five_endpoints=[dict(metric=m,source_metric=s,K=k) for m,s,k in five_endpoints],
            formal_endpoints=[dict(metric=m,source_metric=s,K=k) for m,s,k in COMBOS],
            preservation=preservation,backward_max_absolute_error=errors,
            weighting='Each patient in class c receives 1/(C*n_c); each class contributes 1/C.',
            quantiles='Inverse weighted empirical CDF: inf{x:F_weighted(x)>=alpha}; stable sorting, long-double cumulative weights, no interpolation.',
            failure_definition='Retrieval failure is abs(patient Hit@K)<=1e-12.',
            retrieval_failure_rates_all_depths=original[3],
            closest_pair_selection='Smallest absolute observed class-balanced mean gap; exact equality only uses alphabetical pair-name tie breaking. Descriptive closest-mean comparison.',
            formal_mean_difference='Stored macro_mean_A minus macro_mean_B; four/five-combination tables use weighted paired differences.',
            closest_mean_pairs_K3_K5=closest[closest.K.isin([3,5])][['task','metric','K','method_A','method_B','absolute_mean_gap']].to_dict('records'))
        for path, digest in watched.items():
            base.verify_hash(path,digest)
        report.update(input_files_unchanged=True,runtime_seconds=time.perf_counter()-started,
                      output_sha256={name:sha(stage/name) for name in (*CSV_B,*CSV_EXTENDED,*CSV_FORMAL)})
        write_json(stage/'patient_consistency_validation.json',report)
        write_json(stage/'patient_consistency_run.log',report)
        output_dir.mkdir(exist_ok=False)
        for path in stage.iterdir():
            path.rename(output_dir/path.name)
    return dict(zip((*CSV_B,*CSV_EXTENDED,*CSV_FORMAL),(*original[:3],*extended,profiles,pairs,closest)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True,help='Patient-level metrics CSV for the study cohort')
    parser.add_argument('--output-dir',type=Path,required=True,help='New patient-consistency output directory')
    args = parser.parse_args()
    try:
        run(args.input,args.output_dir)
    except (ValueError,KeyError,OSError,TypeError) as error:
        parser.exit(2,str(error)+'\n')


if __name__ == '__main__':
    main()
