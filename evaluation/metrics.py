"""Original study metric definitions for finalized, patient-excluded rankings."""
from collections import Counter
import math

CLASSES = {'site': ['Cervix', 'Ovary', 'Uterus'], 'diagnosis': ['CESC', 'OV', 'UCEC', 'UCS']}

METRICS = ['Hit', 'Precision', 'Recall', 'mAP', 'MRR', 'NDCG', 'F1', 'mMV']

DIAG = dict(zip([
    'Cervical Squamous Cell Carcinoma and Endocervical Adenocarcinoma',
    'Ovarian Serous Cystadenocarcinoma', 'Uterine Corpus Endometrial Carcinoma',
    'Uterine Carcinosarcoma'], CLASSES['diagnosis']))

def canonical(value, task):
    if value is None or not str(value).strip():
        raise ValueError(f'Missing {task} label')
    value = str(value).strip()
    aliases = {x.casefold(): x for x in CLASSES[task]}
    if task == 'diagnosis':
        aliases.update({k.casefold(): v for k, v in DIAG.items()})
    result = aliases.get(value.casefold())
    if result is None:
        raise ValueError(f'Unknown {task} label: {value!r}')
    return result

def metric_curves(labels, truth, relevant, k_max):
    """HSHR-style mAP@K denominator = number of correct items retrieved within top-K"""
    if k_max < 1 or relevant < 0:
        raise ValueError('K must be positive and relevant count nonnegative')
    if sum(label == truth for label in labels[:k_max]) > relevant:
        raise ValueError('Retrieved relevant count exceeds the eligible gallery count')
    out = {name: [] for name in METRICS}
    hits = 0
    ap_sum = dcg = reciprocal = 0.0
    for k in range(1, k_max + 1):
        rel = k <= len(labels) and labels[k - 1] == truth
        hits += int(rel)
        if rel:
            ap_sum += hits / k
            dcg += 1 / math.log2(k + 1)
            if not reciprocal:
                reciprocal = 1 / k
        precision = hits / k
        recall = hits / relevant if relevant else 0.0
        idcg = sum(1 / math.log2(i + 1) for i in range(1, min(k, relevant) + 1))
        # HSHR vote uses available, already patient-excluded ranks; ties keep first appearance.
        top_k_labels = labels[:k]
        mmv = 0.0
        if top_k_labels:
            majority_vote = Counter(top_k_labels).most_common(1)[0][0]
            mmv = float(majority_vote == truth)
        values = [float(hits > 0), precision, recall,
                  ap_sum / hits if hits else 0.0,
                  reciprocal, dcg / idcg if idcg else 0.0,
                  2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                  mmv]
        for name, value in zip(METRICS, values):
            out[name].append(value)
    return out
