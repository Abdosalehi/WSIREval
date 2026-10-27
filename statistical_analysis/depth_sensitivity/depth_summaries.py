"""Summarize depth concordance and pairwise ranking reversals."""
import pandas as pd
from statistical_analysis.depth_sensitivity import depth as base
require = base.require

def kendall_summary(frame):
    require(len(frame)==80 and not frame.duplicated(['task','metric','K']).any(),'Incomplete concordance grid')
    require(set(map(tuple,frame[['task','metric','K']].to_numpy()))=={(t,m,k) for t in base.TASKS for m in base.METRICS for k in range(1,11)},'Concordance endpoints differ')
    def extrema(column):
        finite=frame[column].dropna()
        require(len(finite)>0,'No defined concordance values')
        result={'minimum':float(finite.min()),'median':float(finite.median()),'maximum':float(finite.max()),'n_undefined':int(frame[column].isna().sum())}
        for key,op in [('minimum','min'),('maximum','max')]:
            result[key+'_cells']=frame.loc[frame[column].eq(getattr(finite,op)()),['task','metric','K']].to_dict('records')
        return result
    med=extrema('bootstrap_tau_median');obs=extrema('observed_tau_vs_K10');match=extrema('exact_order_match_frequency_vs_K10')
    unique=[dict(value=float(v),cells=frame.loc[frame.bootstrap_tau_median.eq(v),['task','metric','K']].to_dict('records')) for v in sorted(frame.bootstrap_tau_median.dropna().unique())]
    sentence=(f'Across the two tasks, four retained metrics and K=1–10, observed Kendall τ-b relative to K=10 ranged '
              f'from {obs["minimum"]:.3f} to {obs["maximum"]:.3f}, whereas median bootstrap Kendall τ-b ranged from '
              f'{med["minimum"]:.3f} to {med["maximum"]:.3f}; exact-order-match frequency ranged from '
              f'{100*match["minimum"]:.1f}% to {100*match["maximum"]:.1f}% (median {100*match["median"]:.1f}%).')
    return dict(unique_median_bootstrap_tau=unique,median_bootstrap_tau=med,observed_tau=obs,exact_order_match=match,
                results_sentence=sentence)


def reversal_summary(frame):
    require(len(frame)==120 and frame.any_direction_reversal.isin([True,False]).all(),'Invalid pairwise depth pattern grid')
    require(not frame.duplicated(['task','metric','method_A','method_B']).any(),'Duplicate pairwise patterns')
    groups=[]
    for task in base.TASKS:
        for metric in base.METRICS:
            part=frame[(frame.task==task)&(frame.metric==metric)]
            require(len(part)==15,'Incomplete reversal pair grid')
            n=int(part.any_direction_reversal.sum())
            groups.append(dict(task=task,metric=metric,total_pairs_examined=len(part),number_with_reversal=n,percentage_with_reversal=100*n/len(part)))
    columns=['task','metric','method_A','method_B','sign_sequence','n_direction_changes','n_tied_depths','first_nonzero_K','last_nonzero_K']
    return frame.loc[frame.any_direction_reversal,columns].copy(),groups
