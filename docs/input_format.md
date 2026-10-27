# Preparing initial inputs

Choose **A** if you already have per-query metrics, or **B** to calculate them from finalized rankings. Use local `inputs/` for data and `results/` for generated outputs; their contents are excluded from Git. Run the [README commands](../README.md#running-analyses) from the repository root.

## A. Precomputed per-query metrics

Supply a compatible `per_query_metrics.csv` directly to Patient Aggregation, skipping Evaluation. Required columns are:

```text
task,method,query,patient_id,class,K,eligible_relevant,Hit,Precision,Recall,mAP,MRR,NDCG,F1,mMV
```

Each row identifies a task (`site` or `diagnosis`), method, query slide, patient, class and K=1–10; include every depth with matching method cohorts. `eligible_relevant` counts relevant gallery slides outside the query patient's case; preserve the eight metric values at their original precision.

## B. Finalized ranked retrieval results

Complete retrieval and post-search reranking first, including same-patient exclusion and slide deduplication. Evaluation reads these two CSVs; it validates the supplied rankings without repairing or reranking them.

### Slide metadata

Prepare `slide_metadata.csv` with these required columns and synthetic example:

```csv
slide_id,patient_id,site,diagnosis,is_query,is_gallery
Q1,P1,Cervix,CESC,1,1
Sibling,P1,Cervix,CESC,0,1
R1,P2,Cervix,CESC,0,1
R2,P3,Ovary,OV,0,1
```

Use explicit, unique slide IDs and patient ownership, canonical task labels, and `0`/`1` membership flags. Include the complete gallery, even slides absent from rankings; query slides must also belong to the gallery.

### Retrieval results

Prepare `retrieval_results.csv` with these required columns and synthetic example:

```csv
task,method,query_id,retrieved_id,rank
site,Example,Q1,R1,1
site,Example,Q1,R2,2
diagnosis,Example,Q1,R1,1
diagnosis,Example,Q1,R2,2
```

Provide both tasks for every declared query and method, with unique retrieved gallery IDs and consecutive ranks starting at 1.

Use the [README commands](../README.md#query-metrics-and-patient-aggregation) to calculate per-query metrics and aggregate them by patient.

## C. Native Profile inputs

Create `inputs/profile-inputs.json` with exactly the following 13 keys. Paths are relative to the JSON file, so `../results/` points to the repository's results directory when the manifest is saved under `inputs/`.

```json
{
  "primary_inference.csv": "../results/primary_inference_results/primary_inference.csv",
  "ranking_stability.csv": "../results/ranking_stability_results/ranking_stability.csv",
  "pairwise_bootstrap_stability.csv": "../results/ranking_stability_results/pairwise_bootstrap_stability.csv",
  "ranking_bootstrap_replicates.npz": "../results/ranking_stability_results/ranking_bootstrap_replicates.npz",
  "pairwise_depth_patterns.csv": "../results/depth_sensitivity_results/pairwise_depth_patterns.csv",
  "depth_concordance.csv": "../results/depth_sensitivity_results/depth_concordance.csv",
  "depth_rankings.csv": "../results/depth_sensitivity_results/depth_rankings.csv",
  "patient_profiles_formal_set.csv": "../results/patient_consistency_results/patient_profiles_formal_set.csv",
  "pairwise_patient_comparisons_formal_set.csv": "../results/patient_consistency_results/pairwise_patient_comparisons_formal_set.csv",
  "patient_level_metrics.csv": "../results/patient_aggregation_results/patient_level_metrics.csv",
  "effect_conclusion_sensitivity.csv": "../results/slide_sensitivity_results/effect_conclusion_sensitivity.csv",
  "ranking_sensitivity.csv": "../results/slide_sensitivity_results/ranking_sensitivity.csv",
  "slide_sensitivity_summary.csv": "../results/slide_sensitivity_results/slide_sensitivity_summary.csv"
}
```

Run the [Reliability-oriented profiles commands](../README.md#reliability-oriented-profiles) from the repository root.
