# WSIREval — Whole-Slide Image Retrieval Evaluation

WSIREval provides research code for comparative analysis of finalized whole-slide image retrieval results, including patient-aware paired inference, ranking stability, sensitivity analyses, reliability-oriented profiles and preference analysis. This repository accompanies the manuscript “Interpreting Comparative Evidence in Whole-Slide Image Retrieval: A Reliability-Oriented Benchmark Evaluation."

## Methods and data

The study compares six configurations of four base methods: [Yottixel](https://github.com/KimiaLabMayo/yottixel), [SISH](https://github.com/mahmoodlab/SISH), [RetCCL](https://github.com/Xiyue-Wang/RetCCL) ([third-party WSI search implementation](https://github.com/jacobluber/PathologySearchComparison)) and [HSHR](https://github.com/Lucius-lsr/HSHR). SISH-R and RetCCL-R are the study's post-search ranking variants. TCGA data are available through the official [GDC Data Portal](https://portal.gdc.cancer.gov/). Original method publications are listed in [References](#references). WSIREval evaluates finalized retrieval outputs and does not distribute these retrieval implementations.

## Installation

Use Python 3.10 or later. From this checkout:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Runtime packages are NumPy, pandas, SciPy and threadpoolctl.

Downstream statistical analyses use the fixed study configuration ([Primary Inference](config/primary_inference.json), [Design Sensitivity](config/design_sensitivity.json)) and may require saved upstream outputs.

## Running analyses

Prepare inputs using the [input guide](docs/input_format.md) and run commands from the repository root. Create `inputs/` when preparing local files. Run upstream producers before consumers and retain complete output directories, including companion files; summary commands read saved outputs.

```bash
mkdir -p results
```

Keep local data in `inputs/` and outputs in `results/`. Use a new, absent output directory for each analysis; the CLIs create it and its parents. Statistical analyses can require substantial time and memory.

### Query metrics and patient aggregation

Evaluation calculates eight retrieval metrics at K=1–10 from finalized rankings using the [HSHR evaluator&#39;s](https://github.com/Lucius-lsr/HSHR/blob/main/utils/evaluate.py) mAP denominator and mMV voting/tie conventions.

```bash

# Optional: calculate retrieval metrics
python -m evaluation.evaluate \
  --retrieval-results "inputs/retrieval_results.csv" \
  --slide-metadata "inputs/slide_metadata.csv" \
  --output-dir "results/evaluation_results"

# Aggregate query metrics by patient
python -m patient_aggregation.aggregate \
  --input "results/evaluation_results/per_query_metrics.csv" \
  --output-dir "results/patient_aggregation_results"
```

If precomputed `per_query_metrics.csv` is available, skip Evaluation and use that file as the input to Patient Aggregation.

### Metric evidence — an independent patient-data branch

```bash
python -m metric_analysis.redundancy --input "results/patient_aggregation_results/patient_level_metrics.csv" --query-validation "results/evaluation_results/per_query_metrics.csv" --output-dir "results/metric-evidence"
python -m metric_analysis.aggregate_evidence --input "results/patient_aggregation_results/patient_level_metrics.csv" --evidence-dir "results/metric-evidence" --output-dir "results/metric-ordering"
python -m metric_analysis.numerical_summaries --input "results/patient_aggregation_results/patient_level_metrics.csv" --evidence-dir "results/metric-evidence" --output-dir "results/metric-summaries"
```

Metric Evidence describes metric resolution, redundancy and method-ordering disagreement; the two summary commands reuse its saved outputs. Supply query validation when producing evidence for aggregate ordering.

### Primary inference

```bash
python -m statistical_analysis.primary_inference.inference \
  --input results/patient_aggregation_results/patient_level_metrics.csv \
  --output-dir results/primary_inference_results
```

Primary Inference estimates paired patient effects with uncertainty and [BH-adjusted](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x) significance tests.

The optional BH macro/class supplement summarizes directional discordance from saved Primary Inference results.

```bash
python -m statistical_analysis.primary_inference.macro_class_discordance \
  --input results/primary_inference_results/primary_inference.csv \
  --output-dir results/macro_class_discordance_results
```

### Ranking stability

```bash
python -m statistical_analysis.ranking_stability.stability \
  --input results/patient_aggregation_results/patient_level_metrics.csv \
  --bootstrap-indices results/primary_inference_results/primary_bootstrap_indices.npz \
  --primary-inference results/primary_inference_results/primary_inference.csv \
  --output-dir results/ranking_stability_results

python -m statistical_analysis.ranking_stability.ranking_summaries \
  --ranking results/ranking_stability_results/ranking_stability.csv \
  --bootstrap-replicates results/ranking_stability_results/ranking_bootstrap_replicates.npz \
  --output-dir results/ranking_summaries_results
```

Ranking Stability describes rank variability using saved Primary Inference bootstrap indices. Ranking Summaries reads its saved ranks and scores.

### Sensitivity and patient distributions

Design Sensitivity estimates MDE80 and prospective sample-size requirements from patient data, independently of saved primary/ranking results. Design Sensitivity Reporting summarizes its saved outputs.

```bash
python -m statistical_analysis.design_sensitivity.sensitivity \
  --input results/patient_aggregation_results/patient_level_metrics.csv \
  --output-dir results/design_sensitivity_results

python -m statistical_analysis.design_sensitivity.design_summaries \
  --results-dir results/design_sensitivity_results \
  --output-dir results/design_sensitivity_reporting_results
```

Depth Sensitivity describes changes across retrieval depths using saved ranking replicates. Patient Consistency summarizes patient-level distributions and paired advantages.

```bash
python -m statistical_analysis.depth_sensitivity.depth \
  --input results/patient_aggregation_results/patient_level_metrics.csv \
  --bootstrap-replicates results/ranking_stability_results/ranking_bootstrap_replicates.npz \
  --output-dir results/depth_sensitivity_results

python -m statistical_analysis.patient_analysis.consistency \
  --input results/patient_aggregation_results/patient_level_metrics.csv \
  --output-dir results/patient_consistency_results
```

Slide Sensitivity compares one-slide-per-patient results with saved primary/ranking baselines. Its reporting command summarizes saved CSVs.

```bash
python -m statistical_analysis.slide_sensitivity.sensitivity \
  --per-query results/evaluation_results/per_query_metrics.csv \
  --patient results/patient_aggregation_results/patient_level_metrics.csv \
  --primary-inference results/primary_inference_results/primary_inference.csv \
  --ranking results/ranking_stability_results/ranking_stability.csv \
  --output-dir results/slide_sensitivity_results

python -m statistical_analysis.slide_sensitivity.instability_summaries \
  --results-dir results/slide_sensitivity_results \
  --output-dir results/slide_sensitivity_reporting_results
```

### Reliability-oriented profiles

Prepare `inputs/profile-inputs.json` using the [Native Profile input guide](docs/input_format.md#c-native-profile-inputs), then run the following components in order with a new output directory for each.

**Native Profiles** summarizes seven reliability-oriented indicators.

```bash
python -m reliability_profiles.native_profiles \
  --inputs-json inputs/profile-inputs.json \
  --output-dir results/native_profiles_results
```

**Indicator Relationships** examines agreement and complementary information among the native indicators.

```bash
python -m reliability_profiles.indicator_relationships \
  --input-dir results/native_profiles_results \
  --output-dir results/indicator_relationships_results
```

**Display Transforms** scales native indicators for presentation (Phase C: Native Profiles; Phase D: Indicator Relationships; Phase E: Display Transforms).

```bash
python -m reliability_profiles.display_transforms \
  --phase-c-dir results/native_profiles_results \
  --phase-d-dir results/indicator_relationships_results \
  --output-dir results/display_transforms_results
```

### Pareto screening and preference sensitivity

```bash
python -m preference_analysis.pareto \
  --phase-c-dir results/native_profiles_results \
  --phase-d-dir results/indicator_relationships_results \
  --phase-e-dir results/display_transforms_results \
  --output-dir results/pareto_results
python -m preference_analysis.smaa \
  --phase-c-dir results/native_profiles_results \
  --pareto-dir results/pareto_results \
  --phase-d-dir results/indicator_relationships_results \
  --phase-e-dir results/display_transforms_results \
  --output-dir results/smaa_results
```

Pareto identifies nondominated methods; SMAA summarizes preference-dependent rankings (see [SMAA](https://doi.org/10.1016/S0377-2217(97)00163-X), [SMAA-2](https://doi.org/10.1287/opre.49.3.444.11220) and the [review](https://doi.org/10.1007/s10479-019-03151-z)). Run Pareto before SMAA; both use saved Native Profile outputs.

## References

- **Yottixel:** Kalra et al. (2020). "Yottixel – An Image Search Engine for Large Archives of Histopathology Whole Slide Images." *Medical Image Analysis*, 65, 101757. [Publication](https://doi.org/10.1016/j.media.2020.101757).
- **SISH:** Chen et al. (2022). "Fast and scalable search of whole-slide images via self-supervised deep learning." *Nature Biomedical Engineering*, 6, 1420–1434. [Publication](https://doi.org/10.1038/s41551-022-00929-8).
- **RetCCL:** Wang et al. (2023). "RetCCL: Clustering-guided contrastive learning for whole-slide image retrieval." *Medical Image Analysis*, 83, 102645. [Publication](https://doi.org/10.1016/j.media.2022.102645).
- **HSHR:** Li et al. (2023). "High-Order Correlation-Guided Slide-Level Histology Retrieval With Self-Supervised Hashing." *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 45(9), 11008–11023. [Publication](https://doi.org/10.1109/TPAMI.2023.3269810).
- **BH adjustment:** Benjamini and Hochberg (1995). "Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing." *Journal of the Royal Statistical Society: Series B (Methodological)*, 57(1), 289–300. [Publication](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x).
- **SMAA:** Lahdelma, Hokkanen, and Salminen (1998). "SMAA - Stochastic multiobjective acceptability analysis." *European Journal of Operational Research*, 106(1), 137–143. [Publication](https://doi.org/10.1016/S0377-2217(97)00163-X).
- **SMAA-2:** Lahdelma and Salminen (2001). "SMAA-2: Stochastic Multicriteria Acceptability Analysis for Group Decision Making." *Operations Research*, 49(3), 444–454. [Publication](https://doi.org/10.1287/opre.49.3.444.11220).
- **SMAA review:** Pelissari et al. (2020). "SMAA methods and their applications: a literature review and future research directions." *Annals of Operations Research*, 293(2), 433–493. [Publication](https://doi.org/10.1007/s10479-019-03151-z).
