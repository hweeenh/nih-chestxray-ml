# NIH Chest X-ray: Tabular Metadata Baseline

## Overview

This project establishes a **metadata-only baseline** for predicting Effusion using the NIH ChestX-ray14 dataset.

**Key finding:** Tabular metadata alone yields a mean ROC-AUC of approximately **0.67** for Effusion prediction, establishing a baseline for comparison against image-based models.

## Methodology

- **Dataset:** NIH ChestX-ray14 (`Data_Entry_2017.csv`)
- **Target:** Binary Effusion label derived from `Finding Labels`
- **Features:** Patient age, gender, view position (AP/PA), and follow-up number
- **Models:** Logistic Regression, Random Forest, XGBoost
- **Evaluation:** 5-fold Stratified Group Cross-Validation, grouped by patient ID
- **Interpretability:** SHAP feature importance and dependence plots

## Results

| Model | ROC-AUC | Average Precision |
|---|---:|---:|
| Logistic Regression | 0.637 | 0.178 |
| Random Forest | 0.561 | 0.152 |
| XGBoost | **0.675** | **0.192** |

XGBoost achieved the strongest ranking performance. However, it produced almost no positive predictions at the default 0.5 threshold, highlighting the importance of evaluating threshold-dependent metrics separately.

SHAP identified follow-up number as the most influential feature, followed by patient age. Removing follow-up number reduced ROC-AUC to 0.582. The substantial influence of follow-up number raises the possibility that the model is capturing dataset-specific examination patterns rather than purely clinical characteristics associated with Effusion.

## Clinical Interpretation

Metadata contains some predictive signal for Effusion, but its performance is limited. View position had relatively little influence on the fitted model, despite differences in Effusion prevalence between AP and PA images in the dataset. These findings represent associations with dataset labels, not causal relationships or confirmed clinical diagnoses.

## Comparison with Image-Based Modelling

The subsequent ResNet18 transfer-learning experiment achieved a held-out test ROC-AUC of 0.7687, compared with the XGBoost metadata baseline's mean cross-validation ROC-AUC of 0.6750, suggesting that image-based features may provide additional predictive information beyond the selected metadata features.

However, the 2 results were obtained using different evaluation methodologies: 5-fold patient-grouped cross-validation for XGBoost and a held-out test set for ResNet18. Therefore, this comparison is contextual rather than a direct benchmark.

The longer-term goal is to investigate whether combining metdata and image-based features could further improve classification performance.

## Limitations

- NIH labels may be noisy and are not independently verified diagnoses.
- Follow-up number may capture dataset-specific patterns.
- Internal cross-validation does not establish generalisation to other hospitals.
- The baseline uses a limited set of demographic and examination metadata features and does not incorporate radiographic image information.
- This educational project is not intended for clinical diagnosis.