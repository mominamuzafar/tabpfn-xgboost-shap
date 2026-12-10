# Do TabPFN and XGBoost Agree on Why?

Code and results for the paper "Do TabPFN and XGBoost Agree on Why? Explanation Agreement Between a Tabular Foundation Model and Gradient Boosting in Credit Scoring".

The study compares two credit scoring models, TabPFN (a pretrained tabular foundation model) and XGBoost (gradient boosted trees). Both models are explained with the same SHAP permutation explainer, the same background applicants and the same settings, so differences in the explanations come from the models and not from the explanation method.

## Research questions

- **RQ1. Agreement between models.** How much do TabPFN and XGBoost agree on which features drive each credit decision?
- **RQ2. Subgroups.** Does agreement differ for rejected, borderline and misclassified applicants compared with all other applicants?
- **RQ3. Disagreement beyond SHAP noise.** Is the disagreement between the two models larger than the disagreement between two SHAP runs of the same model with a different seed and different background applicants?

Agreement is measured per applicant on the top-k features by absolute SHAP value, following Krishna et al. (2024): feature agreement (FA@k), rank agreement (RA@k) and sign agreement (SA@k), with k = 3 and k = 5. Global agreement is measured with the Spearman correlation of mean |SHAP| per feature and the overlap of the global top 3 and top 5 features.

## Datasets

All three datasets come from OpenML.

| Name in code | Dataset | OpenML source | Rows used |
|---|---|---|---|
| German | German Credit (UCI) | `credit-g`, version 1 | 1,000 |
| Taiwan | Taiwan credit card default | ID 46919 | 10,000 |
| GiveMeCred | Give Me Some Credit | ID 45577 | 10,000 |

The datasets are not included in this repository. The notebooks download them from OpenML. Taiwan and Give Me Some Credit are reduced to a stratified sample of 10,000 rows so that the default rate stays the same. In every dataset the target is coded as 1 = default (bad payer) and 0 = good.

## Repository layout

```
notebooks/     the three Colab notebooks
results/       result tables (CSV)
figures/       paper figures (PNG, 300 dpi)
shap_values/   SHAP values for every dataset (NPZ)
```

## How to run

Run the notebooks in this order:

1. `notebooks/ICMI_Day1_German_Credit.ipynb`: first run on German Credit. Sets up the environment and compares XGBoost and TabPFN on one dataset.
2. `notebooks/ICMI_Day1b_All_Datasets.ipynb`: runs both models on all three datasets with the same code (70/30 stratified split, seed 42, light XGBoost tuning, TabPFN with default settings). Writes `accuracy_table.csv`, `categorical_columns.json` and one `*_prepared.csv` file per dataset.
3. `notebooks/ICMI_Day1c_SHAP_Agreement.ipynb`: takes the prepared files from notebook 2 as uploads, computes SHAP values for both models and the agreement statistics for RQ1 to RQ3, and makes the figures.

The `*_prepared.csv` files and `categorical_columns.json` are intermediate files and are not part of the repository. Running notebook 2 creates them again.

## Environment

The experiments were run on Google Colab with an NVIDIA T4 GPU. Library versions are listed in `requirements.txt`. The notebooks install tabpfn, xgboost and shap with pinned versions and use the pandas, scikit-learn, numpy and torch versions that Colab provided at the time.

TabPFN needs an access token from Prior Labs (platform.priorlabs.ai) with the TabPFN-3.5 licence accepted. The notebooks read it from a Colab secret named `TABPFN_TOKEN`. No token is stored in this repository.

## Results files

| File | Contents |
|---|---|
| `results/accuracy_table.csv` | Accuracy, ROC-AUC and F1 (default class) for XGBoost and TabPFN on each dataset. |
| `results/agreement_summary.csv` | Mean FA, RA and SA at k = 3 and k = 5 plus global agreement, for four comparisons per dataset: TabPFN vs XGBoost, each model against a second run of itself (noise baseline), and XGBoost permutation SHAP vs TreeSHAP. The TabPFN vs XGBoost row uses the same background set for both models. |
| `results/fair_comparison.csv` | FA@5 for TabPFN vs XGBoost with the same and with different background applicants, next to each model's agreement with itself, and a one-sided Wilcoxon test of whether cross-model agreement is lower than self-agreement (RQ3). |
| `results/agreement_fair.csv` | FA@5, RA@5 and SA@5 for TabPFN vs XGBoost computed with different backgrounds and seeds, so it carries the same noise as the self-comparisons. It also contains each model's self-agreement (noise) rows, measured the same way. This is the data behind `fig_agreement.png`. |
| `results/subgroup_results_fair.csv` | FA@5 inside and outside the rejected, borderline and misclassified subgroups, with Mann-Whitney p-values and a Bonferroni correction over the nine tests (RQ2). This is the data behind `fig_subgroups.png`. |

Each `shap_values/shap_<dataset>.npz` file holds, for the explained test applicants: their test-set indices (`idx`), the feature names (`feats`), the true labels (`y`), both models' predicted default probabilities (`p_xgb`, `p_tab`), two permutation SHAP runs per model (`S_xgb`, `S_xgb2`, `S_tab`, `S_tab2`) and TreeSHAP values for XGBoost (`S_tree`). Load them with `numpy.load(path, allow_pickle=True)`.

## Citation

Paper submitted to IEEE ICMI 2027.

Momina Muzafar and Malik Shahzain. "Do TabPFN and XGBoost Agree on Why? Explanation Agreement Between a Tabular Foundation Model and Gradient Boosting in Credit Scoring." Submitted to IEEE ICMI 2027.

```bibtex
@unpublished{muzafar2027tabpfn,
  author = {Muzafar, Momina and Shahzain, Malik},
  title  = {Do TabPFN and XGBoost Agree on Why? Explanation Agreement Between a Tabular Foundation Model and Gradient Boosting in Credit Scoring},
  note   = {Submitted to IEEE ICMI 2027},
  year   = {2027}
}
```

## License

MIT. See `LICENSE`.
