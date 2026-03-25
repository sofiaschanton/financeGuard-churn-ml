# FinanceGuard · Bank Customer Churn Prediction

> End-to-end ML project combining supervised and unsupervised learning to predict and understand customer churn in a digital banking context.

[![Python](https://img.shields.io/badge/Python-3.10-blue?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?style=flat-square)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-red?style=flat-square)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Boosting-green?style=flat-square)](https://lightgbm.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-Boosting-yellow?style=flat-square)](https://catboost.ai/)
[![Optuna](https://img.shields.io/badge/Optuna-Hyperparameter--Tuning-purple?style=flat-square)](https://optuna.org/)

---

## What this project does

FinanceGuard is a digital bank with ~10,000 customers and a 20% annual churn rate. This project builds a production-style ML system to:

1. **Predict** which customers are most likely to churn (supervised learning)
2. **Segment** the customer base to understand underlying behavioural patterns (unsupervised learning)
3. **Integrate** clustering outputs as engineered features to improve predictive models

**Business motivation:** Acquiring new customers costs significantly more than retaining existing ones. Early churn detection enables proactive retention actions, especially for high-value customers.

---

## What makes this project different

Most churn projects stop at "train a model and show metrics." This one goes further:

- **Clustering integrated into supervised learning** — K-Means segments (k=3) are encoded as additional features (distance to centroid, cluster risk score, high-risk indicator) and fed into the classification models. Very few academic projects do this.
- **GridSearchCV vs Optuna comparison** — both optimisers are applied to XGBoost and their convergence, performance, and computational cost are compared analytically.
- **StackingClassifier** — XGBoost + LightGBM + CatBoost as base models with Logistic Regression as meta-learner, not just "best model wins."
- **Statistical interpretability** — Logistic Regression baseline analysed with `statsmodels`: coefficients, odds ratios with 95% confidence intervals, and business-language interpretation per variable.
- **Dual dimensionality reduction** — PCA and t-SNE applied simultaneously to visualise cluster structure alongside the actual churn label.
- **Business context throughout** — each model result is translated into actionable retention strategies per segment.

---

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | PR AUC |
|---|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.712 | 0.387 | 0.710 | 0.501 | 0.776 | 0.466 |
| XGBoost (optimised) | 0.863 | 0.766 | 0.471 | 0.583 | 0.888 | 0.730 |
| LightGBM | 0.870 | 0.788 | 0.497 | 0.609 | 0.882 | 0.730 |
| CatBoost | 0.870 | 0.794 | 0.490 | 0.606 | **0.894** | **0.743** |
| Stacking Ensemble | 0.872 | 0.782 | 0.516 | **0.622** | 0.893 | 0.741 |

**Best discriminative model:** CatBoost (ROC AUC 0.894)
**Best overall balance:** Stacking Ensemble (highest F1 and Recall)

---

## Key findings

**Top churn drivers (Logistic Regression odds ratios):**
- `BalanceGroup_Low` — OR 2.84: customers with low balance are almost 3x more likely to churn
- `Geography_Germany` — OR 2.27: German customers show double the churn odds
- `Age` — OR 2.25: older customers carry significantly higher churn risk
- `IsActiveMember` — OR 0.54: active membership reduces churn odds by ~46% (strongest retention factor)

**Customer segments (K-Means, k=3):**
- **Cluster 0** — stable, low-balance, high-tenure customers (churn rate 16%) → maintenance strategies
- **Cluster 1** — high-balance, low-product-diversity customers (churn rate 23.6%) → priority retention segment
- **Cluster 2** — new customers with rapid product adoption (churn rate 19.2%) → early onboarding focus

---

## Architecture

```
FinanceGuard-Churn/
├── 1_EDA_RegresionLogistica.ipynb      # EDA + baseline model + odds ratios
├── 2_GradientBoosting_Optimizacion.ipynb  # Boosting models + GridSearchCV vs Optuna + Stacking
├── 3_AprendizajeNoSupervisado.ipynb    # K-Means + DBSCAN + PCA + t-SNE + cluster features
├── 4_Reporte_Modelos.ipynb             # Full results report (notebook)
├── 4_Reporte_Modelos.pdf               # Full results report (PDF)
├── Churn_Modelling.csv             # Dataset: 10,000 customers × 14 features
```

---

## Stack

| Category | Tools |
|---|---|
| Language | Python 3.10 |
| Data manipulation | pandas, NumPy |
| Visualisation | matplotlib, seaborn |
| ML | scikit-learn (pipelines, preprocessing, metrics, clustering) |
| Boosting | XGBoost, LightGBM, CatBoost |
| Hyperparameter tuning | Optuna (Bayesian), GridSearchCV |
| Statistical analysis | statsmodels (VIF, odds ratios, confidence intervals) |
| Dimensionality reduction | PCA, t-SNE |

---

## Feature engineering

4 domain-specific features created from the original dataset:

- `AgeGroup` — age binning (young / adult / senior)
- `BalanceGroup` — balance binning (no balance / low / medium / high)
- `ProductsPerTenure` = NumOfProducts / (Tenure + 1)
- `ActiveWithCard` = IsActiveMember × HasCrCard (interaction term)

4 additional features derived from K-Means clustering:

- `dist_to_own_centroid` — how atypical a customer is within their segment (correlation with churn: 0.20)
- `dist_to_high_risk_cluster` — geometric proximity to the highest-churn segment
- `is_high_risk_cluster` — binary indicator of high-risk segment membership
- `cluster_churn_score` — average churn rate of the assigned cluster

---

## Hyperparameter optimisation comparison

XGBoost was optimised using two approaches:

| Method | ROC AUC | Training time |
|---|---|---|
| GridSearchCV | 0.8596 | 16.4s |
| Optuna (Bayesian) | 0.8580 | 33.7s |

**Conclusion:** GridSearchCV achieved slightly better performance with lower computational cost for this dataset size. Optuna is expected to outperform in larger search spaces.

---

## Local setup

```bash
git clone https://github.com/sofiaschanton/REPO_NAME.git
cd financeGuard-churn-ml
pip install -r requirements.txt
jupyter notebook
```

Run notebooks in order: `1_EDA` → `2_GradientBoosting` → `3_NoSupervisado` → `4_Reporte`
