# Indian Health Insurance Claim Status Prediction

**Predict whether a health insurance claim will be Approved or Rejected using machine learning on 15,000 Indian health insurance claims.**

## Description

This project builds and compares binary classification models that predict the outcome (`claim_status`: *Approved* / *Rejected*) of Indian health insurance claims. The dataset captures the policyholder profile, policy terms, hospitalisation and treatment details, billing, pre-authorisation, and fraud/compliance signals that influence a claim decision under Indian health insurance rules (for example PED waiting periods, sub-limits, co-pay, zone mismatch, and non-disclosure of material facts).

The notebook walks through the full workflow: data loading and cleaning, removal of leakage columns, feature encoding and scaling, dimensionality reduction with PCA, and training and tuning five classifiers with `GridSearchCV`.

## Repository Contents

| File | Description |
|---|---|
| `dataset.csv` | 15,000 claim records with 58 columns |
| `Insurance_data.ipynb` | End-to-end notebook: preprocessing, modelling, tuning, evaluation |
| `README.md` | Project documentation |

## Dataset

- **Rows:** 15,000 claims
- **Columns:** 58 (including the target)
- **Target:** `claim_status` — Approved (7,405) / Rejected (7,595), a nearly balanced split
- **Currency:** all monetary fields are in Indian Rupees (`_inr`)

**Feature groups**

| Group | Example columns |
|---|---|
| Policyholder | `age`, `gender`, `is_senior_citizen`, `vulnerable_category`, `ped_type` |
| Policy terms | `sum_insured_inr`, `annual_premium_inr`, `policy_zone`, `continuous_coverage_months`, `portability_status`, `grace_period_status` |
| Waiting periods | `ped_waiting_period_served`, `specific_disease_waiting_period_served` |
| Treatment & hospital | `diagnosis_category`, `treatment_system`, `hospital_accreditation`, `hospitalization_type`, `days_hospitalised`, `hospital_risk_score`, `provider_blacklist_flag` |
| Billing | `claim_amount_inr`, `standard_rate_inr`, `standard_rate_deviation_pct`, `non_medical_expenses_pct`, `bill_structure` |
| Limits & deductions | `disease_sub_limit_applies`, `sub_limit_amount_inr`, `mandatory_copay_pct`, `copay_deduction_inr`, `zone_mismatch` |
| Process & compliance | `pre_auth_status`, `pre_auth_tat_hours`, `disclosure_of_material_fact`, `fraud_indicator`, `investigation_triggered`, `document_status`, `claim_submission_timeline_days` |
| Outcome fields | `claim_status`, `rejection_reason`, `settled_amount_inr`, `settlement_ratio_pct`, `claim_settlement_type` |

Diagnosis categories include Cardiac, Cancer, Maternity, Orthopedic, Diabetes Complications, Mental Health, Cataract, Kidney Stones, Hernia, and General Surgery.

## Methodology

1. **Data cleaning:** Dropped `rejection_reason`, which is empty for every approved claim and would reveal the answer.
2. **Leakage prevention:** Dropped `claim_settlement_type`, `settlement_ratio_pct`, and `settled_amount_inr`, since they are only known after the decision is made.
3. **Feature split:** Columns were grouped into categorical, boolean, and numerical.
4. **Encoding:** Categorical columns were encoded with `category_encoders.OrdinalEncoder`.
5. **Scaling:** Numerical columns were scaled with `MinMaxScaler`.
6. **Dimensionality reduction:** PCA retaining 98% of variance, reducing the features to 28 components.
7. **Split:** 80/20 train-test split (`random_state=42`).
8. **Modelling:** Five classifiers, each trained with defaults and then tuned with 5-fold `GridSearchCV`.

## Results

Test-set accuracy on the 20% hold-out set:

| Model | Default | After GridSearchCV | Best parameters |
|---|---|---|---|
| Logistic Regression | 0.9030 | 0.9030 | `C=6, penalty=l2, max_iter=100` |
| Decision Tree | 0.9217 | 0.9327 | `criterion=gini, max_depth=10, min_samples_split=10` |
| Random Forest | 0.9570 | 0.9543 | `criterion=gini, max_depth=15, n_estimators=40` |
| K-Nearest Neighbours | 0.8683 | 0.8920 | `metric=manhattan, n_neighbors=10, weights=distance` |
| **SVM** | 0.9453 | **0.9577** | `kernel=rbf, C=8` |

**Best model:** SVM (RBF kernel, `C=8`) at about 95.8% test accuracy, closely followed by Random Forest at about 95.4–95.7%.

## Tech Stack

- Python 3
- pandas, NumPy
- scikit-learn
- category_encoders
- Jupyter Notebook

## Getting Started

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd <your-repo-name>

# 2. Install dependencies
pip install numpy pandas scikit-learn category_encoders jupyter

# 3. Launch the notebook
jupyter notebook Insurance_data.ipynb
```

Keep `dataset.csv` in the same folder as the notebook, since it is loaded with `pd.read_csv("dataset.csv")`.

## Limitations and Future Work

- **Preprocessing order:** The encoder, scaler, and PCA are fit on the full dataset before the train-test split. Wrapping them in a scikit-learn `Pipeline` would remove this small source of leakage.
- **Evaluation metric:** Only accuracy is reported. Adding precision, recall, F1, ROC-AUC, and a confusion matrix would give a fuller picture.
- **Strong rule-based features:** Several columns (for example `ped_waiting_period_served`, `fraud_indicator`, `disclosure_of_material_fact`) map almost directly onto rejection rules, which likely explains the high accuracy.
- **Interpretability:** PCA makes it hard to see which original features drive a decision. Feature importance on the original features (for example from Random Forest or SHAP) would help.
- **Multi-class extension:** Predicting `rejection_reason` for rejected claims would be a natural next step.
- **Synthetic data:** The dataset looks synthetic, so results may not carry over to real insurer data.

## License

Add your preferred license here (for example MIT).
