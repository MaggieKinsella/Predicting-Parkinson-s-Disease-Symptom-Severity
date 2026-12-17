# Comparative Analysis of Machine Learning Regression Models for Predicting Parkinson's Disease Symptom Severity

**Authors:** Maggie Kinsella and Amanda Balta

## Project Overview

This project evaluates whether biomedical voice measurements and patient information can be used to estimate Parkinson's disease symptom severity. Using the Parkinson's Telemonitoring dataset from the UCI Machine Learning Repository, we compare four regression algorithms and investigate whether Principal Component Analysis (PCA) improves predictive performance.

The prediction target is **`total_UPDRS`**, the clinician-assessed total Unified Parkinson's Disease Rating Scale score. The project compares model performance on recordings from patients who were not included in model training.

> **Important:** This is an academic machine-learning analysis, not a clinically validated diagnostic or monitoring tool. Its results should not be used to make medical decisions.

## Research Questions

- How well can Multiple Linear Regression, Random Forest, XGBoost, and Support Vector Regression predict `total_UPDRS` from voice measurements and patient information?
- Does PCA, retaining 95% of the variance, improve prediction accuracy or consistency?
- How consistently do the models perform across repeated patient-level train/test splits?

## Dataset

- **Dataset:** Parkinsons Telemonitoring
- **Source:** [UCI Machine Learning Repository — Parkinsons Telemonitoring (ID 189)](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring)
- **Observations:** 5,875 voice recordings
- **Participants:** 42 individuals with early-stage Parkinson's disease
- **Input variables:** 19 features, including age, sex, test time, and biomedical voice measurements
- **Target:** `total_UPDRS`

The dataset contains repeated voice recordings from each participant. The notebook retrieves the dataset programmatically with the `ucimlrepo` package rather than requiring a manually downloaded CSV file.

### Feature groups

The input variables include:

- Patient and recording information: `age`, `sex`, and `test_time`
- Jitter measures: frequency variation in vocal-fold vibration
- Shimmer measures: amplitude variation in vocal-fold vibration
- Noise and harmonic measures: `NHR` and `HNR`
- Nonlinear voice measures: `RPDE`, `DFA`, and `PPE`

The dataset also includes `motor_UPDRS`, but this project focuses on predicting `total_UPDRS`.

## Methodology

### 1. Exploratory Data Analysis and Preprocessing

The notebook examines dataset dimensions, data types, missing values, duplicate observations, unusual entries, target distribution, outliers, and correlations among input variables. It also explores relationships among the jitter, shimmer, and other voice measurements.

### 2. Patient-Level Data Splitting

To reduce data leakage, recordings are grouped by `subject#` when creating training and test sets. All recordings belonging to a participant are assigned to either the training set or the test set, rather than allowing recordings from the same person to appear in both.

The notebook uses an 80/20 `GroupShuffleSplit` and 5-fold `GroupKFold` cross-validation during hyperparameter tuning. This evaluates generalization to participants not represented in the training data, which is more demanding than randomly splitting individual recordings.

### 3. Models

The notebook evaluates:

- **Dummy Regressor:** mean-prediction baseline
- **Multiple Linear Regression**
- **Random Forest Regressor**
- **XGBoost Regressor**
- **Support Vector Regression (SVR)** with an RBF kernel

Hyperparameters are tuned using `RandomizedSearchCV` and 5-fold group cross-validation. The best estimator is refitted on the training partition.

### 4. PCA Comparison

Each model is evaluated both with and without PCA. When PCA is enabled, the pipeline retains enough principal components to explain **95% of the variance**. Standardization and PCA are placed in scikit-learn pipelines so preprocessing is fitted within the training folds during cross-validation.

### 5. Repeated Experiments

The complete experiment is repeated for 10 random seeds (42–51), with and without PCA. This produces 100 model-configuration results: five model types (including the baseline), two PCA settings, and ten replications.

### 6. Evaluation Metrics

The notebook reports:

- **RMSE:** Root Mean Squared Error; lower is better.
- **MAPE:** Mean Absolute Percentage Error; lower is better.
- **R²:** Coefficient of determination; higher is better. A negative R² means the model performed worse than predicting the test-set mean.

The notebook also visualizes metric distributions, compares PCA and non-PCA results, examines residuals, and uses permutation importance to investigate feature contributions.

## Results

The saved notebook output reports these **average test metrics across 10 replications**:

| Model | PCA | Test RMSE | Test MAPE (%) | Test R² |
|---|---|---:|---:|---:|
| SVR | No | **10.4803** | **39.8984** | -0.1814 |
| Dummy baseline | No | 10.5204 | 42.0960 | -0.1777 |
| SVR | Yes | 10.5545 | 40.5656 | -0.2013 |
| Linear Regression | Yes | 10.7977 | 42.7676 | -0.2908 |
| XGBoost | Yes | 10.8707 | 43.8353 | -0.2752 |
| Linear Regression | No | 10.8957 | 41.9110 | -0.3063 |
| XGBoost | No | 11.1111 | 44.0775 | -0.3734 |
| Random Forest | Yes | 11.4527 | 45.0360 | -0.4422 |
| Random Forest | No | 12.2058 | 45.1701 | -0.6849 |

### Key Visualizations

**SVR Without PCA - Actual vs Predicted**
![Actual vs predicted symptom severity for SVR without PCA](figures/actual%20vs%20predicted.png)

*For all exploratory, residual, and permutation-importance plots, see the [full figures gallery](https://github.com/MaggieKinsella/Predicting-Parkinson-s-Disease-Symptom-Severity/blob/main/figures).*

### Interpretation

- **SVR without PCA** achieved the lowest average test RMSE (10.4803) and lowest average test MAPE (39.8984%) among the four machine-learning models.
- The Dummy Regressor baseline had a slightly lower (less negative) average R² than SVR without PCA. This is an important reminder that the best result depends on which metric is used.
- All four machine-learning models had negative average test R² values. The models therefore did not explain test-set variation well when predicting recordings from unseen participants.
- PCA reduced average test RMSE for Linear Regression, Random Forest, and XGBoost, but slightly increased it for SVR.
- The notebook's paired Wilcoxon analysis reports a statistically significant RMSE improvement from PCA for Random Forest (p = 0.0098). The reported tests for Linear Regression, XGBoost, and SVR do not show a statistically significant improvement at the 0.05 level.

These results suggest that predicting symptom severity for previously unseen patients is difficult with the available features and sample of participants. They do not establish that any model is suitable for clinical use.

## Limitations and Ethical Considerations

- **Limited number of participants:** Although there are 5,875 recordings, they come from only 42 people. The effective diversity of patients is therefore limited.
- **Generalization:** Patient-level splitting is appropriate for testing new-patient generalization, but results may vary depending on which participants are assigned to the test group.
- **Negative R²:** The negative average R² values indicate weak generalization relative to a mean-prediction baseline.
- **Repeated measurements:** Recordings from the same person are correlated. Patient-level grouping helps prevent leakage between training and test sets, but does not increase the number of independent participants.
- **Feature limitations:** Voice measures alone may not capture all relevant aspects of Parkinson's symptom severity.
- **Clinical caution:** The dataset and models are not sufficient to support diagnosis, treatment decisions, or clinical deployment.
- **Representation and fairness:** The small cohort may not represent the full range of ages, demographics, disease progression, and voice characteristics found in the broader Parkinson's population.

## Future Improvements

- Evaluate additional participants and more diverse patient populations.
- Investigate additional clinical and demographic predictors where appropriate.
- Compare additional models, such as Ridge, Lasso, and Elastic Net regression.
- Explore feature selection and alternative dimensionality-reduction methods.
- Report uncertainty and patient-level performance distributions.
- Validate findings on an independent dataset collected from different patients or sites.

## Repository Structure

```text
Predicting-Parkinson-s-Disease-Symptom-Severity/
├── figures/
│   ├── actual vs predicted.png
│   ├── corr matrix heatmap.png
│   ├── target variable distribution.png
│   └── testing RMSE .png
├── .gitignore
├── Parkinsons Disease Symptom Severity.ipynb
├── README.md
└── requirements.txt
```

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/MaggieKinsella/Predicting-Parkinson-s-Disease-Symptom-Severity.git
cd Predicting-Parkinson-s-Disease-Symptom-Severity
```

### 2. Install the dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Launch Jupyter

```bash
jupyter notebook
```

Open `Parkinsons Disease Symptom Severity.ipynb` and run the cells in order. The notebook fetches the dataset from UCI using `ucimlrepo`, so an internet connection is required for the data-retrieval cell.

**Runtime note:** The notebook repeats hyperparameter tuning across 10 seeds and two PCA configurations. This can take a considerable amount of time. The notebook also saves `results_df.csv` and `artifacts.joblib` when the repeated experiment finishes; these are generated outputs, not required source files.

## Dependencies

See [`requirements.txt`](requirements.txt) for the Python packages used in the notebook.

## Acknowledgment

The project uses the Parkinsons Telemonitoring dataset provided through the UCI Machine Learning Repository. Please cite the dataset and its original publication in academic work:

Little, M. A., McSharry, P. E., Hunter, E. J., Spielman, J., & Ramig, L. O. (2009). Suitability of dysphonia measurements for telemonitoring of Parkinson's disease. *IEEE Transactions on Biomedical Engineering, 56*(4), 1015–1022. https://doi.org/10.1109/TBME.2008.2005954
