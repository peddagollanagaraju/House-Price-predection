# House Price Prediction Ames (Kaggle data set)
## Problem statement
Predict the final sale price of residential home in Ames, Iowa using a wide range of explanatory variables describing variables describing almost every aspect of the house.

This project follows a **Git-style, prodcution-orianted machine learning workflow**, even though the final execution is done on Kaggle.


----

## Data set
Source: Kaggle - House Prices: Advanced Regression Techniques
Train samples: 1,460
Test samples: 1.459
Fetrures: 80(Numeric + categorical)
Target variable: `SalePrice`

---

## Evaluation Metric
**Root Mean Squared Error(RMSE)**
on Kaggle, evaluation is preformed on:


Therefore:
- Target variable is **log-transformed** using `log1p`
- Predictions are inverse-transformed using `expm1`

---

## Project Structure (Git Style)

house-price-prediction/
│
├── data/
│ ├── raw/ # Original Kaggle data (ignored by git)
│ └── processed/ # Processed features (ignored by git)
│
├── notebooks/
│ ├── 01_data_overview.ipynb
│ ├── 02_eda.ipynb
│ ├── 03_feature_engineering.ipynb
│ ├── 04_model_baselines.ipynb
│ ├── 05_boosting_models.ipynb
│ ├── 06_stacking.ipynb
│ └── 07_submission.ipynb
│
├── src/
│ ├── config.py # Paths, constants, random seeds
│ ├── preprocessing.py # Imputation, encoding
│ ├── features.py # Feature engineering logic
│ ├── models.py # Model definitions
│ └── utils.py # Metrics and helpers
│
├── experiments/ # Manual experiment tracking
├── submissions/ # Versioned Kaggle submissions
│
├── .gitignore
└── README.md

---

## Modeling Strategy

### Baseline Models
- Linear Regression
- Ridge Regression
- Lasso Regression

Purpose:
- Establish baseline RMSE
- Validate preprocessing pipeline

---

### Tree-Based Models
- Random Forest Regressor
- Gradient Boosting Regressor

Why:
- Handle non-linear relationships
- Capture feature interactions

---

### Advanced Models
- Hyperparameter-tuned Gradient Boosting
- Cross-validated training (K-Fold)

---

### Stacking (Optional / Advanced)
- Combine:
  - Linear models
  - Tree-based models
- Meta-learner trained on out-of-fold predictions

---

## Validation Strategy
- **K-Fold Cross Validation (K=5)**
- Metric: RMSE on log-transformed target
- Prevents overfitting to single train/validation split

---

## Submission Strategy
- Each experiment produces a versioned submission file:


Example:

---

## Key Design Principles
- Reproducibility over leaderboard chasing
- Clean separation of data, code, and experiments
- Git-first mindset, Kaggle-compatible execution
- End-to-end ML workflow (EDA → Modeling → Submission)

---

## Tools & Libraries
- Python
- NumPy, Pandas
- Scikit-learn
- Matplotlib, Seaborn
- Git, VS Code
- Kaggle Notebooks

---

## Status
🚧 In progress  
Current focus:
- Clean baselines
- Robust preprocessing
- Boosting models
