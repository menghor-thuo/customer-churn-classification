# Predict the Churn Rate of a Mobile Phone Operator

**Author:** THUO Menghor \
**Institution:** ENSIIE \
**Course:** MAL (Machine Learning) Practical Evaluation 2025 - M. Mougeot

## Objective

Advise the Director of a mobile phone operator on which machine learning model to use for predicting the **customer churn rate**, and study fairness criteria with respect to the **Gender** sensitive attribute.

## Dataset

The dataset `celldata.csv` contains **8,000 observations** with:
- **Target variable:** `Churn` (binary: 0 = stays, 1 = leaves)
- **10 covariables:** CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, Salary

## Project Structure

```
customer-churn-classification/
                            ├── M2AI_THUO.ipynb          # Jupyter notebook with full analysis
                            ├── celldata.csv             # Dataset
                            └── README.md                # This file
```

## Methodology

### 1. Exploratory Data Analysis

**Feature distributions** were analyzed using histograms and box plots to understand the data characteristics.

![Histograms of Features Data](output1.png)

Key observations:
- **CreditScore** follows a roughly normal distribution centered around 600-700
- **Age** is right-skewed, most customers between 30-50 years old
- **Balance** is heavily skewed with many zero values
- **Salary** is uniformly distributed
- **Tenure** is approximately uniform across 0-10 years

![Box Plots of Features Data](output2.png)

Box plots reveal outliers in **Balance** (high account balances) and **Salary** (high-income customers), motivating the use of log transformations.

**Categorical variable distributions:**

![Categorical Variable Counts](categorical_counts.png)

**Correlation analysis** shows weak to moderate correlations between features, indicating low multicollinearity:

![Correlation Heatmap](output3.png)

Key correlations with Churn:
- **Age** (+0.27): older customers tend to churn more
- **IsActiveMember** (-0.15): active customers are less likely to leave
- **Balance** (+0.12): higher balance customers churn slightly more

### 2. Target Variable & Class Imbalance

The target variable is **highly imbalanced**: 6,391 non-churners (80%) vs 1,609 churners (20%).

![Target Variable Distribution](output4.png)

**SMOTE** (Synthetic Minority Oversampling Technique) was applied to balance the dataset to a 1:1 ratio before training.

### 3. Data Preprocessing

| Step | Details |
|------|---------|
| Log transformation | Applied to `Balance` and `Salary` to reduce skewness: X_log = log(X + 1) |
| Standardization | Applied to `Age`, `Balance`, `Salary`, `CreditScore` (mean=0, std=1) |
| Label Encoding | `Gender` (Female=0, Male=1), `Geography` (LabelEncoder) |
| Train-Test Split | 80% training / 20% testing |

### 4. Model Comparison

Seven baseline models were trained, followed by hyperparameter tuning and ensemble stacking.

#### Results Summary

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.7028 | 0.6552 | 0.8244 | 0.7301 | 0.9464 |
| Random Forest | 0.8706 | 0.8534 | 0.8869 | 0.8698 | 0.9464 |
| CatBoost (baseline) | 0.8909 | 0.8929 | 0.8821 | 0.8875 | 0.9464 |
| RF + Hyperparameter Tuning | 0.8749 | 0.8809 | 0.8597 | 0.8701 | 0.9473 |
| XGBoost + Tuning | 0.8706 | 0.9018 | 0.8244 | 0.8613 | 0.9433 |
| LightGBM + Tuning | 0.8858 | 0.9237 | 0.8348 | 0.8770 | 0.9506 |
| CatBoost + Tuning | 0.9034 | 0.9105 | 0.8893 | 0.8998 | 0.9614 |
| **Stacking Classifier** | **0.9050** | **0.9095** | **0.8941** | **0.9017** | **0.9631** |

### 5. Selected Model: Stacking Classifier

The **Stacking Classifier** was selected as the best model:
- **Base learners:** Random Forest, CatBoost, LightGBM, XGBoost
- **Meta-learner:** Logistic Regression
- **Optimal threshold:** 0.49 (determined via Youden's J statistic)

**Confusion Matrix:**

![Confusion Matrix - Stacking Model](output6.png)

- True Negatives: 1,199 | False Positives: 111
- False Negatives: 132 | True Positives: 1,115

**Precision-Recall Tradeoff:**

![Precision-Recall Tradeoff](output7.png)

The tradeoff curve shows the selected threshold provides the best balance between detecting churners (recall) and avoiding false alarms (precision).

### 6. Why Stacking?

- **Highest ROC AUC** (0.9631) among all models tested
- **Best F1 Score** (0.9017), balancing precision and recall
- **Robustness** through combining complementary base learners
- Polynomial feature engineering was tested but **degraded performance** (ROC AUC dropped to 0.90), confirming the original features are sufficient

## Key Findings

1. **Tree-based ensemble methods** significantly outperform linear models (Logistic Regression) for this problem
2. **SMOTE resampling** is essential for handling the 80/20 class imbalance
3. **Threshold optimization** via Youden's J statistic improves churn detection over the default 0.5 threshold
4. **Stacking** provides marginal but consistent improvements over the best single model (CatBoost)

## Requirements

```
numpy
pandas
matplotlib
seaborn
scikit-learn
imbalanced-learn
catboost
lightgbm
xgboost
```
