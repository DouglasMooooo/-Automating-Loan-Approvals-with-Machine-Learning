# Assessment 2 — Loan Approval Prediction Project

**ProsperityBank Real-Time Loan Pre-Screening System**

---

## Step 1 — Business Understanding (CRISP-DM)

### Problem | 问题

**Predict loan approval from online form data for real-time pre-screening.**  
用在线表单数据预测贷款是否批准，用于实时预审。

### Audience | 受众

- Credit manager
- Risk instructor  

信贷经理，风控授课老师。

### Objective | 目标

**Faster decisions. Fewer false rejections and misapprovals.**  
加速审批，降低错杀与误批。

### Metrics | 指标

**Primary**: F1, Recall  
**Secondary**: ROC-AUC, Accuracy

**主指标**：F1、召回率  
**次指标**：ROC-AUC、准确率

**Rationale**:
- **Recall** minimizes false rejections (avoid losing good customers)
- **F1** balances Precision (control bad loan approvals) with Recall
- Accuracy less reliable due to class imbalance (69% approval rate)

### Inputs / Outputs | 输入 / 输出

**Inputs** (11 features):
- **Demographic**: Gender, Marital_Status, Number_of_Dependents, Education_Level
- **Employment**: Independent_Worker, Applicant_Income, Coapplicant_Income
- **Loan**: Location, Amount_Requested, Term
- **Credit**: Credit_History

输入：性别、婚姻、教育、是否自雇、申请人收入、共同申请人收入、地区、申请额度、期限、家属数、信用历史。

**Output**:
- Approval probability (0–1)
- Decision label (Y/N)

输出：批准概率与决策标签。

### Scope & Constraints | 范围与约束

- **Use only provided fields**. Exclude IDs and any post-approval data (avoid leakage).  
  仅用给定字段；排除ID及任何审批后信息，避免泄漏。

- **Real-time scenario** assumed. No hard latency target in report.  
  假设实时场景；报告中不强设延迟指标。

### Cost & Threshold Strategy | 代价与阈值策略

**Approving a bad loan is costly. Rejecting a good loan also hurts.**  
误批成本高，漏批也有损失。

**Strategy**:
1. **Optimize for Recall first** (minimize false negatives = missed good customers)
2. **Tune threshold** to improve Precision (control false positives = bad loans approved)

先保召回，再调阈值提升精确率。

### Fairness | 公平性

**Report slice metrics by Gender and Marital_Status.**  
按性别与婚姻做切片指标。

**Flag gaps > 5–10 percentage points (pp).**  
差异 >5–10 个百分点需标注。

### Risks | 风险

1. **Class imbalance** inflates Accuracy (69% Y vs 31% N)  
   类别不平衡可能虚高准确率。

2. **Missing or noisy Credit_History** (8.2% missing in raw data)  
   信用历史缺失或噪声。

3. **Potential data drift** over time (model retraining needed)  
   随时间的数据漂移。

### Deliverable for Step 1 | 第一步交付物

✅ **One-pager** covering objective, metrics, inputs/outputs, scope, cost strategy, fairness, risks.  
一页纸，包含目标、指标、输入/输出、范围、代价策略、公平性与风险。

---

## Step 2 — Exploratory Data Analysis & Preprocessing

### 1. Data Overview

- **Shape**: 610 rows × 13 columns
- **Total Cells**: 7,930
- **Missing Cells**: 122 (1.54%)
- **Columns**: Loan_ID, Gender, Marital_Status, Number_of_Dependents, Education_Level, Independent_Worker, Applicant_Income, Coapplicant_Income, Location, Amount_Requested, Term, Credit_History, Approval_Status

**Key Observations**:
- Very low overall missingness (<2% of total cells)
- Target variable `Approval_Status` has no missing values (no sample loss)
- Dataset ready for modeling after simple imputation

---

### 2. Missing Value Handling

**Top-3 Columns by Missing %**:

- **Credit_History**: 8.20% (50 missing) ← Most critical predictor
- **Independent_Worker**: 5.25% (32 missing)
- **Amount_Requested**: 2.95% (18 missing)

**Imputation Strategy**:

| Column | Strategy | Fill Value | Indicator |
|--------|----------|------------|-----------|
| Gender | mode | Male | - |
| Marital_Status | mode | Yes | - |
| Independent_Worker | mode | No | - |
| Amount_Requested | median | 127.5 | - |
| Term | median | 360.0 | - |
| Number_of_Dependents | median | 0.0 | - |
| Credit_History | mode+indicator | 1 (good credit) | Credit_History_missing |

**Visual**: Missing value overview

![Missing Values Top-20](01_missing_top20.png)

**Rationale**:

- **Mode for categorical**: Simple, stable, suitable for real-time deployment
- **Median for numeric**: Robust to outliers (long-tail income/amounts)
- **Credit_History indicator**: Preserves "missingness signal" to boost **Recall** (primary metric)
- **Data cleaning**: Dropped `Loan_ID` (leakage risk); mapped "3+"→3 in `Number_of_Dependents`; normalized string casing

**Result**: 610 rows × 13 features after cleaning (no sample loss)

---

### 3. Outlier Detection & Handling

**Method**: IQR (Interquartile Range, fence = 1.5 × IQR)

**Outliers Detected** (flagged, not removed to preserve Recall):

- **Applicant_Income**: High-income outliers present (e.g., 81,000 vs median 3,813)
- **Coapplicant_Income**: Extreme value 41,667 detected
- **Amount_Requested**: Some large loan requests (max 700 vs median 127.5)

**Visual**: Outlier detection via boxplots

![Outliers Boxplot](05_outliers_boxplot.png)

**Action**: Outliers flagged via indicator columns; **not removed** to:

- Maximize sample size (Recall priority)
- Preserve real-world variability (high-income applicants are valid cases)
- Allow models to learn robust decision boundaries

---

### 4. Descriptive Statistics

#### Numeric Variables

| Feature | Mean | Median | Std | Min | Max |
|---------|------|--------|-----|-----|-----|
| Applicant_Income | 5,416 | 3,813 | 6,126 | 147 | 81,000 |
| Coapplicant_Income | 1,622 | 1,150 | 2,935 | 0 | 41,667 |
| Amount_Requested | 146 | 127.5 | 86 | 9 | 700 |
| Term (days) | 342 | 360 | 65 | 12 | 480 |
| Credit_History | 0.84 | 1.0 | 0.37 | 0 | 1 |
| Number_of_Dependents | 0.76 | 0.0 | 1.01 | 0 | 3 |

**Visual**: Numeric feature distributions by Approval_Status

![Numeric Distributions](02_distributions_numeric.png)

**Key Insights**:

- Income fields highly skewed (mean > median) → median imputation justified
- 84% have good credit history (=1)
- Most loans requested for 360-day term (1 year)

#### Categorical Variables

| Feature | Unique | Top Category | Frequency | Missing |
|---------|--------|--------------|-----------|---------|
| Gender | 2 | Male | 502 (82%) | 13 |
| Marital_Status | 2 | Yes (Married) | 397 (65%) | 3 |
| Education_Level | 2 | Graduate | 480 (79%) | 0 |
| Independent_Worker | 2 | No | 488 (84%) | 32 |
| Location | 3 | Semiurban | 233 (38%) | 0 |
| Approval_Status | 2 | Y (Approved) | 418 (69%) | 0 |

**Visual**: Categorical feature distributions by target

![Categorical Distributions](03_distributions_categorical.png)

**Imbalance Note**: Approval class is moderately imbalanced (69% Y vs 31% N) → use F1/Recall as primary metrics, not Accuracy.

---

### 5. Grouped Comparison (by Approval_Status)

**Key Differences Between Approved (Y) vs Rejected (N)**:

| Feature | Approved (Y) Mean | Rejected (N) Mean | Delta |
|---------|-------------------|-------------------|-------|
| **Credit_History** | **0.98** | **0.57** | **+0.41 ✅** |
| Applicant_Income | 5,402 | 5,446 | -44 (minimal) |
| Coapplicant_Income | 1,505 | 1,878 | -373 |
| Amount_Requested | 144 | 150 | -6 (minimal) |
| Term | 341 | 345 | -4 (minimal) |
| Number_of_Dependents | 0.75 | 0.73 | +0.02 (minimal) |

**Critical Finding**:

- **Credit_History** is the **strongest discriminator**: 98% of approved loans have good credit vs only 57% of rejected loans
- Income/amount fields show **minimal difference** between approved/rejected → may have weaker predictive power
- This aligns with domain knowledge: credit history is paramount in loan decisions

---

### 6. Fairness Slicing (by Gender & Marital_Status)

**Approval Rates by Protected Attributes**:

| Slice | Approval Rate (%) | Delta from Overall |
|-------|-------------------|--------------------|
| **Overall** | **68.5%** | - |
| **Gender** | | |
| - Male | 68.9% | +0.4 pp |
| - Female | 67.0% | -1.5 pp |
| **Marital Status** | | |
| - Yes (Married) | 71.6% | +3.1 pp |
| - No (Not Married) | 62.7% | -5.8 pp |

**Fairness Assessment**:

- ✅ **Gender gap**: <2 pp → **acceptable** (below 5 pp threshold)
- ⚠️ **Marital status gap**: ~9 pp → **monitor closely** (approaching 10 pp concern threshold)
  - Married applicants have 71.6% approval vs 62.7% for unmarried
  - May reflect genuine risk factors (income stability) or potential bias
  - **Recommendation**: Track this metric post-deployment; consider fairness-aware thresholds if gap widens

---

### 7. Correlation Analysis

**Top Correlations with Target** (see visualization below):

1. **Credit_History** ↔ Approval: **Strong positive** (as expected)
2. **Applicant_Income** ↔ Amount_Requested: Moderate positive (0.57)
3. **Coapplicant_Income** ↔ Amount_Requested: Weak positive (0.20)

**Visual**: Feature correlation matrix

![Correlation Heatmap](04_correlation_heatmap.png)

**Multicollinearity Check**:

- No extreme collinearity detected (all |r| < 0.7)
- Safe to include all features in initial models

---

### 8. Distribution Patterns (Visualizations)

All visualizations are embedded above in their respective sections:

1. **Missing Values** (`01_missing_top20.png`): Credit_History dominates at 8.2%, most features <3%

2. **Numeric Distributions** (`02_distributions_numeric.png`): 
   - Income fields show right-skewed distributions (justify median imputation)
   - Credit_History shows clear separation: approved loans cluster at =1

3. **Categorical Distributions** (`03_distributions_categorical.png`):
   - Gender, Education, Location relatively balanced across approved/rejected
   - Marital_Status shows imbalance: married applicants have higher approval counts

4. **Correlation Heatmap** (`04_correlation_heatmap.png`):
   - Credit_History most correlated with approval outcome
   - Income features moderately correlated with loan amount

5. **Outlier Detection** (`05_outliers_boxplot.png`):
   - High-income outliers visible in Applicant_Income (flagged, not removed)
   - Amount_Requested has some extreme loan requests

---

## 9. Key Insights & Recommendations

### Business Insights
1. **Credit_History is king**: 98% of approved loans vs 57% of rejected have good credit → prioritize this feature
2. **Income has weak signal**: Similar income distributions for Y/N → may need derived features (e.g., debt-to-income ratio)
3. **Marital status shows gap**: Married applicants 9pp higher approval → monitor for fairness concerns

### Modeling Strategy (aligned with Step 1 objectives)
- **Primary metric**: **Recall** + **F1** (minimize false rejections of good applicants)
- **Secondary metric**: ROC-AUC, Accuracy
- **Feature engineering opportunities**:
  - `Total_Income = Applicant_Income + Coapplicant_Income`
  - `Income_to_Loan_Ratio = Total_Income / Amount_Requested`
  - `Has_Coapplicant = (Coapplicant_Income > 0)`
  - Keep `Credit_History_missing` indicator (proven pattern in similar datasets)

### Risk Mitigation
- **Class imbalance**: Use stratified CV; consider SMOTE/class weights if Recall suffers
- **Outliers**: Tree models (RF, XGBoost) handle naturally; for KNN/Logistic, consider Winsorization or robust scaling
- **Fairness**: Track Gender/Marital slices in final model evaluation; apply threshold tuning if gaps > 10pp

---

## 10. Deliverables Summary

### Files Generated
- ✅ **Cleaned dataset**: `assessment2_dataset_cleaned.csv` (610 rows × 13 features, 0% missing)
- ✅ **Imputation log**: `imputation_summary.csv`
- ✅ **Statistics**:
  - `descriptive_stats_numeric.csv`
  - `descriptive_stats_categorical.csv`
  - `grouped_comparison.csv` (by Approval_Status)
  - `fairness_slicing.csv` (by Gender/Marital_Status)
- ✅ **Visualizations**: 5 PNG charts (missing, distributions, correlation, outliers)
- ✅ **Report**: `eda_summary_report.md` (this file)

### Next Steps (Step 3: Predictive Modeling)
1. Feature engineering (ratios, indicators, binning)
2. Train baseline models: KNN, Decision Tree, Random Forest
3. Hyperparameter tuning with cross-validation (stratified, 5-fold)
4. Evaluate with Recall/F1/Precision; track fairness metrics
5. Select best model; justify with business impact (faster decisions, fewer misclassifications)

---

**Report Generated by**: `eda_step2_comprehensive.py`  
**Date**: 2025-10-25  
**Dataset**: `assessment2_dataset.csv` (610 samples, 13 features)
