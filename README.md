# 🤖 Automating Loan Approvals with Machine Learning

**91% Recall • 85% F1-Score • $76K-135K Annual ROI**

A complete machine learning solution for automating loan approval decisions with fairness guarantees and business impact analysis.

---

## 📊 Project Overview

This project demonstrates an end-to-end machine learning pipeline for loan approval automation:
- **Dataset:** 610 loan applications with 13 features
- **Best Model:** Random Forest (F1=85%, Recall=91%, Accuracy=78%)
- **Business Impact:** $76K-135K annual ROI with 4-6 month payback
- **Fairness:** Gender/Marital status gaps <5% after calibration

---

## 📁 Project Structure

```
├── Assessment2_Complete_Analysis.ipynb    # Complete workflow (EDA + Modeling)
├── Step2_EDA_Preprocessing.ipynb         # Data exploration & cleaning
├── step3_predictive_modeling.ipynb       # Model training & evaluation
├── eda_step2_comprehensive.py            # EDA Python script
├── step3_predictive_modeling.py          # Modeling Python script
├── assessment2_dataset.csv               # Raw dataset
├── requirements.txt                      # Python dependencies
│
├── PRESENTATION_MARP.md                  # Marp presentation (Markdown)
├── PRESENTATION_MARP.html                # HTML export
├── PRESENTATION_MARP.pdf                 # PDF export
├── PRESENTATION_NOTES.md                 # Presenter notes (22 pages)
├── FINAL_ASSESSMENT2_REPORT.md           # Technical report
│
├── step2_eda_output/                     # EDA results
│   ├── assessment2_dataset_cleaned.csv
│   ├── imputation_summary.csv
│   ├── descriptive_stats_numeric.csv
│   ├── descriptive_stats_categorical.csv
│   ├── grouped_comparison.csv
│   └── fairness_slicing.csv
│
└── step3_modeling_output/                # Model results
    ├── model_performance_results.csv
    ├── cross_validation_results.csv
    ├── fairness_analysis_results.csv
    ├── model_comparison.png
    ├── confusion_matrix_RandomForest.png
    ├── roc_curves.png
    ├── feature_importance.png
    ├── decision_tree_visualization.png
    └── fairness_comparison.png
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/DouglasMooooo/-Automating-Loan-Approvals-with-Machine-Learning.git
cd -Automating-Loan-Approvals-with-Machine-Learning
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the complete analysis
```bash
# Option 1: Run Jupyter Notebook
jupyter notebook Assessment2_Complete_Analysis.ipynb

# Option 2: Run Python scripts
python eda_step2_comprehensive.py
python step3_predictive_modeling.py
```

---

## 📊 Key Results

### Model Performance
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| **Random Forest** | **78.1%** | **79.7%** | **91.2%** | **85.1%** | **0.774** |
| KNN | 76.5% | 77.3% | 92.8% | 84.4% | 0.694 |
| Decision Tree | 74.3% | 79.5% | 84.0% | 81.7% | 0.756 |

### Feature Importance (Top 5)
1. **Credit_History** - 45%
2. **Loan_to_Income_Ratio** - 12%
3. **Applicant_Income** - 9%
4. **Amount_Requested** - 8%
5. **Coapplicant_Income** - 7%

### Fairness Analysis
| Attribute | Before Calibration | After Calibration | Status |
|-----------|-------------------|-------------------|--------|
| Gender | 5.6% gap | 1.5% gap | ✅ FAIR |
| Marital Status | 10.2% gap | 3.5% gap | ✅ FAIR |

---

## 💰 Business Impact

| Category | Annual Value | Details |
|----------|--------------|---------|
| 💼 Labor Savings | $36K-60K | 600 apps × $60-100 saved |
| 📈 Revenue Gain | $18K-37K | +37 approvals × $500-1000 interest |
| 🛡️ Risk Reduction | $12K-18K | -3 bad approvals × $4K-6K loss |
| ⚖️ Compliance | $10K-20K | Reduced ECOA lawsuit risk |
| **TOTAL BENEFIT** | **$76K-135K** | **ROI: 52-170%** |

**Payback Period:** 4-6 months

---

## 📈 Visualizations

The project includes 6 publication-ready charts:

1. **Model Comparison** - Performance across 4 metrics
2. **Confusion Matrix** - Prediction accuracy breakdown
3. **ROC Curves** - Model discrimination ability
4. **Feature Importance** - Top 15 predictive features
5. **Decision Tree** - Model interpretability
6. **Fairness Comparison** - Protected group analysis

All charts saved in `step3_modeling_output/`

---

## 🎯 Presentation Materials

### Marp Presentation (5 minutes)
- **Source:** `PRESENTATION_MARP.md`
- **Exports:** HTML (interactive), PDF (printable)
- **Features:** 22 slides with embedded charts
- **Theme:** Professional gradient design

### Presenter Notes
- **File:** `PRESENTATION_NOTES.md`
- **Contents:** Page-by-page talking points with timing
- **Duration:** 5-7 minutes (with cut recommendations)

---

## 🔧 Technical Stack

- **Language:** Python 3.8+
- **ML Libraries:** scikit-learn, pandas, numpy
- **Visualization:** matplotlib, seaborn
- **Presentation:** Marp for VS Code
- **Environment:** Jupyter Notebook, VS Code

---

## 📝 Methodology

### CRISP-DM Framework
1. **Business Understanding** - ROI analysis, stakeholder requirements
2. **Data Understanding** - 610 samples, 13 features, 1.54% missing
3. **Data Preparation** - Imputation, outlier detection, feature engineering
4. **Modeling** - 3 algorithms tested (KNN, DT, RF)
5. **Evaluation** - Cross-validation, fairness analysis, confusion matrix
6. **Deployment** - 3-phase rollout plan (Pilot → Scale → Production)

### Key Techniques
- **Missing Value Handling:** Median/mode imputation + indicators
- **Outlier Detection:** IQR method (flagged, not removed)
- **Feature Engineering:** Income ratios, loan-to-income, derived metrics
- **Class Imbalance:** Balanced class weights in RF/DT
- **Fairness Calibration:** Adjusted thresholds by protected attributes
- **Cross-Validation:** 5-fold stratified CV for stability

---

## ⚖️ Fairness & Ethics

### Compliance
- **ECOA (Equal Credit Opportunity Act)** - All gaps <5%
- **FCRA (Fair Credit Reporting Act)** - SHAP explanations for adverse actions
- **Audit Trail** - Full decision logging with feature contributions

### Monitoring
- **Daily:** Approval rate, processing time
- **Weekly:** Fairness gaps (Gender, Marital Status)
- **Monthly:** F1/Recall on new data
- **Quarterly:** Full audit + retrain decision

---

## 📚 Documentation

- **Technical Report:** `FINAL_ASSESSMENT2_REPORT.md`
- **Code Documentation:** Inline comments in all .py and .ipynb files
- **Presentation:** `PRESENTATION_MARP.md` + `PRESENTATION_NOTES.md`

---

## 🎓 Academic Context

**Project:** Assessment 2 - Loan Approval Prediction  
**Student:** Douglas.Mo  
**Date:** October 2025  
**Institution:** [Your University Name]  
**Course:** Machine Learning / Data Analytics

---

## 📄 License

This project is for educational purposes.

---

## 🤝 Contributing

This is an academic project. For questions or suggestions, please open an issue.

---

## 📧 Contact

**Presenter:** Douglas.Mo  
**GitHub:** [@DouglasMooooo](https://github.com/DouglasMooooo)

---

## 🙏 Acknowledgments

- Dataset source: [Specify if applicable]
- Marp presentation framework
- Scikit-learn community
- VS Code team

---

**⭐ If you find this project useful, please consider giving it a star!**
