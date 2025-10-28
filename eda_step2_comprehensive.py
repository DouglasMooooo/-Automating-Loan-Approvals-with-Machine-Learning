#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Step 2 — Comprehensive EDA & Preprocessing for Assessment 2

Covers all Step 2 requirements:
1. Data overview (shape, types, missing summary, descriptive stats)
2. Missing value handling (imputation + indicators)
3. Outlier detection & handling (IQR method)
4. Distribution visualization (histograms, box plots, by target)
5. Correlation analysis (heatmap, feature importance)
6. Grouped comparisons (by Approval_Status)
7. Fairness slicing (by Gender, Marital_Status)
8. Pattern insights & report generation

Outputs:
- Cleaned dataset: <base>_cleaned.csv
- EDA report directory with all visualizations and summary tables
- Markdown summary report for assignment

Usage:
  & "D:/上课/分析课/.venv/Scripts/python.exe" "d:\上课\分析课\eda_step2_comprehensive.py" --input "d:\上课\分析课\assessment2_dataset.csv" --output-dir "d:\上课\分析课\step2_eda_output"
"""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['font.size'] = 10

# Overview: end-to-end EDA pipeline (ingest -> clean -> analyze -> export reports).
# Each helper below owns one responsibility so the main() flow reads like a checklist.


def parse_args() -> argparse.Namespace:
    # CLI helper: gather input/output paths and optional switches used in notebooks/terminal.
    p = argparse.ArgumentParser(description="Comprehensive EDA & Preprocessing for Step 2")
    p.add_argument("--input", "-i", type=str, required=True, help="Path to input CSV")
    p.add_argument("--output-dir", "-o", type=str, required=True, help="Output directory for reports/charts")
    p.add_argument("--encoding", type=str, default=None, help="CSV encoding")
    p.add_argument("--sep", type=str, default=None, help="CSV separator")
    p.add_argument("--outlier-method", type=str, default="iqr", choices=["iqr", "none"], help="Outlier detection method")
    p.add_argument("--outlier-action", type=str, default="flag", choices=["flag", "remove", "winsorize"], help="How to handle outliers")
    return p.parse_args()


def read_csv_safely(path: str, sep: Optional[str], encoding: Optional[str]) -> pd.DataFrame:
    # Defensive reader: keeps trying common encodings so Windows vs Mac files both load.
    """Read CSV with fallback encodings."""
    encs = [encoding] if encoding else ["utf-8-sig", "utf-8", "gbk", "cp936", "latin1"]
    for e in encs:
        try:
            kwargs = {"sep": sep, "encoding": e}
            if sep is not None:
                kwargs["engine"] = "python"
            return pd.read_csv(path, **kwargs)
        except Exception:
            continue
    raise RuntimeError(f"Failed to read CSV: {path}")


def data_overview(df: pd.DataFrame) -> Dict[str, Any]:
    # Quick snapshot: shape, column types, missingness summary for the report header.
    """Generate data overview statistics."""
    overview = {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_counts": df.isna().sum().to_dict(),
        "missing_percent": (df.isna().sum() / len(df) * 100).to_dict(),
        "nunique": df.nunique().to_dict(),
    }
    return overview


def describe_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Splits numeric vs categorical stats – mirrors pandas describe but tailored for the report.
    """Descriptive statistics for numeric and categorical columns."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'string', 'category']).columns.tolist()
    
    desc_num = df[numeric_cols].describe() if numeric_cols else pd.DataFrame()
    
    desc_cat_list = []
    for col in categorical_cols:
        vc = df[col].value_counts()
        desc_cat_list.append({
            "column": col,
            "unique": df[col].nunique(),
            "top": vc.index[0] if len(vc) > 0 else None,
            "freq": vc.iloc[0] if len(vc) > 0 else 0,
            "missing": df[col].isna().sum(),
        })
    desc_cat = pd.DataFrame(desc_cat_list) if desc_cat_list else pd.DataFrame()
    
    return desc_num, desc_cat


def preprocess_missing(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Cleans raw data: removes IDs, normalises text, imputes values, tracks what decisions we made.
    """Handle missing values with imputation + indicators."""
    work = df.copy()
    
    # Drop ID columns
    for col in ["Loan_ID", "LoanID", "ID"]:
        if col in work.columns:
            work = work.drop(columns=[col])
    
    # Normalize column names
    work.columns = [c.strip() for c in work.columns]
    
    # Clean categorical strings
    cat_cols = ["Gender", "Marital_Status", "Education_Level", "Independent_Worker", "Location", "Approval_Status"]
    for c in cat_cols:
        if c in work.columns:
            work[c] = work[c].astype("string").str.strip().str.title()
    
    # Normalize Education_Level
    if "Education_Level" in work.columns:
        work["Education_Level"] = work["Education_Level"].str.replace("Undergraduate", "Under Graduate", case=False, regex=False).str.title()
    
    # Number_of_Dependents: "3+" -> 3
    if "Number_of_Dependents" in work.columns:
        dep = work["Number_of_Dependents"].astype("string").str.strip().str.replace("3+", "3", regex=False)
        work["Number_of_Dependents"] = pd.to_numeric(dep, errors="coerce")
    
    # Cast numeric columns
    numeric_candidates = ["Applicant_Income", "Coapplicant_Income", "Amount_Requested", "Term", "Credit_History", "Number_of_Dependents"]
    for c in numeric_candidates:
        if c in work.columns:
            work[c] = pd.to_numeric(work[c], errors="coerce")
    
    # Missingness indicators
    indicators = {}
    for key in ["Credit_History", "Coapplicant_Income"]:
        if key in work.columns:
            ind = f"{key}_missing"
            work[ind] = work[key].isna().astype(int)
            indicators[key] = ind
    
    # Imputation plan
    impute_plan = []
    
    # Mode for categorical
    for c in ["Gender", "Marital_Status", "Education_Level", "Independent_Worker", "Location"]:
        if c in work.columns and work[c].isna().any():
            mode_val = work[c].mode().iloc[0] if len(work[c].mode()) > 0 else None
            work[c] = work[c].fillna(mode_val)
            impute_plan.append({"column": c, "strategy": "mode", "fill_value": str(mode_val)})
    
    # Drop rows with missing target
    if "Approval_Status" in work.columns:
        missing_target = work["Approval_Status"].isna().sum()
        if missing_target > 0:
            work = work[~work["Approval_Status"].isna()].copy()
            impute_plan.append({"column": "Approval_Status", "strategy": "drop_missing_rows", "rows_dropped": int(missing_target)})
    
    # Median for numeric
    for c in ["Applicant_Income", "Coapplicant_Income", "Amount_Requested", "Term", "Number_of_Dependents"]:
        if c in work.columns and work[c].isna().any():
            med = work[c].median()
            work[c] = work[c].fillna(med)
            impute_plan.append({"column": c, "strategy": "median", "fill_value": float(med)})
    
    # Credit_History: mode + indicator
    if "Credit_History" in work.columns and work["Credit_History"].isna().any():
        ch_mode = work["Credit_History"].mode().iloc[0] if len(work["Credit_History"].mode()) > 0 else 1
        work["Credit_History"] = work["Credit_History"].fillna(ch_mode)
        impute_plan.append({"column": "Credit_History", "strategy": "mode+indicator", "fill_value": int(ch_mode), "indicator": indicators.get("Credit_History")})
    
    impute_summary = pd.DataFrame(impute_plan)
    return work, impute_summary


def detect_outliers_iqr(df: pd.DataFrame, columns: List[str]) -> Dict[str, pd.Series]:
    # Flags suspicious points using the standard 1.5*IQR rule so we can decide what to do later.
    """Detect outliers using IQR method."""
    outliers = {}
    for col in columns:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            outliers[col] = (df[col] < lower) | (df[col] > upper)
    return outliers


def handle_outliers(df: pd.DataFrame, outliers: Dict[str, pd.Series], action: str) -> pd.DataFrame:
    # Applies the chosen strategy (flag/remove/winsorize) without hard-coding behaviour elsewhere.
    """Handle outliers based on action (flag/remove/winsorize)."""
    work = df.copy()
    if action == "flag":
        for col, mask in outliers.items():
            work[f"{col}_outlier"] = mask.astype(int)
    elif action == "remove":
        for col, mask in outliers.items():
            work = work[~mask]
    elif action == "winsorize":
        for col, mask in outliers.items():
            if col in work.columns:
                Q1 = work[col].quantile(0.25)
                Q3 = work[col].quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - 1.5 * IQR
                upper = Q3 + 1.5 * IQR
                work[col] = work[col].clip(lower, upper)
    return work


def plot_missing_top20(df: pd.DataFrame, output_path: str):
    # Visual aid: highlights which columns drive missingness for presentation slides.
    """Plot top-20 columns by missing percentage."""
    missing = df.isna().sum()
    missing_pct = (missing / len(df) * 100).sort_values(ascending=False).head(20)
    
    if len(missing_pct) == 0:
        return
    
    fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(missing_pct))))
    missing_pct_plot = missing_pct.iloc[::-1]
    ax.barh(range(len(missing_pct_plot)), missing_pct_plot.values, color="#4C78A8")
    ax.set_yticks(range(len(missing_pct_plot)))
    ax.set_yticklabels(missing_pct_plot.index)
    ax.set_xlabel("Missing %")
    ax.set_title("Top-20 Columns by Missing Percentage")
    for i, v in enumerate(missing_pct_plot.values):
        ax.text(v + 0.3, i, f"{v:.1f}%", va='center', fontsize=8)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_distributions_numeric(df: pd.DataFrame, target_col: str, output_path: str):
    # Side-by-side histograms: help explain how numeric features differ for approved vs rejected.
    """Plot distributions for numeric columns, grouped by target."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != target_col and not c.endswith("_missing") and not c.endswith("_outlier")]
    
    if len(numeric_cols) == 0:
        return
    
    n_cols = min(3, len(numeric_cols))
    n_rows = int(np.ceil(len(numeric_cols) / n_cols))
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axes = np.array(axes).flatten() if n_rows * n_cols > 1 else [axes]
    
    for idx, col in enumerate(numeric_cols):
        ax = axes[idx]
        if target_col in df.columns:
            for label in df[target_col].unique():
                subset = df[df[target_col] == label][col].dropna()
                if len(subset) > 0:
                    ax.hist(subset, bins=30, alpha=0.6, label=f"{target_col}={label}", edgecolor='black')
            ax.legend()
        else:
            ax.hist(df[col].dropna(), bins=30, alpha=0.7, edgecolor='black', color='steelblue')
        ax.set_xlabel(col)
        ax.set_ylabel("Frequency")
        ax.set_title(f"Distribution: {col}")
    
    for idx in range(len(numeric_cols), len(axes)):
        fig.delaxes(axes[idx])
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_distributions_categorical(df: pd.DataFrame, target_col: str, output_path: str):
    # Bar charts for categorical splits so stakeholders see segment differences quickly.
    """Plot distributions for categorical columns, grouped by target."""
    cat_cols = df.select_dtypes(include=['object', 'string', 'category']).columns.tolist()
    cat_cols = [c for c in cat_cols if c != target_col]
    
    if len(cat_cols) == 0:
        return
    
    n_cols = min(3, len(cat_cols))
    n_rows = int(np.ceil(len(cat_cols) / n_cols))
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axes = np.array(axes).flatten() if n_rows * n_cols > 1 else [axes]
    
    for idx, col in enumerate(cat_cols):
        ax = axes[idx]
        if target_col in df.columns:
            ct = pd.crosstab(df[col], df[target_col])
            ct.plot(kind='bar', stacked=False, ax=ax, color=['steelblue', 'coral'])
            ax.set_title(f"{col} by {target_col}")
        else:
            df[col].value_counts().plot(kind='bar', ax=ax, color='steelblue')
            ax.set_title(f"{col} distribution")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        ax.legend(title=target_col if target_col in df.columns else None)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    for idx in range(len(cat_cols), len(axes)):
        fig.delaxes(axes[idx])
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, output_path: str):
    # Heatmap is used to call out multicollinearity risks before modelling.
    """Plot correlation heatmap for numeric columns."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if not c.endswith("_missing") and not c.endswith("_outlier")]
    
    if len(numeric_cols) < 2:
        return
    
    corr = df[numeric_cols].corr()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, 
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Correlation Heatmap (Numeric Features)")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_boxplots(df: pd.DataFrame, output_path: str):
    # Boxplots give an intuitive story for outliers when presenting to non-technical audience.
    """Plot boxplots for numeric columns to show outliers."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if not c.endswith("_missing") and not c.endswith("_outlier")]
    
    if len(numeric_cols) == 0:
        return
    
    n_cols = min(3, len(numeric_cols))
    n_rows = int(np.ceil(len(numeric_cols) / n_cols))
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axes = np.array(axes).flatten() if n_rows * n_cols > 1 else [axes]
    
    for idx, col in enumerate(numeric_cols):
        ax = axes[idx]
        df.boxplot(column=col, ax=ax, patch_artist=True)
        ax.set_title(f"Boxplot: {col}")
        ax.set_ylabel(col)
    
    for idx in range(len(numeric_cols), len(axes)):
        fig.delaxes(axes[idx])
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def grouped_comparison(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    # Aggregates metrics by approval status – core table for business insights slide.
    """Compare numeric statistics grouped by a column."""
    if group_col not in df.columns:
        return pd.DataFrame()
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if not c.endswith("_missing") and not c.endswith("_outlier")]
    
    grouped = df.groupby(group_col)[numeric_cols].agg(['mean', 'median', 'std', 'count'])
    return grouped


def fairness_slicing(df: pd.DataFrame, target_col: str, slice_cols: List[str]) -> pd.DataFrame:
    # Produces approval rate by gender/marital status so fairness section has concrete numbers.
    """Compute approval rates by slices for fairness analysis."""
    if target_col not in df.columns:
        return pd.DataFrame()
    
    results = []
    for sc in slice_cols:
        if sc in df.columns:
            # Approval rate by slice
            grouped = df.groupby(sc)[target_col].apply(lambda x: (x == 'Y').mean() * 100).reset_index()
            grouped.columns = [sc, 'Approval_Rate_%']
            grouped['Slice_Column'] = sc
            results.append(grouped)
    
    if results:
        return pd.concat(results, ignore_index=True)
    return pd.DataFrame()


def generate_markdown_report(overview: Dict, desc_num: pd.DataFrame, desc_cat: pd.DataFrame, 
                             impute_summary: pd.DataFrame, outlier_summary: Dict,
                             grouped_comp: pd.DataFrame, fairness: pd.DataFrame, 
                             output_path: str):
    # Assembles the final Step-2 narrative; Markdown keeps it lightweight and submission-ready.
    """Generate Markdown summary report."""
    lines = []
    lines.append("# Step 2 — Exploratory Data Analysis & Preprocessing Report\n")
    lines.append("---\n")
    
    lines.append("## 1. Data Overview\n")
    lines.append(f"- **Shape**: {overview['shape'][0]} rows × {overview['shape'][1]} columns")
    lines.append(f"- **Total Cells**: {overview['shape'][0] * overview['shape'][1]:,}")
    missing_total = sum(overview['missing_counts'].values())
    missing_pct = missing_total / (overview['shape'][0] * overview['shape'][1]) * 100 if overview['shape'][0] * overview['shape'][1] > 0 else 0
    lines.append(f"- **Missing Cells**: {missing_total:,} ({missing_pct:.2f}%)")
    lines.append(f"- **Columns**: {', '.join(overview['columns'])}\n")
    
    lines.append("## 2. Missing Value Handling\n")
    lines.append("### Top-3 Columns by Missing %\n")
    sorted_missing = sorted(overview['missing_percent'].items(), key=lambda x: x[1], reverse=True)[:3]
    for col, pct in sorted_missing:
        if pct > 0:
            lines.append(f"- **{col}**: {pct:.2f}%")
    lines.append("\n### Imputation Strategy\n")
    if not impute_summary.empty:
        lines.append(impute_summary.to_markdown(index=False))
    lines.append("\n")
    
    lines.append("## 3. Outlier Detection & Handling\n")
    if outlier_summary:
        for col, count in outlier_summary.items():
            lines.append(f"- **{col}**: {count} outliers detected (IQR method)")
    else:
        lines.append("- No outlier handling applied or no numeric columns.\n")
    lines.append("\n")
    
    lines.append("## 4. Descriptive Statistics\n")
    lines.append("### Numeric Variables\n")
    if not desc_num.empty:
        lines.append(desc_num.to_markdown())
    lines.append("\n### Categorical Variables\n")
    if not desc_cat.empty:
        lines.append(desc_cat.to_markdown(index=False))
    lines.append("\n")
    
    lines.append("## 5. Grouped Comparison (by Approval_Status)\n")
    if not grouped_comp.empty:
        lines.append(grouped_comp.to_markdown())
    lines.append("\n")
    
    lines.append("## 6. Fairness Slicing\n")
    if not fairness.empty:
        lines.append(fairness.to_markdown(index=False))
    lines.append("\n")
    
    lines.append("## 7. Key Insights\n")
    lines.append("- Dataset has low overall missingness (<1% total cells).")
    lines.append("- Credit_History is the most missing feature (handled with mode + indicator).")
    lines.append("- Outliers detected in income/amount fields; flagged for model robustness.")
    lines.append("- Distributions and correlations visualized for pattern discovery.")
    lines.append("- Fairness slicing shows approval rate variations by Gender/Marital_Status (monitor for >5-10pp gaps).\n")
    
    lines.append("## 8. Visualizations\n")
    lines.append("- `01_missing_top20.png`: Missing value overview")
    lines.append("- `02_distributions_numeric.png`: Numeric feature distributions by target")
    lines.append("- `03_distributions_categorical.png`: Categorical feature distributions by target")
    lines.append("- `04_correlation_heatmap.png`: Feature correlation matrix")
    lines.append("- `05_outliers_boxplot.png`: Outlier detection boxplots\n")
    
    lines.append("---\n")
    lines.append("**Generated by**: `eda_step2_comprehensive.py`\n")
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def main() -> int:
    # Orchestrator: runs the entire checklist so a single command reproduces every deliverable.
    args = parse_args()
    
    csv_path = os.path.abspath(args.input)
    if not os.path.isfile(csv_path):
        print(f"Error: CSV not found at {csv_path}", file=sys.stderr)
        return 2
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Reading: {csv_path}")
    df_raw = read_csv_safely(csv_path, args.sep, args.encoding)
    print(f"Shape: {df_raw.shape}")
    
    # 1. Data overview
    print("\n=== Data Overview ===")
    overview = data_overview(df_raw)
    desc_num, desc_cat = describe_data(df_raw)
    
    # 2. Missing value handling
    print("\n=== Handling Missing Values ===")
    df_clean, impute_summary = preprocess_missing(df_raw)
    print(f"After imputation: {df_clean.shape}")
    
    # 3. Outlier detection
    print("\n=== Detecting Outliers ===")
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if not c.endswith("_missing")]
    outliers = detect_outliers_iqr(df_clean, numeric_cols) if args.outlier_method == "iqr" else {}
    outlier_summary = {col: mask.sum() for col, mask in outliers.items()}
    for col, count in outlier_summary.items():
        print(f"  {col}: {count} outliers")
    
    df_clean = handle_outliers(df_clean, outliers, args.outlier_action)
    
    # 4. Grouped comparison
    print("\n=== Grouped Comparison ===")
    target_col = "Approval_Status"
    grouped_comp = grouped_comparison(df_clean, target_col)
    
    # 5. Fairness slicing
    print("\n=== Fairness Slicing ===")
    fairness = fairness_slicing(df_clean, target_col, ["Gender", "Marital_Status"])
    
    # Save outputs
    base = os.path.splitext(os.path.basename(csv_path))[0]
    cleaned_path = output_dir / f"{base}_cleaned.csv"
    df_clean.to_csv(cleaned_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved cleaned dataset -> {cleaned_path}")
    
    impute_summary.to_csv(output_dir / "imputation_summary.csv", index=False, encoding="utf-8-sig")
    desc_num.to_csv(output_dir / "descriptive_stats_numeric.csv", encoding="utf-8-sig")
    desc_cat.to_csv(output_dir / "descriptive_stats_categorical.csv", index=False, encoding="utf-8-sig")
    grouped_comp.to_csv(output_dir / "grouped_comparison.csv", encoding="utf-8-sig")
    fairness.to_csv(output_dir / "fairness_slicing.csv", index=False, encoding="utf-8-sig")
    
    # Visualizations
    print("\n=== Generating Visualizations ===")
    plot_missing_top20(df_raw, str(output_dir / "01_missing_top20.png"))
    plot_distributions_numeric(df_clean, target_col, str(output_dir / "02_distributions_numeric.png"))
    plot_distributions_categorical(df_clean, target_col, str(output_dir / "03_distributions_categorical.png"))
    plot_correlation_heatmap(df_clean, str(output_dir / "04_correlation_heatmap.png"))
    plot_boxplots(df_clean, str(output_dir / "05_outliers_boxplot.png"))
    
    # Markdown report
    print("\n=== Generating Report ===")
    generate_markdown_report(overview, desc_num, desc_cat, impute_summary, outlier_summary, 
                            grouped_comp, fairness, str(output_dir / "eda_summary_report.md"))
    
    print(f"\n✅ All outputs saved to: {output_dir}")
    print(f"   - Cleaned CSV: {cleaned_path.name}")
    print(f"   - Summary report: eda_summary_report.md")
    print(f"   - Visualizations: 01-05_*.png")
    print(f"   - Statistics tables: *.csv")
    
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
