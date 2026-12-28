"""Feature Type Registry and Low-Variance / Collinearity Audits (Phase 9).

Classifies all approved predictors into rigorous semantic types, audits
for zero-variance / low-variance constants, and produces linear-specific
collinearity diagnostics.
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from statsmodels.stats.outliers_influence import variance_inflation_factor

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
AUDIT_DIR = PROJECT_ROOT / "data" / "processed" / "leakage_audit"
PREPROC_DIR = PROJECT_ROOT / "data" / "processed" / "preprocessing"
PREPROC_DIR.mkdir(parents=True, exist_ok=True)


def build_feature_type_registry() -> pd.DataFrame:
    """Build authoritative feature type registry for all 105 approved predictors."""
    print("=== [PHASE 9] Building Feature Type Registry ===")
    train_path = SPLITS_DIR / "regression" / "train.parquet"
    df_train = pd.read_parquet(train_path)
    total_rows = len(df_train)

    with open(AUDIT_DIR / "regression_approved_features.txt", "r", encoding="utf-8") as f:
        approved = [line.strip() for line in f if line.strip()]

    records = []
    for feat in approved:
        dtype = str(df_train[feat].dtype)
        null_cnt = int(df_train[feat].isna().sum())
        null_pct = round((null_cnt / total_rows) * 100, 4)

        # Classify semantic types
        if feat == "grade_level_id":
            sem_type = "ORDINAL"
            scaling_req = True
            enc_req = False
            imp_strat = "none"
            role = "demographic_academic_stage"
            notes = "Academic grade 1 through 12; natural educational progression order"
        elif feat in ["gender", "school_type", "gender_category", "urban_rural", "term1_payment_status"]:
            sem_type = "NOMINAL_CATEGORICAL"
            scaling_req = False
            enc_req = True
            imp_strat = "most_frequent"
            role = "demographic_administrative_context"
            notes = "Discrete categorical label; requires OneHotEncoding inside pipeline"
        elif feat in [
            "is_attending_initial_school", "term1_chronic_absence_flag_25pct", "term1_absence_gt30_flag",
            "term1_financial_hardship_flag", "prior_year_at_risk", "prior_year_repeated",
            "is_attending_home_area", "is_attending_home_governorate", "transferred_this_year"
        ]:
            sem_type = "BINARY"
            scaling_req = False
            enc_req = False
            imp_strat = "median" if null_cnt > 0 else "none"
            role = "risk_indicator_or_transfer_flag"
            notes = "Binary 0/1 flag; historical indicators may contain structural NaNs for new students"
        elif "count" in feat or "days" in feat or "incidents" in feat or "sum" in feat or feat in [
            "student_age_at_year_start", "years_in_system", "school_age", "capacity",
            "class_teacher_experience_min", "class_teacher_experience_max"
        ]:
            sem_type = "NUMERIC_COUNT"
            scaling_req = True
            enc_req = False
            imp_strat = "median" if null_cnt > 0 else "none"
            role = "volumetric_frequency_metric"
            notes = "Integer count of events, days, or units"
        else:
            sem_type = "NUMERIC_CONTINUOUS"
            scaling_req = True
            enc_req = False
            imp_strat = "median" if null_cnt > 0 else "none"
            role = "performance_rate_or_ratio"
            notes = "Continuous numeric measure (GPA, score, rate, ratio, mean, std)"

        # Branch assignment
        if feat in ["term1_school_days_count", "term1_meetings_scheduled_count", "class_teacher_count", "class_weekly_periods_sum"]:
            branch = "EXCLUDED_ZERO_VARIANCE"
        else:
            branch = "ALL_BRANCHES"

        records.append({
            "feature_name": feat,
            "feature_origin": "PHASE7_APPROVED_BASE",
            "task": "REGRESSION_AND_CLASSIFICATION",
            "raw_dtype": dtype,
            "semantic_type": sem_type,
            "missing_count_train": null_cnt,
            "missing_pct_train": null_pct,
            "preprocessing_branch": branch,
            "scaling_required": scaling_req,
            "encoding_required": enc_req,
            "imputation_strategy": imp_strat,
            "feature_engineering_role": role,
            "notes": notes,
        })

    # Register the 8 Phase 9 Engineered Features
    from src.preprocessing.feature_engineering import PhaseNineFeatEng, get_engineered_feature_names
    fe_transformer = PhaseNineFeatEng()
    df_fe = fe_transformer.transform(df_train[approved])
    for eng_feat in get_engineered_feature_names():
        null_cnt = int(df_fe[eng_feat].isna().sum())
        null_pct = round((null_cnt / total_rows) * 100, 4)
        role = "interaction_index" if "interaction" in eng_feat or "index" in eng_feat else "historical_delta"
        note = "Deterministic Term 1 interaction" if "interaction" in eng_feat or "index" in eng_feat else "Term 1 vs prior year change; structural NaN for first-year students"
        records.append({
            "feature_name": eng_feat,
            "feature_origin": "PHASE9_ENGINEERED",
            "task": "REGRESSION_AND_CLASSIFICATION",
            "raw_dtype": "float64",
            "semantic_type": "NUMERIC_CONTINUOUS",
            "missing_count_train": null_cnt,
            "missing_pct_train": null_pct,
            "preprocessing_branch": "ALL_BRANCHES",
            "scaling_required": True,
            "encoding_required": False,
            "imputation_strategy": "median",
            "feature_engineering_role": role,
            "notes": note,
        })

    df_registry = pd.DataFrame(records)
    out_path = PREPROC_DIR / "feature_type_registry.csv"
    df_registry.to_csv(out_path, index=False)
    print(f"Feature type registry saved: {out_path} ({len(df_registry)} features: 105 base + 8 engineered)")
    return df_registry


def build_low_variance_audit() -> pd.DataFrame:
    """Audit Train predictors for zero-variance constants and low-variance features."""
    print("=== [PHASE 9] Auditing Zero and Near-Zero Variance Features ===")
    train_path = SPLITS_DIR / "regression" / "train.parquet"
    df_train = pd.read_parquet(train_path)

    with open(AUDIT_DIR / "regression_approved_features.txt", "r", encoding="utf-8") as f:
        approved = [line.strip() for line in f if line.strip()]

    records = []
    for feat in approved:
        series = df_train[feat]
        nun = int(series.nunique(dropna=False))
        vc = series.value_counts(dropna=False, normalize=True)
        dom_pct = round(float(vc.iloc[0]) * 100, 4)
        dom_val = vc.index[0]

        if nun == 1:
            decision = "EXCLUDE"
            reason = f"Zero variance constant (value={dom_val} across 100% of rows)"
        elif dom_pct >= 99.5:
            decision = "FLAG_NEAR_ZERO_VARIANCE"
            reason = f"Extreme dominance: single value {dom_val} accounts for {dom_pct:.2f}% of rows"
        else:
            decision = "RETAIN"
            reason = "Sufficient variance for predictive discrimination"

        records.append({
            "feature_name": feat,
            "nunique_train": nun,
            "dominant_value_pct": dom_pct,
            "decision": decision,
            "reason": reason,
        })

    df_low_var = pd.DataFrame(records)
    out_path = PREPROC_DIR / "low_variance_audit.csv"
    df_low_var.to_csv(out_path, index=False)
    excluded = df_low_var[df_low_var["decision"] == "EXCLUDE"]
    print(f"Low-variance audit saved: {out_path}")
    print(f"  Zero-variance excluded count: {len(excluded)}")
    for _, row in excluded.iterrows():
        print(f"    - {row['feature_name']}: {row['reason']}")
    return df_low_var


def build_linear_collinearity_audit() -> pd.DataFrame:
    """Perform linear-model-specific multicollinearity audit on Train partition."""
    print("=== [PHASE 9] Building Linear-Model Collinearity Audit ===")
    train_path = SPLITS_DIR / "regression" / "train.parquet"
    df_train = pd.read_parquet(train_path)

    with open(AUDIT_DIR / "regression_approved_features.txt", "r", encoding="utf-8") as f:
        approved = [line.strip() for line in f if line.strip()]

    # Exclude constants
    active_feats = [f for f in approved if f not in [
        "term1_school_days_count", "term1_meetings_scheduled_count", "class_teacher_count", "class_weekly_periods_sum"
    ]]
    num_cols = df_train[active_feats].select_dtypes(include=[np.number]).columns.tolist()

    # Pairwise correlation analysis
    corr = df_train[num_cols].corr()

    high_corr_pairs = []
    for i in range(len(num_cols)):
        for j in range(i + 1, len(num_cols)):
            c1, c2 = num_cols[i], num_cols[j]
            r = corr.loc[c1, c2]
            if abs(r) >= 0.85:
                # Determine recommendation for linear models
                if abs(r) >= 0.99:
                    rec = "DROP_ONE_FOR_LINEAR_BRANCH"
                    rat = f"Exact or near-exact collinearity (|r|={abs(r):.4f}). Causes severe rank deficiency in unregularized OLS/Logistic Regression."
                elif abs(r) >= 0.90:
                    rec = "CONSIDER_REGULARIZATION_OR_REMOVAL"
                    rat = f"Strong collinearity (|r|={abs(r):.4f}). Ridge/Lasso can handle, but standard OLS standard errors will inflate."
                else:
                    rec = "MONITOR_IN_LINEAR_BRANCH"
                    rat = f"Moderate-high correlation (|r|={abs(r):.4f}). Benign for tree models, monitor VIF for linear models."

                high_corr_pairs.append({
                    "feature_1": c1,
                    "feature_2": c2,
                    "pearson_r": round(float(r), 4),
                    "abs_pearson_r": round(float(abs(r)), 4),
                    "linear_branch_recommendation": rec,
                    "rationale": rat,
                })

    df_corr_audit = pd.DataFrame(high_corr_pairs).sort_values("abs_pearson_r", ascending=False)

    # Compute VIF on representative subset of key core numerical predictors (using 20,000 sample)
    np.random.seed(42)
    sample_df = df_train.sample(n=20000, random_state=42)
    core_linear_candidates = [
        "term1_gpa", "term1_attendance_rate", "term1_homework_score_mean",
        "term1_behavior_score", "term1_unexcused_absence_days", "term1_failed_subjects_count",
        "student_age_at_year_start", "prior_repeat_count", "capacity", "school_age"
    ]
    sub_df = sample_df[core_linear_candidates].dropna()
    vif_records = []
    for i, col in enumerate(core_linear_candidates):
        vif_val = variance_inflation_factor(sub_df.values, i)
        vif_records.append({
            "feature": col,
            "vif": round(float(vif_val), 2),
            "collinearity_level": "MODERATE" if vif_val < 5 else ("HIGH" if vif_val < 10 else "VERY_HIGH")
        })

    out_path = PREPROC_DIR / "linear_collinearity_audit.csv"
    df_corr_audit.to_csv(out_path, index=False)
    print(f"Collinearity audit saved: {out_path} ({len(df_corr_audit)} pairs with |r| >= 0.85)")

    vif_out_path = PREPROC_DIR / "linear_core_vif_summary.csv"
    pd.DataFrame(vif_records).to_csv(vif_out_path, index=False)
    print(f"Core VIF summary saved: {vif_out_path}")
    return df_corr_audit


if __name__ == "__main__":
    build_feature_type_registry()
    build_low_variance_audit()
    build_linear_collinearity_audit()
