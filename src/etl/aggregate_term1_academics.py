"""Term 1 Academic & Assessment Feature Aggregation Module.

Aggregates observable Term 1 academic performance, including GPA, credits,
failed subjects count, component scores, and semantic subject/category breakdowns.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow.parquet as pq


def build_term1_academics(raw_dir: Path) -> pd.DataFrame:
    """Extract and aggregate Term 1 academic and assessment features.

    Parameters
    ----------
    raw_dir : Path
        Directory containing raw parquet tables.

    Returns
    -------
    pd.DataFrame
        Aggregated Term 1 academic features keyed on enrollment_id.
    """
    # 1. Base academic records (Term 1 observable columns only)
    acad_path = raw_dir / "facts" / "fact_academic_records.parquet"
    df_acad = pq.read_table(
        acad_path,
        columns=[
            "enrollment_id",
            "term1_gpa",
            "term1_credits_passed",
            "term1_failed_subjects_count",
        ],
    ).to_pandas()

    # 2. Dim_Subjects for semantic mapping
    subj_path = raw_dir / "dimensions" / "dim_subjects.parquet"
    df_subj = pq.read_table(
        subj_path,
        columns=["subject_id", "subject_code", "subject_name_en", "subject_category"],
    ).to_pandas()

    # 3. Fact_Subject_Assessments (Term 1 only)
    ass_path = raw_dir / "facts" / "fact_subject_assessments.parquet"
    table_ass = pq.read_table(
        ass_path,
        columns=[
            "enrollment_id",
            "subject_id",
            "term",
            "quiz_score",
            "oral_score",
            "coursework_score",
            "midterm_score",
            "term_total_score",
            "is_term_passed",
        ],
        filters=[("term", "==", 1)],
    )
    df_ass = table_ass.to_pandas()

    # Merge subjects for semantic categorization
    df_ass = df_ass.merge(df_subj, on="subject_id", how="left")

    # Overall Term 1 assessment aggregates
    agg_overall = df_ass.groupby("enrollment_id").agg(
        term1_subject_score_mean=("term_total_score", "mean"),
        term1_subject_score_std=("term_total_score", "std"),
        term1_subject_score_min=("term_total_score", "min"),
        term1_subject_score_max=("term_total_score", "max"),
        term1_quiz_score_mean=("quiz_score", "mean"),
        term1_oral_score_mean=("oral_score", "mean"),
        term1_coursework_score_mean=("coursework_score", "mean"),
        term1_midterm_score_mean=("midterm_score", "mean"),
        term1_assessment_count=("assessment_id", "count") if "assessment_id" in df_ass.columns else ("term_total_score", "count"),
    ).reset_index()

    # Domain Category Aggregates (STEM and Languages)
    df_stem = df_ass[df_ass["subject_category"] == "STEM"]
    agg_stem = df_stem.groupby("enrollment_id")["term_total_score"].mean().rename("term1_stem_score_mean").reset_index()

    df_lang = df_ass[df_ass["subject_category"] == "Languages"]
    agg_lang = df_lang.groupby("enrollment_id")["term_total_score"].mean().rename("term1_language_score_mean").reset_index()

    # Core individual subject scores resolved semantically
    # Arabic Language
    df_arb = df_ass[df_ass["subject_code"] == "SUB-ARB"]
    agg_arb = df_arb.groupby("enrollment_id")["term_total_score"].mean().rename("term1_arabic_score").reset_index()

    # English Language
    df_eng = df_ass[df_ass["subject_code"] == "SUB-ENG"]
    agg_eng = df_eng.groupby("enrollment_id")["term_total_score"].mean().rename("term1_english_score").reset_index()

    # Mathematics
    df_mth = df_ass[df_ass["subject_code"] == "SUB-MTH"]
    agg_mth = df_mth.groupby("enrollment_id")["term_total_score"].mean().rename("term1_math_score").reset_index()

    # General Science (or high school STEM science components)
    df_sci = df_ass[df_ass["subject_code"].isin(["SUB-SCI", "SUB-PHY", "SUB-CHM", "SUB-BIO"])]
    agg_sci = df_sci.groupby("enrollment_id")["term_total_score"].mean().rename("term1_science_score").reset_index()

    # Merge all academic features onto df_acad
    df_out = df_acad.merge(agg_overall, on="enrollment_id", how="left")
    df_out = df_out.merge(agg_stem, on="enrollment_id", how="left")
    df_out = df_out.merge(agg_lang, on="enrollment_id", how="left")
    df_out = df_out.merge(agg_arb, on="enrollment_id", how="left")
    df_out = df_out.merge(agg_eng, on="enrollment_id", how="left")
    df_out = df_out.merge(agg_mth, on="enrollment_id", how="left")
    df_out = df_out.merge(agg_sci, on="enrollment_id", how="left")

    return df_out
