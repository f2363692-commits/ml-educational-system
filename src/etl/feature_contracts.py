"""Feature Contracts, Taxonomies, and Timing Governance for Phase 6.

Specifies approved feature roles, the prediction cutoff invariant (End-of-Term-1),
quarantined fields, and catalog entry schemas.
"""
from dataclasses import dataclass, asdict
from typing import List, Optional

# Authoritative Prediction Timing Cutoff
PREDICTION_CUTOFF_STAGE = "END_OF_TERM_1"

# Approved Feature Roles
ROLE_IDENTIFIER = "IDENTIFIER"
ROLE_JOIN_KEY = "JOIN_KEY"
ROLE_STATIC_FEATURE = "STATIC_FEATURE"
ROLE_TERM1_FEATURE = "TERM1_FEATURE"
ROLE_HISTORICAL_FEATURE = "HISTORICAL_FEATURE"
ROLE_CONTEXT_FEATURE = "CONTEXT_FEATURE"
ROLE_TARGET = "TARGET"
ROLE_QUARANTINED = "QUARANTINED"
ROLE_NON_MODEL_METADATA = "NON_MODEL_METADATA"

ALL_APPROVED_ROLES = {
    ROLE_IDENTIFIER,
    ROLE_JOIN_KEY,
    ROLE_STATIC_FEATURE,
    ROLE_TERM1_FEATURE,
    ROLE_HISTORICAL_FEATURE,
    ROLE_CONTEXT_FEATURE,
    ROLE_TARGET,
    ROLE_QUARANTINED,
    ROLE_NON_MODEL_METADATA,
}

# Quarantined Fields (Barred from Student Predictor Sets)
QUARANTINED_FIELDS = [
    "school_academic_value_added",
    "school_performance_index",
    "school_performance_tier",
    "teacher_effectiveness_score",
    "student_growth_mean",
    "annual_class_rank",
    "school_final_rank",
]

# Forbidden Predictor Names / Patterns (Lookahead Leakage)
FORBIDDEN_PREDICTOR_SUBSTRINGS = [
    "term2",
    "term_2",
    "final_gpa",
    "at_risk",
    "promotion_status",
    "withdrawal_date",
    "class_rank",
    "school_rank",
    "value_added",
    "effectiveness_score",
    "growth_mean",
]

# Sensitive / Demographic Proxy Features Subject to Fairness Review
SENSITIVE_OR_PROXY_FEATURES = {
    "gender",
    "home_governorate_id",
    "home_area_id",
    "governorate_id",
    "area_id",
    "term1_financial_hardship_flag",
    "term1_discount_pct",
    "term1_net_tuition_due",
    "term1_tuition_due",
}


@dataclass
class FeatureCatalogEntry:
    feature_name: str
    source_table: str
    source_column_or_formula: str
    data_type: str
    role: str
    availability_time: str
    aggregation_rule: str
    lag: str
    candidate_for_regression: bool
    candidate_for_classification: bool
    identifier_flag: bool
    quarantine_flag: bool
    sensitive_or_proxy_flag: bool
    fairness_review_required: bool
    notes: str

    def to_dict(self):
        return asdict(self)


@dataclass
class FeatureTimingEntry:
    feature_name: str
    earliest_availability: str
    latest_source_period: str
    current_year_or_lagged: str
    allowed_by_end_term1: bool
    target_or_predictor: str
    reason: str

    def to_dict(self):
        return asdict(self)
