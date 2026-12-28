"""Central Configuration Contract for Intelligent Educational Analytics & School Recommendation System.

Enforces scope, entities, targets, temporal splits, random seed, and system paths.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any

# Root Directory of the Project
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Central Reproducibility Seed
RANDOM_STATE: int = 42

# -----------------------------------------------------------------------------
# 1. ACADEMIC YEARS CONTRACT (EXACTLY 20 ACADEMIC YEARS: 2006/2007 - 2025/2026)
# -----------------------------------------------------------------------------
EXACT_20_ACADEMIC_YEARS: List[str] = [
    "2006/2007",
    "2007/2008",
    "2008/2009",
    "2009/2010",
    "2010/2011",
    "2011/2012",
    "2012/2013",
    "2013/2014",
    "2014/2015",
    "2015/2016",
    "2016/2017",
    "2017/2018",
    "2018/2019",
    "2019/2020",
    "2020/2021",
    "2021/2022",
    "2022/2023",
    "2023/2024",
    "2024/2025",
    "2025/2026",
]

# -----------------------------------------------------------------------------
# 2. TEMPORAL SPLIT CONTRACT
# -----------------------------------------------------------------------------
TRAIN_YEARS: List[str] = EXACT_20_ACADEMIC_YEARS[:16]       # 2006/2007 through 2021/2022 (16 years)
VALIDATION_YEARS: List[str] = EXACT_20_ACADEMIC_YEARS[16:18] # 2022/2023 through 2023/2024 (2 years)
TEST_YEARS: List[str] = EXACT_20_ACADEMIC_YEARS[18:]        # 2024/2025 through 2025/2026 (2 years)

# -----------------------------------------------------------------------------
# 3. CORE ML TARGETS AND SPECIFICATIONS
# -----------------------------------------------------------------------------
REGRESSION_MAIN_TARGET: str = "Final_GPA_Score"
CLASSIFICATION_MAIN_TARGET: str = "At_Risk"

SECONDARY_REGRESSION_TARGETS: List[str] = [
    "Future_Attendance_Rate",
    "Future_Homework_Score",
    "Next_Year_GPA",
    "Academic_Growth_Score",
    "Transfer_GPA_Change",
    "Transfer_Attendance_Change",
]

SECONDARY_CLASSIFICATION_TARGETS: List[str] = [
    "Chronic_Absence_Risk",
    "Academic_Decline_Risk",
    "Homework_NonCompletion_Risk",
    "Repeat_or_Withdraw_Risk",
    "Transfer_Success",
]

PREDICTION_CUTOFF: str = "END_OF_TERM_1"

# -----------------------------------------------------------------------------
# 4. SCALE SPECIFICATIONS
# -----------------------------------------------------------------------------
NUM_UNIQUE_STUDENTS: int = 200_000
NUM_INDEPENDENT_SCHOOLS: int = 20
NUM_ACADEMIC_YEARS: int = 20

# -----------------------------------------------------------------------------
# 5. SCHOOL PERFORMANCE TIERS
# -----------------------------------------------------------------------------
SCHOOL_PERFORMANCE_TIERS: List[str] = ["A+", "A", "B", "C", "D"]

@dataclass(frozen=True)
class AcademicYearsConfig:
    years: List[str] = field(default_factory=lambda: list(EXACT_20_ACADEMIC_YEARS))
    total_count: int = len(EXACT_20_ACADEMIC_YEARS)

    def validate(self) -> bool:
        assert len(self.years) == 20, f"Expected exactly 20 academic years, got {len(self.years)}"
        assert self.years[0] == "2006/2007", f"First year must be 2006/2007, got {self.years[0]}"
        assert self.years[-1] == "2025/2026", f"Final year must be 2025/2026, got {self.years[-1]}"
        return True

@dataclass(frozen=True)
class SplitConfig:
    train_years: List[str] = field(default_factory=lambda: list(TRAIN_YEARS))
    validation_years: List[str] = field(default_factory=lambda: list(VALIDATION_YEARS))
    test_years: List[str] = field(default_factory=lambda: list(TEST_YEARS))

    def validate(self) -> bool:
        assert len(self.train_years) == 16, f"Train set must have 16 years, got {len(self.train_years)}"
        assert len(self.validation_years) == 2, f"Validation set must have 2 years, got {len(self.validation_years)}"
        assert len(self.test_years) == 2, f"Test set must have 2 years, got {len(self.test_years)}"
        # Disjoint check
        all_years = set(self.train_years) | set(self.validation_years) | set(self.test_years)
        assert len(all_years) == 20, "Split sets must be mutually exclusive and exhaustively cover 20 years"
        return True

@dataclass(frozen=True)
class TargetsConfig:
    main_regression: str = REGRESSION_MAIN_TARGET
    main_classification: str = CLASSIFICATION_MAIN_TARGET
    secondary_regression: List[str] = field(default_factory=lambda: list(SECONDARY_REGRESSION_TARGETS))
    secondary_classification: List[str] = field(default_factory=lambda: list(SECONDARY_CLASSIFICATION_TARGETS))
    prediction_cutoff: str = PREDICTION_CUTOFF

@dataclass(frozen=True)
class PathsConfig:
    root: Path = PROJECT_ROOT
    config: Path = PROJECT_ROOT / "config"
    database: Path = PROJECT_ROOT / "database"
    data_raw: Path = PROJECT_ROOT / "data" / "raw"
    data_interim: Path = PROJECT_ROOT / "data" / "interim"
    data_processed: Path = PROJECT_ROOT / "data" / "processed"
    data_modeling: Path = PROJECT_ROOT / "data" / "modeling"
    docs: Path = PROJECT_ROOT / "docs"
    src: Path = PROJECT_ROOT / "src"
    notebooks: Path = PROJECT_ROOT / "notebooks"
    models: Path = PROJECT_ROOT / "models"
    deployment_api: Path = PROJECT_ROOT / "deployment" / "api"
    deployment_web_app: Path = PROJECT_ROOT / "deployment" / "web_app"
    tests: Path = PROJECT_ROOT / "tests"
    reports_figures: Path = PROJECT_ROOT / "reports" / "figures"
    reports_tables: Path = PROJECT_ROOT / "reports" / "tables"
    logs: Path = PROJECT_ROOT / "logs"

    # Specific key file paths
    db_path: Path = PROJECT_ROOT / "database" / "educational_system.db"
    master_feature_store: Path = PROJECT_ROOT / "data" / "processed" / "ml_master_feature_store.parquet"
    regression_dataset: Path = PROJECT_ROOT / "data" / "modeling" / "regression_dataset.parquet"
    classification_dataset: Path = PROJECT_ROOT / "data" / "modeling" / "classification_dataset.parquet"
    transfer_dataset: Path = PROJECT_ROOT / "data" / "modeling" / "transfer_analysis_dataset.parquet"
    model_registry: Path = PROJECT_ROOT / "models" / "model_registry.json"

@dataclass(frozen=True)
class ProjectConfig:
    random_state: int = RANDOM_STATE
    num_students: int = NUM_UNIQUE_STUDENTS
    num_schools: int = NUM_INDEPENDENT_SCHOOLS
    num_academic_years: int = NUM_ACADEMIC_YEARS
    years: AcademicYearsConfig = field(default_factory=AcademicYearsConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    targets: TargetsConfig = field(default_factory=TargetsConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)

# Global singleton configuration object
config = ProjectConfig()
