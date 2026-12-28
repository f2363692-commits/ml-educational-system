from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

class StudentPredictRequest(BaseModel):
    student_id: Optional[str] = Field(None, description="Anonymized student ID")
    school_id: int = Field(..., ge=1, le=20, description="School identifier (1-20)")
    grade: int = Field(..., ge=1, le=12, description="Student grade level (1-12)")
    term1_gpa: float = Field(..., ge=0.0, le=4.0, description="Term 1 observed GPA")
    attendance_rate: float = Field(..., ge=0.0, le=100.0, description="Term 1 attendance percentage")
    behavior_incidents: int = Field(0, ge=0, description="Term 1 recorded behavior incidents")
    study_hours_weekly: float = Field(10.0, ge=0.0, description="Reported weekly study hours")
    previous_year_gpa: Optional[float] = Field(None, ge=0.0, le=4.0)

class GPAPredictResponse(BaseModel):
    model_version: str
    predicted_final_gpa: float
    confidence_interval_95: List[float]
    status: str

class AtRiskPredictResponse(BaseModel):
    model_version: str
    calibrated_probability: float
    threshold_applied: float
    at_risk_prediction: bool
    risk_tier: str
    explanation: str

class SchoolRecommendationItem(BaseModel):
    school_id: int
    school_name: str
    academic_fit_score: float
    expected_outcome: float
    expected_improvement: float
    explanation: str

class RecommendationResponse(BaseModel):
    engine_version: str
    student_grade: int
    recommendations: List[SchoolRecommendationItem]
    methodology_note: str

class ModelInfoResponse(BaseModel):
    system_name: str
    status: str
    regression_model: Dict[str, Any]
    classification_model: Dict[str, Any]
    decision_threshold: float
    governance_verified: bool
