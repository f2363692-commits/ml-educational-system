"""Automated Pytest Test Suite for Phase 2: Relational Database Schema & Constraints.
"""
import sqlite3
import pytest
from pathlib import Path

SCHEMA_SQL_PATH = Path(__file__).resolve().parent.parent / "database" / "schema.sql"
DB_PATH = Path(__file__).resolve().parent.parent / "database" / "educational_system.db"

ALL_23_TABLES = [
    "Dim_Governorates",
    "Dim_Areas",
    "Dim_Schools",
    "Dim_Academic_Years",
    "Dim_Grade_Levels",
    "Dim_Subjects",
    "Bridge_Grade_Subjects",
    "Dim_Classes",
    "Dim_Students",
    "Dim_Teachers",
    "Fact_Student_Enrollment",
    "Fact_Academic_Records",
    "Fact_Subject_Assessments",
    "Fact_Attendance",
    "Fact_Homework",
    "Fact_Behavior",
    "Fact_Parent_Engagement",
    "Fact_Finance",
    "Fact_Teacher_Assignments",
    "Fact_Teacher_Performance",
    "Fact_Student_Transfers",
    "Fact_School_Year_Metrics",
    "Fact_School_Rankings",
]

@pytest.fixture
def memory_db():
    """Fixture providing an in-memory SQLite connection with foreign keys enabled and schema applied."""
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = ON;")
    with open(SCHEMA_SQL_PATH, "r", encoding="utf-8") as f:
        conn.executescript(f.read())
    yield conn
    conn.close()

def test_all_23_tables_exist(memory_db):
    """Verify that all 23 expected normalized and fact tables exist."""
    cursor = memory_db.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = set(row[0] for row in cursor.fetchall())
    
    for tbl in ALL_23_TABLES:
        assert tbl in tables, f"Expected table '{tbl}' was not created by schema.sql"
    assert len(ALL_23_TABLES) == 23

def test_foreign_key_violation_blocked(memory_db):
    """Verify that SQLite strictly blocks orphaned child records when foreign_keys = ON."""
    cursor = memory_db.cursor()
    with pytest.raises(sqlite3.IntegrityError):
        # Insert area with invalid governorate_id 999
        cursor.execute("""
            INSERT INTO Dim_Areas (area_id, area_name_ar, area_name_en, governorate_id, area_type)
            VALUES (1, 'منطقة', 'Area', 999, 'Urban');
        """)

def test_school_check_constraints(memory_db):
    """Verify CHECK constraints on Dim_Schools (capacity, establishment year, types)."""
    cursor = memory_db.cursor()
    cursor.execute("INSERT INTO Dim_Governorates (governorate_id, governorate_name_ar, governorate_name_en) VALUES (1, 'عدن', 'Aden');")
    cursor.execute("INSERT INTO Dim_Areas (area_id, area_name_ar, area_name_en, governorate_id, area_type) VALUES (1, 'كريتر', 'Crater', 1, 'Urban');")
    
    # Capacity too small (< 200)
    with pytest.raises(sqlite3.IntegrityError):
        cursor.execute("""
            INSERT INTO Dim_Schools (school_id, school_code, school_name_ar, school_name_en, governorate_id, area_id, city_name, school_type, gender_category, establishment_year, capacity, urban_rural)
            VALUES (1, 'SCH-01', 'مدرسة', 'School', 1, 1, 'Aden', 'Public', 'Co-Educational', 2010, 50, 'Urban');
        """)
        
    # Invalid school type
    with pytest.raises(sqlite3.IntegrityError):
        cursor.execute("""
            INSERT INTO Dim_Schools (school_id, school_code, school_name_ar, school_name_en, governorate_id, area_id, city_name, school_type, gender_category, establishment_year, capacity, urban_rural)
            VALUES (1, 'SCH-01', 'مدرسة', 'School', 1, 1, 'Aden', 'InvalidType', 'Co-Educational', 2010, 500, 'Urban');
        """)

def test_transfer_distinct_schools_constraint(memory_db):
    """Verify that Fact_Student_Transfers rejects identical from_school_id and to_school_id."""
    cursor = memory_db.cursor()
    cursor.execute("INSERT INTO Dim_Governorates (governorate_id, governorate_name_ar, governorate_name_en) VALUES (1, 'تعز', 'Taiz');")
    cursor.execute("INSERT INTO Dim_Areas (area_id, area_name_ar, area_name_en, governorate_id, area_type) VALUES (1, 'المظفر', 'Al-Mudhaffar', 1, 'Urban');")
    cursor.execute("INSERT INTO Dim_Schools (school_id, school_code, school_name_ar, school_name_en, governorate_id, area_id, city_name, school_type, gender_category, establishment_year, capacity, urban_rural) VALUES (1, 'SCH-01', 'مدرسة 1', 'School 1', 1, 1, 'Taiz', 'Public', 'Co-Educational', 2000, 1000, 'Urban');")
    cursor.execute("INSERT INTO Dim_Academic_Years (year_id, academic_year_code, start_year, end_year, start_date, term1_end_date, end_date, is_current_year, education_era) VALUES (1, '2006/2007', 2006, 2007, '2006-09-01', '2007-01-15', '2007-06-30', 0, 'Baseline_Era');")
    cursor.execute("INSERT INTO Dim_Grade_Levels (grade_level_id, grade_code, grade_name_ar, grade_name_en, educational_stage, grade_order) VALUES (1, 'G1', 'الصف الأول', 'Grade 1', 'Primary', 1);")
    cursor.execute("INSERT INTO Dim_Students (student_id, student_code, gender, birth_date, home_governorate_id, home_area_id, initial_enrollment_year_id, initial_school_id) VALUES (1, 'STD-000001', 'F', '2000-01-01', 1, 1, 1, 1);")
    
    # from_school_id == to_school_id (1 == 1) must raise IntegrityError
    with pytest.raises(sqlite3.IntegrityError):
        cursor.execute("""
            INSERT INTO Fact_Student_Transfers (transfer_id, student_id, from_school_id, to_school_id, academic_year_id, grade_level_id, transfer_date, transfer_timing, transfer_reason)
            VALUES (1, 1, 1, 1, 1, 1, '2006-11-01', 'Mid_Year', 'Relocation');
        """)

def test_enrollment_uniqueness_grain(memory_db):
    """Verify that Fact_Student_Enrollment enforces unique (student_id, academic_year_id)."""
    cursor = memory_db.cursor()
    cursor.execute("INSERT INTO Dim_Governorates (governorate_id, governorate_name_ar, governorate_name_en) VALUES (1, 'إب', 'Ibb');")
    cursor.execute("INSERT INTO Dim_Areas (area_id, area_name_ar, area_name_en, governorate_id, area_type) VALUES (1, 'الظهار', 'Al-Dhar', 1, 'Urban');")
    cursor.execute("INSERT INTO Dim_Schools (school_id, school_code, school_name_ar, school_name_en, governorate_id, area_id, city_name, school_type, gender_category, establishment_year, capacity, urban_rural) VALUES (1, 'SCH-01', 'مدرسة إب', 'Ibb School', 1, 1, 'Ibb', 'Public', 'Co-Educational', 2002, 1500, 'Urban');")
    cursor.execute("INSERT INTO Dim_Academic_Years (year_id, academic_year_code, start_year, end_year, start_date, term1_end_date, end_date, is_current_year, education_era) VALUES (1, '2006/2007', 2006, 2007, '2006-09-01', '2007-01-15', '2007-06-30', 0, 'Baseline_Era');")
    cursor.execute("INSERT INTO Dim_Grade_Levels (grade_level_id, grade_code, grade_name_ar, grade_name_en, educational_stage, grade_order) VALUES (1, 'G1', 'الصف الأول', 'Grade 1', 'Primary', 1);")
    cursor.execute("INSERT INTO Dim_Classes (class_id, class_code, school_id, academic_year_id, grade_level_id, section_name, capacity) VALUES (1, 'CLS-01', 1, 1, 1, 'A', 35);")
    cursor.execute("INSERT INTO Dim_Students (student_id, student_code, gender, birth_date, home_governorate_id, home_area_id, initial_enrollment_year_id, initial_school_id) VALUES (1, 'STD-000001', 'M', '2000-02-02', 1, 1, 1, 1);")
    
    # First enrollment succeeds
    cursor.execute("""
        INSERT INTO Fact_Student_Enrollment (enrollment_id, student_id, school_id, academic_year_id, grade_level_id, class_id, enrollment_date)
        VALUES (1, 1, 1, 1, 1, 1, '2006-09-01');
    """)
    
    # Second duplicate enrollment in the same year for the same student must fail
    with pytest.raises(sqlite3.IntegrityError):
        cursor.execute("""
            INSERT INTO Fact_Student_Enrollment (enrollment_id, student_id, school_id, academic_year_id, grade_level_id, class_id, enrollment_date)
            VALUES (2, 1, 1, 1, 1, 1, '2006-09-10');
        """)

def test_attendance_and_grades_range_constraints(memory_db):
    """Verify CHECK constraints on Fact_Attendance and Fact_Academic_Records."""
    cursor = memory_db.cursor()
    # Baseline setup
    cursor.execute("INSERT INTO Dim_Governorates VALUES (1, 'حضرموت', 'Hadhramaut', 'Yemen', CURRENT_TIMESTAMP);")
    cursor.execute("INSERT INTO Dim_Areas VALUES (1, 'المكلا', 'Mukalla', 1, 'Urban', CURRENT_TIMESTAMP);")
    cursor.execute("INSERT INTO Dim_Schools VALUES (1, 'SCH-01', 'مدرسة المكلا', 'Mukalla School', 1, 1, 'Mukalla', 'Public', 'Co-Educational', 1998, 1200, 'Urban', 14.5, 49.1, 'Active', CURRENT_TIMESTAMP);")
    cursor.execute("INSERT INTO Dim_Academic_Years VALUES (1, '2006/2007', 2006, 2007, '2006-09-01', '2007-01-15', '2007-06-30', 0, 'Baseline_Era');")
    cursor.execute("INSERT INTO Dim_Grade_Levels VALUES (1, 'G1', 'الأول', 'Grade 1', 'Primary', 1);")
    cursor.execute("INSERT INTO Dim_Classes VALUES (1, 'CLS-01', 1, 1, 1, 'A', '101', 30, 'Standard');")
    cursor.execute("INSERT INTO Dim_Students VALUES (1, 'STD-000001', 'M', '2000-01-01', 1, 1, 1, 1, 'Active', CURRENT_TIMESTAMP);")
    cursor.execute("INSERT INTO Fact_Student_Enrollment VALUES (1, 1, 1, 1, 1, 1, '2006-09-01', 'Enrolled', 'Pending', NULL);")
    
    # 1. Invalid attendance rate > 100
    with pytest.raises(sqlite3.IntegrityError):
        cursor.execute("""
            INSERT INTO Fact_Attendance (attendance_id, enrollment_id, term, school_days_count, present_days, excused_absence_days, unexcused_absence_days, late_days, attendance_rate)
            VALUES (1, 1, 1, 90, 90, 0, 0, 0, 105.0);
        """)
        
    # 2. Invalid academic GPA > 100
    with pytest.raises(sqlite3.IntegrityError):
        cursor.execute("""
            INSERT INTO Fact_Academic_Records (academic_record_id, enrollment_id, term1_gpa, final_gpa_score, at_risk)
            VALUES (1, 1, 85.0, 108.5, 0);
        """)

def test_database_file_exists_and_indexes():
    """Verify that educational_system.db exists on disk and contains performance indexes."""
    assert DB_PATH.exists(), f"Physical database file does not exist at: {DB_PATH}"
    
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='index';")
    indexes = set(row[0] for row in cursor.fetchall())
    conn.close()
    
    expected_sample_indexes = [
        "idx_areas_gov",
        "idx_schools_gov_area",
        "idx_enrollment_student",
        "idx_enrollment_school_year",
        "idx_acad_records_enrollment",
        "idx_attendance_enrollment_term",
        "idx_transfers_schools",
    ]
    for idx_name in expected_sample_indexes:
        assert idx_name in indexes, f"Index '{idx_name}' missing in physical database"
