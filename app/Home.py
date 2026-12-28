import streamlit as st
from components.ui import load_custom_css, metric_card, section_header, arabic_callout

st.set_page_config(
    page_title="Intelligent Educational Analytics & School Recommendation System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)
load_custom_css()

# App Header
st.markdown("""
<div style="background: linear-gradient(135deg, #1e3a8a 0%, #0f172a 100%); padding: 35px; border-radius: 16px; color: white; margin-bottom: 25px;">
    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
        <div>
            <h1 style="color: #ffffff; margin: 0; font-size: 2.2rem; font-weight: 800;">
                🎓 Intelligent Educational Analytics & School Recommendation System
            </h1>
            <h3 style="font-family: 'Cairo', sans-serif; color: #93c5fd; margin-top: 10px; font-weight: 600; direction: rtl;">
                نظام التحليلات التعليمية الذكي والإنذار المبكر وتوصية المدارس
            </h3>
            <p style="color: #cbd5e1; margin-top: 8px; font-size: 1rem; max-width: 800px;">
                GPA prediction and early warning, built on synthetic data that simulates 20 schools and 200,000 students over 20 years.
            </p>
        </div>
        <div style="text-align: right; background: rgba(255,255,255,0.1); padding: 15px 25px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.15);">
            <div style="font-size: 0.85rem; color: #93c5fd; font-weight: 600;">DATA</div>
            <div style="font-size: 1.3rem; font-weight: 800; color: #4ade80;">SYNTHETIC</div>
            <div style="font-size: 0.75rem; color: #e2e8f0;">No real students</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Key Metrics Row
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    metric_card("Total Students", "200,000", "Longitudinal Cohort", "20 Academic Years")
with col2:
    metric_card("Schools Monitored", "20", "Across 4 Governorates", "100% Retained")
with col3:
    metric_card("Regression R²", "0.8778", "Term 2 GPA Regressor", "RMSE = 3.63")
with col4:
    metric_card("Early Warning Recall", "78.33%", "At Threshold 0.1150", "F2 = 0.5802")
with col5:
    metric_card("Calibrated Brier", "0.07666", "Platt Sigmoid Scaling", "ECE = 0.0035")

arabic_callout("""
<strong>ملخص الاعتماد العلمي للنظام:</strong> تم تصميم وتدريب النماذج استناداً إلى أحدث منهجيات التعلم الآلي المنضبطة زمنياً (Strict Chronological Temporal Splits). 
تلتزم جميع وحدات النظام بنقطة القطع الصارمة عند نهاية الفصل الأول لمنع أي تسريب مستقبلي للبيانات (Zero Data Leakage)، 
مع توظيف خوارزميات تقليص الانحدار الإمبيريكي (Empirical Shrinkage) لتقدير القيمة المضافة للمعلمين والمدارس دون ادعاء سببية قاطعة غير مبررة.
""")

section_header("System Navigation & Quick Access", "الوصول السريع إلى وحدات النظام الرئيسية", "🧭")

q1, q2, q3 = st.columns(3)
with q1:
    st.markdown("""
    <div class="metric-card" style="margin-bottom: 15px;">
        <h4 style="margin: 0 0 8px 0; color: #1e3a8a;">🎯 Student Trajectory & Prediction</h4>
        <p style="font-size: 0.85rem; color: #64748b;">Instant Term 2 GPA forecasting and calibrated At-Risk early warning radar with actionable interventions.</p>
    </div>
    """, unsafe_allow_html=True)
    if st.button("👉 Go to GPA Prediction", use_container_width=True):
        st.switch_page("pages/3_GPA_Prediction.py")
    if st.button("⚠️ Go to Early Warning Radar", use_container_width=True):
        st.switch_page("pages/4_Early_Warning_Radar.py")

with q2:
    st.markdown("""
    <div class="metric-card" style="margin-bottom: 15px;">
        <h4 style="margin: 0 0 8px 0; color: #1e3a8a;">🏫 Institutional Performance</h4>
        <p style="font-size: 0.85rem; color: #64748b;">Multi-attribute School Performance Index (SPI), academic value-added growth, and direct school comparisons.</p>
    </div>
    """, unsafe_allow_html=True)
    if st.button("🏆 Go to School Rankings", use_container_width=True):
        st.switch_page("pages/6_School_Rankings.py")
    if st.button("⚖️ Go to School Comparison", use_container_width=True):
        st.switch_page("pages/7_School_Comparison.py")

with q3:
    st.markdown("""
    <div class="metric-card" style="margin-bottom: 15px;">
        <h4 style="margin: 0 0 8px 0; color: #1e3a8a;">🧭 Personalized Recommendations</h4>
        <p style="font-size: 0.85rem; color: #64748b;">Tailored Top-3 school recommendation engine matching student growth potential, track interest, and capacity.</p>
    </div>
    """, unsafe_allow_html=True)
    if st.button("🌟 Go to School Recommendation", use_container_width=True):
        st.switch_page("pages/10_Best_School_Recommendation.py")
    if st.button("📈 Go to Executive Dashboard", use_container_width=True):
        st.switch_page("pages/1_Executive_Dashboard.py")

section_header("Scientific & Architectural Workflow", "هيكلية النظام وسير العمل العلمي للبيانات", "🏗️")
st.markdown("""
```mermaid
graph LR
    A[Raw 20-Yr Data: 200k Students] --> B[Phase 9: Preprocessing & Leakage Cutoff]
    B --> C[Phase 10: LightGBM GPA Regressor]
    B --> D[Phase 11: LightGBM Risk Classifier]
    D --> E[Phase 12: Platt Calibration & Threshold 0.115]
    C --> F[Phase 14 & 15: Shrinkage Value Added]
    E --> F
    F --> G[Phase 16: Multi-Dimensional Ranking]
    G --> H[Phase 18: Personalized Recommendation]
    C --> I[Phase 20 & 21: Registry & Drift Monitoring]
    D --> I
    H --> J[Production FastAPI & Streamlit UI]
```
""")
