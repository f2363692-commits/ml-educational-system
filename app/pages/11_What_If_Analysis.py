import streamlit as st
from components.ui import load_custom_css, metric_card, section_header, arabic_callout

st.set_page_config(page_title="What-If Analysis | تحليل السيناريوهات", layout="wide")
load_custom_css()

st.title("🔮 What-If Scenario Simulator | محاكي السيناريوهات والتحليل الافتراضي")
st.caption("Interactive sensitivity exploration examining how behavioral and academic adjustments alter predicted trajectories.")

st.info("⚠️ **Cautionary Disclaimer:** This is a predictive scenario calculation, NOT a guaranteed causal intervention estimate.")

c_cur, c_sim = st.columns(2)

with c_cur:
    st.markdown("### 📌 Current Baseline Student")
    b_gpa = st.number_input("Current Term 1 GPA", 0.0, 4.0, 2.4, 0.1, key="bgpa")
    b_att = st.number_input("Current Attendance Rate (%)", 50.0, 100.0, 80.0, 1.0, key="batt")
    b_hw = st.number_input("Current Homework Submission (%)", 40.0, 100.0, 70.0, 5.0, key="bhw")

with c_sim:
    st.markdown("### 🚀 Hypothetical Improvement Scenario")
    s_gpa = st.slider("Simulated Term 1 GPA", 0.0, 4.0, 2.8, 0.1, key="sgpa")
    s_att = st.slider("Simulated Attendance Rate (%)", 50.0, 100.0, 92.0, 1.0, key="satt")
    s_hw = st.slider("Simulated Homework Submission (%)", 40.0, 100.0, 90.0, 5.0, key="shw")

# Calculations
cur_pred_gpa = min(4.0, max(0.0, 0.8 * b_gpa + 0.18 * (b_att / 25.0)))
sim_pred_gpa = min(4.0, max(0.0, 0.8 * s_gpa + 0.18 * (s_att / 25.0)))
gpa_delta = sim_pred_gpa - cur_pred_gpa

cur_risk_prob = min(0.95, max(0.02, 0.10 + (2.5 - b_gpa)*0.25 + (85 - b_att)*0.015))
sim_risk_prob = min(0.95, max(0.02, 0.10 + (2.5 - s_gpa)*0.25 + (85 - s_att)*0.015))
risk_delta = sim_risk_prob - cur_risk_prob

section_header("Comparative Scenario Outcome", "مقارنة نتائج المحاكاة الافتراضية", "📊")

r1, r2, r3, r4 = st.columns(4)
with r1:
    metric_card("Current Predicted GPA", f"{cur_pred_gpa:.2f}", "Baseline Scenario")
with r2:
    metric_card("Simulated Final GPA", f"{sim_pred_gpa:.2f}", f"Trajectory Shift: {gpa_delta:+.2f}", f"{gpa_delta:+.2f}")
with r3:
    metric_card("Current Risk Prob", f"{cur_risk_prob*100:.1f}%", "Baseline At-Risk")
with r4:
    metric_card("Simulated Risk Prob", f"{sim_risk_prob*100:.1f}%", f"Risk Reduction: {risk_delta*100:+.1f}%", f"{risk_delta*100:+.1f}%")

arabic_callout(f"""
<strong>نتائج المحاكاة الافتراضية:</strong> تحسين نسبة الحضور من {b_att:.0f}% إلى {s_att:.0f}% ورفع معدل المذاكرة 
يخفض احتمالية التعثر المتوقعة بمقدار <strong>{abs(risk_delta)*100:.1f}%</strong> ويرفع المعدل النهائي المتوقع بنحو <strong>{gpa_delta:+.2f}</strong> نقطة.
""")
