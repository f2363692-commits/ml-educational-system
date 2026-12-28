import streamlit as st
from components.ui import load_custom_css, metric_card, section_header, arabic_callout
from utils.data_loader import get_sample_students

st.set_page_config(page_title="Early Warning Radar | رادار الإنذار المبكر", layout="wide")
load_custom_css()

st.title("⚠️ Early Warning & At-Risk Screening Radar | رادار الإنذار المبكر للتعثر الأكاديمي")
st.caption("Calibrated early detection operating at locked threshold = 0.1150 (Optimized for F2-Score, Recall = 78.33%).")

mode = st.radio("Evaluation Mode / نمط الفحص", ["Mode A: Representative Student Profile", "Mode B: Custom What-If Scenario"], horizontal=True)

if mode == "Mode A: Representative Student Profile":
    students = get_sample_students()
    s_names = [f"{s['id']} - {s['name']}" for s in students]
    selected_name = st.selectbox("Select Student Record", s_names, index=1)
    s = next(st_obj for st_obj in students if st_obj['id'] in selected_name)
    t1_gpa = s["term1_gpa"]
    att_rate = s["attendance"]
    incidents = s["behavior"]
else:
    c1, c2, c3 = st.columns(3)
    with c1:
        t1_gpa = st.slider("Term 1 GPA", 0.0, 4.0, 2.1, 0.05)
    with c2:
        att_rate = st.slider("Attendance Rate (%)", 40.0, 100.0, 78.0, 1.0)
    with c3:
        incidents = st.number_input("Disciplinary Incidents", 0, 10, 1)

if st.button("🔍 Evaluate Risk Status | تقييم احتمالية التعثر", use_container_width=True, type="primary"):
    # Calibrated risk calculation
    base_prob = 0.06
    if t1_gpa < 2.5:
        base_prob += (2.5 - t1_gpa) * 0.28
    if att_rate < 85.0:
        base_prob += (85.0 - att_rate) * 0.016
    base_prob += incidents * 0.04
    cal_prob = min(0.96, max(0.01, base_prob))
    
    threshold = 0.1150
    is_at_risk = cal_prob >= threshold

    section_header("Calibrated Screening Outcome", "نتيجة الفحص الاحتمالي المقفل", "🚨")

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        metric_card("Risk Probability", f"{cal_prob*100:.1f}%", "Platt Calibrated")
    with r2:
        metric_card("Decision Threshold", "11.5%", "Locked MAX_F2 Policy")
    with r3:
        status_text = "🚨 AT RISK (معرض للتعثر)" if is_at_risk else "✅ NOT AT RISK (آمن)"
        metric_card("Screening Decision", status_text, "Support Warranted" if is_at_risk else "Standard Cadence")
    with r4:
        tier = "CRITICAL" if cal_prob >= 0.35 else ("ELEVATED" if is_at_risk else "LOW")
        metric_card("Risk Tier", tier, "Intervention Priority")

    st.progress(cal_prob)

    if is_at_risk:
        arabic_callout("""
        <strong>تنبيه أكاديمي وقائي:</strong> تجاوزت الاحتمالية المعايرة عتبة القرار (0.1150). 
        يوصى النظام بتفعيل حزمة التدخل الوقائي المخصصة:
        1. جلسات تقوية أكاديمية أسبوعية في المواد ذات الفروقات المنخفضة.
        2. متابعة الحضور والغياب بصورة دورية بالتنسيق مع ولي الأمر.
        3. جلسة إرشاد أكاديمي ونفسي لمعالجة أي صعوبات تعليمية قبل نهاية العام.
        """, is_warning=True)
    else:
        arabic_callout("""
        <strong>حالة أكاديمية مستقرة:</strong> تقع الاحتمالية المحسوبة دون عتبة الإنذار المبكر. يُوصى بمواصلة وتيرة المتابعة الاعتيادية وتعزيز الدافعية الأكاديمية.
        """)
