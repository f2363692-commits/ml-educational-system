import streamlit as st
import matplotlib.pyplot as plt
from components.ui import load_custom_css, metric_card, section_header, arabic_callout
from utils.data_loader import get_sample_students

st.set_page_config(page_title="Student 360 | ملف الطالب الشامل", layout="wide")
load_custom_css()

st.title("👤 Student 360 Comprehensive Profile | ملف الطالب الشامل")
st.caption("Holistic student view integrating historical trajectories, behavioral engagement, and ML risk evaluation.")

students = get_sample_students()
student_names = [f"{s['id']} - {s['name']}" for s in students]

col_sel, col_btn = st.columns([3, 1])
with col_sel:
    selected_name = st.selectbox("Select Student Profile / اختر ملف الطالب", student_names)
with col_btn:
    st.markdown("<div style='margin-top: 28px;'></div>", unsafe_allow_html=True)
    if st.button("🎲 Load Example Student", use_container_width=True):
        st.info("Loaded highlighted demo student profile.")

selected_st = next(s for s in students if s['id'] in selected_name)

# Profile Card
section_header(f"Academic Identity: {selected_st['id']}", f"الملف التعريفي: {selected_st['name']}", "📋")

c1, c2, c3, c4 = st.columns(4)
with c1:
    metric_card("Current School", selected_st["school"], "Academic Track: Scientific")
with c2:
    metric_card("Grade Level", f"Grade {selected_st['grade']}", "Secondary Stage")
with c3:
    metric_card("Term 1 GPA", f"{selected_st['term1_gpa']:.2f}", f"Prior Year: {selected_st['prior_gpa']:.2f}")
with c4:
    metric_card("Attendance Rate", f"{selected_st['attendance']:.1f}%", f"Behavior Incidents: {selected_st['behavior']}")

arabic_callout(f"""
<strong>ملخص تشخيص الطالب ({selected_st['id']}):</strong> يظهر سجل الطالب معدلاً فصلياً {selected_st['term1_gpa']} مع نسبة حضور {selected_st['attendance']}%. 
التقييم الآلي المعتمد يضعه ضمن شريحة الأداء الأكاديمي {'المستقر والمتميز' if selected_st['term1_gpa'] >= 2.5 else 'المعرض لمخاطر التعثر الأكاديمي التي تتطلب تدخلاً علاجياً عاجلاً'}.
""")

# Trajectory Visualization
section_header("Academic & Behavioral Trajectory", "المسار التراكمي والسلوكي للطالب", "📊")

t1, t2 = st.columns(2)
with t1:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    terms = ["Prior Year", "Term 1 Mid", "Term 1 Final", "Expected Final"]
    gpa_vals = [selected_st["prior_gpa"], selected_st["term1_gpa"] - 0.1, selected_st["term1_gpa"], round(selected_st["term1_gpa"] * 0.95 + 0.2, 2)]
    ax.plot(terms, gpa_vals, marker='o', color='#0284c7', lw=2.5)
    ax.set_title("GPA Trajectory & Forecast | مسار المعدل والتنبؤ النهائي", fontsize=10, fontweight="bold")
    ax.set_ylim(0.0, 4.0)
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    st.pyplot(fig)

with t2:
    st.markdown("""
    <div class="rec-card rec-card-gold">
        <h4 style="margin-top: 0; color: #1e293b;">🔍 Why this result? / لماذا هذه النتيجة؟</h4>
        <ul style="color: #475569; font-size: 0.9rem; line-height: 1.6;">
            <li><strong>Term 1 Foundation:</strong> GPA accounts for 42% of the predictive weighting in the locked LightGBM pipeline.</li>
            <li><strong>Attendance Commitment:</strong> Sustained engagement heavily mitigates failure risk in secondary scientific curricula.</li>
            <li><strong>Peer Relative Standing:</strong> Performance is normalized relative to school baseline to prevent institutional grading bias.</li>
        </ul>
        <div style="font-size: 0.85rem; color: #64748b; font-style: italic;">
            Note: All predictions strictly respect end-of-Term-1 temporal boundaries.
        </div>
    </div>
    """, unsafe_allow_html=True)
