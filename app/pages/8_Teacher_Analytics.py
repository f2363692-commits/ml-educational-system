import streamlit as st
from components.ui import load_custom_css, metric_card, section_header, arabic_callout
from utils.data_loader import load_teacher_summary

st.set_page_config(page_title="Teacher Analytics | تحليلات الكادر التعليمي", layout="wide")
load_custom_css()

st.title("👨‍🏫 Teacher Analytics & Adjusted Effectiveness | تحليلات الكادر التعليمي والفاعلية المعدلة")
st.caption("Empirical shrinkage estimation of teacher contributions controlling for classroom baseline.")

st.info("📌 **Methodological Assertion:** 'Adjusted Teacher Effectiveness' represents a shrinkage-regularized statistical metric, NOT an individual causal attribution.")

c1, c2, c3, c4 = st.columns(4)
with c1:
    metric_card("Monitored Teachers", "3,120", "Across All Departments")
with c2:
    metric_card("Mean Adjusted Effect", "1.02", "Baseline = 1.00")
with c3:
    metric_card("Annual Turnover", "6.2%", "Within Normal Range")
with c4:
    metric_card("Avg Training Hours", "42 hrs/yr", "Continuous Development")

df_teacher = load_teacher_summary()
section_header("Teacher Effectiveness Sample Distribution", "عينة توزيع درجات فاعلية المعلمين", "📋")
st.dataframe(df_teacher, use_container_width=True)

arabic_callout("""
<strong>أهمية التقليص الإمبيريكي (Empirical Shrinkage):</strong> يعمل نموذج شيرنكج على جذب تقديرات المعلمين ذوي الفصول الصغيرة 
نحو المتوسط العام، مما يمنع حصول تقييمات متطرفة وغير عادلة ناتجة عن صغر حجم العينة الإحصائية.
""")
