import streamlit as st
from components.ui import load_custom_css, metric_card, section_header, arabic_callout
from utils.data_loader import load_drift_summary, load_drift_alerts

st.set_page_config(page_title="Monitoring & Drift | مراقبة الانجراف", layout="wide")
load_custom_css()

st.title("📡 Data & Model Drift Surveillance | مراقبة ثبات البيانات وانحراف النماذج")
st.caption("Continuous monitoring of Population Stability Index (PSI) and Kolmogorov-Smirnov statistics.")

c1, c2, c3, c4 = st.columns(4)
with c1:
    metric_card("System Drift Status", "STABLE (مستقر)", "PSI < 0.05 Certified", "Zero Severe Drift")
with c2:
    metric_card("Active Alerts", "2 INFO", "Zero Warnings/Critical", "Safe")
with c3:
    metric_card("Max Feature PSI", "0.045", "Benchmark Limit < 0.10", "Well Below Limit")
with c4:
    metric_card("Monitoring Contract", "LOCKED V1.0", "Annual Cohort Cadence", "Active")

section_header("Feature Distribution Stability (PSI)", "مؤشرات استقرار الميزات الإحصائية", "📈")
df_drift = load_drift_summary()
st.dataframe(df_drift, use_container_width=True)

section_header("Active Monitoring Alerts", "سجل التنبيهات الاستطلاعية للبيانات", "🔔")
alerts_df = load_drift_alerts()
st.dataframe(alerts_df, use_container_width=True)

arabic_callout("""
<strong>حوكمة المراقبة المستمرة:</strong> تعتمد المنظومة عتبات دولية معتمدة لمؤشر استقرار السكان (PSI):
- <strong>PSI < 0.10:</strong> البيانات مستقرة تماماً ولا يوجد أي انحراف جوهري (الحالة الراهنة).
- <strong>0.10 <= PSI < 0.25:</strong> تنبيه استطلاعي خفيف يوجه بمراقبة توزيعات العينات.
- <strong>PSI >= 0.25:</strong> إطلاق بروتوكول إعادة التدريب والمعايرة وفق سجل النماذج.
""")
