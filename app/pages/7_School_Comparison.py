import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from components.ui import load_custom_css, section_header, arabic_callout
from utils.data_loader import load_school_rankings

st.set_page_config(page_title="School Comparison | مقارنة المدارس", layout="wide")
load_custom_css()

st.title("⚖️ Multi-School Comparative Audit | المقارنة المباشرة بين المدارس")
st.caption("Side-by-side multidimensional evaluation of educational institutions.")

df = load_school_rankings()
school_list = list(df["school"].unique())

selected_schools = st.multiselect("Select 2 to 4 Schools to Compare", school_list, default=school_list[:3])

if len(selected_schools) >= 2:
    comp_df = df[df["school"].isin(selected_schools)]
    st.write("### Institutional Metrics Matrix")
    st.dataframe(comp_df, use_container_width=True)

    section_header("Comparative Performance Bars", "مقارنة مؤشر الأداء الشامل (SPI)", "📊")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(comp_df["school"], comp_df["School_Performance_Index"], color=['#1e3a8a', '#0284c7', '#10b981', '#f59e0b'][:len(comp_df)])
    ax.set_ylabel("SPI Score")
    ax.set_ylim(60, 100)
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    st.pyplot(fig)

    arabic_callout("""
    <strong>خلاصة الفروقات المحايدة:</strong> تظهر المقارنة تفاوتاً طبيعياً بين المدارس المختارة في أبعاد القيمة المضافة واستقرار الكادر التعليمي. 
    هذا التباين يوفر أساساً موضوعياً لتوجيه الدعم المالي والتربوي دون إطلاق أحكام سببية متسرعة.
    """)
else:
    st.warning("Please select at least 2 schools to view comparative analytics.")
