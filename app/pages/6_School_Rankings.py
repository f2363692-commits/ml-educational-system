import streamlit as st
import matplotlib.pyplot as plt
from components.ui import load_custom_css, section_header, arabic_callout
from utils.data_loader import load_school_rankings

st.set_page_config(page_title="School Rankings | تصنيف المدارس", layout="wide")
load_custom_css()

st.title("🏆 Multi-Dimensional School Rankings | الترتيب المؤسسي الشامل للمدارس")
st.caption("Rankings based on the transparent School Performance Index (SPI) across 6 weighted dimensions.")

st.warning("⚠️ **Important Legal & Methodology Notice:** 'National Rank' in this system refers strictly and exclusively to the 20 synthetic schools evaluated within this educational study.")

df_rank = load_school_rankings()

section_header("Top 3 Leading Institutions", "المدارس الثلاث الأولى في مؤشر الأداء", "🥇")
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("""
    <div class="rec-card rec-card-gold">
        <h3 style="margin: 0; color: #b45309;">🥇 Rank #1: School_01</h3>
        <p style="font-weight: 700; font-size: 1.2rem; margin: 6px 0;">SPI Score: 95.00</p>
        <div style="font-size: 0.85rem; color: #475569;">Top Tier Academic Outcomes and High Empirical Value-Added (+0.21).</div>
    </div>
    """, unsafe_allow_html=True)
with c2:
    st.markdown("""
    <div class="rec-card rec-card-silver">
        <h3 style="margin: 0; color: #475569;">🥈 Rank #2: School_04</h3>
        <p style="font-weight: 700; font-size: 1.2rem; margin: 6px 0;">SPI Score: 93.80</p>
        <div style="font-size: 0.85rem; color: #475569;">Exceptional Teacher Effectiveness Index and Attendance Stability.</div>
    </div>
    """, unsafe_allow_html=True)
with c3:
    st.markdown("""
    <div class="rec-card rec-card-bronze">
        <h3 style="margin: 0; color: #78350f;">🥉 Rank #3: School_02</h3>
        <p style="font-weight: 700; font-size: 1.2rem; margin: 6px 0;">SPI Score: 92.50</p>
        <div style="font-size: 0.85rem; color: #475569;">Balanced Performance with High Retention and At-Risk Reduction.</div>
    </div>
    """, unsafe_allow_html=True)

section_header("Comprehensive Institutional Leaderboard", "جدول الترتيب الشامل لجميع المدارس", "📋")
st.dataframe(df_rank, use_container_width=True)

arabic_callout("""
<strong>حوكمة أوزان المؤشر المركب (SPI):</strong> يتم حساب الترتيب بناءً على صيغة خطية شفافة تدمج: 
النتائج الأكاديمية (25%)، القيمة المضافة للنمو (25%)، فاعلية المعلمين (15%)، نسبة نجاح الطلاب (15%)، 
معدل الحضور (10%)، ونسبة تقليص التعثر (10%). هذا يضمن عدم الاعتماد على درجات المعدل الخام وحدها.
""")
