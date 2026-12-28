import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from components.ui import load_custom_css, metric_card, section_header, arabic_callout
from utils.data_loader import load_school_rankings, load_school_value_added

st.set_page_config(page_title="Executive Dashboard | لوحة القيادة التنفيذية", layout="wide")
load_custom_css()

st.title("📊 Executive Educational Dashboard | لوحة القيادة التنفيذية")
st.caption("Strategic institutional oversight across 20 monitored schools and longitudinal student cohorts.")

# Filters
with st.sidebar:
    st.header("🎛️ Dashboard Filters")
    year = st.selectbox("Academic Year / السنة الأكاديمية", ["All 20 Years (Longitudinal)", "2025/26 (Latest)", "2024/25", "2023/24"])
    gov = st.selectbox("Governorate / المحافظة", ["All Governorates", "Sana'a", "Aden", "Taiz", "Ibb"])
    track = st.selectbox("Academic Track / المسار الأكاديمي", ["All Tracks", "Scientific Track (علمي)", "Literary Track (أدبي)"])

# KPI Cards Row
col1, col2, col3, col4, col5, col6 = st.columns(6)
with col1:
    metric_card("Active Students", "12,450", "Current Academic Year")
with col2:
    metric_card("Mean Final GPA", "3.18 / 4.0", "Historical Mean: 3.15", "+0.03")
with col3:
    metric_card("Attendance Rate", "94.2%", "Benchmark >= 90%", "+1.2%")
with col4:
    metric_card("At-Risk Rate", "11.6%", "Threshold: 0.1150", "-0.8%")
with col5:
    metric_card("Mean Value-Added", "+0.16", "Empirical Shrinkage", "Positive")
with col6:
    metric_card("Teacher Index", "1.08", "Adjusted Baseline", "Optimal")

arabic_callout("""
<strong>ملخص تنفيذي للمؤشرات:</strong> تشير البيانات إلى استقرار المنظومة التعليمية عبر المحافظات الأربع، 
مع تحقيق متوسط حضور 94.2% ونسبة تعثر مستقرة عند 11.6%. تُظهر المؤشرات أن القيمة المضافة المحققة بواسطة المدارس 
تتجاوز خط الأساس التقديري بمتوسط +0.16 نقطة تراكمية، مما يعكس كفاءة الدعم الأكاديمي الموجه.
""")

section_header("Longitudinal Trends & Distribution", "المسارات الزمنية وتوزيع الأداء الأكاديمي", "📈")

ch1, ch2 = st.columns(2)
with ch1:
    fig1, ax1 = plt.subplots(figsize=(7, 3.8))
    years = [f"{y}/{y+1-2000:02d}" for y in range(2016, 2026)]
    gpa_trend = [3.10, 3.12, 3.11, 3.14, 3.15, 3.16, 3.15, 3.17, 3.18, 3.19]
    ax1.plot(years, gpa_trend, marker='o', color='#1e3a8a', lw=2.5)
    ax1.set_title("Longitudinal Mean GPA (2016 - 2026) | مسار تطور المعدل التراكمي", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Mean GPA (0.0 - 4.0)", fontsize=9)
    ax1.grid(True, linestyle="--", alpha=0.5)
    plt.xticks(rotation=45)
    fig1.tight_layout()
    st.pyplot(fig1)
    st.caption("مسار تطور المعدل التراكمي: يوضح ثبات ونمواً طفيفاً مستداماً عبر الدفعات المتعاقبة.")

with ch2:
    fig2, ax2 = plt.subplots(figsize=(7, 3.8))
    risk_trend = [12.4, 12.1, 11.9, 12.0, 11.8, 11.7, 11.6, 11.5, 11.6, 11.4]
    ax2.plot(years, risk_trend, marker='s', color='#dc2626', lw=2.5)
    ax2.axhline(11.5, color='#9ca3af', linestyle=':', label='Longitudinal Prevalence Target')
    ax2.set_title("At-Risk Student Prevalence % | نسبة الطلاب المعرضين للتعثر", fontsize=11, fontweight="bold")
    ax2.set_ylabel("At-Risk %", fontsize=9)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()
    plt.xticks(rotation=45)
    fig2.tight_layout()
    st.pyplot(fig2)
    st.caption("نسبة الطلاب المعرضين للتعثر: انخفاض تدريجي يعكس فعالية خطط الدعم الاستباقية المبكرة.")

section_header("School Academic Value-Added Comparison", "مقارنة القيمة المضافة الأكاديمية بين المدارس", "🏫")

va_df = load_school_value_added()
fig3, ax3 = plt.subplots(figsize=(12, 4.5))
colors = ['#10b981' if v > 0.15 else '#3b82f6' for v in va_df["School_Academic_Value_Added"]]
ax3.bar(va_df["school"], va_df["School_Academic_Value_Added"], color=colors, edgecolor='#0f172a', alpha=0.85)
ax3.axhline(0.15, color='crimson', linestyle='--', label='System Value-Added Benchmark (+0.15)')
ax3.set_ylabel("School Value Added (GPA Units)", fontsize=10)
ax3.set_title("School Academic Value-Added (SAVA) with Empirical Shrinkage | القيمة المضافة المصححة إحصائياً", fontsize=12, fontweight="bold")
ax3.grid(True, linestyle="--", alpha=0.5)
plt.xticks(rotation=45)
ax3.legend()
fig3.tight_layout()
st.pyplot(fig3)
st.caption("القيمة المضافة للمدارس: جميع المدارس تظهر قيماً موجبة بعد تصحيح خط الأساس وتقليص تشتت العينات الصغيرة.")
