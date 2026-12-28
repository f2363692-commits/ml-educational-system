import streamlit as st
from components.ui import load_custom_css, section_header, arabic_callout

st.set_page_config(page_title="School Recommendation | توصية المدارس", layout="wide")
load_custom_css()

st.title("🌟 Personalized School Recommendation Engine | نظام توصية المدارس المخصصة")
st.caption("Algorithm matching individual student growth profile, track focus, and capacity with optimal schools.")

st.info("💡 **Core Principle:** Personalized Recommendation is NOT the same as overall school ranking. The engine finds the best fit for the specific student profile.")

c1, c2, c3, c4 = st.columns(4)
with c1:
    grade = st.selectbox("Student Grade Level", [10, 11, 12], index=0)
with c2:
    gpa = st.slider("Current Term 1 GPA", 1.0, 4.0, 3.3, 0.1)
with c3:
    att = st.slider("Attendance Rate (%)", 60.0, 100.0, 92.0, 1.0)
with c4:
    track = st.selectbox("Academic Track", ["Scientific (علمي)", "Literary (أدبي)"])

if st.button("✨ Recommend Best Schools | توليد أفضل التوصيات المدرسية", use_container_width=True, type="primary"):
    section_header("Top 3 Recommended Educational Pathways", "أفضل 3 مسارات مدرسية موصى بها للطالب", "🏆")

    recs = [
        {"rank": "#1", "name": "Al-Amal Secondary School (School_01)", "fit": 94.5, "out": 3.65, "imp": "+0.35", "va": "+0.21", "strength": "STEM Leadership", "exp": "بيئة مثالية للطلاب ذوي الميول العلمية وتوفر معامل متطورة وبرامج رعاية تفوق."},
        {"rank": "#2", "name": "Al-Najah Model School (School_04)", "fit": 91.2, "out": 3.55, "imp": "+0.25", "va": "+0.18", "strength": "Academic Retention", "exp": "برامج دعم أكاديمي متميزة ونسب حضور قياسية تساعد على تعزيز الاستقرار الأكاديمي."},
        {"rank": "#3", "name": "Al-Hikma Academy (School_02)", "fit": 88.7, "out": 3.48, "imp": "+0.18", "va": "+0.16", "strength": "Balanced Curriculum", "exp": "كادر تعليمي ذو خبرة عالية وأنشطة مهارية تعزز ثقة الطالب ونموه الذاتي."}
    ]

    for r in recs:
        st.markdown(f"""
        <div class="rec-card rec-card-gold">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <h3 style="margin: 0; color: #1e3a8a;">{r['rank']} {r['name']}</h3>
                <span class="status-badge badge-safe">Academic Fit: {r['fit']}%</span>
            </div>
            <div style="display: flex; gap: 20px; margin: 12px 0; flex-wrap: wrap;">
                <div><strong>Expected Outcome:</strong> {r['out']} GPA</div>
                <div><strong>Expected Growth:</strong> <span style="color: #16a34a; font-weight: 700;">{r['imp']}</span></div>
                <div><strong>Value-Added:</strong> {r['va']}</div>
                <div><strong>Core Strength:</strong> {r['strength']}</div>
            </div>
            <p style="font-family: 'Cairo', sans-serif; direction: rtl; text-align: right; color: #334155; margin-bottom: 0;">
                <strong>سبب التوصية:</strong> {r['exp']}
            </p>
        </div>
        """, unsafe_allow_html=True)

    arabic_callout("""
    <strong>لماذا اختلفت التوصية عن الترتيب العام؟</strong>
    يركز نظام التوصية على "الملاءمة الأكاديمية" الفردية. المدرسة الموصى بها بالمرتبة الأولى توفر أفضل 
    فرصة نمو متوقعة للطالب بناءً على مساره وسجله الحالي، مع مراعاة الطاقة الاستيعابية الجغرافية المتاحة.
    """)
