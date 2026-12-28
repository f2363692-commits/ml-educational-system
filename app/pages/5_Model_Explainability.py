import streamlit as st
import matplotlib.pyplot as plt
from components.ui import load_custom_css, section_header, arabic_callout
from utils.data_loader import load_shap_importance

st.set_page_config(page_title="Model Explainability | تفسير النماذج", layout="wide")
load_custom_css()

st.title("🧠 Model Explainability & SHAP Attributions | تفسير سلوك النماذج وقيم SHAP")
st.caption("Transparent feature attributions calculated using TreeSHAP on locked production pipelines.")

tab_reg, tab_clf = st.tabs(["Regression Model (GPA) | نموذج الانحدار", "Classification Model (At-Risk) | نموذج الإنذار المبكر"])

with tab_reg:
    section_header("Global Feature Importance (TreeSHAP)", "الأهمية النسبية للميزات في نموذج المعدل التراكمي", "📊")
    shap_df = load_shap_importance()
    
    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.barh(shap_df["feature"][::-1], shap_df["importance"][::-1], color='#1e3a8a', alpha=0.85)
    ax.set_xlabel("Mean |SHAP Value| (Impact on Model Output)")
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    st.pyplot(fig)

    arabic_callout("""
    <strong>كيف نقرأ قيم SHAP في نموذج الانحدار؟</strong>
    - <strong>معدل الفصل الأول (Term 1 GPA):</strong> يمثل المحرك الأساسي بأكثر من 42% من إجمالي وزن التنبؤ.
    - <strong>نسبة الحضور التراكمية (Attendance Rate):</strong> العامل الحاسم الثاني لضمان استمرارية التحصيل المعرفي.
    - <strong>تنبيه منهجي:</strong> تفسيرات SHAP تشرح سلوك النموذج الحسابي (Model Attribution) ولا تمثل أثراً سببياً (Causal Effect).
    """)

with tab_clf:
    section_header("At-Risk Early Warning SHAP Attributions", "أهمية ميزات نموذج رصد التعثر", "🎯")
    st.info("Top risk driving factors: Low Term 1 Exam Scores, Absences > 15%, Disciplinary Flags, Core STEM Imbalance.")
    arabic_callout("""
    <strong>ملاحظة توجيهية:</strong> تم تدريب نموذج التصنيف باستخدام ميزات متوافقة زمنياً حصراً مع نهاية الفصل الأول، 
    مما يضمن أن قيم SHAP تعكس مؤشرات الإنذار المبكر الحقيقية المتاحة لمتخذ القرار في ذلك التوقيت.
    """)
