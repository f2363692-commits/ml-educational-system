import streamlit as st

def load_custom_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;900&family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, sans-serif;
    }
    
    .ar-font {
        font-family: 'Cairo', sans-serif;
        direction: rtl;
        text-align: right;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.08);
    }
    
    .metric-title {
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        margin-bottom: 6px;
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.1;
    }
    
    .metric-subtext {
        font-size: 0.8rem;
        color: #94a3b8;
        margin-top: 6px;
    }
    
    .ar-box {
        background: #f0fdf4;
        border-right: 4px solid #16a34a;
        padding: 14px 18px;
        border-radius: 8px;
        font-family: 'Cairo', sans-serif;
        direction: rtl;
        text-align: right;
        margin: 14px 0;
        color: #166534;
        font-size: 0.95rem;
    }
    
    .ar-box-warning {
        background: #fffbeb;
        border-right: 4px solid #f59e0b;
        padding: 14px 18px;
        border-radius: 8px;
        font-family: 'Cairo', sans-serif;
        direction: rtl;
        text-align: right;
        margin: 14px 0;
        color: #92400e;
        font-size: 0.95rem;
    }
    
    .rec-card {
        background: #ffffff;
        border-radius: 12px;
        border: 1px solid #cbd5e1;
        padding: 20px;
        margin-bottom: 16px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.04);
    }
    .rec-card-gold {
        border-top: 5px solid #eab308;
    }
    .rec-card-silver {
        border-top: 5px solid #94a3b8;
    }
    .rec-card-bronze {
        border-top: 5px solid #b45309;
    }
    
    .status-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 0.05em;
    }
    .badge-safe { background: #dcfce7; color: #15803d; }
    .badge-risk { background: #fee2e2; color: #b91c1c; }
    .badge-warning { background: #fef3c7; color: #b45309; }
    </style>
    """, unsafe_allow_html=True)

def metric_card(title: str, value: str, subtext: str = "", delta: str = None, is_ar: bool = False):
    delta_html = f"<span style='color: #10b981; font-weight: 600;'>{delta}</span>" if delta else ""
    st.markdown(f"""
    <div class="metric-card {'ar-font' if is_ar else ''}">
        <div class="metric-title">{title}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-subtext">{delta_html} {subtext}</div>
    </div>
    """, unsafe_allow_html=True)

def section_header(title_en: str, title_ar: str, icon: str = "📌"):
    st.markdown(f"""
    <div style="margin: 25px 0 15px 0; border-bottom: 2px solid #e2e8f0; padding-bottom: 8px;">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <h3 style="margin: 0; color: #1e293b; font-weight: 700;">{icon} {title_en}</h3>
            <span style="font-family: 'Cairo', sans-serif; font-size: 1.15rem; color: #0284c7; font-weight: 600; direction: rtl;">{title_ar}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

def arabic_callout(text: str, is_warning: bool = False):
    css_class = "ar-box-warning" if is_warning else "ar-box"
    st.markdown(f'<div class="{css_class}">{text}</div>', unsafe_allow_html=True)
