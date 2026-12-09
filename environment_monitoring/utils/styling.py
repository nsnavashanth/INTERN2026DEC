import streamlit as st

def inject_css() -> None:
    st.markdown("""
    <style>
    .stApp { background: #08131f; color: #dce8ef; }
    section[data-testid="stSidebar"] { background: #0b1a28; border-right: 1px solid #183449; }
    .block-container { max-width: 1450px; padding-top: 1.2rem; }
    h1, h2, h3 { color: #ecf7f4 !important; letter-spacing: .02em; }
    .kpi-card { background: #0d2030; border: 1px solid #1b3a50; border-radius: 14px; padding: 16px 18px; min-height: 128px; box-shadow: 0 8px 22px rgba(0,0,0,.16); }
    .kpi-label { color: #91aabd; font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; }
    .kpi-value { color: #f4fbff; font-size: 1.75rem; font-weight: 700; margin: 5px 0; }
    .kpi-sub { color: #9db3c2; font-size: .82rem; }
    .status-good { color: #47d7a3; } .status-warn { color: #f1b84b; } .status-bad { color: #ff6b73; }
    .panel-title { color:#aebfca; font-size:.82rem; text-transform:uppercase; letter-spacing:.08em; margin-bottom:.4rem; }
    div[data-testid="stMetric"] { background:#0d2030; border:1px solid #1b3a50; border-radius:12px; padding:12px; }
    .stDataFrame { border:1px solid #1b3a50; border-radius:10px; }
    </style>
    """, unsafe_allow_html=True)

