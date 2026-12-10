from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import html
import io
import os
import textwrap
import warnings
from dataclasses import dataclass
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import joblib
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
import streamlit.components.v1 as components
from packaging.version import Version

warnings.filterwarnings("ignore", message="LightGBM binary classifier with TreeExplainer")

# =============================================================================
# 1. Page configuration (must be the first Streamlit call)
# =============================================================================
st.set_page_config(
    page_title="CreditShield | Credit Risk Assessment System",
    page_icon="💳",
    layout="wide",
    # "auto" keeps the sidebar open on desktop but collapsed on phones.
    initial_sidebar_state="auto",
    menu_items={"About": "CreditShield: explainable credit default prediction."},
)

# Streamlit deprecated `use_container_width` in favour of `width="stretch"`.
# Pick whichever one the installed version supports.
STRETCH: dict = (
    {"width": "stretch"}
    if Version(st.__version__) >= Version("1.52.0")
    else {"use_container_width": True}
)

# =============================================================================
# 2. Constants
# =============================================================================
MODEL_PATH = os.path.join("models", "champion_model.joblib")
MODEL_ARCHITECTURE = "Stacking Ensemble"

DEFAULT_THRESHOLD = 0.59      # Used when the artifact does not carry a threshold
WATCHLIST_THRESHOLD = 0.35    # Lower bound of the "Moderate Watchlist" band
TOP_N_DRIVERS = 10            # Number of SHAP drivers shown in the chart
PREVIEW_ROWS = 50             # Rows shown in the batch preview table

# Display timezone & timestamp formatting (Indian Standard Time)
IST_TIMEZONE_NAME = "Asia/Kolkata"
try:
    IST_TZ = ZoneInfo(IST_TIMEZONE_NAME)
except ZoneInfoNotFoundError:
    IST_TZ = timezone(timedelta(hours=5, minutes=30), name="IST")
DATE_FORMAT_IST = "%d/%m/%Y"
TIME_FORMAT_IST = "%I:%M:%S %p"

# Raw input columns (UCI credit-card default schema).
PAY_STATUS_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
RAW_REQUIRED_COLS = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    *PAY_STATUS_COLS, *BILL_COLS, *PAY_AMT_COLS,
]

# Human-readable label -> model code (aligned with Notebook/Data_Preprocessing.ipynb).
GENDER_MAP = {"Male": 1, "Female": 0}
EDUCATION_MAP = {"Graduate School": 1, "University": 2, "High School": 3, "Others": 4}
MARRIAGE_MAP = {"Married": 1, "Single": 2, "Others": 3}
REPAYMENT_STATUS_MAP = {
    "Paid in full (-1)": -1,
    "Revolving / min. due paid (0)": 0,
    "1 month delay (1)": 1,
    "2 months delay (2)": 2,
    "3 months delay (3)": 3,
    "4 months delay (4)": 4,
    "5+ months delay (5)": 5,
}
STATUS_OPTIONS = list(REPAYMENT_STATUS_MAP)
STATUS_LABEL_BY_VALUE = {v: k for k, v in REPAYMENT_STATUS_MAP.items()}

MONTH_LABELS = [
    "Month 1 (Latest)", "Month 2", "Month 3", "Month 4", "Month 5", "Month 6 (Oldest)",
]

# Training-split preprocessing parameters (Notebook/Feature_Engineering.ipynb).
# Keeping these exact StandardScaler stats ensures live single/batch inputs
# match the feature distribution on which the StackingClassifier was trained.
PAYMENT_BILL_MEDIAN = 0.0937198467922166
SCALER_MEAN = {
    "LIMIT_BAL": 167364.66666666666,
    "AGE": 35.432625,
    "BILL_AMT1": 51100.50225,
    "BILL_AMT2": 49012.267583333334,
    "BILL_AMT3": 46861.88008333333,
    "BILL_AMT4": 43156.661458333336,
    "BILL_AMT5": 40164.412625,
    "BILL_AMT6": 38675.979875,
    "PAY_AMT1": 5623.556291666667,
    "PAY_AMT2": 5879.974916666667,
    "PAY_AMT3": 5215.7775833333335,
    "PAY_AMT4": 4790.331833333334,
    "PAY_AMT5": 4769.94175,
    "PAY_AMT6": 5229.9055,
    "TOTAL_BILL_AMT": 268971.703875,
    "TOTAL_PAY_AMT": 31509.487875,
    "PAYMENT_BILL_RATIO": 0.39613287680737175,
    "CURRENT_CREDIT_UTILIZATION": 42.3341573950447,
    "AVG_CREDIT_UTILIZATION": 37.219087386198275,
}
SCALER_STD = {
    "LIMIT_BAL": 129508.61497041638,
    "AGE": 9.19506447010433,
    "BILL_AMT1": 73508.50058524577,
    "BILL_AMT2": 70838.62655922779,
    "BILL_AMT3": 68402.50859476234,
    "BILL_AMT4": 64045.396557310014,
    "BILL_AMT5": 60626.58751820057,
    "BILL_AMT6": 59307.50221618301,
    "PAY_AMT1": 16147.980218779103,
    "PAY_AMT2": 20252.561247174086,
    "PAY_AMT3": 17513.189605688076,
    "PAY_AMT4": 15060.379817481475,
    "PAY_AMT5": 15048.156892277771,
    "PAY_AMT6": 17849.975089088213,
    "TOTAL_BILL_AMT": 378116.1012093542,
    "TOTAL_PAY_AMT": 59102.20986874789,
    "PAYMENT_BILL_RATIO": 8.140589246020394,
    "CURRENT_CREDIT_UTILIZATION": 41.04387911746701,
    "AVG_CREDIT_UTILIZATION": 35.11071675545713,
}

# Friendly names for the SHAP chart. Unknown features fall back to Title Case.
FEATURE_DISPLAY_NAMES = {
    "PAY_0": "Latest Repayment Status (Month 1)",
    "PAY_2": "Repayment Status (Month 2)",
    "PAY_3": "Repayment Status (Month 3)",
    "PAY_4": "Repayment Status (Month 4)",
    "PAY_5": "Repayment Status (Month 5)",
    "PAY_6": "Repayment Status (Month 6)",
    "DELAYED_MONTHS": "Total Delayed Months (6M)",
    "MAX_DELAY_STATUS": "Maximum Delay Severity",
    "AVG_DELAY_STATUS": "Average Payment Delay",
    "ON_TIME_MONTHS": "On-Time Paid Months (6M)",
    "CURRENT_CREDIT_UTILIZATION": "Current Credit Utilization",
    "AVG_CREDIT_UTILIZATION": "Average Credit Utilization",
    "PAYMENT_BILL_RATIO": "6-Month Payment-to-Bill Ratio",
    "PAYMENT_BILL_RATIO_MISSING": "Zero-Bill Ratio Indicator",
    "TOTAL_BILL_AMT": "6-Month Total Billed Amount",
    "TOTAL_PAY_AMT": "6-Month Total Paid Amount",
    "LIMIT_BAL": "Sanctioned Credit Limit",
    "BILL_AMT1": "Latest Statement Bill (Month 1)",
    "BILL_AMT2": "Statement Bill (Month 2)",
    "BILL_AMT3": "Statement Bill (Month 3)",
    "BILL_AMT4": "Statement Bill (Month 4)",
    "BILL_AMT5": "Statement Bill (Month 5)",
    "BILL_AMT6": "Statement Bill (Month 6)",
    "PAY_AMT1": "Latest Payment Amount (Month 1)",
    "PAY_AMT2": "Payment Amount (Month 2)",
    "PAY_AMT3": "Payment Amount (Month 3)",
    "PAY_AMT4": "Payment Amount (Month 4)",
    "PAY_AMT5": "Payment Amount (Month 5)",
    "PAY_AMT6": "Payment Amount (Month 6)",
    "AGE": "Applicant Age",
    "SEX": "Applicant Gender",
    "EDUCATION_2": "Education: University",
    "EDUCATION_3": "Education: High School",
    "EDUCATION_4": "Education: Others",
    "MARRIAGE_2": "Marital Status: Single",
    "MARRIAGE_3": "Marital Status: Others",
}

# Sample applicant profiles used by the preset buttons and the CSV template.
PRESETS = {
    "low": {
        "limit_bal": 200_000, "age": 35, "gender": "Male",
        "education": "University", "marriage": "Single",
        "status": [-1, -1, 0, 0, -1, -1],
        "bills": [15000, 14200, 12000, 11500, 9800, 8500],
        "payments": [15000, 14200, 5000, 11500, 9800, 8500],
    },
    "high": {
        "limit_bal": 30_000, "age": 26, "gender": "Male",
        "education": "High School", "marriage": "Single",
        "status": [2, 2, 2, 1, 1, 0],
        "bills": [29500, 29800, 29400, 28900, 28500, 28000],
        "payments": [0, 0, 500, 0, 500, 0],
    },
}

# Chart colours (the chart always renders on a white card, so it reads well in
# both light and dark Streamlit themes).
COLOR_RISK_UP = "#d9534f"
COLOR_RISK_DOWN = "#2b7bba"

# =============================================================================
# 3. Styling: typography + responsive layout
# =============================================================================
# Behaviour switches
DISABLE_COPY = True            # Block text selection, copying, dragging and the right-click menu
BLOCK_PASTE_IN_INPUTS = False  # Also block pasting into input fields

APP_CSS = """
<style>
:root{--ink:#061B3A;--ink2:#2C4159;--muted:#64748B;--line:#DCE5F2;--bg:#F1F5FF;--card:#FFFFFF;--brand:#0D9488;
--brand-soft:#E6F7F5;--brand-line:#B2E5DF;--hi:#C2413B;--mod:#C98308;--lo:#1F8A5B;
--sans:'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}

/* Consistent Inter sans-serif typography across all elements, widgets, and popovers */
.stApp,.stApp input,.stApp textarea,.stApp button,.stApp [data-baseweb="select"] div,
[data-baseweb="popover"] li{font-family:var(--sans)!important}
.stApp{background:var(--bg);color:var(--ink);font-size:15px;line-height:1.5}
.stApp [data-testid="stMarkdownContainer"] h1,.stApp [data-testid="stMarkdownContainer"] h2,
.stApp [data-testid="stMarkdownContainer"] h3,.stApp [data-testid="stMarkdownContainer"] h4,
.cs-sec-title,.cs-eval-title,.cs-wordmark,.cs-tile .v,.cs-gauge svg text{
font-family:var(--sans)!important;color:var(--ink)}
.stApp [data-testid="stMarkdownContainer"] h2{font-size:clamp(1.25rem,1.15rem + .35vw,1.4375rem)!important;font-weight:650!important;letter-spacing:-.015em;line-height:1.3!important}
.stApp [data-testid="stMarkdownContainer"] h3{font-size:clamp(1.25rem,1.15rem + .35vw,1.4375rem)!important;font-weight:650!important;letter-spacing:-.015em;line-height:1.3!important}
.stApp [data-testid="stMarkdownContainer"] h4{font-size:1.0625rem!important;font-weight:600!important;line-height:1.35!important}
.stApp [data-testid="stCaptionContainer"] p{font-size:.8rem!important;font-weight:400!important;line-height:1.4!important;color:var(--muted)}

/* Chrome: hide anchors, Deploy button, footer */
[data-testid="stHeaderActionElements"],[data-testid="stDeployButton"],[data-testid="stAppDeployButton"],.stAppDeployButton{display:none!important}
footer{visibility:hidden}
[data-testid="stHeader"]{background:transparent}
[data-testid="stMainBlockContainer"],.block-container{max-width:1240px;padding:1.5rem 2rem 6rem!important}
.stApp hr{border-color:var(--line)}

/* Columns wrap instead of squeezing inputs */
[data-testid="stHorizontalBlock"]{flex-wrap:wrap!important;row-gap:.8rem}
[data-testid="stColumn"],[data-testid="column"]{min-width:min(170px,100%)!important}

/* Hero */
.cs-hero{background:var(--ink);border-radius:16px;padding:clamp(1.15rem,2.5vw,1.8rem) clamp(1.15rem,3vw,2.2rem);
display:flex;flex-wrap:wrap;gap:1.1rem;align-items:center;justify-content:space-between;margin-bottom:1rem;
contain:layout style}
.cs-brand{display:flex;gap:.9rem;align-items:center}
.cs-shield{width:46px;height:46px;flex:none}
.stApp .cs-hero h1{margin:0!important;padding:0!important;color:#fff!important;
font-size:clamp(1.75rem,1.5rem + .75vw,2rem)!important;font-weight:700!important;
letter-spacing:-.02em;line-height:1.2!important}
.stApp .cs-hero p{margin:.35rem 0 0!important;color:#B5C6DA!important;font-size:.9375rem!important;font-weight:400!important;line-height:1.45!important}
.cs-chips{display:flex;flex-wrap:wrap;gap:.5rem}
.cs-chip{border:1px solid rgba(255,255,255,.22);border-radius:999px;padding:.3rem .8rem;font-size:.78rem;font-weight:500;color:#DCE7F2;white-space:nowrap}

/* Top evaluation status banners */
.cs-status-banner{border-radius:14px;padding:.95rem 1.2rem;margin-bottom:1.15rem;border:1px solid var(--line);
background:#fff;display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:.75rem;
contain:layout style}
.cs-status-banner.ready{background:#FFFFFF;border-color:var(--line);border-left:4px solid var(--brand)}
.cs-status-banner.evaluating{background:#EEF6FB;border-color:#93C5FD;border-left:4px solid #0284C7}
.cs-status-banner.success{background:#F3FBF6;border-color:#A8DEC0;border-left:4px solid #18794E}
.cs-status-banner.stale{background:#FFFBEB;border-color:#F6D57A;border-left:4px solid #C98308}
.cs-status-main{display:flex;flex-direction:column;gap:.2rem}
.cs-status-title{font-weight:600;font-size:1rem;color:var(--ink);display:flex;align-items:center;gap:.45rem;line-height:1.35}
.cs-status-banner.success .cs-status-title{color:#125438}
.cs-status-banner.stale .cs-status-title{color:#7C4D00}
.cs-status-banner.evaluating .cs-status-title{color:#075985}
.cs-status-sub{font-size:.875rem;font-weight:400;color:var(--ink2);line-height:1.45}
.cs-status-meta{display:flex;flex-wrap:wrap;gap:.45rem;align-items:center}
.cs-meta-pill{border-radius:999px;padding:.26rem .75rem;font-size:.78rem;font-weight:600;background:#fff;
border:1px solid var(--line);color:var(--ink2);white-space:nowrap;font-variant-numeric:lining-nums tabular-nums}
.cs-status-banner.success .cs-meta-pill{border-color:#B7E4CA;color:#125438}
.cs-status-banner.stale .cs-meta-pill{border-color:#F5D98B;color:#7C4D00}
@keyframes csPulse{0%,100%{opacity:1}50%{opacity:.4}}
.cs-pulse-dot{width:10px;height:10px;border-radius:50%;background:#0284C7;display:inline-block;animation:csPulse 1s infinite}

/* Premium section cards (lightweight border-only containment for smooth 60fps scrolling) */
.stApp .st-key-card_applicant_line,
.stApp .st-key-card_repayment_status,
.stApp .st-key-card_bill_amounts,
.stApp .st-key-card_payments_made,
.stApp .st-key-card_shap_drivers{
background:var(--card)!important;border:1px solid var(--line)!important;border-radius:14px!important;
padding:1.3rem 1.45rem 1.35rem!important;margin-bottom:.35rem!important;contain:layout style}

/* Section header inside each card */
.cs-sec-head{display:flex;align-items:center;gap:.8rem;padding-bottom:.8rem;margin-bottom:.95rem;
border-bottom:1px solid #E8EEF7}
.cs-sec-icon{width:38px;height:38px;border-radius:10px;background:var(--brand-soft);border:1px solid var(--brand-line);
color:var(--brand);display:flex;align-items:center;justify-content:center;flex:none}
.cs-sec-icon svg{width:19px;height:19px}
.cs-sec-title{font-size:1.0625rem;font-weight:600;color:var(--ink);line-height:1.3}
.cs-sec-sub{font-size:.8rem;font-weight:400;color:var(--muted);margin-top:.15rem;line-height:1.4}

/* Evaluation results branding header */
.cs-eval-header{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--brand);
border-radius:14px;padding:1rem 1.3rem;margin:.5rem 0 1rem;display:flex;flex-wrap:wrap;
align-items:center;justify-content:space-between;gap:.85rem;contain:layout style}
.cs-eval-brand{display:flex;align-items:center;gap:.85rem}
.cs-eval-brand .cs-shield{width:40px;height:40px}
.cs-eval-title{font-size:1.3125rem;font-weight:650;color:var(--ink);line-height:1.25;letter-spacing:-.015em}
.cs-eval-sub{font-size:.8125rem;font-weight:400;color:var(--muted);margin-top:.15rem}
.cs-eval-badge{border-radius:999px;padding:.3rem .85rem;font-size:.78rem;font-weight:600;
font-variant-numeric:lining-nums tabular-nums;white-space:nowrap}
.cs-eval-badge.fresh{background:var(--brand-soft);border:1px solid var(--brand-line);color:#0F766E}
.cs-eval-badge.stale{background:#FEF3C7;border:1px solid #E5A93B;color:#7C4D00}

/* Cards, gauge, tiles */
.cs-card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:1.35rem 1.45rem;
contain:layout style}
.cs-card.cs-gauge.risk-low{background:#F4FBF7;border:1.5px solid #B7E1CA}
.cs-card.cs-gauge.risk-moderate{background:#FFFDF5;border:1.5px solid #F2D794}
.cs-card.cs-gauge.risk-high{background:#FDF6F6;border:1.5px solid #EFC1BF}
.cs-card.cs-gauge.stale{border-style:dashed!important;border-width:1.5px!important;border-color:#C98308!important}
.cs-gauge{text-align:center}
.cs-gauge svg.cs-gauge-svg{width:100%;max-width:340px;height:auto}
.cs-tier-badge{display:inline-flex;align-items:center;justify-content:center;gap:.45rem;border-radius:999px;
padding:.4rem 1.05rem;font-weight:700;font-size:.88rem;letter-spacing:.01em;margin-top:.35rem}
.cs-tier-badge svg{width:16px;height:16px;flex:none}
.cs-tier-badge.low{background:#E1F4EA;border:1px solid #9CD4B6;color:#125438}
.cs-tier-badge.moderate{background:#FEF3D6;border:1px solid #E9C163;color:#784B00}
.cs-tier-badge.high{background:#FBE7E6;border:1px solid #E5A5A2;color:#8E201C}
.cs-rec-box{margin-top:1rem;padding:.95rem 1.1rem;border-radius:12px;background:#FFFFFF;text-align:left;
border:1px solid var(--line)}
.cs-rec-box.low{border-color:#CDE9DA;border-left:3.5px solid #1B7A4E}
.cs-rec-box.moderate{border-color:#F3DFAD;border-left:3.5px solid #C98308}
.cs-rec-box.high{border-color:#F1CDCB;border-left:3.5px solid #B8332E}
.cs-rec-headline{font-size:.9375rem;font-weight:600;color:var(--ink);margin:0 0 .35rem;line-height:1.4}
.cs-rec-box.low .cs-rec-headline{color:#125438}
.cs-rec-box.moderate .cs-rec-headline{color:#784B00}
.cs-rec-box.high .cs-rec-headline{color:#8E201C}
.cs-action{margin:0;color:var(--ink2);font-size:.9rem;font-weight:400;line-height:1.55;text-align:left}
.cs-stale-pill{display:inline-flex;align-items:center;gap:.35rem;border-radius:999px;padding:.24rem .75rem;
font-weight:600;font-size:.75rem;background:#FEF3C7;color:#7C4D00;border:1px solid #E5A93B;margin-bottom:.45rem;
font-variant-numeric:lining-nums tabular-nums}
.cs-fresh-pill{display:inline-flex;align-items:center;gap:.35rem;border-radius:999px;padding:.24rem .75rem;
font-weight:600;font-size:.75rem;background:#FFFFFF;color:#125438;border:1px solid #A8DEC0;margin-bottom:.45rem;
font-variant-numeric:lining-nums tabular-nums}
.cs-note{margin:.8rem 0 0;color:var(--muted);font-size:.78rem;font-weight:400}
.cs-tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:.8rem}
.cs-tile{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:.9rem 1.05rem;
contain:layout style}
.cs-tile .k{font-size:.8rem;font-weight:500;color:var(--muted)}
.cs-tile .v{font-size:1.55rem;font-weight:700;line-height:1.2;margin-top:.2rem;color:var(--ink);
font-variant-numeric:lining-nums tabular-nums}

/* Sidebar */
[data-testid="stSidebar"]{background:#fff;border-right:1px solid var(--line)}
.cs-side .cs-shield{width:32px;height:32px}
.cs-wordmark{font-size:1.25rem;font-weight:700;letter-spacing:-.015em;color:var(--ink)}
.cs-kv{display:flex;justify-content:space-between;gap:.6rem;padding:.55rem 0;border-bottom:1px solid var(--line);font-size:.875rem}
.cs-kv span{color:var(--muted);font-weight:400}.cs-kv b{color:var(--ink);font-weight:600;text-align:right}
.cs-side-title{margin:1.35rem 0 .55rem;font-weight:600;font-size:1rem;color:var(--ink)}
.cs-pol{display:flex;gap:.6rem;padding:.65rem .75rem;margin-bottom:.5rem;border-radius:11px;font-size:.84rem;
font-weight:400;line-height:1.48;color:var(--ink2);border:1px solid var(--line)}
.cs-pol.high{background:#FDF6F6;border-color:#EFC1BF}
.cs-pol.moderate{background:#FFFDF5;border-color:#F2D794}
.cs-pol.low{background:#F4FBF7;border-color:#B7E1CA}
.cs-pol b{color:var(--ink);font-weight:600}.cs-pol .rng{color:var(--muted);font-weight:500}
.cs-dot{width:9px;height:9px;border-radius:50%;margin-top:.38rem;flex:none}

/* Tabs */
.stApp button[data-baseweb="tab"]{font-weight:600;font-size:.9375rem;padding:.5rem 1rem}
.stApp button[data-baseweb="tab"] p{color:var(--muted);font-weight:600!important}
.stApp button[data-baseweb="tab"][aria-selected="true"] p{color:var(--ink)}
.stApp [data-baseweb="tab-highlight"]{background:var(--brand)!important;height:3px!important}

/* Consistent form inputs & labels (14-15px medium labels, clean input values) */
.stApp [data-testid="stWidgetLabel"] p{font-size:.875rem!important;font-weight:500!important;line-height:1.4!important;color:var(--ink2);margin-bottom:.15rem}
.stApp [data-baseweb="input"],.stApp [data-baseweb="select"]>div{background:#FAFBFD!important;border:1px solid var(--line)!important;
border-radius:10px!important;min-height:2.65rem!important;font-size:.9375rem!important;font-weight:400!important}
.stApp [data-baseweb="base-input"]{background:transparent!important}
.stApp [data-baseweb="input"]:focus-within,.stApp [data-baseweb="select"]>div:focus-within{background:#FFFFFF!important;
border-color:var(--brand)!important;box-shadow:0 0 0 2px rgba(13,148,136,.16)}

/* Buttons (14-15px semibold, >= 44px touch targets) */
.stApp .stButton>button,.stApp .stDownloadButton>button{
border-radius:11px;font-weight:600;font-size:.9rem;min-height:2.8rem;background:#fff;color:var(--ink);border:1px solid var(--line);
transition:background-color .15s ease,border-color .15s ease,color .15s ease}
.stApp .stButton>button p,.stApp .stDownloadButton>button p{font-size:.9rem!important;font-weight:600!important}
.stApp .stButton>button:hover,.stApp .stDownloadButton>button:hover{border-color:var(--brand);color:var(--brand)}
.stApp .st-key-evaluate_risk_btn button{background:var(--ink)!important;border:1.5px solid var(--ink)!important;
border-radius:12px!important;min-height:3.1rem!important;
transition:background-color .15s ease,border-color .15s ease!important}
.stApp .st-key-evaluate_risk_btn button p,.stApp .st-key-evaluate_risk_btn button span,
.stApp .st-key-evaluate_risk_btn button svg{color:#fff!important;fill:currentColor;font-size:.9375rem!important;font-weight:600!important}
.stApp .st-key-evaluate_risk_btn button:hover{background:var(--brand)!important;border-color:var(--brand)!important}

/* Dropdown menu: capped height so it fits BELOW the field instead of flipping upward */
[data-baseweb="popover"] [role="listbox"],[data-baseweb="popover"] ul,[data-testid="stSelectboxVirtualDropdown"]{
max-height:208px!important;overflow-y:auto!important}
[data-baseweb="popover"]>div{border-radius:12px;box-shadow:0 8px 20px rgba(6,27,58,.12)}
[data-baseweb="popover"] li{font-size:.9rem!important;font-weight:400!important}
[data-baseweb="popover"] li:hover,[data-baseweb="popover"] li[aria-selected="true"]{background:#E6F7F5!important}

/* Images (SHAP chart) */
.stApp [data-testid="stImage"] img{border-radius:12px;border:1px solid var(--line)}

/* Phones */
@media (max-width:640px){
[data-testid="stMainBlockContainer"],.block-container{padding:.75rem .8rem 5rem!important}
.cs-hero{border-radius:14px}.cs-chips{display:none}
.stApp .st-key-card_applicant_line,
.stApp .st-key-card_repayment_status,
.stApp .st-key-card_bill_amounts,
.stApp .st-key-card_payments_made,
.stApp .st-key-card_shap_drivers{padding:1rem!important}
.cs-eval-header{padding:.9rem 1rem}
.stApp button[data-baseweb="tab"]{padding:.4rem .7rem;font-size:.9rem}
/* 16px inputs stop iOS Safari from zooming on focus */
.stApp input,.stApp textarea,.stApp [data-baseweb="select"] div{font-size:16px!important}
}
</style>
"""


LOCK_CSS = """
<style>
.stApp{-webkit-user-select:none;user-select:none}
.stApp input,.stApp textarea{-webkit-user-select:text;user-select:text}
.stApp img,.stApp svg{-webkit-user-drag:none}
.stApp .st-key-cs_lock_host{display:none!important}
</style>
"""


LOCK_JS = """
(function () {
  const doc = window.parent.document;
  if (doc.__csLocked) return;
  doc.__csLocked = true;
  const editable = (t) => {
    const el = t && t.nodeType === 1 ? t : (t && t.parentElement);
    return !!(el && el.closest('input, textarea, [contenteditable="true"]'));
  };
  const block = (e) => { if (!editable(e.target)) e.preventDefault(); };
  ['copy', 'cut', 'contextmenu'].forEach((ev) => doc.addEventListener(ev, block, true));
  doc.addEventListener('keydown', (e) => {
    const k = (e.key || '').toLowerCase();
    if ((e.ctrlKey || e.metaKey) && ['c', 'x', 'a'].includes(k) && !editable(e.target)) {
      e.preventDefault(); e.stopPropagation();
    }
  }, true);
  if (__BLOCK_PASTE__) doc.addEventListener('paste', (e) => e.preventDefault(), true);
})();
"""

SHIELD_SVG = (
    '<svg class="cs-shield" viewBox="0 0 48 48" fill="none" aria-hidden="true">'
    '<path d="M24 4l16 6v12c0 10-7 18-16 22C15 40 8 32 8 22V10l16-6z" fill="#0D9488"/>'
    '<path d="M17 24l5 5 9-10" stroke="#fff" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/></svg>'
)

SECTION_ICONS = {
    "profile": (
        '<svg viewBox="0 0 24 24" fill="none" aria-hidden="true">'
        '<circle cx="12" cy="8" r="4" stroke="currentColor" stroke-width="1.9"/>'
        '<path d="M4.5 20c0-3.6 3.4-6 7.5-6s7.5 2.4 7.5 6" stroke="currentColor" '
        'stroke-width="1.9" stroke-linecap="round"/></svg>'
    ),
    "calendar": (
        '<svg viewBox="0 0 24 24" fill="none" aria-hidden="true">'
        '<rect x="3.5" y="5" width="17" height="15.5" rx="3" stroke="currentColor" stroke-width="1.9"/>'
        '<path d="M8 3v4M16 3v4M3.5 10h17" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"/>'
        '<path d="M8 14h2M12 14h4M8 17.2h5" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"/></svg>'
    ),
    "receipt": (
        '<svg viewBox="0 0 24 24" fill="none" aria-hidden="true">'
        '<path d="M6 3.5h12v17l-2.5-1.5-2.5 1.5-2.5-1.5-2.5 1.5-2-1.2V3.5z" '
        'stroke="currentColor" stroke-width="1.9" stroke-linejoin="round"/>'
        '<path d="M9 8.5h6M9 12h6M9 15.5h4" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"/></svg>'
    ),
    "payment": (
        '<svg viewBox="0 0 24 24" fill="none" aria-hidden="true">'
        '<rect x="3" y="5.5" width="18" height="13" rx="2.5" stroke="currentColor" stroke-width="1.9"/>'
        '<path d="M3 10h18M7 14.5h4" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"/></svg>'
    ),
}

st.markdown(APP_CSS + (LOCK_CSS if DISABLE_COPY else ""), unsafe_allow_html=True)


def lock_page_content() -> None:
    """Attach the copy-protection listeners to the host page inside a hidden container."""
    script = LOCK_JS.replace("__BLOCK_PASTE__", "true" if BLOCK_PASTE_IN_INPUTS else "false")
    html_payload = f"<script>{script}</script>"
    with st.container(key="cs_lock_host"):
        try:
            if hasattr(st, "iframe"):
                st.iframe(html_payload, height=1, alt="Page interaction lock")
            else:
                components.html(html_payload, height=0)
        except Exception:
            pass  # CSS-level protection still applies


if DISABLE_COPY:
    lock_page_content()


# =============================================================================
# 4. Model loading (cached once per server process)
# =============================================================================
@st.cache_resource(show_spinner="Loading model...")
def load_artifact(path: str) -> dict:
    """Load the champion model bundle (model, threshold, feature list, explainer)."""
    return joblib.load(path)


@st.cache_resource(show_spinner=False)
def get_explainer(_model):
    """Build the SHAP explainer once. The underscore skips Streamlit's hashing."""
    return shap.TreeExplainer(_model)


try:
    artifact = load_artifact(MODEL_PATH)
    champion_model = artifact["model"]
    THRESHOLD = float(artifact.get("threshold", DEFAULT_THRESHOLD))
    EXPECTED_FEATURES = list(artifact["features"])
    explainer_model = artifact.get("lgb_explainer_model")
except Exception as exc:  # Missing file, corrupt pickle, missing keys, ...
    st.error(f"Unable to load the model artifact (`{MODEL_PATH}`): {exc}")
    st.stop()

WATCHLIST_CUTOFF = min(WATCHLIST_THRESHOLD, THRESHOLD)


# =============================================================================
# 5. Risk tier policy
# =============================================================================
@dataclass(frozen=True)
class RiskTier:
    """One band of the credit-risk policy."""

    name: str
    level: str      # "high" | "moderate" | "low" (maps to the banner style)
    headline: str
    action: str


TIER_HIGH = RiskTier(
    "High Risk", "high",
    "HIGH RISK: Elevated default probability",
    "Restrict credit limit enhancements and initiate proactive collections outreach.",
)
TIER_MODERATE = RiskTier(
    "Moderate Watchlist", "moderate",
    "MODERATE WATCHLIST: Early delinquency signal",
    "Trigger an automated payment reminder before the statement due date.",
)
TIER_LOW = RiskTier(
    "Low Risk", "low",
    "LOW RISK: Creditworthy applicant",
    "Approve the standard credit line and regular billing cycle.",
)
TIER_ORDER = [TIER_HIGH.name, TIER_MODERATE.name, TIER_LOW.name]


def classify_risk(prob: float) -> RiskTier:
    """Map a default probability to its policy tier."""
    if prob >= THRESHOLD:
        return TIER_HIGH
    if prob >= WATCHLIST_CUTOFF:
        return TIER_MODERATE
    return TIER_LOW


def classify_risk_batch(probs: np.ndarray) -> np.ndarray:
    """Vectorised version of `classify_risk` for whole portfolios."""
    return np.select(
        [probs >= THRESHOLD, probs >= WATCHLIST_CUTOFF],
        [TIER_HIGH.name, TIER_MODERATE.name],
        default=TIER_LOW.name,
    )


# =============================================================================
# 6. Feature engineering & model preprocessing (matches training pipeline)
# =============================================================================
def engineer_unscaled_features(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Derive all domain features from raw credit records in unscaled units.

    Matches `Notebook/Data_Preprocessing.ipynb` and `Notebook/Feature_Engineering.ipynb`
    so every feature (including ratios, utilization %, delinquency counts, and
    one-hot demographic flags) aligns with the trained model schema.
    """
    df = raw.copy()
    limit_safe = df["LIMIT_BAL"].replace(0, 1)

    # Normalise raw UCI categorical codes if raw datasets contain legacy values.
    if "SEX" in df.columns:
        df["SEX"] = df["SEX"].replace({2: 0})
    if "EDUCATION" in df.columns:
        df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    if "MARRIAGE" in df.columns:
        df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

    # Bill and payment aggregations
    df["TOTAL_BILL_AMT"] = df[BILL_COLS].sum(axis=1)
    df["TOTAL_PAY_AMT"] = df[PAY_AMT_COLS].sum(axis=1)

    # Payment-to-bill ratio with explicit zero-bill flag and training-median fill
    total_bill_nonzero = df["TOTAL_BILL_AMT"].replace(0, np.nan)
    raw_ratio = df["TOTAL_PAY_AMT"] / total_bill_nonzero
    df["PAYMENT_BILL_RATIO_MISSING"] = raw_ratio.isna().astype(float)
    df["PAYMENT_BILL_RATIO"] = raw_ratio.fillna(PAYMENT_BILL_MEDIAN)

    # Delinquency metrics (clipped at 0 for max/avg severity, matching training)
    status = df[PAY_STATUS_COLS]
    df["DELAYED_MONTHS"] = (status > 0).sum(axis=1)
    df["MAX_DELAY_STATUS"] = status.clip(lower=0).max(axis=1)
    df["AVG_DELAY_STATUS"] = status.clip(lower=0).mean(axis=1)
    df["ON_TIME_MONTHS"] = (status == -1).sum(axis=1)

    # Credit utilisation percentages (0-100+ scale as in training)
    df["CURRENT_CREDIT_UTILIZATION"] = (df["BILL_AMT1"] / limit_safe) * 100.0
    df["AVG_CREDIT_UTILIZATION"] = (df[BILL_COLS].mean(axis=1) / limit_safe) * 100.0

    # One-hot encoding matching OneHotEncoder(drop="first") on EDUCATION & MARRIAGE
    if "EDUCATION" in df.columns:
        for code in (2, 3, 4):
            df[f"EDUCATION_{code}"] = (df["EDUCATION"] == code).astype(float)
    if "MARRIAGE" in df.columns:
        for code in (2, 3):
            df[f"MARRIAGE_{code}"] = (df["MARRIAGE"] == code).astype(float)

    return df


def scale_numerical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the training StandardScaler parameters to the 19 numerical columns."""
    scaled = df.copy()
    for col, mean in SCALER_MEAN.items():
        if col in scaled.columns:
            scaled[col] = (scaled[col].astype(float) - mean) / SCALER_STD[col]
    return scaled


def align_to_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Select and order columns exactly as the model expects (missing ones become 0)."""
    return df.reindex(columns=EXPECTED_FEATURES, fill_value=0.0).astype(float)


def engineer_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Full feature engineering + scaling pipeline producing model-ready features."""
    unscaled = engineer_unscaled_features(raw)
    scaled = scale_numerical_features(unscaled)
    return align_to_schema(scaled)


def preset_to_raw_record(preset: dict) -> dict:
    """Convert a preset profile into a raw model-input record."""
    record = {
        "LIMIT_BAL": preset["limit_bal"],
        "SEX": GENDER_MAP[preset["gender"]],
        "EDUCATION": EDUCATION_MAP[preset["education"]],
        "MARRIAGE": MARRIAGE_MAP[preset["marriage"]],
        "AGE": preset["age"],
    }
    record.update(zip(PAY_STATUS_COLS, preset["status"]))
    record.update({f"BILL_AMT{i}": v for i, v in enumerate(preset["bills"], start=1)})
    record.update({f"PAY_AMT{i}": v for i, v in enumerate(preset["payments"], start=1)})
    return record


def inputs_to_raw_record(inputs: dict) -> dict:
    """Convert the UI input dictionary into a raw model-input record."""
    record = {
        "LIMIT_BAL": inputs["limit_bal"],
        "SEX": GENDER_MAP[inputs["gender"]],
        "EDUCATION": EDUCATION_MAP[inputs["education"]],
        "MARRIAGE": MARRIAGE_MAP[inputs["marriage"]],
        "AGE": inputs["age"],
    }
    for col in PAY_STATUS_COLS:
        record[col] = REPAYMENT_STATUS_MAP[inputs[f"status_{col}"]]
    for i in range(1, 7):
        record[f"BILL_AMT{i}"] = inputs[f"bill_{i}"]
        record[f"PAY_AMT{i}"] = inputs[f"pay_amt_{i}"]
    return record


def compute_shap_drivers(feature_df: pd.DataFrame) -> pd.DataFrame | None:
    """Compute top SHAP risk drivers for a single aligned applicant row."""
    if explainer_model is None:
        return None

    raw_values = get_explainer(explainer_model).shap_values(feature_df)

    # Normalise the different shapes SHAP returns across versions/models.
    if isinstance(raw_values, list):            # [class0, class1] -> take class 1
        values = np.asarray(raw_values[-1])[0]
    else:
        arr = np.asarray(raw_values)
        values = arr[0, :, -1] if arr.ndim == 3 else arr[0]

    labels = [
        FEATURE_DISPLAY_NAMES.get(f, f.replace("_", " ").title())
        for f in EXPECTED_FEATURES
    ]
    return (
        pd.DataFrame({"Feature": labels, "Impact": values})
        .assign(Abs=lambda d: d["Impact"].abs())
        .nlargest(TOP_N_DRIVERS, "Abs")
        .iloc[::-1]  # Largest driver at the top of the chart
        .reset_index(drop=True)
    )


def get_ist_now() -> datetime:
    """Return the current timestamp converted from UTC to Asia/Kolkata (IST)."""
    return datetime.now(timezone.utc).astimezone(IST_TZ)


def to_ist_datetime(value: datetime | str | int | float | None = None) -> datetime:
    """
    Convert a backend timestamp into Asia/Kolkata (IST, UTC+05:30).

    Naive datetimes and timezone-less ISO strings are treated as UTC before
    converting to IST so cloud/UTC servers never display UTC directly.
    """
    if value is None:
        return get_ist_now()
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc).astimezone(IST_TZ)
    if isinstance(value, str):
        raw = value.strip()
        if raw.endswith("Z"):
            raw = f"{raw[:-1]}+00:00"
        dt = datetime.fromisoformat(raw)
    elif isinstance(value, datetime):
        dt = value
    else:
        raise TypeError(f"Unsupported timestamp type: {type(value).__name__}")

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(IST_TZ)


def format_ist_timestamp(
    value: datetime | str | int | float | None = None,
    *,
    include_tz: bool = True,
) -> str:
    """Format a timestamp consistently in IST as DD/MM/YYYY with 12-hour AM/PM time."""
    ist_dt = to_ist_datetime(value)
    formatted = f"{ist_dt:{DATE_FORMAT_IST}}\u00a0 \u00a0{ist_dt:{TIME_FORMAT_IST}}"
    return f"{formatted} IST" if include_tz else formatted


def resolve_evaluation_timestamp(last_eval: dict) -> str:
    """Convert an evaluation record's backend timestamp to formatted IST."""
    if "evaluated_at" in last_eval:
        return format_ist_timestamp(last_eval["evaluated_at"])
    return str(last_eval.get("timestamp", format_ist_timestamp()))


def evaluate_applicant(inputs: dict, profile_source: str) -> dict:
    """Run fresh, uncached prediction + SHAP attribution on the latest inputs."""
    raw_record = inputs_to_raw_record(inputs)
    raw_df = pd.DataFrame([raw_record])
    unscaled = engineer_unscaled_features(raw_df)
    feature_df = align_to_schema(scale_numerical_features(unscaled))

    prob = float(champion_model.predict_proba(feature_df)[0, 1])
    tier = classify_risk(prob)
    snapshot = unscaled.iloc[0]
    shap_top = compute_shap_drivers(feature_df)

    evaluated_at = datetime.now(timezone.utc)
    timestamp = format_ist_timestamp(evaluated_at)

    return {
        "inputs": dict(inputs),
        "prob": prob,
        "tier": tier,
        "indicators": {
            "utilization_pct": float(snapshot["CURRENT_CREDIT_UTILIZATION"]),
            "payment_bill_ratio": float(snapshot["PAYMENT_BILL_RATIO"]),
            "delayed_months": int(snapshot["DELAYED_MONTHS"]),
            "worst_delay": max(int(snapshot["MAX_DELAY_STATUS"]), 0),
        },
        "shap_top": shap_top,
        "evaluated_at": evaluated_at,
        "timestamp": timestamp,
        "profile_source": profile_source,
    }


# =============================================================================
# 7. Batch scoring (cached by file content, so reruns are instant)
# =============================================================================
def prepare_batch_features(batch_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    Turn an uploaded table into a model-ready matrix.

    Accepts either preprocessed rows (all 36 model features present, scaled or
    unscaled) or raw credit records (all raw columns present). Returns the
    matrix and the number of rows that contained missing or non-numeric values.
    """
    df = batch_df
    # Some public versions of the dataset call the latest status "PAY_1".
    if "PAY_0" not in df.columns and "PAY_1" in df.columns:
        df = df.rename(columns={"PAY_1": "PAY_0"})

    is_preprocessed = set(EXPECTED_FEATURES).issubset(df.columns)
    if is_preprocessed:
        source_cols = EXPECTED_FEATURES
    else:
        missing = [c for c in RAW_REQUIRED_COLS if c not in df.columns]
        if missing:
            raise ValueError(
                "The file is missing required columns: " + ", ".join(missing)
                + ". Download the CSV template for the expected format."
            )
        source_cols = RAW_REQUIRED_COLS

    numeric = df[source_cols].apply(pd.to_numeric, errors="coerce")
    invalid_rows = int(numeric.isna().any(axis=1).sum())
    numeric = numeric.fillna(0.0)

    if is_preprocessed:
        # Handle both already-standardized files (e.g. test_data.joblib exports)
        # and unscaled 36-column feature matrices (e.g. Data/X_test.csv).
        if numeric["LIMIT_BAL"].abs().max() > 50 or numeric["AGE"].min() >= 10:
            numeric = scale_numerical_features(numeric)
        return align_to_schema(numeric), invalid_rows

    return engineer_features(numeric), invalid_rows


@st.cache_data(show_spinner=False)
def get_template_csv_bytes() -> bytes:
    """Build the downloadable raw-input CSV template once."""
    template_df = pd.DataFrame(
        [preset_to_raw_record(PRESETS["low"]), preset_to_raw_record(PRESETS["high"])],
        columns=RAW_REQUIRED_COLS,
    )
    return template_df.to_csv(index=False).encode("utf-8")


@st.cache_resource(show_spinner=False)
def get_chart_font_family() -> str:
    """Resolve an installed sans-serif font once so Matplotlib never emits findfont warnings."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for candidate in ("Inter", "Segoe UI", "Arial", "DejaVu Sans"):
        if candidate in installed:
            return candidate
    return "sans-serif"


@st.cache_data(show_spinner=False, max_entries=16)
def render_shap_chart_png(features: tuple[str, ...], impacts: tuple[float, ...]) -> bytes:
    """Render and cache the SHAP horizontal bar chart PNG for identical driver vectors."""
    wrapped = [textwrap.fill(label, 26) for label in features]
    colors = [COLOR_RISK_UP if v > 0 else COLOR_RISK_DOWN for v in impacts]
    y_pos = np.arange(len(features))
    font_family = get_chart_font_family()

    fig, ax = plt.subplots(figsize=(7, 4.4))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.barh(y_pos, impacts, color=colors, height=0.65)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(wrapped, fontsize=9, color="#111827", fontfamily=font_family)
    ax.axvline(0, color="#1f2937", linewidth=0.8)
    ax.set_xlabel("SHAP value (impact on default risk)", fontsize=9, color="#374151", fontfamily=font_family)
    ax.tick_params(axis="x", labelsize=8, colors="#374151")
    for label in ax.get_xticklabels():
        label.set_fontfamily(font_family)
    ax.set_title(
        f"Top {TOP_N_DRIVERS} risk drivers for this applicant",
        fontsize=11, fontweight="bold", loc="left", color="#111827", fontfamily=font_family,
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, facecolor="white")
    plt.close(fig)
    return buf.getvalue()


@st.cache_data(show_spinner="Scoring portfolio...", max_entries=5)
def score_portfolio(file_bytes: bytes) -> tuple[pd.DataFrame, int]:
    """Score an uploaded CSV and return the annotated table plus a data-quality count."""
    batch_df = pd.read_csv(io.BytesIO(file_bytes))
    batch_df.columns = [str(c).strip() for c in batch_df.columns]
    if batch_df.empty:
        raise ValueError("The uploaded file contains no rows.")

    features, invalid_rows = prepare_batch_features(batch_df)
    probs = champion_model.predict_proba(features)[:, 1]

    scored = batch_df.copy()
    scored["Default_Probability"] = np.round(probs, 4)
    scored["Risk_Classification"] = classify_risk_batch(probs)
    return scored, invalid_rows


# =============================================================================
# 8. Session state & UI helpers
# =============================================================================
def preset_snapshot(name: str) -> dict:
    """Return a normalized dictionary of all 23 widget values for a preset."""
    p = PRESETS[name]
    snap = {
        "limit_bal": int(p["limit_bal"]),
        "age": int(p["age"]),
        "gender": str(p["gender"]),
        "education": str(p["education"]),
        "marriage": str(p["marriage"]),
    }
    for col, value in zip(PAY_STATUS_COLS, p["status"]):
        snap[f"status_{col}"] = STATUS_LABEL_BY_VALUE[value]
    for i, (bill, paid) in enumerate(zip(p["bills"], p["payments"]), start=1):
        snap[f"bill_{i}"] = float(bill)
        snap[f"pay_amt_{i}"] = float(paid)
    return snap


LOW_PRESET_SNAP = preset_snapshot("low")
HIGH_PRESET_SNAP = preset_snapshot("high")


def apply_preset(name: str) -> None:
    """Button callback: write a sample profile into session state and mark it selected."""
    st.session_state.update(preset_snapshot(name))
    st.session_state["selected_sample"] = name


def init_session_state() -> None:
    """Initialize application session state once per user session."""
    if "limit_bal" not in st.session_state:
        st.session_state.update(LOW_PRESET_SNAP)
    st.session_state.setdefault("selected_sample", None)
    st.session_state.setdefault("last_evaluation", None)
    st.session_state.setdefault("eval_count", 0)
    st.session_state.setdefault("batch_scored_meta", None)


def collect_current_inputs() -> dict:
    """Read the latest normalized values for all 23 applicant inputs from session state."""
    snap = {
        "limit_bal": int(st.session_state["limit_bal"]),
        "age": int(st.session_state["age"]),
        "gender": str(st.session_state["gender"]),
        "education": str(st.session_state["education"]),
        "marriage": str(st.session_state["marriage"]),
    }
    for col in PAY_STATUS_COLS:
        snap[f"status_{col}"] = str(st.session_state[f"status_{col}"])
    for i in range(1, 7):
        snap[f"bill_{i}"] = float(st.session_state[f"bill_{i}"])
        snap[f"pay_amt_{i}"] = float(st.session_state[f"pay_amt_{i}"])
    return snap


def detect_sample_state(inputs: dict) -> str:
    """Determine whether current inputs match Low-Risk, High-Risk, or Custom."""
    if inputs == LOW_PRESET_SNAP:
        return "low"
    if inputs == HIGH_PRESET_SNAP:
        return "high"
    return "custom"


def format_sample_label(sample_state: str) -> str:
    """Readable profile source label."""
    if sample_state == "low":
        return "Low-Risk Sample"
    if sample_state == "high":
        return "High-Risk Sample"
    return "Custom Applicant Profile"


def render_sample_button_styles(selected_sample: str | None) -> None:
    """Style Low-Risk (Emerald Green) and High-Risk (Deep Indigo) sample buttons."""
    base_shared = (
        "border-radius:11px!important;min-height:3.05rem!important;height:100%!important;"
        "font-weight:600!important;font-size:.94rem!important;letter-spacing:.005em!important;"
        "transition:background-color .15s ease,border-color .15s ease,color .15s ease!important;"
    )
    if selected_sample == "low":
        low_css = (
            ".stApp .st-key-btn_load_low_risk button{"
            f"{base_shared}"
            "background:#047857!important;border:1.5px solid #047857!important;"
            "box-shadow:0 3px 8px rgba(4,120,87,.22)!important}"
            ".stApp .st-key-btn_load_low_risk button p,"
            ".stApp .st-key-btn_load_low_risk button span,"
            ".stApp .st-key-btn_load_low_risk button svg{color:#FFFFFF!important;fill:currentColor}"
            ".stApp .st-key-btn_load_low_risk button:hover{"
            "background:#065F46!important;border-color:#065F46!important}"
        )
    else:
        low_css = (
            ".stApp .st-key-btn_load_low_risk button{"
            f"{base_shared}"
            "background:#D1FAE5!important;border:1.5px solid #A7F3D0!important;"
            "box-shadow:none!important}"
            ".stApp .st-key-btn_load_low_risk button p,"
            ".stApp .st-key-btn_load_low_risk button span,"
            ".stApp .st-key-btn_load_low_risk button svg{color:#065F46!important;fill:currentColor}"
            ".stApp .st-key-btn_load_low_risk button:hover{"
            "background:#A7F3D0!important;border-color:#047857!important}"
        )

    if selected_sample == "high":
        high_css = (
            ".stApp .st-key-btn_load_high_risk button{"
            f"{base_shared}"
            "background:#3730A3!important;border:1.5px solid #3730A3!important;"
            "box-shadow:0 3px 8px rgba(55,48,163,.22)!important}"
            ".stApp .st-key-btn_load_high_risk button p,"
            ".stApp .st-key-btn_load_high_risk button span,"
            ".stApp .st-key-btn_load_high_risk button svg{color:#FFFFFF!important;fill:currentColor}"
            ".stApp .st-key-btn_load_high_risk button:hover{"
            "background:#312E81!important;border-color:#312E81!important}"
        )
    else:
        high_css = (
            ".stApp .st-key-btn_load_high_risk button{"
            f"{base_shared}"
            "background:#E0E7FF!important;border:1.5px solid #C7D2FE!important;"
            "box-shadow:none!important}"
            ".stApp .st-key-btn_load_high_risk button p,"
            ".stApp .st-key-btn_load_high_risk button span,"
            ".stApp .st-key-btn_load_high_risk button svg{color:#3730A3!important;fill:currentColor}"
            ".stApp .st-key-btn_load_high_risk button:hover{"
            "background:#C7D2FE!important;border-color:#3730A3!important}"
        )

    st.markdown(f"<style>{low_css}{high_css}</style>", unsafe_allow_html=True)


def summarize_inputs_line(inputs: dict) -> str:
    """Format a concise summary of the latest applicant inputs for verification."""
    status_short = html.escape(inputs["status_PAY_0"])
    return (
        f"Limit: {inputs['limit_bal']:,} | Age: {inputs['age']} | "
        f"Latest Status: {status_short} | "
        f"Month 1 Bill: {inputs['bill_1']:,.0f} | "
        f"Month 1 Payment: {inputs['pay_amt_1']:,.0f}"
    )


def build_status_banner_html(
    mode: str,
    *,
    sample_state: str,
    current_inputs: dict,
    last_eval: dict | None = None,
    eval_count: int = 0,
) -> str:
    """Build HTML for the top evaluation status banner below the main header."""
    if mode == "evaluating":
        return (
            '<div class="cs-status-banner evaluating">'
            '<div class="cs-status-main">'
            '<div class="cs-status-title"><span class="cs-pulse-dot"></span>Evaluating Credit Risk...</div>'
            '<div class="cs-status-sub">Scoring latest applicant inputs with the Stacking Ensemble and calculating SHAP drivers.</div>'
            "</div>"
            '<div class="cs-status-meta"><span class="cs-meta-pill">Running inference</span></div>'
            "</div>"
        )

    if mode == "success" and last_eval is not None:
        summary = summarize_inputs_line(last_eval["inputs"])
        ts = html.escape(resolve_evaluation_timestamp(last_eval))
        return (
            '<div class="cs-status-banner success">'
            '<div class="cs-status-main">'
            '<div class="cs-status-title">✓ Credit Risk Evaluation Completed Successfully</div>'
            f'<div class="cs-status-sub">Prediction reflects the latest submitted inputs — {summary}</div>'
            "</div>"
            '<div class="cs-status-meta">'
            f'<span class="cs-meta-pill">Evaluated: {ts}</span>'
            f'<span class="cs-meta-pill">Evaluation #{eval_count}</span>'
            '<span class="cs-meta-pill">Latest Inputs Verified</span>'
            "</div></div>"
        )

    if mode == "stale" and last_eval is not None:
        ts = html.escape(resolve_evaluation_timestamp(last_eval))
        return (
            '<div class="cs-status-banner stale">'
            '<div class="cs-status-main">'
            '<div class="cs-status-title">⚠️ Inputs Changed — Previous Result Outdated</div>'
            f'<div class="cs-status-sub">Applicant details or repayment values changed after the {ts} evaluation. '
            'Click <b>Evaluate Default Risk</b> below to score the latest inputs.</div>'
            "</div>"
            '<div class="cs-status-meta">'
            f'<span class="cs-meta-pill">Last evaluated: {ts}</span>'
            '<span class="cs-meta-pill">Re-evaluation required</span>'
            "</div></div>"
        )

    # Ready state (before first evaluation)
    summary = summarize_inputs_line(current_inputs)
    return (
        '<div class="cs-status-banner ready">'
        '<div class="cs-status-main">'
        '<div class="cs-status-title">Ready to Evaluate Applicant Default Risk</div>'
        f'<div class="cs-status-sub">Current profile — {summary}. Click <b>Evaluate Default Risk</b> below to score.</div>'
        "</div>"
        '<div class="cs-status-meta"><span class="cs-meta-pill">Awaiting evaluation</span></div>'
        "</div>"
    )


def column_grid(n_items: int, per_row: int = 3) -> list:
    """
    Return `n_items` column containers laid out row by row.

    A fresh `st.columns` call per row keeps the DOM order identical to the visual
    order, so fields stay in chronological order when columns stack on mobile.
    """
    cols: list = []
    for _ in range(0, n_items, per_row):
        cols.extend(st.columns(per_row))
    return cols[:n_items]


def _polar(cx: float, cy: float, r: float, frac: float) -> tuple[float, float]:
    """Point on the gauge arc; frac 0 = far left, 1 = far right."""
    angle = np.pi * (1.0 - frac)
    return cx + r * np.cos(angle), cy - r * np.sin(angle)


def build_gauge_svg(prob: float) -> str:
    """Semicircular risk gauge: policy bands as coloured arcs, marker at the probability."""
    cx, cy, r = 150, 140, 110
    bands = [
        (0.0, WATCHLIST_CUTOFF, "#1F8A5B"),
        (WATCHLIST_CUTOFF, THRESHOLD, "#E0A21B"),
        (THRESHOLD, 1.0, "#C2413B"),
    ]
    arcs = []
    for lo, hi, color in bands:
        if hi <= lo:
            continue
        x1, y1 = _polar(cx, cy, r, lo)
        x2, y2 = _polar(cx, cy, r, hi)
        arcs.append(
            f'<path d="M{x1:.1f} {y1:.1f} A{r} {r} 0 0 1 {x2:.1f} {y2:.1f}" '
            f'stroke="{color}" stroke-width="16" fill="none"/>'
        )
    mx, my = _polar(cx, cy, r, min(max(prob, 0.0), 1.0))
    return (
        '<svg class="cs-gauge-svg" viewBox="0 0 300 170" role="img" aria-label="Default probability gauge" '
        'style="font-family:\'Inter\',-apple-system,BlinkMacSystemFont,\'Segoe UI\',sans-serif">'
        + "".join(arcs)
        + f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="11" fill="#fff" stroke="#061B3A" stroke-width="4"/>'
        + f'<text x="150" y="132" text-anchor="middle" font-size="38" '
        f'font-weight="700" fill="#061B3A">{prob:.1%}</text>'
        + '<text x="150" y="157" text-anchor="middle" font-size="12" font-weight="500" fill="#64748B">'
        "Predicted default probability</text></svg>"
    )


TIER_BADGE_ICONS = {
    "low": (
        '<svg viewBox="0 0 20 20" fill="none" aria-hidden="true">'
        '<path d="M10 2L16.5 4.5V9.5C16.5 13.7 13.7 17 10 18.5C6.3 17 3.5 13.7 3.5 9.5V4.5L10 2Z" '
        'stroke="currentColor" stroke-width="1.8" fill="none"/>'
        '<path d="M7.2 10.2L9.2 12.2L13 8.2" stroke="currentColor" stroke-width="1.8" '
        'stroke-linecap="round" stroke-linejoin="round"/></svg>'
    ),
    "moderate": (
        '<svg viewBox="0 0 20 20" fill="none" aria-hidden="true">'
        '<circle cx="10" cy="10" r="7.5" stroke="currentColor" stroke-width="1.8"/>'
        '<path d="M10 6V10.5M10 13.5H10.01" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round"/></svg>'
    ),
    "high": (
        '<svg viewBox="0 0 20 20" fill="none" aria-hidden="true">'
        '<path d="M10 2.5L17.5 16H2.5L10 2.5Z" stroke="currentColor" stroke-width="1.8" '
        'stroke-linejoin="round"/>'
        '<path d="M10 7.5V11.2M10 13.8H10.01" stroke="currentColor" stroke-width="1.8" '
        'stroke-linecap="round"/></svg>'
    ),
}


def render_decision_card(
    prob: float,
    tier: RiskTier,
    *,
    timestamp: str,
    eval_count: int,
    is_stale: bool,
) -> None:
    """Gauge + tier badge + recommended action in one refined risk-status card."""
    card_cls = f"cs-card cs-gauge risk-{tier.level}" + (" stale" if is_stale else "")
    status_pill = (
        f'<div class="cs-stale-pill">OUTDATED RESULT • EVALUATED {html.escape(timestamp)}</div>'
        if is_stale
        else f'<div class="cs-fresh-pill">✓ LATEST EVALUATION #{eval_count} • {html.escape(timestamp)}</div>'
    )
    tier_icon = TIER_BADGE_ICONS.get(tier.level, "")
    st.markdown(
        f'<div class="{card_cls}">'
        f"{status_pill}"
        f"{build_gauge_svg(prob)}"
        f'<div><span class="cs-tier-badge {tier.level}">{tier_icon}<span>{tier.name}</span></span></div>'
        f'<div class="cs-rec-box {tier.level}">'
        f'<p class="cs-rec-headline">{html.escape(tier.headline)}</p>'
        f'<p class="cs-action"><b>Recommended action:</b> {html.escape(tier.action)}</p>'
        "</div>"
        f'<p class="cs-note">Decision cutoff {THRESHOLD:.0%} | Watchlist from {WATCHLIST_CUTOFF:.0%}</p>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_stat_tiles(items: list[tuple[str, str]]) -> None:
    """Responsive grid of label/value tiles (two per row on phones)."""
    tiles = "".join(
        f'<div class="cs-tile"><div class="k">{label}</div><div class="v">{value}</div></div>'
        for label, value in items
    )
    st.markdown(f'<div class="cs-tiles">{tiles}</div>', unsafe_allow_html=True)


def render_section_header(title: str, subtitle: str, icon_key: str) -> None:
    """Render a consistent white-card header with a teal-accented icon badge."""
    icon_svg = SECTION_ICONS.get(icon_key, "")
    st.markdown(
        '<div class="cs-sec-head">'
        f'<div class="cs-sec-icon">{icon_svg}</div>'
        '<div>'
        f'<div class="cs-sec-title">{html.escape(title)}</div>'
        f'<div class="cs-sec-sub">{html.escape(subtitle)}</div>'
        '</div></div>',
        unsafe_allow_html=True,
    )


def render_evaluation_header(*, eval_count: int, timestamp: str, is_stale: bool) -> None:
    """Render the CreditShield shield-check logo and header above evaluation results."""
    badge_cls = "stale" if is_stale else "fresh"
    badge_text = (
        f"⚠️ Outdated • Evaluated {timestamp}"
        if is_stale
        else f"✓ Verified • {timestamp}"
    )
    st.markdown(
        '<div class="cs-eval-header">'
        '<div class="cs-eval-brand">'
        f'{SHIELD_SVG}'
        '<div>'
        '<div class="cs-eval-title">CreditShield Risk Evaluation Report</div>'
        f'<div class="cs-eval-sub">Underwriting decision, SHAP risk drivers &amp; key indicators • Evaluation #{eval_count}</div>'
        '</div></div>'
        f'<span class="cs-eval-badge {badge_cls}">{html.escape(badge_text)}</span>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    """Page header with brand mark, title and model status chips."""
    chips = "".join(
        f'<span class="cs-chip">{t}</span>'
        for t in (MODEL_ARCHITECTURE, f"Threshold {THRESHOLD:.0%}", "SHAP explainability")
    )
    st.markdown(
        f'<div class="cs-hero"><div class="cs-brand">{SHIELD_SVG}<div>'
        "<h1>Credit Risk Assessment &amp; Default Prediction</h1>"
        "<p>Explainable credit-default scoring powered by a stacking ensemble and SHAP.</p>"
        f'</div></div><div class="cs-chips">{chips}</div></div>',
        unsafe_allow_html=True,
    )


def render_shap_explanation(top: pd.DataFrame | None) -> None:
    """Display the cached SHAP horizontal bar chart for one applicant."""
    if top is None:
        st.info("The SHAP explainer model is not bundled in the model artifact.")
        return

    features = tuple(str(x) for x in top["Feature"])
    impacts = tuple(float(x) for x in top["Impact"])
    png_bytes = render_shap_chart_png(features, impacts)

    strongest = top.iloc[-1]
    direction = "increases default risk" if strongest["Impact"] > 0 else "reduces default risk"
    alt_text = (
        f"Top {TOP_N_DRIVERS} SHAP risk drivers for the applicant; "
        f"strongest driver is {strongest['Feature']}, which {direction}."
    )
    st.image(png_bytes, alt=alt_text, **STRETCH)
    st.caption("Red bars increase default risk; blue bars reduce it.")


def render_batch_results(
    scored: pd.DataFrame,
    invalid_rows: int,
    *,
    scored_at: datetime | None = None,
) -> None:
    """Show summary metrics, distribution chart, preview table and download button."""
    total = len(scored)
    counts = scored["Risk_Classification"].value_counts().reindex(TIER_ORDER, fill_value=0)
    high = int(counts[TIER_HIGH.name])
    moderate = int(counts[TIER_MODERATE.name])
    scored_ts = format_ist_timestamp(scored_at)

    st.caption(
        f"Loaded {total:,} records across {scored.shape[1] - 2} columns • Scored: {scored_ts}"
    )
    if invalid_rows:
        st.warning(
            f"{invalid_rows:,} row(s) contained missing or non-numeric values. "
            "Those values were treated as 0 when scoring."
        )

    render_stat_tiles([
        ("Accounts scored", f"{total:,}"),
        ("High risk", f"{high:,}"),
        ("Moderate watchlist", f"{moderate:,}"),
        ("High-risk rate", f"{high / total:.2%}"),
    ])

    st.markdown("#### Risk distribution")
    st.bar_chart(
        counts.rename("Accounts").to_frame(),
        alt=f"Portfolio risk tier counts across {total:,} accounts: {high:,} high risk, {moderate:,} moderate watchlist.",
    )

    st.markdown(f"#### Top {PREVIEW_ROWS} highest-risk accounts")
    preview = scored.sort_values("Default_Probability", ascending=False).head(PREVIEW_ROWS)
    st.dataframe(
        preview,
        column_config={
            "Default_Probability": st.column_config.ProgressColumn(
                "Default probability", min_value=0.0, max_value=1.0, format="%.2f"
            )
        },
        alt=f"Top {min(PREVIEW_ROWS, total)} highest-risk accounts sorted by predicted default probability.",
        **STRETCH,
    )

    st.download_button(
        "Download scored portfolio (CSV)",
        data=scored.to_csv(index=False).encode("utf-8"),
        file_name="credit_risk_scored_portfolio.csv",
        mime="text/csv",
        **STRETCH,
    )


# =============================================================================
# 9. Sidebar: model overview and risk policy
# =============================================================================
def policy_row(level: str, color: str, title: str, band: str, text: str) -> str:
    """One styled risk-tier policy card in the sidebar."""
    return (
        f'<div class="cs-pol {level}"><span class="cs-dot" style="background:{color}"></span>'
        f'<div><b>{title}</b> <span class="rng">{band}</span><br>{text}</div></div>'
    )


with st.sidebar:
    st.markdown(
        '<div class="cs-side"><div class="cs-brand">'
        f'{SHIELD_SVG}<span class="cs-wordmark">CreditShield</span></div>'
        '<div style="height:.9rem"></div>'
        f'<div class="cs-kv"><span>Architecture</span><b>{MODEL_ARCHITECTURE}</b></div>'
        f'<div class="cs-kv"><span>Decision threshold</span><b>{THRESHOLD:.0%}</b></div>'
        f'<div class="cs-kv"><span>Feature schema</span><b>{len(EXPECTED_FEATURES)} features</b></div>'
        '<p class="cs-side-title">Risk tier policy</p>'
        + policy_row("high", "#B8332E", "High Risk", f"(&ge; {THRESHOLD:.0%})",
                     "Restrict credit limit and escalate for manual underwriting.")
        + policy_row("moderate", "#C98308", "Moderate Watchlist", f"({WATCHLIST_CUTOFF:.0%} to &lt; {THRESHOLD:.0%})",
                     "Send an automated payment reminder before the due date.")
        + policy_row("low", "#1B7A4E", "Low Risk", f"(&lt; {WATCHLIST_CUTOFF:.0%})",
                     "Maintain the standard credit facility.")
        + "</div>",
        unsafe_allow_html=True,
    )

# =============================================================================
# 10. Main page
# =============================================================================
init_session_state()
render_hero()

# Compute current input state before rendering tabs/banners to prevent double-renders
current_inputs = collect_current_inputs()
sample_state = detect_sample_state(current_inputs)
selected_sample = st.session_state.get("selected_sample")
if selected_sample == "low" and current_inputs != LOW_PRESET_SNAP:
    selected_sample = None
elif selected_sample == "high" and current_inputs != HIGH_PRESET_SNAP:
    selected_sample = None
st.session_state["selected_sample"] = selected_sample

# Top evaluation status slot
top_status_slot = st.empty()

tab_single, tab_batch = st.tabs(
    ["Single Applicant", "Batch Portfolio"],
    key="main_tabs",
    on_change="rerun",
)

# -----------------------------------------------------------------------------
# Tab 1: Single applicant assessment
# -----------------------------------------------------------------------------
if tab_single.open:
    with tab_single:
        st.subheader("Applicant Profile & 6-Month Repayment History")

        # Apply button theme CSS before rendering the buttons to avoid style flash
        render_sample_button_styles(selected_sample)

        preset_cols = st.columns(2, gap="medium")
        preset_cols[0].button(
            "Load Low-Risk Sample",
            key="btn_load_low_risk",
            icon=":material/verified_user:",
            on_click=apply_preset,
            args=("low",),
            **STRETCH,
        )
        preset_cols[1].button(
            "Load High-Risk Sample",
            key="btn_load_high_risk",
            icon=":material/gpp_maybe:",
            on_click=apply_preset,
            args=("high",),
            **STRETCH,
        )

        with st.container(border=True, key="card_applicant_line"):
            render_section_header(
                "1. Applicant & Credit Line",
                "Demographics, education, marital status, and sanctioned credit facility",
                "profile",
            )
            row1 = st.columns(3)
            row1[0].number_input(
                "Sanctioned Credit Limit", min_value=10_000, max_value=1_000_000,
                step=10_000, key="limit_bal", persist_state="page",
            )
            row1[1].number_input(
                "Applicant Age (Years)", min_value=18, max_value=90,
                key="age", persist_state="page",
            )
            row1[2].selectbox("Gender", list(GENDER_MAP), key="gender", persist_state="page")
            row2 = st.columns(2)
            row2[0].selectbox("Education Level", list(EDUCATION_MAP), key="education", persist_state="page")
            row2[1].selectbox("Marital Status", list(MARRIAGE_MAP), key="marriage", persist_state="page")

        with st.container(border=True, key="card_repayment_status"):
            render_section_header(
                "2. Repayment Status (Last 6 Months)",
                "Monthly payment timeliness from Month 1 (Latest) to Month 6 (Oldest)",
                "calendar",
            )
            for col, pay_key, month in zip(
                column_grid(len(PAY_STATUS_COLS)), PAY_STATUS_COLS, MONTH_LABELS
            ):
                col.selectbox(month, STATUS_OPTIONS, key=f"status_{pay_key}", persist_state="page")

        with st.container(border=True, key="card_bill_amounts"):
            render_section_header(
                "3. Statement Bill Amounts (Last 6 Months)",
                "Monthly statement balances from Month 1 (Latest) to Month 6 (Oldest)",
                "receipt",
            )
            for i, (col, month) in enumerate(
                zip(column_grid(len(BILL_COLS)), MONTH_LABELS), start=1
            ):
                col.number_input(
                    month, step=1000.0, format="%.0f", key=f"bill_{i}", persist_state="page",
                )

        with st.container(border=True, key="card_payments_made"):
            render_section_header(
                "4. Payments Made (Last 6 Months)",
                "Actual monthly payments submitted from Month 1 (Latest) to Month 6 (Oldest)",
                "payment",
            )
            for i, (col, month) in enumerate(
                zip(column_grid(len(PAY_AMT_COLS)), MONTH_LABELS), start=1
            ):
                col.number_input(
                    month, min_value=0.0, step=500.0, format="%.0f", key=f"pay_amt_{i}", persist_state="page",
                )

        evaluate_clicked = st.button(
            "Evaluate Default Risk",
            key="evaluate_risk_btn",
            type="primary",
            icon=":material/analytics:",
            **STRETCH,
        )

        # Re-read inputs after widgets run so same-rerun edits are always reflected
        current_inputs = collect_current_inputs()
        sample_state = detect_sample_state(current_inputs)

        if evaluate_clicked:
            top_status_slot.markdown(
                build_status_banner_html(
                    "evaluating",
                    sample_state=sample_state,
                    current_inputs=current_inputs,
                ),
                unsafe_allow_html=True,
            )
            with st.spinner("Evaluating Credit Risk..."):
                result = evaluate_applicant(
                    current_inputs, profile_source=format_sample_label(sample_state)
                )
                st.session_state["eval_count"] += 1
                st.session_state["last_evaluation"] = result

        last_eval = st.session_state.get("last_evaluation")
        eval_count = st.session_state.get("eval_count", 0)

        if last_eval is None:
            top_status_slot.markdown(
                build_status_banner_html(
                    "ready",
                    sample_state=sample_state,
                    current_inputs=current_inputs,
                ),
                unsafe_allow_html=True,
            )
        else:
            is_stale = current_inputs != last_eval["inputs"]
            banner_mode = "stale" if is_stale else "success"
            top_status_slot.markdown(
                build_status_banner_html(
                    banner_mode,
                    sample_state=sample_state,
                    current_inputs=current_inputs,
                    last_eval=last_eval,
                    eval_count=eval_count,
                ),
                unsafe_allow_html=True,
            )

            eval_timestamp = resolve_evaluation_timestamp(last_eval)
            st.divider()
            if is_stale:
                st.warning(
                    f"Applicant inputs changed after the {eval_timestamp} evaluation. "
                    "The results below are outdated — click **Evaluate Default Risk** above to score the latest inputs.",
                    icon=":material/warning:",
                )
            else:
                st.success(
                    f"✓ Credit Risk Evaluation Completed Successfully at **{eval_timestamp}** "
                    f"(Evaluation #{eval_count}).",
                )

            render_evaluation_header(
                eval_count=eval_count,
                timestamp=eval_timestamp,
                is_stale=is_stale,
            )

            col_decision, col_shap = st.columns([1, 1.45], gap="large")

            with col_decision:
                st.subheader("Underwriting Decision")
                render_decision_card(
                    last_eval["prob"],
                    last_eval["tier"],
                    timestamp=eval_timestamp,
                    eval_count=eval_count,
                    is_stale=is_stale,
                )

            with col_shap:
                with st.container(border=True, key="card_shap_drivers"):
                    st.subheader("Risk Drivers (SHAP)")
                    render_shap_explanation(last_eval["shap_top"])

            indicators = last_eval["indicators"]
            st.subheader("Key Indicators")
            render_stat_tiles([
                ("Credit utilization", f"{indicators['utilization_pct']:.0f}%"),
                ("Payment-to-bill ratio", f"{indicators['payment_bill_ratio']:.2f}"),
                ("Delayed months (of 6)", f"{indicators['delayed_months']}"),
                ("Worst delay (months)", f"{indicators['worst_delay']}"),
            ])

# -----------------------------------------------------------------------------
# Tab 2: Batch portfolio scoring (rendered only when Batch tab is active)
# -----------------------------------------------------------------------------
if tab_batch.open:
    with tab_batch:
        last_eval = st.session_state.get("last_evaluation")
        eval_count = st.session_state.get("eval_count", 0)
        if last_eval is None:
            top_status_slot.markdown(
                build_status_banner_html(
                    "ready",
                    sample_state=sample_state,
                    current_inputs=current_inputs,
                ),
                unsafe_allow_html=True,
            )
        else:
            is_stale = current_inputs != last_eval["inputs"]
            top_status_slot.markdown(
                build_status_banner_html(
                    "stale" if is_stale else "success",
                    sample_state=sample_state,
                    current_inputs=current_inputs,
                    last_eval=last_eval,
                    eval_count=eval_count,
                ),
                unsafe_allow_html=True,
            )

        st.subheader("Batch Portfolio Scoring")
        st.write(
            f"Upload a CSV with the {len(RAW_REQUIRED_COLS)} raw credit columns, or "
            f"preprocessed rows containing all {len(EXPECTED_FEATURES)} model features."
        )

        template_exp = st.expander("Need a template?", on_change="rerun")
        if template_exp.open:
            with template_exp:
                st.download_button(
                    "Download CSV template",
                    data=get_template_csv_bytes(),
                    file_name="creditshield_template.csv",
                    mime="text/csv",
                )

        uploaded_file = st.file_uploader("Upload portfolio CSV", type=["csv"], key="batch_csv_uploader")

        if uploaded_file is not None:
            try:
                file_bytes = uploaded_file.getvalue()
                file_digest = hashlib.sha256(file_bytes).hexdigest()
                scored_df, invalid_row_count = score_portfolio(file_bytes)
            except ValueError as exc:  # Validation problems with a clear message
                st.error(str(exc))
            except Exception as exc:   # Unreadable or corrupt file
                st.error(f"The file could not be processed: {exc}")
            else:
                batch_meta = st.session_state.get("batch_scored_meta")
                if not batch_meta or batch_meta.get("digest") != file_digest:
                    batch_meta = {"digest": file_digest, "scored_at": datetime.now(timezone.utc)}
                    st.session_state["batch_scored_meta"] = batch_meta
                render_batch_results(
                    scored_df,
                    invalid_row_count,
                    scored_at=batch_meta["scored_at"],
                )

# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------
st.divider()
st.caption(
    "CreditShield is a decision-support tool. Predictions should be reviewed by a "
    "qualified underwriter before any credit action is taken."
)
