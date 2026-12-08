"""
CreditShield | Credit Risk Assessment & Default Prediction System
=================================================================
Explainable credit-default scoring (stacking ensemble + SHAP) with:
  * Single-applicant assessment with an explainable risk-driver chart
  * Batch portfolio scoring from CSV (vectorised, cached)
  * Responsive layout for mobile, tablet and desktop

Run locally:
    streamlit run app.py

Expected project layout:
    app.py
    models/champion_model.joblib
"""

from __future__ import annotations

import io
import os
import textwrap
import warnings
from dataclasses import dataclass

import joblib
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

# Raw input columns (UCI credit-card default schema).
PAY_STATUS_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
RAW_REQUIRED_COLS = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    *PAY_STATUS_COLS, *BILL_COLS, *PAY_AMT_COLS,
]

# Human-readable label -> model code.
GENDER_MAP = {"Male": 1, "Female": 2}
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
    "CURRENT_CREDIT_UTILIZATION": "Current Credit Utilization",
    "AVG_UTILIZATION": "Average Credit Utilization",
    "PAYMENT_BILL_RATIO": "6-Month Payment-to-Bill Ratio",
    "LIMIT_BAL": "Sanctioned Credit Limit",
    "BILL_AMT1": "Latest Statement Bill (Month 1)",
    "PAY_AMT1": "Latest Payment Amount (Month 1)",
    "PAY_AMT2": "Payment Amount (Month 2)",
    "PAY_AMT3": "Payment Amount (Month 3)",
    "AGE": "Applicant Age",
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
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=Inter:wght@400;500;600;700&display=swap');
:root{--ink:#0B1F33;--ink2:#34495E;--muted:#6B7C8F;--line:#E2E8EF;--bg:#F3F5F8;--card:#FFFFFF;--brand:#0F6B6B;
--hi:#C2413B;--mod:#C98308;--lo:#1F8A5B;
--sans:'Inter',system-ui,-apple-system,'Segoe UI',Roboto,Arial,sans-serif;
--serif:'Fraunces',Georgia,'Times New Roman',serif}

/* Typography. Selectors are prefixed with .stApp (and use !important) so they beat Streamlit's own font rules. */
.stApp{background:var(--bg);color:var(--ink)}
.stApp,.stApp p,.stApp label,.stApp li,.stApp input,.stApp textarea,.stApp button,
.stApp [data-baseweb="select"] div,.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stMarkdownContainer"] *,[data-baseweb="popover"] li{font-family:var(--sans)!important}
.stApp [data-testid="stMarkdownContainer"] h1,.stApp [data-testid="stMarkdownContainer"] h2,
.stApp [data-testid="stMarkdownContainer"] h3,.stApp [data-testid="stMarkdownContainer"] h4,
.stApp [data-testid="stMarkdownContainer"] .cs-serif{font-family:var(--serif)!important;color:var(--ink)}
.stApp [data-testid="stMarkdownContainer"] h3{font-size:clamp(1.15rem,1rem + .7vw,1.45rem)!important;font-weight:600!important;letter-spacing:-.01em}
.stApp [data-testid="stMarkdownContainer"] h4{font-size:1.02rem!important;font-weight:600!important}

/* Chrome: hide anchors, Deploy button, footer */
[data-testid="stHeaderActionElements"],[data-testid="stDeployButton"],[data-testid="stAppDeployButton"],.stAppDeployButton{display:none!important}
footer{visibility:hidden}
[data-testid="stHeader"]{background:transparent}
[data-testid="stMainBlockContainer"],.block-container{max-width:1240px;padding:1.5rem 2rem 6rem!important}
.stApp hr{border-color:var(--line)}

/* Columns wrap instead of squeezing inputs */
[data-testid="stHorizontalBlock"]{flex-wrap:wrap!important;row-gap:.75rem}
[data-testid="stColumn"],[data-testid="column"]{min-width:min(170px,100%)!important}

/* Hero */
.cs-hero{background:var(--ink);border-radius:18px;padding:clamp(1.1rem,2.5vw,1.8rem) clamp(1.1rem,3vw,2.2rem);
display:flex;flex-wrap:wrap;gap:1.1rem;align-items:center;justify-content:space-between;margin-bottom:1.4rem}
.cs-brand{display:flex;gap:.9rem;align-items:center}
.cs-shield{width:46px;height:46px;flex:none}
.stApp .cs-hero h1{margin:0!important;padding:0!important;color:#fff!important;font-size:clamp(1.4rem,1rem + 1.7vw,2.2rem)!important;
font-weight:600!important;letter-spacing:-.015em;line-height:1.15!important}
.stApp .cs-hero p{margin:.35rem 0 0!important;color:#A9BACB!important;font-size:.92rem}
.cs-chips{display:flex;flex-wrap:wrap;gap:.5rem}
.cs-chip{border:1px solid rgba(255,255,255,.2);border-radius:999px;padding:.3rem .8rem;font-size:.78rem;color:#D5E0EA;white-space:nowrap}

/* Cards, gauge, tiles */
.cs-card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:1.1rem 1.25rem}
.cs-gauge{text-align:center}
.cs-gauge svg{width:100%;max-width:340px;height:auto}
.cs-tier{display:inline-block;border-radius:999px;padding:.3rem .9rem;font-weight:600;font-size:.85rem;margin-top:.2rem}
.cs-tier.high{background:#FBE7E5;color:var(--hi)}.cs-tier.moderate{background:#FCEFD3;color:#8A5A00}.cs-tier.low{background:#E0F3E9;color:var(--lo)}
.cs-action{margin:.85rem 0 0;color:var(--ink2);font-size:.92rem;line-height:1.55;text-align:left}
.cs-note{margin:.6rem 0 0;color:var(--muted);font-size:.78rem}
.cs-tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:.75rem}
.cs-tile{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:.85rem 1rem}
.cs-tile .k{font-size:.78rem;color:var(--muted)}
.cs-tile .v{font-size:1.6rem;font-weight:600;line-height:1.2;margin-top:.2rem;font-variant-numeric:lining-nums tabular-nums}

/* Sidebar */
[data-testid="stSidebar"]{background:#fff;border-right:1px solid var(--line)}
.cs-side .cs-shield{width:32px;height:32px}
.cs-wordmark{font-size:1.3rem;font-weight:600}
.cs-kv{display:flex;justify-content:space-between;gap:.6rem;padding:.55rem 0;border-bottom:1px solid var(--line);font-size:.86rem}
.cs-kv span{color:var(--muted)}.cs-kv b{color:var(--ink);font-weight:600;text-align:right}
.cs-side-title{margin:1.4rem 0 .3rem;font-weight:600;font-size:.95rem;color:var(--ink)}
.cs-pol{display:flex;gap:.65rem;padding:.55rem 0;font-size:.84rem;line-height:1.5;color:var(--ink2)}
.cs-pol b{color:var(--ink)}.cs-pol .rng{color:var(--muted)}
.cs-dot{width:10px;height:10px;border-radius:50%;margin-top:.4rem;flex:none}

/* Tabs */
.stApp button[data-baseweb="tab"]{font-weight:600;padding:.5rem 1rem}
.stApp button[data-baseweb="tab"] p{color:var(--muted)}
.stApp button[data-baseweb="tab"][aria-selected="true"] p{color:var(--ink)}
.stApp [data-baseweb="tab-highlight"]{background:var(--brand)!important;height:3px!important}

/* Form + inputs */
[data-testid="stForm"]{background:#fff;border:1px solid var(--line);border-radius:16px;padding:1.4rem 1.4rem 1.1rem}
.stApp [data-testid="stWidgetLabel"] p{font-size:.82rem;font-weight:500;color:var(--ink2)}
.stApp [data-baseweb="input"],.stApp [data-baseweb="select"]>div{background:#fff!important;border:1px solid var(--line)!important;border-radius:10px!important}
.stApp [data-baseweb="base-input"]{background:transparent!important}
.stApp [data-baseweb="input"]:focus-within,.stApp [data-baseweb="select"]>div:focus-within{border-color:var(--brand)!important;box-shadow:0 0 0 3px rgba(15,107,107,.15)}

/* Buttons (>= 44px touch targets) */
.stApp .stButton>button,.stApp .stDownloadButton>button,.stApp [data-testid="stFormSubmitButton"]>button{
border-radius:10px;font-weight:600;min-height:2.75rem;background:#fff;color:var(--ink);border:1px solid var(--line);transition:all .15s}
.stApp .stButton>button:hover,.stApp .stDownloadButton>button:hover{border-color:var(--brand);color:var(--brand)}
.stApp [data-testid="stFormSubmitButton"]>button{background:var(--ink);border-color:var(--ink)}
.stApp [data-testid="stFormSubmitButton"]>button p{color:#fff!important}
.stApp [data-testid="stFormSubmitButton"]>button:hover{background:var(--brand);border-color:var(--brand)}

/* Dropdown menu: capped height so it fits BELOW the field instead of flipping upward */
[data-baseweb="popover"] [role="listbox"],[data-baseweb="popover"] ul,[data-testid="stSelectboxVirtualDropdown"]{
max-height:208px!important;overflow-y:auto!important}
[data-baseweb="popover"]>div{border-radius:12px;box-shadow:0 12px 32px rgba(11,31,51,.14)}
[data-baseweb="popover"] li:hover,[data-baseweb="popover"] li[aria-selected="true"]{background:#E4F2F1!important}

/* Images (SHAP chart) */
.stApp [data-testid="stImage"] img{border-radius:14px;border:1px solid var(--line)}

/* Phones */
@media (max-width:640px){
[data-testid="stMainBlockContainer"],.block-container{padding:.75rem .8rem 5rem!important}
.cs-hero{border-radius:14px}.cs-chips{display:none}
[data-testid="stForm"]{padding:.9rem}
.stApp button[data-baseweb="tab"]{padding:.4rem .7rem;font-size:.9rem}
/* 16px inputs stop iOS Safari from zooming on focus */
.stApp input,.stApp textarea,.stApp [data-baseweb="select"] div{font-size:16px!important}
}
</style>
"""

# Copy protection (CSS part): no text selection except inside input fields.
LOCK_CSS = """
<style>
.stApp,.stApp *{-webkit-user-select:none;user-select:none}
.stApp input,.stApp textarea{-webkit-user-select:text;user-select:text}
.stApp img,.stApp svg{-webkit-user-drag:none}
.stApp [data-testid="stElementContainer"]:has(iframe[srcdoc*="__csLocked"]){position:absolute;width:0;height:0;overflow:hidden}
</style>
"""

# Copy protection (JS part): block copy/cut/right-click/drag outside input fields.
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
  ['copy', 'cut', 'contextmenu', 'dragstart', 'selectstart'].forEach((ev) => doc.addEventListener(ev, block, true));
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
    '<path d="M24 4l16 6v12c0 10-7 18-16 22C15 40 8 32 8 22V10l16-6z" fill="#0F6B6B"/>'
    '<path d="M17 24l5 5 9-10" stroke="#fff" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/></svg>'
)

st.markdown(APP_CSS + (LOCK_CSS if DISABLE_COPY else ""), unsafe_allow_html=True)


def lock_page_content() -> None:
    """Attach the copy-protection listeners to the host page (zero-height iframe)."""
    script = LOCK_JS.replace("__BLOCK_PASTE__", "true" if BLOCK_PASTE_IN_INPUTS else "false")
    html = f"<script>{script}</script>"
    try:
        if hasattr(st, "iframe"):
            st.iframe(html, height=1)  # `st.components.v1.html` is deprecated
        else:
            components.html(html, height=0)  # Older Streamlit versions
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
# 6. Feature engineering (fully vectorised: works for 1 row or 1 million rows)
# =============================================================================
def engineer_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Derive all domain features from raw credit records."""
    df = raw.copy()
    limit_safe = df["LIMIT_BAL"].replace(0, 1)  # Avoid division by zero

    # Bill and payment aggregations
    df["TOTAL_BILL_AMT"] = df[BILL_COLS].sum(axis=1)
    df["AVG_BILL_AMT"] = df[BILL_COLS].mean(axis=1)
    df["MAX_BILL_AMT"] = df[BILL_COLS].max(axis=1)
    df["BILL_TREND"] = df["BILL_AMT1"] - df["BILL_AMT6"]

    df["TOTAL_PAY_AMT"] = df[PAY_AMT_COLS].sum(axis=1)
    df["AVG_PAY_AMT"] = df[PAY_AMT_COLS].mean(axis=1)
    df["MAX_PAY_AMT"] = df[PAY_AMT_COLS].max(axis=1)

    # Utilisation and payment ratios
    df["CURRENT_CREDIT_UTILIZATION"] = df["BILL_AMT1"] / limit_safe
    df["UTILIZATION_1"] = df["CURRENT_CREDIT_UTILIZATION"]
    df["AVG_UTILIZATION"] = df["AVG_BILL_AMT"] / limit_safe
    df["MAX_UTILIZATION"] = df["MAX_BILL_AMT"] / limit_safe

    df["PAYMENT_BILL_RATIO"] = df["TOTAL_PAY_AMT"] / (df["TOTAL_BILL_AMT"].abs() + 1.0)
    df["PAY_TO_BILL_RATIO"] = df["PAYMENT_BILL_RATIO"]
    df["PAY_RATIO_1"] = df["PAY_AMT1"] / (df["BILL_AMT1"].abs() + 1.0)

    # Delinquency metrics
    status = df[PAY_STATUS_COLS]
    df["DELAYED_MONTHS"] = (status > 0).sum(axis=1)
    df["DELAY_MONTHS_COUNT"] = df["DELAYED_MONTHS"]
    df["SEVERE_DELAY_COUNT"] = (status >= 2).sum(axis=1)
    df["MAX_DELAY_STATUS"] = status.max(axis=1)
    df["MAX_DELAY"] = df["MAX_DELAY_STATUS"]
    df["AVG_DELAY_STATUS"] = status.mean(axis=1)
    df["AVG_DELAY"] = df["AVG_DELAY_STATUS"]
    df["RECENT_VS_OLD_DELAY"] = df["PAY_0"] - df["PAY_6"]
    return df


def align_to_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Select and order columns exactly as the model expects (missing ones become 0)."""
    return df.reindex(columns=EXPECTED_FEATURES, fill_value=0.0).astype(float)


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


# =============================================================================
# 7. Batch scoring (cached by file content, so reruns are instant)
# =============================================================================
def prepare_batch_features(batch_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    Turn an uploaded table into a model-ready matrix.

    Accepts either preprocessed rows (all model features present) or raw credit
    records (all raw columns present). Returns the matrix and the number of rows
    that contained missing or non-numeric values (those values are treated as 0).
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

    features = numeric if is_preprocessed else engineer_features(numeric)
    return align_to_schema(features), invalid_rows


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
# 8. UI helpers
# =============================================================================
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


def apply_preset(name: str) -> None:
    """Button callback: write a sample profile into every input's session state."""
    p = PRESETS[name]
    st.session_state.update(
        limit_bal=p["limit_bal"], age=p["age"], gender=p["gender"],
        education=p["education"], marriage=p["marriage"],
    )
    for col, value in zip(PAY_STATUS_COLS, p["status"]):
        st.session_state[f"status_{col}"] = STATUS_LABEL_BY_VALUE[value]
    for i, (bill, paid) in enumerate(zip(p["bills"], p["payments"]), start=1):
        st.session_state[f"bill_{i}"] = float(bill)
        st.session_state[f"pay_amt_{i}"] = float(paid)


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
        '<svg viewBox="0 0 300 170" role="img" aria-label="Default probability gauge">'
        + "".join(arcs)
        + f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="11" fill="#fff" stroke="#0B1F33" stroke-width="4"/>'
        + f'<text class="cs-serif" x="150" y="132" text-anchor="middle" font-size="40" '
        f'font-weight="600" fill="#0B1F33">{prob:.1%}</text>'
        + '<text x="150" y="157" text-anchor="middle" font-size="12" fill="#6B7C8F">'
        "Predicted default probability</text></svg>"
    )


def render_decision_card(prob: float, tier: RiskTier) -> None:
    """Gauge + tier badge + recommended action in one card."""
    st.markdown(
        '<div class="cs-card cs-gauge">'
        f"{build_gauge_svg(prob)}"
        f'<div class="cs-tier {tier.level}">{tier.name}</div>'
        f'<p class="cs-action"><b>Recommended action:</b> {tier.action}</p>'
        f'<p class="cs-note">Decision cutoff {THRESHOLD:.0%} | Watchlist from {WATCHLIST_CUTOFF:.0%}</p>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_stat_tiles(items: list[tuple[str, str]]) -> None:
    """Responsive grid of label/value tiles (two per row on phones)."""
    tiles = "".join(
        f'<div class="cs-tile"><div class="k">{label}</div><div class="v cs-serif">{value}</div></div>'
        for label, value in items
    )
    st.markdown(f'<div class="cs-tiles">{tiles}</div>', unsafe_allow_html=True)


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


def render_shap_explanation(feature_df: pd.DataFrame) -> None:
    """Plot the top SHAP drivers of one applicant's default probability."""
    if explainer_model is None:
        st.info("The SHAP explainer model is not bundled in the model artifact.")
        return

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
    top = (
        pd.DataFrame({"Feature": labels, "Impact": values})
        .assign(Abs=lambda d: d["Impact"].abs())
        .nlargest(TOP_N_DRIVERS, "Abs")
        .iloc[::-1]  # Largest driver at the top of the chart
    )

    wrapped = [textwrap.fill(label, 26) for label in top["Feature"]]  # Mobile-friendly
    colors = [COLOR_RISK_UP if v > 0 else COLOR_RISK_DOWN for v in top["Impact"]]
    y_pos = np.arange(len(top))

    fig, ax = plt.subplots(figsize=(7, 4.6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.barh(y_pos, top["Impact"], color=colors, height=0.65)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(wrapped, fontsize=9, color="#111827")
    ax.axvline(0, color="#1f2937", linewidth=0.8)
    ax.set_xlabel("SHAP value (impact on default risk)", fontsize=9, color="#374151")
    ax.tick_params(axis="x", labelsize=8, colors="#374151")
    ax.set_title(
        f"Top {TOP_N_DRIVERS} risk drivers for this applicant",
        fontsize=11, fontweight="bold", loc="left", color="#111827",
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()

    st.pyplot(fig)  # Stretches to the container width by default
    plt.close(fig)  # Free memory: figures pile up across reruns otherwise
    st.caption("Red bars increase default risk; blue bars reduce it.")


def render_batch_results(scored: pd.DataFrame, invalid_rows: int) -> None:
    """Show summary metrics, distribution chart, preview table and download button."""
    total = len(scored)
    counts = scored["Risk_Classification"].value_counts().reindex(TIER_ORDER, fill_value=0)
    high = int(counts[TIER_HIGH.name])
    moderate = int(counts[TIER_MODERATE.name])

    st.caption(f"Loaded {total:,} records across {scored.shape[1] - 2} columns.")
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
    st.bar_chart(counts.rename("Accounts").to_frame())

    st.markdown(f"#### Top {PREVIEW_ROWS} highest-risk accounts")
    preview = scored.sort_values("Default_Probability", ascending=False).head(PREVIEW_ROWS)
    st.dataframe(
        preview,
        column_config={
            "Default_Probability": st.column_config.ProgressColumn(
                "Default probability", min_value=0.0, max_value=1.0, format="%.2f"
            )
        },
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
def policy_row(color: str, title: str, band: str, text: str) -> str:
    """One row of the risk policy list in the sidebar."""
    return (
        f'<div class="cs-pol"><span class="cs-dot" style="background:{color}"></span>'
        f'<div><b>{title}</b> <span class="rng">{band}</span><br>{text}</div></div>'
    )


with st.sidebar:
    st.markdown(
        '<div class="cs-side"><div class="cs-brand">'
        f'{SHIELD_SVG}<span class="cs-wordmark cs-serif">CreditShield</span></div>'
        '<div style="height:.9rem"></div>'
        f'<div class="cs-kv"><span>Architecture</span><b>{MODEL_ARCHITECTURE}</b></div>'
        f'<div class="cs-kv"><span>Decision threshold</span><b>{THRESHOLD:.0%}</b></div>'
        f'<div class="cs-kv"><span>Feature schema</span><b>{len(EXPECTED_FEATURES)} features</b></div>'
        '<p class="cs-side-title">Risk tier policy</p>'
        + policy_row("#C2413B", "High Risk", f"(&ge; {THRESHOLD:.0%})",
                     "Restrict credit limit and escalate for manual underwriting.")
        + policy_row("#E0A21B", "Moderate Watchlist", f"({WATCHLIST_CUTOFF:.0%} to &lt; {THRESHOLD:.0%})",
                     "Send an automated payment reminder before the due date.")
        + policy_row("#1F8A5B", "Low Risk", f"(&lt; {WATCHLIST_CUTOFF:.0%})",
                     "Maintain the standard credit facility.")
        + "</div>",
        unsafe_allow_html=True,
    )

# =============================================================================
# 10. Main page
# =============================================================================
render_hero()

tab_single, tab_batch = st.tabs(["Single Applicant", "Batch Portfolio"])

# -----------------------------------------------------------------------------
# Tab 1: Single applicant assessment
# -----------------------------------------------------------------------------
with tab_single:
    st.subheader("Applicant Profile & 6-Month Repayment History")

    # First visit: start with the low-risk sample profile.
    if "limit_bal" not in st.session_state:
        apply_preset("low")

    preset_cols = st.columns(2)
    preset_cols[0].button(
        "Load low-risk sample", on_click=apply_preset, args=("low",), **STRETCH
    )
    preset_cols[1].button(
        "Load high-risk sample", on_click=apply_preset, args=("high",), **STRETCH
    )

    with st.form("customer_form"):
        # 1. Demographics and credit line
        st.markdown("#### 1. Applicant & credit line")
        row1 = st.columns(3)
        limit_bal = row1[0].number_input(
            "Sanctioned credit limit", min_value=10_000, max_value=1_000_000,
            step=10_000, key="limit_bal",
        )
        age = row1[1].number_input(
            "Applicant age (years)", min_value=18, max_value=90, key="age"
        )
        gender_label = row1[2].selectbox("Gender", list(GENDER_MAP), key="gender")
        row2 = st.columns(2)
        edu_label = row2[0].selectbox(
            "Education level", list(EDUCATION_MAP), key="education"
        )
        marriage_label = row2[1].selectbox(
            "Marital status", list(MARRIAGE_MAP), key="marriage"
        )

        # 2. Repayment status per month
        st.markdown("#### 2. Repayment status (last 6 months)")
        pay_vals = {}
        for col, pay_key, month in zip(
            column_grid(len(PAY_STATUS_COLS)), PAY_STATUS_COLS, MONTH_LABELS
        ):
            choice = col.selectbox(month, STATUS_OPTIONS, key=f"status_{pay_key}")
            pay_vals[pay_key] = REPAYMENT_STATUS_MAP[choice]

        # 3. Statement bill amounts
        st.markdown("#### 3. Statement bill amounts (last 6 months)")
        bill_vals = {}
        for i, (col, month) in enumerate(
            zip(column_grid(len(BILL_COLS)), MONTH_LABELS), start=1
        ):
            bill_vals[f"BILL_AMT{i}"] = col.number_input(
                month, step=1000.0, format="%.0f", key=f"bill_{i}"
            )

        # 4. Previous payment amounts
        st.markdown("#### 4. Payments made (last 6 months)")
        pay_amt_vals = {}
        for i, (col, month) in enumerate(
            zip(column_grid(len(PAY_AMT_COLS)), MONTH_LABELS), start=1
        ):
            pay_amt_vals[f"PAY_AMT{i}"] = col.number_input(
                month, min_value=0.0, step=500.0, format="%.0f", key=f"pay_amt_{i}"
            )

        submitted = st.form_submit_button(
            "Evaluate default risk", type="primary", **STRETCH
        )

    if submitted:
        raw_record = {
            "LIMIT_BAL": limit_bal,
            "SEX": GENDER_MAP[gender_label],
            "EDUCATION": EDUCATION_MAP[edu_label],
            "MARRIAGE": MARRIAGE_MAP[marriage_label],
            "AGE": age,
            **pay_vals,
            **bill_vals,
            **pay_amt_vals,
        }
        engineered = engineer_features(pd.DataFrame([raw_record]))
        feature_df = align_to_schema(engineered)

        prob = float(champion_model.predict_proba(feature_df)[0, 1])
        tier = classify_risk(prob)
        snapshot = engineered.iloc[0]

        st.divider()
        col_decision, col_shap = st.columns([1, 1.45])

        with col_decision:
            st.subheader("Underwriting Decision")
            render_decision_card(prob, tier)

        with col_shap:
            st.subheader("Risk Drivers (SHAP)")
            render_shap_explanation(feature_df)

        st.subheader("Key Indicators")
        render_stat_tiles([
            ("Credit utilization", f"{snapshot['CURRENT_CREDIT_UTILIZATION']:.0%}"),
            ("Payment-to-bill ratio", f"{snapshot['PAYMENT_BILL_RATIO']:.2f}"),
            ("Delayed months (of 6)", f"{int(snapshot['DELAYED_MONTHS'])}"),
            ("Worst delay (months)", f"{max(int(snapshot['MAX_DELAY_STATUS']), 0)}"),
        ])

# -----------------------------------------------------------------------------
# Tab 2: Batch portfolio scoring
# -----------------------------------------------------------------------------
with tab_batch:
    st.subheader("Batch Portfolio Scoring")
    st.write(
        f"Upload a CSV with the {len(RAW_REQUIRED_COLS)} raw credit columns, or "
        f"preprocessed rows containing all {len(EXPECTED_FEATURES)} model features."
    )

    with st.expander("Need a template?"):
        template_df = pd.DataFrame(
            [preset_to_raw_record(PRESETS["low"]), preset_to_raw_record(PRESETS["high"])],
            columns=RAW_REQUIRED_COLS,
        )
        st.download_button(
            "Download CSV template",
            data=template_df.to_csv(index=False).encode("utf-8"),
            file_name="creditshield_template.csv",
            mime="text/csv",
        )

    uploaded_file = st.file_uploader("Upload portfolio CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            scored_df, invalid_row_count = score_portfolio(uploaded_file.getvalue())
        except ValueError as exc:  # Validation problems with a clear message
            st.error(str(exc))
        except Exception as exc:   # Unreadable or corrupt file
            st.error(f"The file could not be processed: {exc}")
        else:
            render_batch_results(scored_df, invalid_row_count)

# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------
st.divider()
st.caption(
    "CreditShield is a decision-support tool. Predictions should be reviewed by a "
    "qualified underwriter before any credit action is taken."
)
