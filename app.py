"""
Smart Loan Predictor - Streamlit application.

Run from the project folder (after `python train.py`):
    streamlit run app.py

Target encoding used by the model (LabelEncoder, alphabetical): Approved = 0, Rejected = 1
"""
import json
from pathlib import Path

import dice_ml
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
from dice_ml import Dice

# =====================================================================
#                           CONSTANTS
# =====================================================================
BASE_DIR = Path(__file__).resolve().parent

APPROVED = 0   # encoded target value for "Approved"
REJECTED = 1   # encoded target value for "Rejected"

REQUIRED_FILES = ["model.pkl", "encoders.pkl", "columns.pkl", "dice_data.pkl"]
RANGES_FILE = "feature_ranges.json"

# Features exactly as used in train.py (the order itself comes from columns.pkl)
EXPECTED_FEATURES = [
    "no_of_dependents", "education", "self_employed", "income_annum", "loan_amount",
    "loan_term", "cibil_score", "residential_assets_value", "commercial_assets_value",
    "luxury_assets_value", "bank_asset_value",
]
NUMERIC_FEATURES = [
    "no_of_dependents", "income_annum", "loan_amount", "loan_term", "cibil_score",
    "residential_assets_value", "commercial_assets_value", "luxury_assets_value",
    "bank_asset_value",
]
RUPEE_FEATURES = [
    "income_annum", "loan_amount", "residential_assets_value", "commercial_assets_value",
    "luxury_assets_value", "bank_asset_value",
]
# Dependents, education and self-employment are NOT actionable, so DiCE never varies them
ACTIONABLE_FEATURES = [
    "income_annum", "loan_amount", "loan_term", "cibil_score",
    "residential_assets_value", "commercial_assets_value",
    "luxury_assets_value", "bank_asset_value",
]

EDUCATION_OPTIONS = ["Graduate", "Not Graduate"]
SELF_EMPLOYED_OPTIONS = ["Yes", "No"]

FEATURE_LABELS = {
    "no_of_dependents": "Number of Dependents",
    "education": "Education",
    "self_employed": "Self Employed",
    "income_annum": "Annual Income",
    "loan_amount": "Loan Amount",
    "loan_term": "Loan Term",
    "cibil_score": "CIBIL Score",
    "residential_assets_value": "Residential Assets",
    "commercial_assets_value": "Commercial Assets",
    "luxury_assets_value": "Luxury Assets",
    "bank_asset_value": "Bank Assets",
}
FEATURE_HINTS = {
    "income_annum": "Your annual income, in rupees.",
    "loan_amount": "The loan amount you are requesting, in rupees.",
    "loan_term": "The repayment period, in years.",
    "cibil_score": "Credit score on a 300-900 scale.",
    "residential_assets_value": "Value of residential properties owned.",
    "commercial_assets_value": "Value of commercial properties owned.",
    "luxury_assets_value": "Value of luxury items (cars, jewellery, etc.).",
    "bank_asset_value": "Total savings and investments held in banks.",
}

# Starting values for the input widgets (clipped into the training-data range below)
DEFAULT_INPUTS = {
    "no_of_dependents": 1,
    "income_annum": 500000,
    "loan_amount": 500000,
    "loan_term": 12,
    "cibil_score": 700,
    "residential_assets_value": 100000,
    "commercial_assets_value": 50000,
    "luxury_assets_value": 20000,
    "bank_asset_value": 100000,
}

NEGLIGIBLE_SHAP = 0.01   # contributions smaller than this (probability units) are not shown as factors
MAX_FACTORS = 3
TOTAL_CFS = 3            # number of counterfactual options requested from DiCE
DICE_SAMPLE_SIZE = 5000
DICE_SEEDS = (42, 7, 2024, 99)   # extra seeds are only tried if fewer than 3 valid options are found


# =====================================================================
#                           HELPER FUNCTIONS
# =====================================================================
def format_inr(value):
    """Format a number in the Indian digit-grouping style, e.g. 9900000 -> ₹99,00,000."""
    n = int(round(float(value)))
    sign = "-" if n < 0 else ""
    digits = str(abs(n))
    if len(digits) <= 3:
        return f"{sign}₹{digits}"
    head, tail = digits[:-3], digits[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return f"{sign}₹{','.join(groups)},{tail}"


def format_value(feature, value):
    """Human-readable value for a feature (rupees, years or plain number)."""
    if feature in RUPEE_FEATURES:
        return format_inr(value)
    if feature == "loan_term":
        years = int(round(float(value)))
        return f"{years} year" if years == 1 else f"{years} years"
    return str(int(round(float(value))))


def default_in_range(default, low, high):
    """Make sure a widget default always lies inside [low, high]."""
    return int(min(max(default, low), high))


def derive_ranges(df):
    """Fallback: compute min / max / step per numeric feature straight from dice_data.pkl."""
    ranges = {}
    for col in NUMERIC_FEATURES:
        values = df[col].astype("int64").to_numpy()
        ranges[col] = {
            "min": int(values.min()),
            "max": int(values.max()),
            "step": int(np.gcd.reduce(values)) or 1,
        }
    return ranges


def artifact_signature():
    """Modification times of the artifacts - lets the cache refresh automatically after retraining."""
    names = REQUIRED_FILES + [RANGES_FILE]
    return tuple(
        (BASE_DIR / n).stat().st_mtime_ns if (BASE_DIR / n).exists() else None for n in names
    )


@st.cache_resource(show_spinner=False)
def load_artifacts(signature):
    """Load and validate every artifact produced by train.py."""
    model = joblib.load(BASE_DIR / "model.pkl")
    encoders = joblib.load(BASE_DIR / "encoders.pkl")
    columns = list(joblib.load(BASE_DIR / "columns.pkl"))
    dice_data = joblib.load(BASE_DIR / "dice_data.pkl")

    if sorted(columns) != sorted(EXPECTED_FEATURES):
        raise ValueError(
            f"columns.pkl does not match the expected features. Found: {columns}. "
            "Please re-run `python train.py`."
        )
    for key in ("education", "self_employed", "target"):
        if key not in encoders:
            raise ValueError(f"encoders.pkl is missing the '{key}' encoder. Please re-run `python train.py`.")

    target_map = {
        str(c): int(code)
        for c, code in zip(encoders["target"].classes_, encoders["target"].transform(encoders["target"].classes_))
    }
    if target_map != {"Approved": APPROVED, "Rejected": REJECTED}:
        raise ValueError(f"Unexpected target encoding {target_map}; expected Approved=0, Rejected=1.")
    if not set(EDUCATION_OPTIONS) <= set(encoders["education"].classes_):
        raise ValueError("Education options do not match the saved encoder classes.")
    if not set(SELF_EMPLOYED_OPTIONS) <= set(encoders["self_employed"].classes_):
        raise ValueError("Self-employed options do not match the saved encoder classes.")
    if list(model.classes_) != [APPROVED, REJECTED]:
        raise ValueError(f"Unexpected model classes {list(model.classes_)}; expected [0, 1].")

    dice_data = dice_data.copy()
    dice_data["loan_status"] = dice_data["loan_status"].astype(int)

    ranges_path = BASE_DIR / RANGES_FILE
    if ranges_path.exists():
        with open(ranges_path, "r", encoding="utf-8") as f:
            ranges = json.load(f)
        if not all(col in ranges for col in NUMERIC_FEATURES):
            ranges = derive_ranges(dice_data)
    else:
        ranges = derive_ranges(dice_data)
    ranges = {k: {"min": int(v["min"]), "max": int(v["max"]), "step": int(v.get("step", 1))} for k, v in ranges.items()}

    return {
        "model": model,
        "encoders": encoders,
        "columns": columns,
        "dice_data": dice_data,
        "ranges": ranges,
    }


@st.cache_resource(show_spinner=False)
def get_shap_explainer(_model, signature):
    return shap.TreeExplainer(_model)


@st.cache_resource(show_spinner=False)
def get_dice_explainer(_model, _dice_data, signature):
    data = dice_ml.Data(
        dataframe=_dice_data.copy(),
        continuous_features=NUMERIC_FEATURES,
        outcome_name="loan_status",
    )
    dice_model = dice_ml.Model(model=_model, backend="sklearn")
    return Dice(data, dice_model, method="random")


def validate_inputs(values, ranges, education, self_employed):
    """Return a list of problems with the user input (empty list = valid)."""
    problems = []
    for feature in NUMERIC_FEATURES:
        label = FEATURE_LABELS[feature]
        value = values.get(feature)
        if value is None or (isinstance(value, float) and np.isnan(value)):
            problems.append(f"{label} is missing.")
            continue
        low, high = ranges[feature]["min"], ranges[feature]["max"]
        if not (low <= value <= high):
            problems.append(
                f"{label} must be between {format_value(feature, low)} and {format_value(feature, high)} "
                "(the range of the training data)."
            )
    if education not in EDUCATION_OPTIONS:
        problems.append("Please select a valid education option.")
    if self_employed not in SELF_EMPLOYED_OPTIONS:
        problems.append("Please select a valid self-employed option.")
    return problems


def build_input_frame(values, education, self_employed, encoders, columns):
    """One-row DataFrame with the training encoders applied and the exact training column order."""
    row = {feature: int(values[feature]) for feature in NUMERIC_FEATURES}
    row["education"] = int(encoders["education"].transform([education])[0])
    row["self_employed"] = int(encoders["self_employed"].transform([self_employed])[0])
    return pd.DataFrame([row])[columns]


def approval_shap_values(explainer, model, input_data):
    """
    SHAP values for the APPROVED class (encoded 0) of a single row.
    Positive value -> pushes the prediction toward Approved, negative -> toward Rejected.
    The result is cross-checked against the model's own Approved probability.
    """
    n_feat = input_data.shape[1]
    classes = list(model.classes_)
    n_classes = len(classes)
    cls_idx = classes.index(APPROVED)

    raw = explainer.shap_values(input_data)
    if isinstance(raw, list):                       # older SHAP: list with one array per class
        values = np.asarray(raw[cls_idx])[0]
    else:
        arr = np.asarray(raw)
        if arr.shape == (1, n_feat, n_classes):     # newer SHAP: (samples, features, classes)
            values = arr[0, :, cls_idx]
        elif arr.shape == (n_classes, 1, n_feat):   # (classes, samples, features)
            values = arr[cls_idx, 0, :]
        else:
            raise ValueError(f"Unexpected SHAP output shape {arr.shape}; cannot identify the Approved class.")
    values = np.asarray(values, dtype=float).flatten()
    if values.shape[0] != n_feat:
        raise ValueError(f"SHAP value count ({values.shape[0]}) does not match feature count ({n_feat}).")

    # Sanity check: base value + sum(SHAP) must equal the Approved-class probability
    base = float(np.atleast_1d(explainer.expected_value)[cls_idx])
    prob_approved = float(model.predict_proba(input_data)[0][cls_idx])
    if abs(base + values.sum() - prob_approved) > 1e-3:
        raise ValueError("SHAP values do not reconcile with the Approved-class probability.")
    return values


def split_factors(shap_df):
    """Top positive / negative factors. Dependents stay in the model and chart but not in these cards."""
    display_df = shap_df[shap_df["Feature"] != "no_of_dependents"]
    helps = display_df[display_df["SHAP"] >= NEGLIGIBLE_SHAP].sort_values("SHAP", ascending=False).head(MAX_FACTORS)
    hurts = display_df[display_df["SHAP"] <= -NEGLIGIBLE_SHAP].sort_values("SHAP", ascending=True).head(MAX_FACTORS)
    return helps, hurts


def refine_counterfactual(cf_row, original, model, columns, ranges):
    """
    Turn one raw DiCE row into a clean, verified recommendation:
      1. snap values to the granularity seen in the data and clip them to the observed min / max,
      2. drop it unless the model still predicts Approved,
      3. revert any change that is not needed (smallest relative changes first) so the advice stays minimal.
    Returns {feature: (original_value, suggested_value)} or None.
    """
    def snap(feature, value):
        step = ranges[feature]["step"] if feature in RUPEE_FEATURES else 1
        value = int(round(float(value) / step) * step)
        return int(min(max(value, ranges[feature]["min"]), ranges[feature]["max"]))

    def is_approved(candidate):
        frame = pd.DataFrame([candidate])[columns]
        return int(model.predict(frame)[0]) == APPROVED

    candidate = {col: int(original[col]) for col in columns}
    for feature in ACTIONABLE_FEATURES:
        candidate[feature] = snap(feature, cf_row[feature])

    if not is_approved(candidate):
        return None

    changed = [f for f in ACTIONABLE_FEATURES if candidate[f] != int(original[f])]
    changed.sort(
        key=lambda f: abs(candidate[f] - int(original[f])) / max(ranges[f]["max"] - ranges[f]["min"], 1)
    )
    for feature in changed:
        trial = dict(candidate)
        trial[feature] = int(original[feature])
        if is_approved(trial):
            candidate = trial

    changes = {
        f: (int(original[f]), candidate[f])
        for f in ACTIONABLE_FEATURES
        if candidate[f] != int(original[f])
    }
    return changes or None


def generate_counterfactual_options(dice_exp, model, columns, input_data, ranges):
    """
    Up to TOTAL_CFS distinct, model-verified counterfactual options that flip the prediction to Approved.
    Permitted ranges come from the training data; dependents / education / self-employment are never varied.
    Returns (options, last_error_message).
    """
    original = input_data.iloc[0]
    permitted_range = {f: [ranges[f]["min"], ranges[f]["max"]] for f in ACTIONABLE_FEATURES}

    options, seen, last_error = [], set(), None
    for seed in DICE_SEEDS:
        if len(options) >= TOTAL_CFS:
            break
        try:
            cf = dice_exp.generate_counterfactuals(
                input_data,
                total_CFs=TOTAL_CFS,
                desired_class=APPROVED,
                features_to_vary=ACTIONABLE_FEATURES,
                permitted_range=permitted_range,
                posthoc_sparsity_param=None,   # sparsity is handled in refine_counterfactual (fast + verified)
                sample_size=DICE_SAMPLE_SIZE,
                random_seed=seed,
            )
        except Exception as exc:  # DiCE could not produce counterfactuals for this seed
            last_error = str(exc)
            continue

        for example in getattr(cf, "cf_examples_list", None) or []:
            cf_df = getattr(example, "final_cfs_df", None)
            if cf_df is None or cf_df.empty:
                continue
            for _, cf_row in cf_df.iterrows():
                changes = refine_counterfactual(cf_row, original, model, columns, ranges)
                if changes is None:
                    continue
                key = tuple(sorted(changes.items()))
                if key in seen:
                    continue
                seen.add(key)
                options.append(changes)
                if len(options) >= TOTAL_CFS:
                    break
    return options[:TOTAL_CFS], last_error


def recommendation_card(feature, old, new):
    """HTML for one recommended change (kept flush-left so Markdown does not treat it as code)."""
    direction = "Increase" if new > old else "Decrease"
    sign = "+" if new > old else "-"
    delta = format_value(feature, abs(new - old))
    return (
        '<div class="rec-card">'
        f"<strong>{direction} {FEATURE_LABELS[feature]}</strong><br>"
        '<span style="color: #6b7280;">From </span>'
        f'<span style="color: #ef4444; font-weight: bold;">{format_value(feature, old)}</span>'
        '<span style="color: #6b7280;"> → </span>'
        f'<span style="color: #10b981; font-weight: bold;">{format_value(feature, new)}</span>'
        f'<span style="color: #6b7280;"> ({sign}{delta})</span>'
        f'<br><small style="color: #6b7280;">{FEATURE_HINTS[feature]}</small>'
        "</div>"
    )


def factor_card(feature, good):
    css = "factor-good" if good else "factor-bad"
    colour = "#059669" if good else "#dc2626"
    text = "Working in your favour" if good else "Working against you"
    return (
        f'<div class="factor-card {css}">'
        f"<strong>{FEATURE_LABELS[feature]}</strong><br>"
        f'<small style="color: {colour};">{text}</small>'
        "</div>"
    )


def render_result_banner(result):
    if result == APPROVED:
        st.markdown("""
<div class="result-banner result-approved">
<h2>LOAN APPROVED!</h2>
<p>The model predicts that this application would be approved.</p>
</div>
""", unsafe_allow_html=True)
    else:
        st.markdown("""
<div class="result-banner result-rejected">
<h2>LOAN REJECTED</h2>
<p>The model predicts that this application would be rejected.</p>
</div>
""", unsafe_allow_html=True)


def render_shap_section(model, input_data, signature):
    st.markdown("---")
    st.markdown("### Why This Decision?")
    st.markdown("*AI-powered analysis of your application factors*")

    try:
        explainer = get_shap_explainer(model, signature)
        values = approval_shap_values(explainer, model, input_data)

        shap_df = pd.DataFrame({"Feature": input_data.columns.tolist(), "SHAP": values})
        shap_df = shap_df.sort_values(by="SHAP", key=abs, ascending=False)
        helps, hurts = split_factors(shap_df)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Positive Factors")
            if helps.empty:
                st.info("No strong positive factors found.")
            else:
                for _, row in helps.iterrows():
                    st.markdown(factor_card(row["Feature"], True), unsafe_allow_html=True)
        with col2:
            st.markdown("#### Negative Factors")
            if hurts.empty:
                st.info("No strong negative factors found.")
            else:
                for _, row in hurts.iterrows():
                    st.markdown(factor_card(row["Feature"], False), unsafe_allow_html=True)

        st.markdown("#### Feature Impact Analysis")
        st.caption(
            "SHAP values for the Approved class: positive bars push the prediction toward approval, "
            "negative bars push it toward rejection. Very small contributions are not listed as factors."
        )
        chart_df = pd.DataFrame(
            {"Impact toward approval": shap_df["SHAP"].to_numpy()},
            index=shap_df["Feature"].map(FEATURE_LABELS),
        )
        try:
            st.bar_chart(chart_df)
        except Exception as chart_exc:   # a chart problem must not hide the factor cards above
            st.warning(f"The impact chart could not be drawn: {chart_exc}")
            st.dataframe(chart_df)

    except Exception as exc:
        st.error(f"Explanation could not be generated: {exc}")


def render_dice_section(model, columns, dice_data, ranges, input_data, result, signature):
    st.markdown("---")
    st.markdown("### How to Improve Approval Chances")

    if result != REJECTED:
        st.markdown("""
<div class="info-box">
<strong>Great Profile!</strong><br>
The model predicts approval for this profile. These habits are generally associated with stronger applications:
<ul>
<li>Keep your CIBIL score healthy</li>
<li>Maintain healthy savings in bank assets</li>
<li>Keep the loan amount low relative to your income</li>
</ul>
</div>
""", unsafe_allow_html=True)
        return

    try:
        with st.spinner("Searching for what-if scenarios..."):
            dice_exp = get_dice_explainer(model, dice_data, signature)
            options, last_error = generate_counterfactual_options(dice_exp, model, columns, input_data, ranges)

        if not options:
            st.warning(
                "No valid what-if scenario was found within the value ranges seen in the training data. "
                "You can still experiment by changing the inputs above, for example a higher CIBIL score, "
                "a lower loan amount or a higher income, and analysing again."
            )
            if last_error:
                st.caption(f"Details: {last_error}")
            return

        st.markdown("#### Actionable Recommendations")
        st.markdown(
            f"*Based on AI-generated counterfactual analysis: {len(options)} alternative "
            f"scenario{'s' if len(options) != 1 else ''} that the model predicts would be approved*"
        )
        for number, changes in enumerate(options, start=1):
            count = len(changes)
            st.markdown(f"**Option {number}** &nbsp;·&nbsp; {count} change{'s' if count != 1 else ''}")
            for feature, (old, new) in changes.items():
                st.markdown(recommendation_card(feature, old, new), unsafe_allow_html=True)

        st.info(
            "These are model-generated what-if suggestions, not financial advice and not a guarantee of a real "
            "bank's lending decision. Suggested values stay within the ranges found in the training data; "
            "number of dependents, education and employment type are never changed."
        )

    except Exception as exc:
        st.error(f"Recommendations could not be generated: {exc}")
        st.info("**Quick Tips:**\n- A higher CIBIL score may help\n- A lower loan amount relative to income may help\n- Higher asset values may help")


# =====================================================================
#                           PAGE CONFIG
# =====================================================================
st.set_page_config(
    page_title="Loan Predictor Pro",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =====================================================================
#                           UI THEME (CSS ONLY)
# =====================================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&display=swap');

    :root {
        --navy: #0a1f44;
        --navy-2: #13306b;
        --blue: #1d4ed8;
        --gold: #c9a227;
        --gold-soft: #f5e6a8;
        --bg: #f3f6fb;
        --card: #ffffff;
        --text: #0f172a;
        --muted: #64748b;
        --green: #059669;
        --red: #dc2626;
        --border: #e2e8f0;
    }

    /* ---------- Global ---------- */
    html, body, [class*="css"], .stApp, .stMarkdown, p, label, span, div {
        font-family: 'Inter', sans-serif;
    }
    html { font-size: 18px; }

    .stApp {
        background: linear-gradient(180deg, #eaf0fb 0%, #f7f9fc 40%, #eef2f9 100%);
        color: var(--text);
    }

    /* Full-page width */
    .block-container {
        max-width: 100% !important;
        padding: 0 4rem 3rem 4rem !important;
    }

    /* Hide default Streamlit chrome */
    #MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }

    /* ---------- Utility bar ---------- */
    .utility-bar {
        display:flex; justify-content:space-between; align-items:center;
        background:#06142e; margin:0 -4rem; padding:0.55rem 4rem;
        font-size:0.85rem; color:#9fb0d3; letter-spacing:.3px;
    }
    .utility-bar span { margin-right:1.8rem; cursor:pointer; transition:color .2s ease; }
    .utility-bar span:hover { color:#fff; }
    .utility-right span { margin:0 0 0 1.8rem; }

    /* ---------- Main navigation ---------- */
    .navbar {
        display:flex; align-items:center; justify-content:space-between;
        background:#ffffff; margin:0 -4rem; padding:1rem 4rem;
        border-bottom:1px solid var(--border); box-shadow:0 2px 12px rgba(10,31,68,0.08);
    }
    .nav-brand { display:flex; align-items:center; gap:1rem; }
    .nav-logo {
        width:50px; height:50px; background:var(--navy); border-radius:6px;
        display:flex; align-items:center; justify-content:center; color:#fff;
        font-family:'Playfair Display', serif; font-weight:700; font-size:1.35rem;
        border-bottom:4px solid var(--gold); letter-spacing:1px;
    }
    .nav-title { font-family:'Playfair Display', serif; font-size:1.55rem; font-weight:700; color:var(--navy); letter-spacing:.4px; line-height:1.1; }
    .nav-sub { font-size:0.75rem; color:var(--muted); letter-spacing:2.5px; text-transform:uppercase; margin-top:4px; }
    .nav-links { display:flex; gap:2.6rem; }
    .nav-links span {
        color:var(--navy); font-size:1.02rem; font-weight:600; cursor:pointer;
        padding:0.4rem 0; border-bottom:3px solid transparent; transition:all .25s ease;
    }
    .nav-links span.active, .nav-links span:hover { color:var(--blue); border-bottom:3px solid var(--gold); }
    .nav-cta {
        background:var(--navy); color:#fff; padding:0.7rem 1.7rem; border-radius:6px;
        font-weight:600; font-size:1rem; letter-spacing:.3px; cursor:pointer; transition:all .25s ease;
    }
    .nav-cta:hover { background:var(--blue); }

    .breadcrumb {
        background:#eef2f9; margin:0 -4rem; padding:0.75rem 4rem;
        font-size:0.92rem; color:var(--muted); border-bottom:1px solid var(--border);
    }
    .breadcrumb b { color:var(--navy); }

    /* ---------- Hero ---------- */
    .main-header {
        position:relative; overflow:hidden;
        background: linear-gradient(105deg, #071a3d 0%, #0d2a5e 60%, #143a80 100%);
        margin:0 -4rem 2.2rem -4rem; padding:3.6rem 4rem; color:#fff;
        border-bottom:4px solid var(--gold);
    }
    .main-header::before {
        content:""; position:absolute; inset:0;
        background: repeating-linear-gradient(135deg, rgba(255,255,255,0.035) 0, rgba(255,255,255,0.035) 1px, transparent 1px, transparent 22px);
    }
    .hero-inner { position:relative; z-index:2; display:flex; justify-content:space-between; align-items:center; gap:3rem; flex-wrap:wrap; }
    .hero-left { flex:1 1 520px; max-width:780px; }
    .hero-eyebrow {
        color:var(--gold-soft); letter-spacing:3px; font-size:0.85rem; font-weight:600;
        text-transform:uppercase; padding-left:0.9rem; border-left:3px solid var(--gold);
    }
    .main-header .hero-title {
        font-family:'Playfair Display', serif; font-size:3.3rem; font-weight:700;
        margin:1rem 0; line-height:1.15; color:#ffffff !important;
    }
    .hero-sub { font-size:1.2rem; color:#cbd7f0; margin:0; line-height:1.6; }
    .hero-panel {
        flex:0 1 420px; background:#ffffff; border-radius:8px; padding:1.5rem 1.8rem;
        color:var(--text); box-shadow:0 18px 40px rgba(0,0,0,0.3); border-top:4px solid var(--gold);
    }
    .panel-title { font-size:1rem; font-weight:800; color:var(--navy); text-transform:uppercase; letter-spacing:1.5px; margin-bottom:0.4rem; }
    .panel-row {
        display:flex; justify-content:space-between; align-items:center;
        padding:0.9rem 0; border-bottom:1px solid var(--border); font-size:1.05rem; transition:padding .2s ease;
    }
    .panel-row:last-child { border-bottom:none; }
    .panel-row:hover { padding-left:0.5rem; }
    .panel-row span { color:var(--muted); }
    .panel-row b { color:var(--navy); }

    /* ---------- Section headers ---------- */
    .section-head { display:flex; align-items:center; gap:1rem; margin: 1.6rem 0 1rem 0; }
    .section-icon {
        width:52px; height:52px; border-radius:14px; display:flex; align-items:center; justify-content:center;
        background: linear-gradient(135deg, var(--navy), var(--blue)); font-size:1.15rem; font-weight:800; color:#fff; letter-spacing:1px;
        box-shadow: 0 6px 16px rgba(29,78,216,0.3);
    }
    .section-title { font-size:1.7rem; font-weight:800; color: var(--navy); margin:0; }
    .section-sub { font-size:1rem; color: var(--muted); margin:0; }

    /* ---------- Cards ---------- */
    .card {
        background: var(--card); padding: 1.5rem; border-radius: 16px;
        box-shadow: 0 4px 18px rgba(15,23,42,0.08); margin-bottom: 1rem; border:1px solid var(--border);
    }
    .metric-card {
        background: linear-gradient(135deg, var(--navy), var(--navy-2));
        padding: 1rem; border-radius: 12px; color: white; text-align: center; margin: 0.5rem 0;
    }

    /* ---------- Tabs ---------- */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.6rem; background-color: #e4eaf6; border-radius: 14px; padding: 0.5rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px; padding: 0.85rem 1.8rem; font-weight: 600; font-size: 1.1rem;
        color: var(--navy); transition: all .25s ease; height:auto;
    }
    .stTabs [data-baseweb="tab"]:hover { background: rgba(29,78,216,0.10); }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, var(--navy), var(--blue)) !important; color:#fff !important;
        box-shadow: 0 6px 14px rgba(29,78,216,0.35);
    }
    .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }
    .stTabs [data-baseweb="tab-panel"] {
        background: var(--card); border-radius: 16px; padding: 2rem 2rem 1.2rem 2rem; margin-top: 1rem;
        box-shadow: 0 6px 22px rgba(15,23,42,0.08); border:1px solid var(--border);
    }

    /* ---------- Inputs ---------- */
    .stNumberInput label p, .stSelectbox label p {
        font-size: 1.05rem !important; font-weight: 600 !important; color: var(--navy) !important;
    }
    .stNumberInput input {
        font-size: 1.2rem !important; font-weight: 600; color: var(--text) !important; padding: 0.7rem 0.9rem !important;
    }
    .stNumberInput > div > div, .stSelectbox > div > div {
        border-radius: 10px !important; border: 1.5px solid var(--border) !important;
        background:#fbfcff !important; transition: all .2s ease;
    }
    .stNumberInput > div > div:hover, .stSelectbox > div > div:hover { border-color: var(--blue) !important; }
    .stNumberInput > div > div:focus-within, .stSelectbox > div > div:focus-within {
        border-color: var(--blue) !important; box-shadow: 0 0 0 3px rgba(29,78,216,0.18);
    }
    .stSelectbox div[data-baseweb="select"] > div { font-size: 1.15rem; min-height: 3rem; }

    /* ---------- Live metrics ---------- */
    [data-testid="stMetric"] {
        background: var(--card); border:1px solid var(--border); border-left:5px solid var(--gold);
        padding: 1.1rem 1.4rem; border-radius: 14px; box-shadow: 0 4px 14px rgba(15,23,42,0.07);
        transition: transform .25s ease, box-shadow .25s ease;
    }
    [data-testid="stMetric"]:hover { transform: translateY(-4px); box-shadow: 0 10px 24px rgba(15,23,42,0.14); }
    [data-testid="stMetricLabel"] p { font-size: 1rem !important; color: var(--muted) !important; font-weight:600; }
    [data-testid="stMetricValue"] { font-size: 1.9rem !important; color: var(--navy) !important; font-weight:800; }

    /* ---------- Button ---------- */
    .stButton > button {
        background: linear-gradient(135deg, var(--gold) 0%, #e3bf45 100%);
        color: var(--navy); border: none; padding: 1rem 2rem; font-size: 1.3rem; font-weight: 800;
        border-radius: 14px; transition: all 0.3s ease; width: 100%; letter-spacing: .5px;
        box-shadow: 0 8px 22px rgba(201,162,39,0.45);
    }
    .stButton > button:hover {
        transform: translateY(-3px) scale(1.01); box-shadow: 0 14px 30px rgba(201,162,39,0.55);
        background: linear-gradient(135deg, #e3bf45 0%, var(--gold) 100%); color: var(--navy); border:none;
    }
    .stButton > button:active { transform: translateY(0) scale(0.99); }

    /* ---------- Alerts ---------- */
    .stAlert { border-radius: 12px; border-left: 4px solid; font-size: 1.05rem; }

    /* ---------- Result banners ---------- */
    .result-banner {
        padding: 2.6rem 2rem; border-radius: 20px; text-align: center; margin: 1.5rem 0;
        color:#fff; animation: popIn .7s cubic-bezier(.2,.9,.3,1.2);
        box-shadow: 0 16px 40px rgba(0,0,0,0.22);
    }
    .result-banner h2 { color:#fff; margin:0; font-size:2.6rem; font-weight:800; }
    .result-banner p { color:#fff; margin:0.7rem 0 0 0; font-size:1.25rem; opacity:.95; }
    .result-approved { background: linear-gradient(135deg, #047857 0%, #10b981 100%); }
    .result-rejected { background: linear-gradient(135deg, #b91c1c 0%, #ef4444 100%); }
    @keyframes popIn {
        0% { opacity:0; transform: scale(.85) translateY(20px); }
        100% { opacity:1; transform: scale(1) translateY(0); }
    }
    @keyframes slideUp {
        0% { opacity:0; transform: translateY(18px); }
        100% { opacity:1; transform: translateY(0); }
    }

    /* ---------- Factor + recommendation cards ---------- */
    .factor-card {
        padding: 1.1rem 1.3rem; border-radius: 12px; margin: 0.7rem 0;
        font-size: 1.15rem; animation: slideUp .6s ease both; transition: transform .25s ease, box-shadow .25s ease;
        box-shadow: 0 3px 10px rgba(15,23,42,0.06);
    }
    .factor-card:hover { transform: translateX(6px); box-shadow: 0 8px 20px rgba(15,23,42,0.12); }
    .factor-card small { font-size: 0.95rem !important; }
    .factor-good { background:#f0fdf4; border-left:6px solid #10b981; }
    .factor-bad  { background:#fef2f2; border-left:6px solid #ef4444; }

    .rec-card {
        background:#ffffff; padding:1.3rem 1.5rem; border-radius:14px; margin:0.9rem 0;
        border-left:6px solid var(--blue); font-size:1.15rem; border-top:1px solid var(--border);
        border-right:1px solid var(--border); border-bottom:1px solid var(--border);
        box-shadow: 0 4px 14px rgba(15,23,42,0.08); animation: slideUp .6s ease both;
        transition: transform .25s ease, box-shadow .25s ease;
    }
    .rec-card:hover { transform: translateY(-4px); box-shadow: 0 12px 26px rgba(29,78,216,0.18); }

    /* ---------- Subheadings (markdown h3/h4) ---------- */
    .stMarkdown h3 { font-size: 1.8rem; font-weight: 800; color: var(--navy); }
    .stMarkdown h4 { font-size: 1.35rem; font-weight: 700; color: var(--navy-2); }
    .stMarkdown hr { border-color: #d5deef; margin: 2rem 0; }

    /* ---------- Info box ---------- */
    .info-box {
        background: #eff6ff; border-left: 6px solid #3b82f6; padding: 1.4rem 1.6rem;
        border-radius: 14px; margin: 1rem 0; font-size: 1.15rem; animation: slideUp .6s ease both;
    }
    .info-box li { margin: 0.4rem 0; }

    /* ---------- Footer ---------- */
    .footer {
        text-align:center; padding:2rem; margin: 3rem -4rem -3rem -4rem;
        background: var(--navy); color:#b8c4e0; font-size:0.95rem; border-top:3px solid var(--gold);
    }
    .footer b { color: var(--gold-soft); }
</style>
""", unsafe_allow_html=True)

# =====================================================================
#                           NAVBAR + HERO
# =====================================================================
st.markdown("""
<div class="utility-bar">
<div><span>Personal</span><span>Business</span><span>Corporate</span></div>
<div class="utility-right"><span>Customer Care</span><span>Branch Locator</span><span>Security Centre</span></div>
</div>
<div class="navbar">
<div class="nav-brand">
<div class="nav-logo">SL</div>
<div>
<div class="nav-title">Smart Loan Predictor</div>
<div class="nav-sub">Digital Lending Suite</div>
</div>
</div>
<div class="nav-links">
<span class="active">Home</span>
<span>Loan Application</span>
<span>AI Insights</span>
<span>Recommendations</span>
</div>
<div class="nav-cta">Secure Login</div>
</div>
<div class="breadcrumb">Home &nbsp;/&nbsp; Loans &nbsp;/&nbsp; <b>Loan Eligibility Assessment</b></div>
<div class="main-header">
<div class="hero-inner">
<div class="hero-left">
<div class="hero-eyebrow">AI-Powered Loan Approval Intelligence</div>
<div class="hero-title">Clear, transparent loan decisions in seconds.</div>
<p class="hero-sub">Submit your financial profile to receive an instant decision, a transparent explanation of the factors involved, and a personalised plan to strengthen your application.</p>
</div>

</div>
</div>
""", unsafe_allow_html=True)

# =====================================================================
#                           LOAD MODEL ARTIFACTS
# =====================================================================
missing_files = [name for name in REQUIRED_FILES if not (BASE_DIR / name).exists()]
if missing_files:
    st.error(
        "Missing model files: " + ", ".join(missing_files) + ". "
        "Run `python train.py` in this folder first, then restart the app."
    )
    st.stop()

try:
    SIGNATURE = artifact_signature()
    artifacts = load_artifacts(SIGNATURE)
except Exception as exc:
    st.error(f"Could not load the model files: {exc}")
    st.info("Re-run `python train.py` to regenerate them, then restart the app.")
    st.stop()

model = artifacts["model"]
encoders = artifacts["encoders"]
columns = artifacts["columns"]
dice_data = artifacts["dice_data"]
ranges = artifacts["ranges"]


def number_field(feature, label, help_text=None):
    """Integer input limited to the min / max observed in the training data."""
    low, high = ranges[feature]["min"], ranges[feature]["max"]
    step = ranges[feature]["step"] if feature in RUPEE_FEATURES else 1
    if feature in RUPEE_FEATURES:
        range_text = f"Allowed range (training data): {format_inr(low)} to {format_inr(high)}"
    elif feature == "loan_term":
        range_text = f"Allowed range (training data): {low} to {high} years"
    else:
        range_text = f"Allowed range (training data): {low} to {high}"
    help_full = f"{help_text}. {range_text}" if help_text else range_text
    return st.number_input(
        label,
        min_value=low,
        max_value=high,
        value=default_in_range(DEFAULT_INPUTS[feature], low, high),
        step=step,
        format="%d",
        help=help_full,
    )


st.markdown("""
<div class="section-head">
<div class="section-icon">01</div>
<div>
<p class="section-title">Applicant Information</p>
<p class="section-sub">Fill in the details below across the three sections</p>
</div>
</div>
""", unsafe_allow_html=True)


# Create tabs for organized input
tab1, tab2, tab3 = st.tabs(["Financial Details", "Assets", "Personal Info"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        dependents = number_field("no_of_dependents", "Number of Dependents")
        income = number_field("income_annum", "Annual Income (₹)")
        loan_amount = number_field("loan_amount", "Loan Amount (₹)")

    with col2:
        loan_term = number_field("loan_term", "Loan Term (years)", "Repayment period in years")
        cibil = number_field("cibil_score", "CIBIL Score")

with tab2:
    col1, col2 = st.columns(2)
    with col1:
        res_assets = number_field("residential_assets_value", "Residential Assets (₹)", "Value of residential properties owned")
        com_assets = number_field("commercial_assets_value", "Commercial Assets (₹)", "Value of commercial properties owned")

    with col2:
        lux_assets = number_field("luxury_assets_value", "Luxury Assets (₹)", "Value of luxury items (cars, jewelry, etc.)")
        bank_assets = number_field("bank_asset_value", "Bank Assets (₹)", "Total savings and investments in bank")

with tab3:
    col1, col2 = st.columns(2)
    with col1:
        education = st.selectbox("Education", EDUCATION_OPTIONS, help="Your highest educational qualification")

    with col2:
        self_emp = st.selectbox("Self Employed", SELF_EMPLOYED_OPTIONS, help="Are you self-employed?")

# ---------------- LIVE SNAPSHOT (display only, not used by the model) ----------------
st.markdown("""
<div class="section-head">
<div class="section-icon">02</div>
<div>
<p class="section-title">Live Application Snapshot</p>
<p class="section-sub">Updates instantly as you change the values above</p>
</div>
</div>
""", unsafe_allow_html=True)

_total_assets = res_assets + com_assets + lux_assets + bank_assets
_lti = (loan_amount / income) if income else 0
m1, m2, m3, m4 = st.columns(4)
m1.metric("Loan Amount", format_inr(loan_amount))
m2.metric("Annual Income", format_inr(income))
m3.metric("Total Assets", format_inr(_total_assets))
m4.metric("Loan-to-Income", f"{_lti:.2f}x")

st.markdown("---")
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_button = st.button("Analyze & Predict Loan Status", use_container_width=True)

# ---------------- PREDICTION LOGIC ----------------
if predict_button:
    raw_values = {
        "no_of_dependents": dependents,
        "income_annum": income,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "cibil_score": cibil,
        "residential_assets_value": res_assets,
        "commercial_assets_value": com_assets,
        "luxury_assets_value": lux_assets,
        "bank_asset_value": bank_assets,
    }

    problems = validate_inputs(raw_values, ranges, education, self_emp)
    if problems:
        for problem in problems:
            st.error(problem)
    else:
        input_data, result = None, None
        try:
            # Same encoders, feature names and column order as train.py
            input_data = build_input_frame(raw_values, education, self_emp, encoders, columns)
            result = int(model.predict(input_data)[0])
            if result not in (APPROVED, REJECTED):
                raise ValueError(f"Unexpected model output: {result}")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            result = None

        if result is not None:
            render_result_banner(result)
            render_shap_section(model, input_data, SIGNATURE)
            render_dice_section(model, columns, dice_data, ranges, input_data, result, SIGNATURE)

# ---------------- FOOTER ----------------
st.markdown("""
<div class="footer">
<b>Smart Loan Predictor</b> &nbsp;|&nbsp; AI-Powered Loan Approval Intelligence<br>
Predictions are model-based estimates and not a final lending decision.
</div>
""", unsafe_allow_html=True)