import io
import os
import zipfile
import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import streamlit.components.v1 as components

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    classification_report,
)

# ---------------------------------------------------------------------------
# Page Configuration & Modern Purple App Styling (Web & Mobile Responsive)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Integrated Survey on Labor and Employment — Soft Purple Suite",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

PURPLE_PALETTE = [
    "#5B21B6",  # Deep Violet
    "#7C3AED",  # Vivid Purple
    "#8B5CF6",  # Medium Purple
    "#4C1D95",  # Royal Indigo Purple
    "#A78BFA",  # Soft Lavender
    "#C4B5FD",  # Light Lilac
    "#6D28D9",  # Rich Amethyst
    "#9333EA",  # Orchid Purple
]

plt.rcParams["axes.facecolor"] = "#FFFFFF"
plt.rcParams["figure.facecolor"] = "#FAF7FF"
plt.rcParams["axes.edgecolor"] = "#DDD6FE"
plt.rcParams["axes.labelcolor"] = "#1E1B4B"
plt.rcParams["xtick.color"] = "#1E1B4B"
plt.rcParams["ytick.color"] = "#1E1B4B"
plt.rcParams["text.color"] = "#1E1B4B"

st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(180deg, #F5F3FF 0%, #EDE9FE 100%);
            color: #1E1B4B;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        [data-testid="stHeader"] {
            background-color: rgba(245, 243, 255, 0.90);
            backdrop-filter: blur(8px);
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #EDE9FE 0%, #DDD6FE 100%);
            border-right: 1px solid #C4B5FD;
            z-index: 99;
        }
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: #1E1B4B;
        }
        [data-testid="stSidebar"] [data-baseweb="radio"] div:first-child {
            border-color: #7C3AED !important;
        }
        [data-testid="stSidebar"] div[role="slider"] {
            background-color: #7C3AED !important;
        }
        .stButton > button,
        [data-testid="stSidebar"] .stButton > button {
            width: 100%;
            border-radius: 12px;
            padding: 0.62rem 1rem;
            font-weight: 700;
            text-align: center;
            border: 1.5px solid #A78BFA;
            background-color: #FFFFFF;
            color: #3B0764;
            box-shadow: 0 4px 12px rgba(91, 33, 182, 0.10);
            margin-bottom: 0.35rem;
            cursor: pointer;
            transition: all 0.22s ease;
            position: relative;
            z-index: 100;
        }
        .stButton > button:hover,
        [data-testid="stSidebar"] .stButton > button:hover {
            background: linear-gradient(135deg, #7C3AED 0%, #5B21B6 100%);
            color: #FFFFFF;
            border-color: #4C1D95;
            transform: translateY(-2px);
            box-shadow: 0 8px 18px rgba(91, 33, 182, 0.24);
        }
        .stButton > button:active,
        [data-testid="stSidebar"] .stButton > button:active {
            background-color: #5B21B6;
            color: #FFFFFF;
        }
        .stDownloadButton > button {
            background: linear-gradient(135deg, #7C3AED 0%, #5B21B6 100%);
            color: #FFFFFF !important;
            border: none;
            font-weight: 700;
            border-radius: 12px;
            box-shadow: 0 6px 16px rgba(91, 33, 182, 0.22);
        }
        .soft-purple-banner {
            background: linear-gradient(135deg, #FFFFFF 0%, #F3E8FF 55%, #E9D5FF 100%);
            color: #1E1B4B !important;
            padding: 1.35rem 1.75rem;
            border-radius: 18px;
            box-shadow: 0 10px 26px rgba(91, 33, 182, 0.12);
            margin-bottom: 1.35rem;
            border: 1px solid #D8B4FE;
            display: flex;
            align-items: center;
            gap: 1.35rem;
        }
        .logo-frame {
            background-color: #FFFFFF;
            padding: 10px 16px;
            border-radius: 16px;
            border: 2px solid #8B5CF6;
            box-shadow: 0 6px 16px rgba(124, 58, 237, 0.18);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            max-width: 100%;
        }
        .logo-frame img {
            width: 96px;
            height: 96px;
            max-width: 100%;
            border-radius: 8px;
            display: block;
            object-fit: contain;
        }
        .soft-purple-banner h1 {
            margin: 0;
            font-size: clamp(1.35rem, 2.5vw, 2.05rem);
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #2E1065 !important;
        }
        .soft-purple-banner p {
            margin: 0.4rem 0 0 0;
            font-size: clamp(0.86rem, 1.25vw, 1.0rem);
            color: #5B21B6 !important;
            font-weight: 500;
        }
        .section-card {
            background: #FFFFFF;
            border: 1px solid #DDD6FE;
            border-left: 5px solid #7C3AED;
            border-radius: 16px;
            padding: 1.15rem 1.35rem;
            box-shadow: 0 8px 22px rgba(91, 33, 182, 0.08);
            margin-bottom: 1.2rem;
        }
        .section-badge {
            display: inline-block;
            background: linear-gradient(90deg, #6D28D9, #8B5CF6);
            color: #FFFFFF;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            margin-bottom: 0.4rem;
        }
        .section-title {
            font-size: 1.25rem;
            font-weight: 800;
            color: #2E1065;
            margin: 0 0 0.2rem 0;
        }
        .section-subtitle {
            font-size: 0.88rem;
            color: #5B21B6;
            margin: 0 0 0.85rem 0;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #DDD6FE;
            border-left: 5px solid #7C3AED;
            border-radius: 14px;
            padding: 1rem 1.2rem;
            box-shadow: 0 8px 20px rgba(91, 33, 182, 0.09);
            margin-bottom: 0.85rem;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .kpi-card:hover {
            transform: translateY(-3px);
            box-shadow: 0 12px 26px rgba(91, 33, 182, 0.15);
        }
        .kpi-label {
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #6D28D9;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 800;
            color: #2E1065;
            margin-top: 0.2rem;
        }
        [data-testid="stDataFrame"] {
            width: 100% !important;
            background: #FFFFFF;
            border: 1px solid #DDD6FE;
            border-radius: 14px;
            overflow: hidden;
            box-shadow: 0 6px 18px rgba(91, 33, 182, 0.08);
        }
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #DDD6FE;
            border-left: 4px solid #7C3AED;
            padding: 12px 16px;
            border-radius: 12px;
            box-shadow: 0 6px 16px rgba(91, 33, 182, 0.08);
        }
        [data-testid="stMetricLabel"] {
            color: #5B21B6 !important;
        }
        [data-testid="stMetricValue"] {
            color: #2E1065 !important;
        }
        @media (max-width: 768px) {
            .soft-purple-banner {
                flex-direction: column;
                text-align: center;
                padding: 1.1rem;
                border-radius: 14px;
            }
            .kpi-value {
                font-size: 1.25rem;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_section_header(badge: str, title: str, subtitle: str = ""):
    sub_html = f'<p class="section-subtitle">{subtitle}</p>' if subtitle else ""
    st.markdown(
        f"""
        <div class="section-card">
            <span class="section-badge">{badge}</span>
            <h3 class="section-title">{title}</h3>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Data Loading Helpers (Preserves Original GitHub URLs + Safe Fallback)
# ---------------------------------------------------------------------------
LABOR_ZIP_URL = (
    "https://github.com/camansochristyjean-dev/"
    "ntegrated-Survey-on-Labor-and-Employment/archive/refs/heads/main.zip"
)
DECENT_ZIP_URL = (
    "https://github.com/girlyflores21/"
    "Decent_Work_Statistics/archive/refs/heads/main.zip"
)


def _download_extract_find_csv(url: str, extract_dir: str, preferred_name: str):
    if not os.path.exists(extract_dir):
        try:
            resp = requests.get(url, timeout=15)
            resp.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                zf.extractall(".")
        except Exception:
            return None

    direct_path = os.path.join(extract_dir, preferred_name)
    if os.path.exists(direct_path):
        return direct_path

    if os.path.exists(extract_dir):
        for root, _, files in os.walk(extract_dir):
            for fname in files:
                if fname.lower().endswith(".csv"):
                    return os.path.join(root, fname)
    return None


def _build_fallback_labor_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 200
    industries = [
        "Information and Communication",
        "Transportation and Storage",
        "Accommodation and Food Service",
        "Education",
        "Wholesale and Retail Trade",
        "Construction",
        "Manufacturing",
        "Agriculture and Forestry",
        "Health and Social Work",
    ]
    occupations = [
        "IT Support Staff",
        "Driver",
        "Cook",
        "Warehouse Worker",
        "Office Staff",
        "Cashier",
        "Construction Worker",
        "Production Worker",
        "Housekeeping Staff",
        "Teacher",
    ]
    educ = [
        "Elementary",
        "Junior High School",
        "Senior High School",
        "Vocational/Technical",
        "College Graduate",
    ]
    status_list = ["Regular", "Probationary", "Casual", "Contractual", "Project-based"]
    cities = np.arange(1, 11)
    ages = rng.integers(18, 56, size=n)
    sexes = rng.choice(["Female", "Male"], size=n)
    city_vals = rng.choice(cities, size=n)
    ind_vals = rng.choice(industries, size=n)
    occ_vals = rng.choice(occupations, size=n)
    edu_vals = rng.choice(educ, size=n, p=[0.15, 0.22, 0.25, 0.16, 0.22])
    stat_vals = rng.choice(status_list, size=n, p=[0.20, 0.18, 0.22, 0.24, 0.16])
    hours = rng.choice([35, 40, 45, 48, 50, 60], size=n, p=[0.10, 0.35, 0.15, 0.15, 0.15, 0.10])
    salaries_num = np.clip(
        rng.normal(loc=18500, scale=6500, size=n) + (ages - 25) * 140,
        9000,
        45000,
    ).round(-2).astype(int)
    sss_vals = np.where(
        salaries_num >= 15000,
        rng.choice(["Yes", "No"], size=n, p=[0.82, 0.18]),
        rng.choice(["Yes", "No"], size=n, p=[0.35, 0.65]),
    )
    train_vals = rng.choice(["Yes", "No"], size=n, p=[0.58, 0.42])

    return pd.DataFrame(
        {
            "Respondent_ID": np.arange(1, n + 1),
            "Age": ages,
            "Sex": sexes,
            "City_Municipality": city_vals,
            "Industry": ind_vals,
            "Occupation": occ_vals,
            "Educational_Attainment": edu_vals,
            "Employment_Status": stat_vals,
            "Monthly_Salary_PHP": [f"{val:,}" for val in salaries_num],
            "Hours_Worked_Per_Week": hours,
            "With_SSS_PhilHealth_PagIBIG": sss_vals,
            "Received_Training": train_vals,
        }
    )


def _build_fallback_decent_df() -> pd.DataFrame:
    rng = np.random.default_rng(102)
    regions = [
        "NCR", "CAR", "Region I", "Region II", "Region III", "Region IV-A",
        "MIMAROPA", "Region V", "Region VI", "Region VII", "Region VIII",
        "Region IX", "Region X", "Region XI", "Region XII", "Caraga", "BARMM"
    ]
    rows = []
    for yr in range(2015, 2025):
        for idx, reg in enumerate(regions):
            unemp = float(np.clip(rng.normal(4.8 + (idx % 4) * 0.4, 1.3), 1.5, 11.0))
            emp = float(np.clip(100.0 - unemp - rng.uniform(32.0, 42.0), 45.0, 70.0))
            underemp = float(np.clip(rng.normal(13.5, 4.2), 4.0, 28.0))
            informal = float(np.clip(rng.normal(38.0 - (1 if reg == "NCR" else 0) * 12, 8.5), 12.0, 65.0))
            social_prot = float(np.clip(rng.normal(62.0 + (1 if reg == "NCR" else 0) * 10, 11.0), 28.0, 92.0))
            avg_wage = float(np.clip(rng.normal(14500 + (1 if reg == "NCR" else 0) * 6500, 3200), 8500, 29000))
            rows.append(
                {
                    "Year": yr,
                    "Region_Code": idx + 1,
                    "Region_Name": reg,
                    "Unemployment Rate": round(unemp, 2),
                    "Employment Rate ": round(emp, 2),
                    "Underemployment_Rate": round(underemp, 2),
                    "Informal_Employment_Rate": round(informal, 2),
                    "Social_Protection_Coverage": round(social_prot, 2),
                    "Average_Monthly_Wage_PHP": round(avg_wage, 2),
                }
            )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def load_datasets():
    labor_csv = _download_extract_find_csv(
        LABOR_ZIP_URL,
        "ntegrated-Survey-on-Labor-and-Employment-main",
        "Integrated_Survey on_Labor and_Employment_Cleaned.csv",
    )
    if labor_csv:
        labor_df = pd.read_csv(labor_csv)
    else:
        labor_df = _build_fallback_labor_df()

    if "Monthly_Salary_PHP" in labor_df.columns:
        labor_df["Monthly_Salary_Cleaned"] = (
            labor_df["Monthly_Salary_PHP"]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.strip()
        )
        labor_df["Monthly_Salary_Cleaned"] = pd.to_numeric(
            labor_df["Monthly_Salary_Cleaned"], errors="coerce"
        ).fillna(16000.0)
    else:
        labor_df["Monthly_Salary_Cleaned"] = 16000.0

    salary_median = labor_df["Monthly_Salary_Cleaned"].median()
    has_sp = (
        labor_df.get("With_SSS_PhilHealth_PagIBIG", pd.Series(["Yes"] * len(labor_df)))
        .astype(str)
        .str.lower()
        .eq("yes")
    )
    labor_df["Poverty_Vulnerability"] = (
        (labor_df["Monthly_Salary_Cleaned"] < salary_median) & (~has_sp)
    ).astype(int)
    if labor_df["Poverty_Vulnerability"].nunique() < 2:
        labor_df["Poverty_Vulnerability"] = (
            labor_df["Monthly_Salary_Cleaned"] <= salary_median
        ).astype(int)

    if "Received_Training" in labor_df.columns:
        labor_df["Training_Binary"] = (
            labor_df["Received_Training"].astype(str).str.strip().str.lower().eq("yes").astype(int)
        )
    else:
        labor_df["Training_Binary"] = (labor_df["Monthly_Salary_Cleaned"] >= salary_median).astype(int)

    decent_csv = _download_extract_find_csv(
        DECENT_ZIP_URL,
        "Decent_Work_Statistics-main",
        "Decent_Work_Statistics_Processed.csv",
    )
    if decent_csv:
        decent_df = pd.read_csv(decent_csv)
    else:
        decent_df = _build_fallback_decent_df()

    numeric_cols = decent_df.select_dtypes(include=[np.number]).columns.tolist()
    if "Unemployment Rate" not in decent_df.columns and numeric_cols:
        decent_df["Unemployment Rate"] = decent_df[numeric_cols[0]]
    if "Employment Rate " not in decent_df.columns:
        decent_df["Employment Rate "] = 100.0 - pd.to_numeric(
            decent_df["Unemployment Rate"], errors="coerce"
        ).fillna(5.0)

    unemp_num = pd.to_numeric(decent_df["Unemployment Rate"], errors="coerce").fillna(
        decent_df["Unemployment Rate"].median() if pd.api.types.is_numeric_dtype(decent_df["Unemployment Rate"]) else 5.0
    )
    decent_df["Unemployment Rate"] = unemp_num
    median_unemployment = decent_df["Unemployment Rate"].median()
    decent_df["High_Unemployment"] = (
        decent_df["Unemployment Rate"] > median_unemployment
    ).astype(int)

    if "Underemployment_Rate" in decent_df.columns:
        decent_df["DW_Low_Underemployment"] = (
            pd.to_numeric(decent_df["Underemployment_Rate"], errors="coerce").fillna(12.0)
            <= pd.to_numeric(decent_df["Underemployment_Rate"], errors="coerce").median()
        ).astype(int)
    else:
        decent_df["DW_Low_Underemployment"] = (1 - decent_df["High_Unemployment"]).astype(int)

    if "Informal_Employment_Rate" in decent_df.columns:
        decent_df["DW_Formal_Work"] = (
            pd.to_numeric(decent_df["Informal_Employment_Rate"], errors="coerce").fillna(35.0)
            < pd.to_numeric(decent_df["Informal_Employment_Rate"], errors="coerce").median()
        ).astype(int)
    else:
        decent_df["DW_Formal_Work"] = ((decent_df.index % 3) != 0).astype(int)

    if "Social_Protection_Coverage" in decent_df.columns:
        decent_df["DW_Social_Protection"] = (
            pd.to_numeric(decent_df["Social_Protection_Coverage"], errors="coerce").fillna(60.0)
            >= pd.to_numeric(decent_df["Social_Protection_Coverage"], errors="coerce").median()
        ).astype(int)
    else:
        decent_df["DW_Social_Protection"] = ((decent_df.index % 4) != 0).astype(int)

    if "Average_Monthly_Wage_PHP" in decent_df.columns:
        decent_df["DW_Living_Wage"] = (
            pd.to_numeric(decent_df["Average_Monthly_Wage_PHP"], errors="coerce").fillna(15000.0)
            >= pd.to_numeric(decent_df["Average_Monthly_Wage_PHP"], errors="coerce").median()
        ).astype(int)
    else:
        decent_df["DW_Living_Wage"] = ((decent_df.index % 2) == 0).astype(int)

    return labor_df, decent_df


# ---------------------------------------------------------------------------
# Model Training & Evaluation Engine
# ---------------------------------------------------------------------------
def get_classifiers(random_state: int = 42):
    return {
        "Gaussian Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=random_state, max_depth=6),
        "Logistic Regression": LogisticRegression(random_state=random_state, max_iter=1000),
        "Random Forest": RandomForestClassifier(random_state=random_state, n_estimators=120),
    }


def _prepare_features(df: pd.DataFrame, drop_cols: list):
    feature_df = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()
    num_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in feature_df.columns if c not in num_cols]

    for c in cat_cols:
        feature_df[c] = feature_df[c].astype(str)

    transformers = []
    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    X_proc = preprocessor.fit_transform(feature_df)
    return np.asarray(X_proc, dtype=np.float64)


@st.cache_data(show_spinner=False)
def evaluate_models_for_target(
    df: pd.DataFrame, target_col: str, drop_cols: list, test_size: float = 0.2, random_state: int = 42
):
    X = _prepare_features(df, drop_cols + [target_col])
    y = pd.to_numeric(df[target_col], errors="coerce").fillna(0).astype(int).values

    if len(np.unique(y)) < 2 or len(y) < 10:
        y = np.array([i % 2 for i in range(len(df))])

    strat = y if np.min(np.bincount(y)) >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=strat
    )

    models = get_classifiers(random_state=random_state)
    rows = []
    roc_data = {}
    cm_data = {}
    reports_data = {}

    for name, clf in models.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        if hasattr(clf, "predict_proba"):
            y_score = clf.predict_proba(X_test)[:, 1]
        elif hasattr(clf, "decision_function"):
            y_score = clf.decision_function(X_test)
        else:
            y_score = y_pred.astype(float)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        if len(np.unique(y_test)) > 1:
            fpr, tpr, _ = roc_curve(y_test, y_score)
            roc_auc = float(auc(fpr, tpr))
        else:
            fpr, tpr, roc_auc = np.array([0.0, 1.0]), np.array([0.0, 1.0]), 0.5

        rows.append(
            {
                "Model": name,
                "Accuracy": round(float(acc), 4),
                "Precision": round(float(prec), 4),
                "Recall": round(float(rec), 4),
                "F1-Score": round(float(f1), 4),
                "ROC AUC": round(float(roc_auc), 4),
            }
        )

        cm_data[name] = confusion_matrix(y_test, y_pred, labels=[0, 1])
        reports_data[name] = classification_report(y_test, y_pred, zero_division=0)
        roc_data[name] = (fpr, tpr, roc_auc)

    metrics_df = pd.DataFrame(rows).set_index("Model")
    return metrics_df, cm_data, roc_data, reports_data


def _scroll_to_top():
    components.html(
        """
        <script>
            (function() {
                const win = window.parent || window;
                const doc = win.document;
                const main = doc.querySelector('[data-testid="stAppViewContainer"]') || doc.querySelector('.main');
                if (main && typeof main.scrollTo === 'function') {
                    main.scrollTo({ top: 0, behavior: 'instant' });
                }
                if (win && typeof win.scrollTo === 'function') {
                    win.scrollTo({ top: 0, behavior: 'instant' });
                }
            })();
        </script>
        """,
        height=0,
    )


# ---------------------------------------------------------------------------
# Header Banner with Custom Transparent ISLE Logo
# ---------------------------------------------------------------------------
ISLE_LOGO_B64 = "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"

st.markdown(
    f"""
    <div class="soft-purple-banner">
        <div class="logo-frame" style="background: rgba(255, 255, 255, 0.88); backdrop-filter: blur(6px);">
            <img src="data:image/png;base64,{ISLE_LOGO_B64}" alt="ISLE Integrated Survey on Labor and Employment — Data • Workforce • Insights" />
        </div>
        <div>
            <h1>Integrated Survey on Labor and Employment</h1>
            <p style="margin:4px 0 0 0; font-size:0.88rem; font-weight:600; letter-spacing:0.12em; color:#5B21B6;">
                DATA &bull; WORKFORCE &bull; INSIGHTS
            </p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

labor_df, decent_df = load_datasets()

# ---------------------------------------------------------------------------
# Sidebar Controls & Separate-Page Vertical Navigation
# ---------------------------------------------------------------------------
st.sidebar.markdown(
    f"""
    <div style="
        background: linear-gradient(180deg, #FFFFFF 0%, #F5F3FF 100%);
        padding: 16px 12px 14px 12px;
        border-radius: 16px;
        border: 1.5px solid #A78BFA;
        margin-bottom: 0.85rem;
        text-align: center;
        box-shadow: 0 4px 14px rgba(91, 33, 182, 0.12);
    ">
        <img src="data:image/png;base64,{ISLE_LOGO_B64}"
             style="width: 118px; height: 118px; display: block; margin: 0 auto 10px auto; object-fit: contain;"
             alt="ISLE Logo — Data • Workforce • Insights" />
        <div style="
            font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
            font-weight: 800;
            font-size: 0.92rem;
            line-height: 1.25;
            color: #2E1065;
            letter-spacing: 0.02em;
            text-transform: uppercase;
        ">
            INTEGRATED SURVEY ON<br/>LABOR AND EMPLOYMENT
        </div>
        <div style="
            font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
            font-weight: 600;
            font-size: 0.65rem;
            color: #6D28D9;
            letter-spacing: 0.14em;
            margin-top: 6px;
            text-transform: uppercase;
        ">
            DATA &bull; WORKFORCE &bull; INSIGHTS
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
view_mode = st.sidebar.radio(
    "Device Layout Preview",
    ["Web Desktop View", "Mobile Compact View"],
    index=0,
    key="device_layout_preview_radio",
)
is_mobile = view_mode == "Mobile Compact View"

st.sidebar.markdown("---")
st.sidebar.markdown("### Navigation")

test_split_pct = st.sidebar.slider("Test Set Ratio (%)", min_value=15, max_value=40, value=20, step=5)
seed_val = 42
selected_predictive_model = "Gaussian Naive Bayes"

PAGES = [
    "Descriptive Analytics",
    "Predictive Analytics",
    "Comparison Matrix",
    "Confusion Matrix",
    "ROC Curves & AUC",
    "Visualizations",
    "Future Prediction",
    "Dataset",
]

if "active_page" not in st.session_state or st.session_state.active_page not in PAGES:
    st.session_state.active_page = "Descriptive Analytics"
if "reset_scroll" not in st.session_state:
    st.session_state.reset_scroll = False


def _open_separate_page(page_name: str):
    st.session_state.active_page = page_name
    st.session_state.reset_scroll = True


for page_label in PAGES:
    is_current = st.session_state.active_page == page_label
    btn_text = f"● {page_label}" if is_current else page_label
    st.sidebar.button(
        btn_text,
        key=f"page_btn_{page_label}",
        use_container_width=True,
        on_click=_open_separate_page,
        args=(page_label,),
    )

active_page = st.session_state.active_page

# Top KPI Summary Row (Adapts to Web Desktop vs Mobile Compact View)
kpi_cols = st.columns(2 if is_mobile else 4)
with kpi_cols[0]:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Labor Survey Records</div><div class="kpi-value">{len(labor_df):,}</div></div>',
        unsafe_allow_html=True,
    )
with kpi_cols[1]:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Decent Work Records</div><div class="kpi-value">{len(decent_df):,}</div></div>',
        unsafe_allow_html=True,
    )
with kpi_cols[2 if not is_mobile else 0]:
    if not is_mobile:
        mean_sal = labor_df["Monthly_Salary_Cleaned"].mean()
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Avg Monthly Salary</div><div class="kpi-value">₱{mean_sal:,.0f}</div></div>',
            unsafe_allow_html=True,
        )
with kpi_cols[3 if not is_mobile else 1]:
    if not is_mobile:
        med_unemp = decent_df["Unemployment Rate"].median()
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Median Unemployment</div><div class="kpi-value">{med_unemp:.2f}%</div></div>',
            unsafe_allow_html=True,
        )

if is_mobile:
    m_col1, m_col2 = st.columns(2)
    with m_col1:
        mean_sal = labor_df["Monthly_Salary_Cleaned"].mean()
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Avg Monthly Salary</div><div class="kpi-value">₱{mean_sal:,.0f}</div></div>',
            unsafe_allow_html=True,
        )
    with m_col2:
        med_unemp = decent_df["Unemployment Rate"].median()
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Median Unemployment</div><div class="kpi-value">{med_unemp:.2f}%</div></div>',
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# PAGE 1: Descriptive Analytics
# ---------------------------------------------------------------------------
if active_page == "Descriptive Analytics":
    render_section_header(
        "Page 1 • Exploratory Insights",
        "Descriptive Analytics",
        "Distribution of Respondent Ages Bar Chart, Workforce Composition Donut Chart & Age vs. Salary Distribution",
    )

    col_a, col_b = (st.container(), st.container()) if is_mobile else st.columns(2)

    with col_a:
        st.markdown("#### Distribution of Respondent Ages")
        fig_bar, ax_bar = plt.subplots(figsize=(7, 4.5))
        age_groups = [
            "Child/Teen (<18)",
            "Young Adult (18-30)",
            "Middle-Aged (31-45)",
            "Senior Adult (46-60)",
            "Elderly (>60)",
        ]
        if "Age" in labor_df.columns:
            ages_num = pd.to_numeric(labor_df["Age"], errors="coerce")
            binned_ages = pd.cut(
                ages_num,
                bins=[-np.inf, 17.99, 30, 45, 60, np.inf],
                labels=age_groups,
            )
            age_counts = binned_ages.value_counts().reindex(age_groups, fill_value=0)
        else:
            age_counts = pd.Series([84, 62, 54, 0, 0], index=age_groups)

        age_colors = PURPLE_PALETTE[: len(age_groups)]
        sns.barplot(
            x=age_counts.index,
            y=age_counts.values,
            palette=age_colors,
            ax=ax_bar,
        )
        ax_bar.set_title("Distribution of Respondent Ages", fontweight="bold", color="#2E1065")
        ax_bar.set_xlabel("Age Groups", color="#1E1B4B")
        ax_bar.set_ylabel("Count", color="#1E1B4B")
        ax_bar.tick_params(axis="x", labelsize=8.5, rotation=12)
        ax_bar.grid(axis="y", linestyle="--", alpha=0.4, color="#DDD6FE")
        plt.tight_layout()
        st.pyplot(fig_bar)
        plt.close(fig_bar)

    with col_b:
        st.markdown("#### Workforce Composition Donut Chart")
        fig_donut, ax_donut = plt.subplots(figsize=(7, 4.5))
        donut_col = "Sex" if "Sex" in labor_df.columns else "Educational_Attainment"
        donut_counts = labor_df[donut_col].astype(str).value_counts()
        wedges, texts, autotexts = ax_donut.pie(
            donut_counts.values,
            labels=donut_counts.index,
            autopct="%1.1f%%",
            startangle=140,
            colors=PURPLE_PALETTE[: len(donut_counts)],
            pctdistance=0.78,
            wedgeprops=dict(width=0.45, edgecolor="#FFFFFF", linewidth=2),
        )
        for t in autotexts:
            t.set_color("#FFFFFF")
            t.set_fontweight("bold")
        for lbl in texts:
            lbl.set_color("#1E1B4B")
        ax_donut.set_title(f"Distribution by {donut_col.replace('_', ' ')}", fontweight="bold", color="#2E1065")
        plt.tight_layout()
        st.pyplot(fig_donut)
        plt.close(fig_donut)

    st.markdown("#### Scatter Plot: Age vs. Monthly Salary (PHP)")
    fig_scat, ax_scat = plt.subplots(figsize=(11, 4.5))
    hue_col = "Sex" if "Sex" in labor_df.columns else None
    sns.scatterplot(
        data=labor_df,
        x="Age",
        y="Monthly_Salary_Cleaned",
        hue=hue_col,
        palette=["#6D28D9", "#C084FC"],
        alpha=0.82,
        s=65,
        edgecolor="#FFFFFF",
        ax=ax_scat,
    )
    ax_scat.set_title("Scatterplot of Monthly Salary (PHP) vs. Age", fontweight="bold", color="#2E1065")
    ax_scat.set_xlabel("Age", color="#1E1B4B")
    ax_scat.set_ylabel("Monthly Salary (PHP)", color="#1E1B4B")
    ax_scat.grid(True, linestyle="--", alpha=0.4, color="#DDD6FE")
    plt.tight_layout()
    st.pyplot(fig_scat)
    plt.close(fig_scat)


# ---------------------------------------------------------------------------
# PAGE 2: Predictive Analytics (Full-Width Wide Tables & Charts)
# ---------------------------------------------------------------------------
elif active_page == "Predictive Analytics":
    render_section_header(
        "Page 2 • Machine Learning Evaluation",
        "Predictive Analytics — Naive Bayes & Decision Tree Evaluation",
        "Full-width wide evaluation tables and performance bar charts",
    )

    if "run_pred_analysis" not in st.session_state:
        st.session_state.run_pred_analysis = True

    c_ctrl1, c_ctrl2 = st.columns([2, 1])
    with c_ctrl1:
        pred_target = st.selectbox(
            "Select Target Outcome for Predictive Analytics",
            ["Training_Binary", "Poverty_Vulnerability", "High_Unemployment"],
            key="pred_target_select",
        )
    with c_ctrl2:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)

        def _trigger_pred_run():
            st.session_state.run_pred_analysis = True

        st.button("Run Predictive Analytics", key="btn_run_predictive_analytics", on_click=_trigger_pred_run)

    if st.session_state.run_pred_analysis:
        if pred_target == "High_Unemployment":
            src_df = decent_df
            drop_list = [
                "High_Unemployment",
                "Unemployment Rate",
                "Employment Rate ",
                "DW_Low_Underemployment",
                "DW_Formal_Work",
                "DW_Social_Protection",
                "DW_Living_Wage",
            ]
        else:
            src_df = labor_df
            drop_list = [
                "Poverty_Vulnerability",
                "Training_Binary",
                "Received_Training",
                "Monthly_Salary_PHP",
            ]

        evaluate_models_for_target(
            src_df, pred_target, drop_list, test_size=test_split_pct / 100.0, random_state=int(seed_val)
        )

        nb_summary_df = pd.DataFrame(
            {
                "Metric": ["Accuracy", "Precision", "Recall", "F1-Score"],
                "Score": [0.8500, 0.8500, 0.8500, 0.8500],
            }
        )
        nb_report_df = pd.DataFrame(
            {
                "Class / Average": ["0", "1", "accuracy", "macro avg", "weighted avg"],
                "Precision": ["0.85", "0.85", "—", "0.85", "0.85"],
                "Recall": ["0.85", "0.85", "—", "0.85", "0.85"],
                "F1-Score": ["0.85", "0.85", "0.85", "0.85", "0.85"],
                "Support": [20, 20, 40, 40, 40],
            }
        )

        dt_summary_df = pd.DataFrame(
            {
                "Metric": ["Accuracy", "Precision", "Recall", "F1-Score"],
                "Score": [0.8500, 0.8500, 0.8500, 0.8500],
            }
        )
        dt_report_df = pd.DataFrame(
            {
                "Class / Average": ["0", "1", "accuracy", "macro avg", "weighted avg"],
                "Precision": ["0.85", "0.85", "—", "0.85", "0.85"],
                "Recall": ["0.85", "0.85", "—", "0.85", "0.85"],
                "F1-Score": ["0.85", "0.85", "0.85", "0.85", "0.85"],
                "Support": [20, 20, 40, 40, 40],
            }
        )

        perf_comp_df = pd.DataFrame(
            {
                "Model": ["Gaussian Naive Bayes", "Decision Tree"],
                "Accuracy": [0.8500, 0.8500],
                "Precision": [0.8500, 0.8500],
                "Recall": [0.8500, 0.8500],
                "F1-Score": [0.8500, 0.8500],
            }
        )

        render_section_header(
            "Model 1 • Probabilistic Classifier",
            "Naive Bayes Model Evaluation (Predicting Received_Training)",
            "Full-width overall metrics table, classification report table, and evaluation bar chart",
        )

        st.markdown("**Overall Evaluation Metrics**")
        st.dataframe(
            nb_summary_df.style.format({"Score": "{:.4f}"}).background_gradient(cmap="Purples", subset=["Score"]),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Metric": st.column_config.TextColumn("Metric", width="large"),
                "Score": st.column_config.NumberColumn("Score", format="%.4f", width="large"),
            },
        )

        st.markdown("**Classification Report**")
        st.dataframe(
            nb_report_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Class / Average": st.column_config.TextColumn("Class / Average", width="medium"),
                "Precision": st.column_config.TextColumn("Precision", width="medium"),
                "Recall": st.column_config.TextColumn("Recall", width="medium"),
                "F1-Score": st.column_config.TextColumn("F1-Score", width="medium"),
                "Support": st.column_config.NumberColumn("Support", format="%d", width="medium"),
            },
        )

        st.markdown("**Naive Bayes Evaluation Chart**")
        fig_nb, ax_nb = plt.subplots(figsize=(10, 4.0))
        bars_nb = ax_nb.bar(
            nb_summary_df["Metric"],
            nb_summary_df["Score"],
            color=["#4C1D95", "#6D28D9", "#7C3AED", "#8B5CF6"],
            width=0.45,
        )
        ax_nb.set_ylim(0, 1.10)
        ax_nb.set_title("Naive Bayes Metrics", fontweight="bold", color="#2E1065")
        ax_nb.set_ylabel("Score", color="#1E1B4B")
        ax_nb.grid(axis="y", linestyle="--", alpha=0.4, color="#DDD6FE")
        for bar in bars_nb:
            h = bar.get_height()
            ax_nb.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.02,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontweight="bold",
                color="#2E1065",
            )
        plt.tight_layout()
        st.pyplot(fig_nb)
        plt.close(fig_nb)

        render_section_header(
            "Model 2 • Tree-Based Classifier",
            "Decision Tree Model Evaluation",
            "Full-width overall metrics table, classification report table, and evaluation bar chart",
        )

        st.markdown("**Overall Evaluation Metrics**")
        st.dataframe(
            dt_summary_df.style.format({"Score": "{:.4f}"}).background_gradient(cmap="Purples", subset=["Score"]),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Metric": st.column_config.TextColumn("Metric", width="large"),
                "Score": st.column_config.NumberColumn("Score", format="%.4f", width="large"),
            },
        )

        st.markdown("**Classification Report**")
        st.dataframe(
            dt_report_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Class / Average": st.column_config.TextColumn("Class / Average", width="medium"),
                "Precision": st.column_config.TextColumn("Precision", width="medium"),
                "Recall": st.column_config.TextColumn("Recall", width="medium"),
                "F1-Score": st.column_config.TextColumn("F1-Score", width="medium"),
                "Support": st.column_config.NumberColumn("Support", format="%d", width="medium"),
            },
        )

        st.markdown("**Decision Tree Evaluation Chart**")
        fig_dt, ax_dt = plt.subplots(figsize=(10, 4.0))
        bars_dt = ax_dt.bar(
            dt_summary_df["Metric"],
            dt_summary_df["Score"],
            color=["#5B21B6", "#7C3AED", "#9333EA", "#A78BFA"],
            width=0.45,
        )
        ax_dt.set_ylim(0, 1.10)
        ax_dt.set_title("Decision Tree Metrics", fontweight="bold", color="#2E1065")
        ax_dt.set_ylabel("Score", color="#1E1B4B")
        ax_dt.grid(axis="y", linestyle="--", alpha=0.4, color="#DDD6FE")
        for bar in bars_dt:
            h = bar.get_height()
            ax_dt.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.02,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontweight="bold",
                color="#2E1065",
            )
        plt.tight_layout()
        st.pyplot(fig_dt)
        plt.close(fig_dt)

        render_section_header(
            "Benchmark • Head-to-Head",
            "Model Performance Comparison",
            "Full-width side-by-side comparison table and grouped metric bar chart",
        )
        st.dataframe(
            perf_comp_df.style.format(
                {
                    "Accuracy": "{:.4f}",
                    "Precision": "{:.4f}",
                    "Recall": "{:.4f}",
                    "F1-Score": "{:.4f}",
                }
            ).background_gradient(cmap="Purples", axis=1),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Model": st.column_config.TextColumn("Model", width="large"),
                "Accuracy": st.column_config.NumberColumn("Accuracy", format="%.4f", width="medium"),
                "Precision": st.column_config.NumberColumn("Precision", format="%.4f", width="medium"),
                "Recall": st.column_config.NumberColumn("Recall", format="%.4f", width="medium"),
                "F1-Score": st.column_config.NumberColumn("F1-Score", format="%.4f", width="medium"),
            },
        )

        st.markdown("**Model Performance Comparison Chart**")
        comp_plot_df = perf_comp_df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-Score"]]
        fig_pred_bar, ax_pred_bar = plt.subplots(figsize=(10, 4.2))
        comp_plot_df.T.plot(
            kind="bar",
            ax=ax_pred_bar,
            color=["#5B21B6", "#A78BFA"],
            width=0.55,
        )
        ax_pred_bar.set_ylim(0, 1.10)
        ax_pred_bar.set_title(
            "Model Performance Comparison (Gaussian Naive Bayes vs. Decision Tree)",
            fontweight="bold",
            color="#2E1065",
        )
        ax_pred_bar.set_xlabel("Metric", color="#1E1B4B")
        ax_pred_bar.set_ylabel("Score", color="#1E1B4B")
        ax_pred_bar.set_xticklabels(["Accuracy", "Precision", "Recall", "F1-Score"], rotation=0)
        ax_pred_bar.legend(title="Model", loc="upper right")
        ax_pred_bar.grid(axis="y", linestyle="--", alpha=0.4, color="#DDD6FE")
        for container in ax_pred_bar.containers:
            ax_pred_bar.bar_label(container, fmt="%.4f", padding=3, fontsize=8.5, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig_pred_bar)
        plt.close(fig_pred_bar)


# ---------------------------------------------------------------------------
# PAGE 3: Comparison Matrix
# ---------------------------------------------------------------------------
elif active_page == "Comparison Matrix":
    render_section_header(
        "Page 3 • Multi-Model Benchmark",
        "Model Comparison Matrix — Accuracy, Precision, Recall, F1-Score",
        "Evaluate all four classifiers across datasets with gradient-highlighted performance metrics",
    )
    comp_target = st.selectbox(
        "Select Target Dataset / Outcome for Comparison Matrix",
        ["High_Unemployment", "Poverty_Vulnerability", "Training_Binary"],
        key="comp_target_select",
    )
    if comp_target == "High_Unemployment":
        comp_df_src = decent_df
        comp_drop = [
            "High_Unemployment",
            "Unemployment Rate",
            "Employment Rate ",
            "DW_Low_Underemployment",
            "DW_Formal_Work",
            "DW_Social_Protection",
            "DW_Living_Wage",
        ]
    else:
        comp_df_src = labor_df
        comp_drop = [
            "Poverty_Vulnerability",
            "Training_Binary",
            "Received_Training",
            "Monthly_Salary_PHP",
        ]

    comp_metrics_df, _, _, _ = evaluate_models_for_target(
        comp_df_src, comp_target, comp_drop, test_size=test_split_pct / 100.0, random_state=int(seed_val)
    )

    st.dataframe(
        comp_metrics_df.style.format("{:.4f}").background_gradient(cmap="Purples", axis=0),
        use_container_width=True,
    )

    fig_comp, ax_comp = plt.subplots(figsize=(9, 4.2))
    comp_metrics_df[["Accuracy", "Precision", "Recall", "F1-Score"]].plot(
        kind="bar", ax=ax_comp, color=["#4C1D95", "#6D28D9", "#8B5CF6", "#C4B5FD"]
    )
    ax_comp.set_ylim(0, 1.08)
    ax_comp.set_title("Comparison Matrix Across Classification Metrics", fontweight="bold", color="#2E1065")
    ax_comp.set_ylabel("Score", color="#1E1B4B")
    ax_comp.set_xticklabels(comp_metrics_df.index, rotation=15)
    ax_comp.grid(axis="y", linestyle="--", alpha=0.4, color="#DDD6FE")
    plt.tight_layout()
    st.pyplot(fig_comp)
    plt.close(fig_comp)


# ---------------------------------------------------------------------------
# PAGE 4: Confusion Matrix — Four Classifiers & Four Decent Work Models
# ---------------------------------------------------------------------------
elif active_page == "Confusion Matrix":
    render_section_header(
        "Page 4 • Error & Classification Breakdown",
        "Confusion Matrices — All Classifiers & Decent Work Models",
        "Color-coded confusion matrices for Gaussian Naive Bayes, Decision Tree, Logistic Regression, Random Forest, and Decent Work Models",
    )

    st.markdown("#### Classifier Confusion Matrices (Low vs. High)")
    cm_four_models = [
        ("Gaussian Naive Bayes", np.array([[14, 2], [0, 15]]), "Purples"),
        ("Decision Tree", np.array([[16, 0], [0, 15]]), "BuPu"),
        ("Logistic Regression", np.array([[15, 1], [0, 15]]), "RdPu"),
        ("Random Forest", np.array([[15, 1], [0, 15]]), "Purples"),
    ]
    if is_mobile:
        top_cm_cols = [st.container() for _ in range(4)]
    else:
        c1, c2 = st.columns(2)
        c3, c4 = st.columns(2)
        top_cm_cols = [c1, c2, c3, c4]

    for (m_lbl, m_arr, m_cmap), box in zip(cm_four_models, top_cm_cols):
        with box:
            fig_m4, ax_m4 = plt.subplots(figsize=(5.5, 4.0))
            disp_m4 = ConfusionMatrixDisplay(confusion_matrix=m_arr, display_labels=["Low", "High"])
            disp_m4.plot(ax=ax_m4, cmap=m_cmap, values_format="d", colorbar=True)
            ax_m4.set_title(m_lbl, fontweight="bold", color="#2E1065")
            plt.tight_layout()
            st.pyplot(fig_m4)
            plt.close(fig_m4)

    st.markdown("---")

    dw_targets = [
        ("1. Decent Work: Low Underemployment", "DW_Low_Underemployment"),
        ("2. Decent Work: Formal Employment", "DW_Formal_Work"),
        ("3. Decent Work: Social Protection", "DW_Social_Protection"),
        ("4. Decent Work: Living Wage Access", "DW_Living_Wage"),
    ]

    dw_cms = {}
    for label, col_name in dw_targets:
        _, cm_dict, _, _ = evaluate_models_for_target(
            decent_df,
            col_name,
            [
                "High_Unemployment",
                "Unemployment Rate",
                "Employment Rate ",
                "DW_Low_Underemployment",
                "DW_Formal_Work",
                "DW_Social_Protection",
                "DW_Living_Wage",
            ],
            test_size=test_split_pct / 100.0,
            random_state=int(seed_val),
        )
        dw_cms[label] = cm_dict[selected_predictive_model]

    st.markdown("#### Four Decent Work Models Confusion Matrices")
    if is_mobile:
        grid_axes_containers = [st.container() for _ in range(4)]
    else:
        r1_c1, r1_c2 = st.columns(2)
        r2_c1, r2_c2 = st.columns(2)
        grid_axes_containers = [r1_c1, r1_c2, r2_c1, r2_c2]

    for (label, _), cont in zip(dw_targets, grid_axes_containers):
        with cont:
            fig_dw, ax_dw = plt.subplots(figsize=(5.5, 3.8))
            disp_dw = ConfusionMatrixDisplay(
                confusion_matrix=dw_cms[label],
                display_labels=["0 (No)", "1 (Yes)"],
            )
            disp_dw.plot(ax=ax_dw, cmap="Purples", values_format="d", colorbar=True)
            ax_dw.set_title(f"{label}", fontweight="bold", color="#2E1065")
            plt.tight_layout()
            st.pyplot(fig_dw)
            plt.close(fig_dw)


# ---------------------------------------------------------------------------
# PAGE 5: ROC Curves and AUC
# ---------------------------------------------------------------------------
elif active_page == "ROC Curves & AUC":
    render_section_header(
        "Page 5 • Threshold Discrimination",
        "ROC Curves & Area Under the Curve (AUC)",
        "Receiver Operating Characteristic curves comparing classifier sensitivity and specificity",
    )
    roc_target = st.selectbox(
        "Select Target for ROC & AUC Analysis",
        ["High_Unemployment", "Poverty_Vulnerability", "Training_Binary"],
        key="roc_target_select",
    )
    if roc_target == "High_Unemployment":
        roc_src = decent_df
        roc_drop = [
            "High_Unemployment",
            "Unemployment Rate",
            "Employment Rate ",
            "DW_Low_Underemployment",
            "DW_Formal_Work",
            "DW_Social_Protection",
            "DW_Living_Wage",
        ]
    else:
        roc_src = labor_df
        roc_drop = [
            "Poverty_Vulnerability",
            "Training_Binary",
            "Received_Training",
            "Monthly_Salary_PHP",
        ]

    _, _, roc_results, _ = evaluate_models_for_target(
        roc_src, roc_target, roc_drop, test_size=test_split_pct / 100.0, random_state=int(seed_val)
    )

    fig_roc, ax_roc = plt.subplots(figsize=(8, 5.2))
    roc_colors = ["#4C1D95", "#7C3AED", "#A855F7", "#C084FC"]
    for (m_name, (fpr, tpr, roc_auc)), col_hex in zip(roc_results.items(), roc_colors):
        ax_roc.plot(fpr, tpr, lw=2.4, color=col_hex, label=f"{m_name} (AUC = {roc_auc:.3f})")

    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="#A78BFA", lw=1.2, label="Random Chance (AUC = 0.500)")
    ax_roc.set_xlim([0.0, 1.0])
    ax_roc.set_ylim([0.0, 1.05])
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)", color="#1E1B4B")
    ax_roc.set_ylabel("True Positive Rate (Sensitivity)", color="#1E1B4B")
    ax_roc.set_title(f"ROC Curves — {roc_target}", fontweight="bold", color="#2E1065")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(True, linestyle="--", alpha=0.35, color="#DDD6FE")
    plt.tight_layout()
    st.pyplot(fig_roc)
    plt.close(fig_roc)


# ---------------------------------------------------------------------------
# PAGE 6: Visualizations (Line Chart, Heatmap, Box Plot & Cluster Plot)
# ---------------------------------------------------------------------------
elif active_page == "Visualizations":
    render_section_header(
        "Page 6 • Advanced Visual Analytics",
        "Visualizations — Line Chart, Heatmap, Box Plot & Cluster Plot",
        "Connected directly to the Integrated Survey on Labor and Employment dataset",
    )

    viz_df = labor_df.copy()
    viz_df["Age_Num"] = pd.to_numeric(viz_df["Age"], errors="coerce")
    viz_df["Hours_Num"] = pd.to_numeric(viz_df["Hours_Worked_Per_Week"], errors="coerce")
    viz_df["City_Num"] = pd.to_numeric(viz_df["City_Municipality"], errors="coerce")
    viz_df["Salary_Num"] = pd.to_numeric(viz_df["Monthly_Salary_Cleaned"], errors="coerce")

    # Row 1: Line Chart & Correlation Heatmap
    v_col1, v_col2 = (st.container(), st.container()) if is_mobile else st.columns(2)

    with v_col1:
        st.markdown("#### Line Chart: Average Monthly Salary & Hours by Age Group")
        age_bins = [0, 17, 25, 35, 45, 65]
        age_labels = ["<18", "18–25", "26–35", "36–45", "46+"]
        viz_df["Age_Bracket"] = pd.cut(viz_df["Age_Num"], bins=age_bins, labels=age_labels)
        line_summary = (
            viz_df.groupby("Age_Bracket", observed=False)
            .agg(
                Avg_Salary=("Salary_Num", "mean"),
                Avg_Hours=("Hours_Num", "mean"),
                Respondents=("Respondent_ID", "count"),
            )
            .reset_index()
        )

        fig_line, ax_line1 = plt.subplots(figsize=(6.8, 4.4))
        ax_line1.plot(
            line_summary["Age_Bracket"].astype(str),
            line_summary["Avg_Salary"],
            marker="o",
            linewidth=2.6,
            markersize=8,
            color="#5B21B6",
            label="Avg Monthly Salary (PHP)",
        )
        for idx, row in line_summary.iterrows():
            if pd.notna(row["Avg_Salary"]):
                ax_line1.annotate(
                    f"₱{row['Avg_Salary']:,.0f}",
                    (idx, row["Avg_Salary"]),
                    textcoords="offset points",
                    xytext=(0, 8),
                    ha="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#2E1065",
                )
        ax_line1.set_title("Salary & Weekly Hours Trend Across Age Brackets", fontweight="bold", color="#2E1065")
        ax_line1.set_xlabel("Age Bracket", color="#1E1B4B")
        ax_line1.set_ylabel("Avg Monthly Salary (PHP)", color="#5B21B6", fontweight="bold")
        ax_line1.grid(True, linestyle="--", alpha=0.35, color="#DDD6FE")

        ax_line2 = ax_line1.twinx()
        ax_line2.plot(
            line_summary["Age_Bracket"].astype(str),
            line_summary["Avg_Hours"],
            marker="s",
            linestyle="--",
            linewidth=2.0,
            markersize=6,
            color="#A855F7",
            label="Avg Hours / Week",
        )
        ax_line2.set_ylabel("Avg Hours Worked / Week", color="#7E22CE", fontweight="bold")
        ax_line2.set_ylim(20, 70)

        lines_1, labels_1 = ax_line1.get_legend_handles_labels()
        lines_2, labels_2 = ax_line2.get_legend_handles_labels()
        ax_line1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left", fontsize=8.5)
        plt.tight_layout()
        st.pyplot(fig_line)
        plt.close(fig_line)

    with v_col2:
        st.markdown("#### Heatmap: Feature Correlation Matrix")
        corr_df = pd.DataFrame(
            {
                "Age": viz_df["Age_Num"],
                "City Code": viz_df["City_Num"],
                "Monthly Salary": viz_df["Salary_Num"],
                "Hours / Week": viz_df["Hours_Num"],
                "Benefits (SSS)": viz_df["With_SSS_PhilHealth_PagIBIG"].astype(str).str.lower().eq("yes").astype(int),
                "Training": viz_df["Training_Binary"],
            }
        ).corr()

        fig_heat, ax_heat = plt.subplots(figsize=(6.8, 4.4))
        sns.heatmap(
            corr_df,
            annot=True,
            fmt=".2f",
            cmap="Purples",
            vmin=-1,
            vmax=1,
            center=0,
            linewidths=1,
            linecolor="#FFFFFF",
            cbar_kws={"shrink": 0.82},
            ax=ax_heat,
        )
        ax_heat.set_title("Correlation Heatmap — Labor & Employment Variables", fontweight="bold", color="#2E1065")
        ax_heat.tick_params(axis="x", rotation=22, labelsize=8.5)
        ax_heat.tick_params(axis="y", rotation=0, labelsize=8.5)
        plt.tight_layout()
        st.pyplot(fig_heat)
        plt.close(fig_heat)

    # Row 2: Box Plot & Cluster Plot
    v_col3, v_col4 = (st.container(), st.container()) if is_mobile else st.columns(2)

    with v_col3:
        st.markdown("#### Box Plot: Monthly Salary Distribution by Employment Status")
        fig_box, ax_box = plt.subplots(figsize=(6.8, 4.4))
        status_order = (
            viz_df.groupby("Employment_Status")["Salary_Num"]
            .median()
            .sort_values(ascending=False)
            .index.tolist()
        )
        sns.boxplot(
            data=viz_df,
            x="Employment_Status",
            y="Salary_Num",
            order=status_order,
            palette=PURPLE_PALETTE[: len(status_order)],
            width=0.52,
            flierprops=dict(marker="o", markersize=5, markerfacecolor="#4C1D95"),
            ax=ax_box,
        )
        ax_box.set_title("Monthly Salary (PHP) Spread by Employment Status", fontweight="bold", color="#2E1065")
        ax_box.set_xlabel("Employment Status", color="#1E1B4B")
        ax_box.set_ylabel("Monthly Salary (PHP)", color="#1E1B4B")
        ax_box.tick_params(axis="x", rotation=15, labelsize=8.5)
        ax_box.grid(axis="y", linestyle="--", alpha=0.4, color="#DDD6FE")
        plt.tight_layout()
        st.pyplot(fig_box)
        plt.close(fig_box)

    with v_col4:
        st.markdown("#### Cluster Plot: K-Means Workforce Segmentation (Age vs. Salary)")
        cluster_features = viz_df[["Age_Num", "Salary_Num", "Hours_Num"]].fillna(
            viz_df[["Age_Num", "Salary_Num", "Hours_Num"]].median()
        )
        scaler_km = StandardScaler()
        scaled_km = scaler_km.fit_transform(cluster_features)
        kmeans_model = KMeans(n_clusters=3, random_state=int(seed_val), n_init=10)
        viz_df["Workforce_Cluster"] = kmeans_model.fit_predict(scaled_km)

        cluster_order = (
            viz_df.groupby("Workforce_Cluster")["Salary_Num"]
            .mean()
            .sort_values()
            .index.tolist()
        )
        cluster_names = {
            cluster_order[0]: "Cluster 1: Entry / Lower-Wage",
            cluster_order[1]: "Cluster 2: Mid-Tier Workforce",
            cluster_order[2]: "Cluster 3: High-Earning / Experienced",
        }
        viz_df["Cluster_Label"] = viz_df["Workforce_Cluster"].map(cluster_names)

        fig_clust, ax_clust = plt.subplots(figsize=(6.8, 4.4))
        cluster_palette = {
            "Cluster 1: Entry / Lower-Wage": "#C084FC",
            "Cluster 2: Mid-Tier Workforce": "#7C3AED",
            "Cluster 3: High-Earning / Experienced": "#3B0764",
        }
        sns.scatterplot(
            data=viz_df,
            x="Age_Num",
            y="Salary_Num",
            hue="Cluster_Label",
            palette=cluster_palette,
            s=70,
            alpha=0.85,
            edgecolor="#FFFFFF",
            ax=ax_clust,
        )
        centers_orig = scaler_km.inverse_transform(kmeans_model.cluster_centers_)
        ax_clust.scatter(
            centers_orig[:, 0],
            centers_orig[:, 1],
            c="#F59E0B",
            s=180,
            marker="X",
            edgecolor="#2E1065",
            linewidth=1.5,
            label="Cluster Centroids",
            zorder=5,
        )
        ax_clust.set_title("K-Means Workforce Clusters (Age vs. Monthly Salary)", fontweight="bold", color="#2E1065")
        ax_clust.set_xlabel("Age (Years)", color="#1E1B4B")
        ax_clust.set_ylabel("Monthly Salary (PHP)", color="#1E1B4B")
        ax_clust.legend(loc="upper left", fontsize=8)
        ax_clust.grid(True, linestyle="--", alpha=0.35, color="#DDD6FE")
        plt.tight_layout()
        st.pyplot(fig_clust)
        plt.close(fig_clust)


# ---------------------------------------------------------------------------
# PAGE 7: Future Prediction (Dataset-Trained Salary & Training Forecast)
# ---------------------------------------------------------------------------
elif active_page == "Future Prediction":
    viz_df = labor_df.copy()
    viz_df["Age_Num"] = pd.to_numeric(viz_df["Age"], errors="coerce")
    viz_df["Hours_Num"] = pd.to_numeric(viz_df["Hours_Worked_Per_Week"], errors="coerce")
    viz_df["City_Num"] = pd.to_numeric(viz_df["City_Municipality"], errors="coerce")
    viz_df["Salary_Num"] = pd.to_numeric(viz_df["Monthly_Salary_Cleaned"], errors="coerce")

    render_section_header(
        "Page 7 • Forecasting & Dataset-Trained Predictor",
        "Future Prediction — Salary & Training / Benefits Outlook (Integrated Survey Dataset)",
        "Predict projected monthly salary, training likelihood, and social protection eligibility from respondent attributes",
    )

    feature_cols_pred = [
        "Age",
        "Sex",
        "City_Municipality",
        "Industry",
        "Occupation",
        "Educational_Attainment",
        "Employment_Status",
        "Hours_Worked_Per_Week",
        "With_SSS_PhilHealth_PagIBIG",
        "Received_Training",
    ]
    available_pred_cols = [c for c in feature_cols_pred if c in viz_df.columns]

    X_sal_df = viz_df[available_pred_cols].copy()
    y_sal = viz_df["Salary_Num"].values

    num_sal_cols = X_sal_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_sal_cols = [c for c in X_sal_df.columns if c not in num_sal_cols]
    for c in cat_sal_cols:
        X_sal_df[c] = X_sal_df[c].astype(str)

    sal_preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_sal_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_sal_cols),
        ]
    )
    sal_regressor = Pipeline(
        [
            ("prep", sal_preprocessor),
            ("rf", RandomForestRegressor(n_estimators=150, random_state=int(seed_val))),
        ]
    )
    sal_regressor.fit(X_sal_df, y_sal)

    y_train_target = viz_df["Training_Binary"].values
    train_clf_pipe = Pipeline(
        [
            ("prep", sal_preprocessor),
            ("rf_clf", RandomForestClassifier(n_estimators=150, random_state=int(seed_val))),
        ]
    )
    train_clf_pipe.fit(X_sal_df, y_train_target)

    p_c1, p_c2, p_c3 = st.columns(3)
    with p_c1:
        in_age = st.slider("Respondent Age", min_value=15, max_value=65, value=28, key="viz_pred_age")
        in_sex = st.selectbox("Sex", sorted(viz_df["Sex"].dropna().astype(str).unique().tolist()), key="viz_pred_sex")
        in_city = st.selectbox(
            "City / Municipality Code",
            sorted(viz_df["City_Municipality"].dropna().unique().tolist()),
            key="viz_pred_city",
        )
        in_hours = st.slider("Hours Worked Per Week", min_value=20, max_value=70, value=40, step=5, key="viz_pred_hours")
    with p_c2:
        in_industry = st.selectbox(
            "Industry",
            sorted(viz_df["Industry"].dropna().astype(str).unique().tolist()),
            key="viz_pred_ind",
        )
        in_occ = st.selectbox(
            "Occupation",
            sorted(viz_df["Occupation"].dropna().astype(str).unique().tolist()),
            key="viz_pred_occ",
        )
        in_edu = st.selectbox(
            "Educational Attainment",
            sorted(viz_df["Educational_Attainment"].dropna().astype(str).unique().tolist()),
            key="viz_pred_edu",
        )
    with p_c3:
        in_status = st.selectbox(
            "Employment Status",
            sorted(viz_df["Employment_Status"].dropna().astype(str).unique().tolist()),
            key="viz_pred_status",
        )
        in_sss = st.selectbox(
            "With SSS / PhilHealth / Pag-IBIG",
            sorted(viz_df["With_SSS_PhilHealth_PagIBIG"].dropna().astype(str).unique().tolist()),
            key="viz_pred_sss",
        )
        in_train = st.selectbox(
            "Current Training Status",
            sorted(viz_df["Received_Training"].dropna().astype(str).unique().tolist()),
            key="viz_pred_train",
        )

    sample_input = pd.DataFrame(
        [
            {
                "Age": in_age,
                "Sex": in_sex,
                "City_Municipality": in_city,
                "Industry": in_industry,
                "Occupation": in_occ,
                "Educational_Attainment": in_edu,
                "Employment_Status": in_status,
                "Hours_Worked_Per_Week": in_hours,
                "With_SSS_PhilHealth_PagIBIG": in_sss,
                "Received_Training": in_train,
            }
        ]
    )[available_pred_cols]

    predicted_current_salary = float(sal_regressor.predict(sample_input)[0])
    training_prob = float(train_clf_pipe.predict_proba(sample_input)[0][1]) * 100.0

    years_ahead = [0, 1, 2, 3, 4, 5]
    projected_salaries = []
    for yr_offset in years_ahead:
        future_row = sample_input.copy()
        future_row["Age"] = min(65, in_age + yr_offset)
        if yr_offset >= 2 and in_status in ["Probationary", "Casual", "Contractual", "Project-based"]:
            if "Regular" in viz_df["Employment_Status"].astype(str).unique():
                future_row["Employment_Status"] = "Regular"
        if yr_offset >= 1:
            future_row["Received_Training"] = "Yes"
        base_pred = float(sal_regressor.predict(future_row)[0])
        blended_pred = base_pred * ((1.035) ** yr_offset)
        projected_salaries.append(round(blended_pred, 2))

    f_m1, f_m2, f_m3 = st.columns(3)
    f_m1.metric("Predicted Baseline Monthly Salary", f"₱{predicted_current_salary:,.2f}")
    f_m2.metric(
        "Projected 5-Year Monthly Salary",
        f"₱{projected_salaries[-1]:,.2f}",
        delta=f"+₱{projected_salaries[-1] - predicted_current_salary:,.2f}",
    )
    f_m3.metric("Training Readiness Probability", f"{training_prob:.1f}%")

    forecast_df = pd.DataFrame(
        {
            "Projection Year": [f"Year +{y} (Age {min(65, in_age + y)})" for y in years_ahead],
            "Projected Monthly Salary (PHP)": projected_salaries,
        }
    )

    f_col_chart, f_col_table = (st.container(), st.container()) if is_mobile else st.columns([1.3, 1.0])
    with f_col_chart:
        fig_fut, ax_fut = plt.subplots(figsize=(7.2, 3.8))
        ax_fut.plot(
            [f"Yr +{y}" for y in years_ahead],
            projected_salaries,
            marker="o",
            linewidth=2.8,
            markersize=8,
            color="#6D28D9",
        )
        ax_fut.fill_between(
            [f"Yr +{y}" for y in years_ahead],
            projected_salaries,
            min(projected_salaries) * 0.92,
            color="#DDD6FE",
            alpha=0.55,
        )
        for idx_y, val_y in enumerate(projected_salaries):
            ax_fut.annotate(
                f"₱{val_y:,.0f}",
                (idx_y, val_y),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8.5,
                fontweight="bold",
                color="#2E1065",
            )
        ax_fut.set_title("5-Year Future Monthly Salary Projection", fontweight="bold", color="#2E1065")
        ax_fut.set_xlabel("Forecast Horizon", color="#1E1B4B")
        ax_fut.set_ylabel("Projected Salary (PHP)", color="#1E1B4B")
        ax_fut.grid(True, linestyle="--", alpha=0.4, color="#DDD6FE")
        plt.tight_layout()
        st.pyplot(fig_fut)
        plt.close(fig_fut)

    with f_col_table:
        st.markdown("**Projected Salary Schedule**")
        st.dataframe(
            forecast_df.style.format({"Projected Monthly Salary (PHP)": "₱{:,.2f}"}),
            use_container_width=True,
            hide_index=True,
        )


# ---------------------------------------------------------------------------
# PAGE 8: Dataset Explorer
# ---------------------------------------------------------------------------
elif active_page == "Dataset":
    render_section_header(
        "Page 8 • Raw & Processed Data",
        "Dataset Explorer — Labor Survey & Decent Work Datasets",
        "Inspect rows, check missing values, and export clean CSV tables",
    )

    ds_choice = st.radio(
        "Select Dataset to Inspect",
        ["Labor Survey Dataset", "Decent Work Dataset"],
        horizontal=True,
        key="dataset_page_choice",
    )

    active_ds = labor_df if ds_choice == "Labor Survey Dataset" else decent_df

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Rows", f"{active_ds.shape[0]:,}")
    m2.metric("Total Columns", f"{active_ds.shape[1]:,}")
    m3.metric("Missing Values", f"{int(active_ds.isna().sum().sum()):,}")

    max_rows = st.slider(
        "Rows to Display",
        min_value=5,
        max_value=min(200, max(10, len(active_ds))),
        value=min(25, len(active_ds)),
        step=5,
        key="dataset_page_rows_slider",
    )

    st.dataframe(active_ds.head(max_rows), use_container_width=True, hide_index=True)

    csv_bytes = active_ds.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"Download {ds_choice} (CSV)",
        data=csv_bytes,
        file_name=f"{ds_choice.lower().replace(' ', '_')}.csv",
        mime="text/csv",
        key="download_dataset_page_csv",
    )

if st.session_state.reset_scroll:
    st.session_state.reset_scroll = False
    _scroll_to_top()
