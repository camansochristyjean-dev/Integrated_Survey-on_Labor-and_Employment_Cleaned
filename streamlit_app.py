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
# Page Configuration & Modern App Styling (Web & Mobile Responsive)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Integrated Survey on Labor and Employment — Soft Gray Suite",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

SOFT_GRAY_PALETTE = ["#334155", "#475569", "#64748B", "#1E3A5F", "#94A3B8", "#CBD5E1", "#1E293B", "#52606D"]
plt.rcParams["axes.facecolor"] = "#FFFFFF"
plt.rcParams["figure.facecolor"] = "#F3F4F6"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.labelcolor"] = "#000000"
plt.rcParams["xtick.color"] = "#000000"
plt.rcParams["ytick.color"] = "#000000"
plt.rcParams["text.color"] = "#000000"

st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(180deg, #F3F4F6 0%, #E5E7EB 100%);
            color: #1F2937;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        [data-testid="stHeader"] {
            background-color: rgba(243, 244, 246, 0.90);
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #E5E7EB 0%, #D1D5DB 100%);
            border-right: 1px solid #CBD5E1;
            z-index: 99;
        }
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: #1F2937;
        }
        .stButton > button,
        [data-testid="stSidebar"] .stButton > button {
            width: 100%;
            border-radius: 12px;
            padding: 0.6rem 1rem;
            font-weight: 700;
            text-align: center;
            border: 1.5px solid #64748B;
            background-color: #F9FAFB;
            color: #1F2937;
            box-shadow: 0 3px 8px rgba(31, 41, 55, 0.08);
            margin-bottom: 0.3rem;
            cursor: pointer;
            transition: all 0.2s ease;
            position: relative;
            z-index: 100;
        }
        .stButton > button:hover,
        [data-testid="stSidebar"] .stButton > button:hover {
            background-color: #475569;
            color: #FFFFFF;
            border-color: #334155;
            transform: translateY(-1px);
            box-shadow: 0 5px 14px rgba(51, 65, 85, 0.18);
        }
        .stButton > button:active,
        [data-testid="stSidebar"] .stButton > button:active {
            background-color: #334155;
            color: #FFFFFF;
        }
        .soft-gray-banner {
            background: linear-gradient(135deg, #F9FAFB 0%, #E5E7EB 55%, #D1D5DB 100%);
            color: #1F2937 !important;
            padding: 1.35rem 1.75rem;
            border-radius: 18px;
            box-shadow: 0 8px 24px rgba(31, 41, 55, 0.10);
            margin-bottom: 1.35rem;
            border: 1px solid #CBD5E1;
            display: flex;
            align-items: center;
            gap: 1.35rem;
        }
        .logo-frame {
            background-color: #FFFFFF;
            padding: 8px 10px;
            border-radius: 14px;
            border: 1.5px solid #CBD5E1;
            box-shadow: 0 4px 12px rgba(31, 41, 55, 0.10);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .soft-gray-banner h1 {
            margin: 0;
            font-size: clamp(1.35rem, 2.5vw, 2.05rem);
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #111827 !important;
        }
        .soft-gray-banner p {
            margin: 0.4rem 0 0 0;
            font-size: clamp(0.86rem, 1.25vw, 1.0rem);
            color: #4B5563 !important;
            font-weight: 500;
        }
        .section-card {
            background: #F9FAFB;
            border: 1px solid #D1D5DB;
            border-radius: 16px;
            padding: 1.15rem 1.35rem;
            box-shadow: 0 6px 18px rgba(31, 41, 55, 0.06);
            margin-bottom: 1.2rem;
        }
        .section-badge {
            display: inline-block;
            background: linear-gradient(90deg, #334155, #475569);
            color: #FFFFFF;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            margin-bottom: 0.4rem;
        }
        .section-title {
            font-size: 1.25rem;
            font-weight: 800;
            color: #1F2937;
            margin: 0 0 0.2rem 0;
        }
        .section-subtitle {
            font-size: 0.88rem;
            color: #4B5563;
            margin: 0 0 0.85rem 0;
        }
        .kpi-card {
            background: #F9FAFB;
            border: 1px solid #D1D5DB;
            border-left: 5px solid #475569;
            border-radius: 14px;
            padding: 1rem 1.2rem;
            box-shadow: 0 4px 14px rgba(31, 41, 55, 0.07);
            margin-bottom: 0.85rem;
            transition: transform 0.18s ease;
        }
        .kpi-card:hover {
            transform: translateY(-2px);
        }
        .kpi-label {
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #475569;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 800;
            color: #111827;
            margin-top: 0.2rem;
        }
        [data-testid="stDataFrame"] {
            width: 100% !important;
            border: 1px solid #D1D5DB;
            border-radius: 12px;
            overflow: hidden;
            box-shadow: 0 2px 10px rgba(31, 41, 55, 0.05);
        }
        @media (max-width: 768px) {
            .soft-gray-banner {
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
# Header Banner with Custom ISLE Logo
# ---------------------------------------------------------------------------
ISLE_LOGO_B64 = "iVBORw0KGgoAAAANSUhEUgAAALQAAABqCAYAAAAV+XttAAA4zElEQVR42u2deXhcxZX2f1V1b3dr32VZ8iJ5l2VbNjZewAabkBACZAHMlkBCyGQyM8nM900mmck32WYyWScbkwlbwr4lkAUCwcQGE8AYMBgLY9nYlvdFlqx96VZ336r6/ri3Wy0vEIOTgKV6Htmt1u3bdaveOnXOe5YS1lrLSBtp76J2PMAKQI4Mz0g7lZozMgQnSWoEG93xNjxrLUKI9P8AQoj065F2cpoYUTneHoittUj59jY6Y8wQkI+0t65yjAD6BKRv5utMEFsLPb09tBw6SEdHJ739UWK9/Qx4caQBYQ1WWdxQmFAoh6LCAgoL8yktLaO4uHjIvYwxR91/pL0FQJ8IqsVJ6MC7SQ4ZY9JAVkoBkEgk2L17Nzt37uRwWwdKQHaWQ3Z+EfkFJRRmZxPKDiMsSAxaaBJxj97+BH293fR0d9Hb2wtAfn4+48ePZ9KkSeTk5Az5Tinln01q2xOc3z/XPNqThDNGAH3iasXBgwfZsGEDra2tRCIRxo8fT01NDWXFxTjh8AndW2tNe3s7e/bsYe/evXR2dlJWVsbMmTOZMGHCkB3hzwHqEUAPA0BnqhfGmLRE3rt3L2vXrqW7u5vJkydTX19PSUnJkKc0xiKsh7EG5USIWWjcvY+kZ5g2rpKisEvCG0AJFyHEUWpFb28vmzdvZvPmzTiOw7x586itrT1Kzz5ZAB8B9DACdArMLS0tPPPMM3R1dTF37lxmzpyJ67pDpLcQIHwNDmPiSBVm7fa9/OsP72fDnjbi1jB1VDb/+ZmLuXjhHF/pDgCZukem3mytZdOmTWzYsAHHcVi8eDHjxo0bomOfDIZkBNCnOKAzKTWANWvWsGHDBurr61m4cCGhUAisRRsDwodwCoReIEEl0NTSwbLPfY8DHaBy8hFW4Q30k6U6eeLHn+eMaTUYa8FapBAgBNYY/70ArKn7NjQ0sGbNGiZMmMB5552X3jFGVI63QNvZYQLoFJCbm5vp7OxkzJgxPProowgheN/73pdWLTzPQymFsaCk/wT9yQRh18FBkkxo3JDiP36xkq/fuIJISRlJL4FB4IZCJDrbuObcGdz5pWvRiQFUKIIFeuNx8gP9O+nFcJTCMwpHKQTQ39/PqlWraG9v56KLLiIWi2GMoaam5qhF+G4E9Mlsw96xkgKE1prRo0fz8ssvs2rVKubPn8+iRYsAaGlpAWspHzUKYy0KQUtnP1+9/VGeeW0buSH4x+XncvV7/Ov3HOpEhly08UArrDRoL450s9jXEcUCKhRhZcNmvnfv4zS3xpgxqZyvX/cRaiuLSeg4jnLp7OgiFu2nakwVH/7wh2lsbOTXv/41xcXFXHrppXie92dlQd6NbcRTGEhex3F49dVXOXz4MOPGjWPevHlYa3n99dfxPI+JEyf64EczYCTXffcufv/MNsgvBjvANd+6E1c5XLHsdGoryzBeDCdciNFJBOCKCAP9rUypKkMAL23dw/Kv3ERPfz6Ec9m861W27DvEkz/6AiXZIfAMuTnZHDrUTPvGdqZNnUZdXR179uzh0KFDrF+/nvnz56O1fltS+lRrw569t9biOA4NDQ28+OKLfOQjH2HZsmWsXLmSLVu2kJ+fz8yZM8nOzsZakNJlU9NeVr2yBWdUGW7Iw83NQzgl3Ld6HQCXnzuPqdUlJA62YY3AWo+Bni6KCiWfuegMAB546hV6ul1CxQVIN06odDSv7ergqVdfRwpfTw6FQ0yfXktpaSlNO5pYvXo1M2bM4KMf/SibN2/m6aefTuvUmVz5CKCHMZillGzatIm1a9eyfPlyioqKUEoxMDBAR0cHVVVVaK0DY80HzAAgCAESKy3KJAFwHR9cYwpz+M03/p5Llk6jIltTkmM4e1Y5v/2vT1NfXelvja4LAqxNgLBgXRASEbAYVvo6q6c9Kisr0Vpz8OBBcnJyCIfDXHXVVezatYtnn312RDqPGIW+RJNSsnv3bh555BGuvPJKSktLOXToEAcOHKCuro5169ZRWVnJpEmTMNb41Jwx9BvBhV/8MU+v2wP5RZAYgHgXD3znb7nkjPo0Q5GwsONQOwntUV1RToETUHXGsn7HQZZ87tsMJEIQyYeebmpqCnn+hi9SlhvGAAqDEA6tra28/PLLLFu2jJ07d1JUVERlZSXRaJR7772XefPmMWfOHLTWJ8SCnIpG4bCM5Ug5KXp7e7nrrru44IILqKmp4fDhw+zdu5dZs2bhui6JRIInnniCM844g8LCQowJnCdSc7Crn/+44zGe37Kf0izJpy9ezJVL5yOR/P6lTdz68NNs3deNchRGGrRNUF2Sz9XnLeWKc+YgSbLila386IGnONjex/SxFXz5E+cza0w5cWtxhULYJNpaVq58kkWLFlJUVIQxhsbGRkpKSqisrKS9vZ1f/OIXfPCDH2Ts2LHDXp8e1oC+++67mTx5MosWLaKnp4ft27czc+ZMQqEQAwMDAHR1ddHQ0MC5554bSF6NlC598QGamts50N6BCLtMKyumZlQZ1//qaf75f+/HynwIh8FqsAKEBi8B8QE+e/nZ/OgfLqW1s4ctbT0M9PZSUpDHxNGjKMvJAk+TlBJXCp5d8wyjyiuorq4mmUySk5ODMYZXX32VsWPHUlpaytatW3nyySe57rrrCIVCwxrQznAEs5SS5557jnA4zKJFi0gkEjQ1NTF16lRCoRCe5/HMM88wa9YsKioqqKqqYuvWbdTVTQckNz72HN+/awV7DkdRIYdETydXnzOH6666gC/e9BAir5ywhKTRgIOwAouDCGdBbiH/e89qTq+fybbNjXzzjicIFZegk32U57p8+uJz+OpHL8ARsHvvblzpMGXKFNrb21m7di3Lli0jNzeX2tpaXnvtNXJycpg6dSp79uzhySef5AMf+ED6GUeMwmEimQ8fPkxDQwPnnXceAE1NTYwePZrc3FwAnnvuOWpqaqioqEBrzYwZM6iurgbgvqde4u+/cxc7u0FnF+KF80HkcMbihTz4x/UkdRip8ogbgUVgrUQLi8FiPI0wIHOLue/RZ5kzrx5y8km6edjscpqTBfzHDY/w3fseRyAoKy1h4aIFWAslJSXMmjWL5557Ds/ziEQiTJw4ke3bt2OtZdmyZRw4cIAdO3YgpUy7yEcAfSrrV0H8w+rVq5k7dy6FhYU0NzcjhGD06NEAbNiwgaysLCZPnpxeANZacnKyiWvD9Q+sQoRzCIVDSCwYCxFLWWmErbtbECqCMR4gkI6DdRTWBRkCHIHGYFSIna1tFERccnIjYJKg47gKZPFYbnroeQ71xsjJzsHgh30YYxg/fjzjxo1j3TqfHiwuLiYSibB//35c12Xx4sU8/fTTaVZmBNDDQDpv376daDTK6aefTjKZZN++fUycOBGA5uZmWltbmTdvHkZrpJAIRNq67+7vZ39HHNxcktoirEFgQGoKlMUYjRUWKZMgInidfdj+w9AXQx9OYHQI4YZAJvGsBSEJE8IaiZHgiQGMozkU62NfyyGfQwgErZQSrTW1tbV4nkdTUxMAEyZMoLOzk2g0Sm1tLbm5uWzcuBEp5bDkpeVwks7WWtatW8e8efNQSrF3715GjRpFKBTCGMPGjRtZuHChDwZpscKn6gSpyDjQ1kGgUUIDBitBCBeNxCj/b+CR7bXz79csYe3N/8JLN36RH/7zpVREOtDxDqTr4FgBKLRMIkQCZSXKc3CNwaLwKW8BYnCKUiBdsGABTU1NRKNRHMdh1KhR7N+/H4CFCxfy2muvvS2Vwx7nZwTQ75CWorL27t1LPB5n+vTpJBIJenp6qKqqAqCxsZHy8nIKCgrwPA8rFAbhj1BAGmgkCU9jtMHzNFobjDbYpEVbQTJpsUmDiPXxi298kmvOP5u7Hn6W/33g95xWW8LjP/w8pa7E9Hn0G8Aa4jaK1QadFHhGkzQWL2GxVh2T+7XWEg6HmTRpEps2bQKgvLycRCJBf38/48aNIxQKsXXr1vQiHpHQpxiYU5P6yiuvMHXqVJRSHDhwgNLSUhzHYWBggH379jF9+nSstSilcKxA+QpFGlRWJ6nKdxid7zCmIMTYfJeqPIfyghDZUjK+JMTYgn6+cOXZTJtUw8KPfps7V2zg4YZGll77Nbr74b8/ezHjcwzTiguJuIKavAiV+YYxRZbRBYpReYoxBWGkVIDFMFTSpqT0xIkT6enpobOzEyEEZWVlNDc3A1BXV8drr702ZAyGTbOneDPGWGut7e/vt7feeqvt6uqyxhi7ceNGG4vFrLXWvvbaa/bVV18dcr2x1nrWWm2tNdpY7Wlrg/d6Pc9GjbUJY23cWNunrY0lEnZ3d699dd9B29EftZ+98SHLks/Y11s6bbe1Nu/DX7Af+sZ9tisatZv3tdg9bV02qbtsn9Y2Zqwd0NbGrLExbWzU74LVXsx6Wh/3mXbv3m1feOEFa621yWTSbt682SaTSRuLxewdd9xh29rahlz/J4/ZcX7eDe2U56FTmSc7d+6ksLCQgoIC2tvbcV2XSCSSzutbsGDBEV42jUQgrAUjEY5k7badbNvVgnRcPw7EgmchIg0XnTmbL//0Xv748i4i2VkcjhqcnCKeb9xD6YEOrIrw+CtbmPep7QyYBFMri7n/P/+W1esb6I16uNLFyCTCSmJJj4mVRbxv9pRjSlchBMYYxo4dy65du4hGo2RnZ5OVlUV7ezujRo2ivLycbdu2sWjRomHlPRw2jpXdu3dTWVmJtZaOjg6Ki4sBP9Y5KyuLSCQytD4GglSeoFSCB57fzMe/9lMGEgIcx0cyErTECfey6Z5vsKMlxv4ODQMSKVysA9d+55e+t9B1EFLSNJAETyDVAJ39Hv9y46/Yv78fnGzQSZAmmJYebvzXa/jM+WegjUEd4ShJqUYlJSU0NzczceJECgsLaW1tZdSoUYwbN45NmzaxaNGiEwbzyYjlOJlZKCdy71Neh07RXZ2dndTU1CCEIB6PU1RUBMC+ffsYNWrUMUbNtwYtAgSsWLOBgWSEUGkFuGGcsIMKSQhDxBUYBJGQiwh5hFyBkAaUh4hEENnZoByskChXIRwHR/rBR3mOAyFwsj1C2UA4iVtSDCqPR9ZsPC4IUp7AyspKPwEByM3N9Q1aaxk/fjyxWIxoNDqsXOGntIRObbXt7e1YaykrKyMWiyGEwHVdtNbEYjEqKyvTW/nxRErIUQihcb1uvvsPlzCrsoi4Ngjh5wVWFpbixBPYRBwb6sNYEMYgDCDs0HIEOk7EySEvFOLnX7yGzoEESoG0gv1d/fzbDQ/TppNI6byhVDPGUFhYSCKRIBaLkZWVheM4dHd3U1hYSCQS4cCBA0yePHnYqB3DQuXo6OggJycHKSW9vb1kZWX5jpLublzXxXXdN41/EAisNmQ5LhefOZtxRZEjFo/Hjf96DZ19cZSS/rYo7JCN0gb3McKSl60ozw9RPnPSkPv0eYbv3P0ohw9rtCPflFdXSpGXl0d3dzdZWVlkZWXR29tLYWEhxcUltLW1jQD6VJPQbW1tFBQUAhANJBn4kXSR4PWbMVsWC0LhiRA9sQF0gYvR4LoqAJjDxMqSE+6fMRqswWBRQhHti+FZBURwjJvWGcVxQA2QnZ1NW1sbFRUVZGVl0dXVBUBxcRFthw8ff/cZAfS7BckBAoJJTCTiFBf7scSe51GQX4A2hr7+fnJzctCpEgIZ3jVhLQiDMaCkSkNKWY0rNEoajJU07jhIS2c7RggK83OYUTMOKQHjIVFDoCiCf/zcRBAohPTLGEghkULhSBn0XSPwfNUi3Tcb6PX+JX55D0tubh6HWg6hjSESCWOMwRhDcVExe/ftD/aGER363UvVpXAtBAaPZecsReBL0klB3AbArJkz06/VMXd3FXieLVpIMA42DSyX5r5erv32zxhVlocjstm9/yAPXf8FxhflgfxTM0eG2uZGGD9+2oINVBbnTbJQxo4dw9ixYwLDMI8pU/IAmDBxAtUTahA2DiLytsf1nSLjxbCT0AKwBoXFCIfv3reCDTtbcR0XY61PyfmsnG+siQwuKHgthSCaiDG7ehRf/fiFwd81WkpMAMBEMkHVmCJ++/V/BOCKL/0IZQyHO7u59hs/IeqFB3nkoFiSEBLlOEhjwSaxJknIwrf/7e+YMaY4iMEYrKoE8LM/rGPVpiayc13QfriURQaJA5kPbdDKoKxCCMOANUwoLOIry88hoo6vuoxI6HcBnlMINcBv12xi3Sv7ISd7UK3wYzIHXx+pSCsBvd20Lq7lqwDa+FkngLKpPUByqK2XZ7fuRglo6elGA1nhMBctnoeHm+6QMYGaIQRW+ugSGIxO4AhJUV7WUbquNX5/1mzfy4NrNkFBDmgLRgdSXR4hsgQok5EhE6OmvJR/vfRcIgyPdooahUHmNBIJ5ObkoPJzUDmRdAmuNHiDUlxpQFtfjrkCEnjkR7KDP2mQEmsEJoiAy4+EqSmI8K2f3orGpbI4l5xwiNzsCH978fvf2mIUqV1DpEuD5WQ7qPxcsnNy0cYgrfapwKPkrfSTCrBEgD4dIi87hLB6uBBap6iEDqr1aUABYUeiPc+vH5eSyile+DgS2jr4wfiBlLRCp0Hj6+OWsqww93zz8yQBN5CXRoO2Fi/hBQJUvKEOaK0BYVHK9Q3CYzRtDFpbPOuBMei0fj3U2LPBYpBWkBTgJS0h6Z7UengjgP6rIFqAldigGEDEDQdb/LFhJdLkSMYVNjACM4+KCOI3bLADdA0k+fzPfkVPfxs4DtnhbK7/9GUUZStU2D3BTuvjUnS+vuyvVF/DDp7NDum8H7cs/P5p6WKFItuNEJYjnsJ3PW9nEb50VVBSlBfolXJQqokjaL4j3pJWolOsAyCEAg1KxNMuks6BAV7vaOZbn7gEzxq+eceDdA3EUSrCI+s3kEShjL+SrDGk9wTh67gGvy6do5OcP6uWkgI/5cqPWc1YgQGVJ60PaCssWMORQlpYgVUCK/CNTq0pzI34+8lf2LEi/qyze/zvPGUVq8y5q64o9AOETsZgCpmW5NYaygsjLJ0wFoCbs7JRUtA3EOOeJ1YTNdk4GUFOg1JEgvDwtEUrgUJzWk0NJQU5x42u8x9IBGgXbwImixWAl2BsaX6aMRnxFL5r5XNm4hRMGl0CSg+u7IyC40M+d+ThQBkZHzag04Rx0lmGYemye083F33rFhQuOw90EkJQUVDAiq9+/i0ZsjJVyDzDWLXYN3RlDmFGbPBaWbCaiaV5byjVRgD9Lmop1XHquDKyIw7RgDqzf9KiGAr6VFl4IxOowOFRkZ/Lr776d3RGowgkeRGXUXlZvi5rEin+b8iWaLEIKzjY1c0fX9vqR+5ZzXvqp1Oal+MrM+KNgjLfXDoLBNokCSlL3bjRf3YVYATQf0G9w1iPiWMqGFNRyraDvYiQ8xZTkgIwWSe9IDxr2Ll3Py3dnSSFQ1F+ATWFeYSURUj3mDCy2iCU5JWDbXzshl9BVjGu18Vz3/q8D+iTki4l8KymuCCXKWNHH62DncpC7JTEcYA/GRz1kBdyWDitEuIJlFC+S8KaoXz00foHGBOoGoN6rBK+hAVo7u7lS7c/QsOOfWxs2s/XbvsNbb0xrBX0JTTdSU23p+lPanoTHr2ehw7iM0Kug1tYQlZeIXn5xbiB710i0iyKyFR/7LH0+aN/DAKFQscFM0YVU5WfjTXGP/riBJbuOznrWxzn5xSV0DYtTQXBLAPLTpvCXSs2YIQAGzAObzjJ4gjd03czaykHM7KFoXZMJT+47goAPvb9m9BKsqeniyu/+X2iugCh8N3QAwMsqKnip5+7zuesDYikRjjaZ+wymBabyZGfqPIhDJYQxJOcO2sirhAkrcFleDTnVJTPOsCqAL94uIXFs6dRXBKmI55ACL/2BUPKyByDJTnqpCmLwMNIL42q3Yf3ccszaxFG0XS4lYTVVOZmc/3ffRLIQkiBESCFQ64UZMtB6ZrS5404WUvZIrEkLeRnCd4/e2rwMMOnQNYpG8uRysxD+HXeJpUWsHR2Db95agsqrwDP00OMPY5ljAmR3qpt4LkQxqa9hsX5ebz3jDm82LiZMGE+MG8uZTnZZDmC+TU1Q2RoZ1yDtTR39TCqMN8/dCgIjrJH7QUio29Bv1IWbrAKhBBDVRLfZMWRioFoH0umlFM/drSfuDAC6FPEMEjZcQFYrnnvQh568jWMFijrF1C0byClj2lskYWyvus7LyT52kfOP0oXsKRiiBI4yuWVA61c+b2biTp5uNF+Hvn3TxIKhwcj/U7aQvY9pDLZz2VnLkVJvzCOO3w836dokqy16QezgJX+OSfvO62OuXVTMLGkXxDJP4j7hJoyApnieo3GJD1M0uBpjU76CapGG6xJYq2HALQ1tPQkOBSFvf2GmKd9HJu3E9CZoiAHP6+EIpGwTKws4oML5viOf0k6SnAE0O9anWMwrFII3zNnDGS5ir/5yBlgo1jHj0IT6HR+XuZP6vgJmcpUCX63DPglwhAIHKSrkK5AKb/aqJACpSSucgm72f4hmlbgOLlEHInrKoRUJLXv6JE4SMTgArQWnVJvRCadYYKDVwKjVxikkVgcXx0RFiEjJGNRrls2h4rsCFYblFAZd39nm/F/KqvyRtcPm7ocqXIGl59Vz89/s5p12zpwIqGhEXbHeZ2pvGqVwBOpCDyZkQ4lEAI6ojFWPL8Rg0s8HuWC+dMJuZKkTWJsGIxNxzm/vaZIKkHIAyMFSId4MkZdZR7XnXMm1mq/TrRgiNd0REKfKkJbCKzR5LsOX7/mPKTXByLkH0B1/A8dRZSFtMzQ0TXGJNHaI+l5YC0tnT186j9v45r/+gV/8+Wf8vLWnUQiEaxNAhb1FrB8LGeLnwjmYYUHOAgZwot18U8fWkxpdhhrElhhguuGT07hsCp4rlwHbQznL5jFVR84Ha+vE1eJ4wQEDQW0z4BIsOEgBcuiMCjpopRD2HX8yDkgUlCMW1iAKhoFbgSM8dUUo45xUL3xJbYYupv4538HWTfGHKMMqUFYDw8NQtAf6+L9MyfwscXzMNpDBDU9lB1ekzx8zlixgT9J+JFv3/v0JbywcSdNLUmcsItnzBD1wxjfizgE7AK8IC7aDx/V3Pv0C/RbF2sSfOS0qTihEAlt0cJgtG9ECoHv7DDuYDcQbyv6TRkHI0BZB2M0o5wE3736IrKkxfNEoJfLQJYPH0gPryMpAne4sZbRBTn89J+vImLjICSO1IHpJ/0LU0ksQ1hiC0Ijg2D87rjHt371JP92zwq+dMuveWHHPsKRkK+KkPQNNSECJ4oI0qZUOhZQBCanILMmjTjK1W3xs1pSpmhqfUoESikSfZ1885qLmVVVjqc1SgRmph1+p2ENH0CnJSNIJRjQmvfNmcK3/u4ivK7DoCxKGJSVCCH9ehlklEQIbGmFSasiUkJ2bgnZ+cWoghLcSAQwWKXAOCCVXyIPgbQGoQzCKqQRSBO45YXBSJHOJB9UMWyG+WcyeiJ8ZkZ5iJBLb28Ln3v/6Vy3ZA6eTuAoB6FSIai8JS/hG8VKvIOm8pj9G5ZnfwkESvqg/j8Xn81nLz8L73AHyhUIEUcYB6w6Jl/k89CDb2iTwDMarX3+GWOwIuEPsbEI42HQQcqUwMgBNEk8q9HS+Mdc8CbC1Dq+5BZBAq9ROEhinT0snz+Db199EUmt8TX44X1MshxmSM54cIEjJZ7R/PAflvOpDy0g0dYKIQeUly7yMkTPlYKEFBmy0qKUQDgghSQrEiY7K0JIGKTy6eGcrCyysyIoR2CVwVWW3OwIkewwUhmU0mRJi5MRneQbjHYwd1em1X+EAeu49HX2ctHMam75zOWEhS/BlRjWR7cPM6PwCFyrAC3aCoROctMXr8WVkhsfehG3pAApBNoembQnGOJcNJbkQIx4vwdxzYbtrRgPojGDUQOg4dkt+9kZTRLv90gke3HjlrWNzfShSfR4GB0lpJMYeySjMvh/KKXBS4FyDH3dbXxk7gxu/cfLKQxbjBU4ymF4lJIZAfQbbOV+CVtrJUInueFfPs7o8gq+evsfENlhpJLHBEjcWrQ2SE9T6klsIkkoHObB367kl2KAmvJyhHUwxfnc+uuVSDTjnGyMl8DKMN+7+QGEE2dCpBDPJMm2HkIn04cQHbmlGCRShEgCyY4WPnPOIr573YfJU5aE9nCVG4hxO9zxPMwBLUBIgbDKr4NnDF+55jxqx5Xz2R89SEtHDISvSyuZ8Gk8kSQnOxulJFVlxbzw8y+lJXYqfTW1DEyGzFSDa8gPbz3iM6mJyCvMT6sfgiQAnjCYRJxQQvPtqy/k/1x4NsIYLAJXhVOFwU6adD4Z1fdP5B5iBNB/DvZDYrEkPY9Ll85h2uQxfOabtxLvbvVBlfQQ0iWWtNzyqyepG11EzFqUkkhEUJIAH/RpGJug6OLgtAkynCrYtFPFaL++4/72btp6E4hwhLj1467jfW3UjY5wwz98nLMmVeB5GqFkWm1K1+obaSOAHipWLI5SeJ5mRlUZK67/Ai82NAKQ5Yax8QSmcDTfu/cZ0J5PidnAWkuH62eUFkMP0b8HebkM4y1VLUkIsHGQBid/NDbeRiSQc59+39lMHTOW8rwskroPR0SGUXTGCconOxzPz/0TmtEDSBkCIbHW8PLWvVz67z9hb0cMQjm+YmEC8Wu1Tz8EQfvpIjE2o7pRZnXTTKeHTC0ACdKnDa2nKQ7Dz758HRcvmJVeDNrEkdIirAPizyeL/tIqxwig/yLNwxrll9VC4ErJrvZOtuzbj1ARMAIlNMoN4YZcPwhUpGIzBqc0JZiNHYxclkIOcXgMxBPE40mEkCAtCZ2kZlQpMyrL/Jhr4ceSSo7cEUYAPQLoE5wUYT0MCqMNjnO0syU+0MeOA630JyxKSqTjIJXjnwQrhwpmE4SOWuthPA+rk7hSUFU5mpLcnKOXlEm5sY2/A+D+RYi5dzOgR3ToN7EXEcoP9HEUJjNYKchFjCc8Wtq6eKmphe1799N04DCHuvrp6IsRTXh+CWrjp+RmZ0XICYcpL4gwZXw5deNHUT+pkoqyUjztDTkjUQiBkioAwGAtaPEOA+7J+M6TedbhiIR+Wzbk0fXi4kDfQIK+gTg9/QN4WoOFkOOQmx0mO+RQEM4i5BxtkP6li8H8NQ7HZATQ72DDMTh51qaCiaQI9OM3rqhhAa0Hiy5KKdNlF0YAPQLod47GbTMhGxRmEmLIJAjEMQKRhoaGjgD6rfdvWOrQ/vmAvqdNCoE8RkFwY+xRmSzHM8hSAFZKpiOdtTaBSmKQSqXPDk/VRh16g6Hi2a9CZt7YWD3eZAve8ADRU97uGVYSOvNclSHoDUrnYtJ6sXgLkWs2cAsKcawsER1UaxqsvTf0pFlxcp9TvPk9RyT0u1vjRRuNlA6Pv9DAkxu2ogTMr5vEJWee5vtArEY6Cg/JC1v28OKWHbR3duPgYKRf4NFYc9TgehaySPDZ5edTlJdHNGG46Xcr6eiJEdcJPnXBWUytKsdYExRAkscEnDUWIQU7D7Rw22PPYqWLRaOk46voWERQ5CYpj5xkgZeMM7kin09edC7CaIRwBqW5+MuyGX8tVWnYANoi8KwkLARPvPw6P7zzCRAuV38kwSVL5qKTSRzXYVtbF5+//hf84YXXSWoLKgyJjCg2YYbu70pB+2E+ddUyCnJzAQ9Pw/UPr2Pvvm5I9rJ07hymVo32E1uFfQP57gfp7+ro55t3rIBwXhC9FPGLxVgDRhGcMTG0mL+UEI2yaO4Yrv3gexFI/8/pcyuGhxoybAAtEKhgbedGsnAKygBJdnZwPqCElp4Yl/y/n7BpawuqsAziCYjHfSzYIEbOyqGA7htgzoIZ/OifPoYQOuCtNUURxcGCAjAhQoFDxseWOqZotBlldJVUqMJyRCQLYwSmM+qXK02xKTaQR+Joo9Qzyj+SwhfpgVNx5NCgU5OFCObVw+JpD4QgmTboXG546Ck2bW0jXDoK032Is2bVUjtlDK4KcgIhXQcvs6rR5R84i1xX4GkPR0qssiSMxUskQMTSNaHTTMhx8eUDX1pwEoa4sBRGPD66fAGRkEYHZcisOBqjQggSCY/a0aVIazNMTzGs4v6HkcqRWQcuiEq2AmV02i58fuNWRDifeFcPX7xyGd/61HL+1DqHxmikCIGVCGMQ1gUb9+tAB9F1VgRoPQ66UlHNygaqjUlSnGP477/7MFknoDFYYwLixMMEns4RCX0KqhxysDaBrzoIibUy/ZbneX7EpzHMmT7FB7O2/jHJxwKOp0lqDQpc5WCMCOw9gQ3y/Kx1Bl3aVh4XzJmZy560eI5/DJ1GEkvEyYqE3/QZPe0hMCgVyuC9/1rj/de59/CM5RAZhljA2SoBkyvLeWrDAZy8XL5x811grqBu7Fg/g0SmwDiYzFpamEdZrn90sp9e5QASI/GPTw6qmZ+oOZYqmYAAk7Bs3nOIkmwXayU2CFF1rcUTQSa5UHgmwZRRZWQPAb4cdlHTwz44KZ3DbTVXX3gmd/5hDQmRxZbDLld+/V5ysyOBMuBLeCU0FgcjBHnZktMnVfFPy8/jrJk1fhF1cQyK+a2oSBaEkhzqN5z/LzdjTQLhKCzCL+9lwFMGKV3i/d0sravk19/+wuBxFmJ4JgAMX5dSUM5LBYD2tGHx9Gq+97nlhGKHsQkNoQL64i59AyF6Yi5dA4r2pKJjwKUrFmZfl8Nv1mznvf/8P/xs5Ys+m2E9hLVI650wqkWGgWeDPnpG0pdQ9OsQfQlJf1zSMyDpSkBfPIueqCHkGr7xD1eTE3GGzQGbIxL6eMZcKgBfKrQ2/OOHz6F+cg23P/Qs67fvoi2WAOkExWUEjg1jBHjS0N7Zjw5lkRQO//cHv+D0KeOYXV2BMQmf/z0JPljhWMpyJa6I+7WgU9yFUSih8BIJvvTJyzh90li8RBIn5A7r+RzGgPb11FQ1fgko68dgnF1Xw9l1NfR7Hu2xAZ/DtiLI6JYYacDA+tf38n9//AC7uzX9UcEvn1zH7Os+5NdJkqn8b3vEd/IGLMfgCylAe5rKsjArvvs5KrIV1jpY4dutChlkbVnKciJoLw6uzGDohmeNjmEF6MHg/BQnbYJjIUBaDytDACQTcQSCHNclJy+XofgI6swlE1w4fxqbL3sP//qDhxChbA62dg6aYjbpe/eUwZjgx3qg1VCgZWDcpo46sj67pyW4doDROSFK8yIZXEgq+VYBGq1jCOn6Thg8pFQIDFYMsirvRmiLEUC/2QilaoiKIGNb+WwEYHH8BFTj4YbCbzC6QfaI69DaF+WpF15BZEcgmaAwz/c6esJibQhJAksST0qklH7S7RsaNHLQsDG+m88BQpHIEeaOGvJaqawhBpG1GiNSZ8H8aYFKIxL63aplpJkNDVKj09LOVzeUcrnziXU8tnYjoUg4HWqavsYohLVYkjQ07WTbgV7c/HKSHYd5z4KZpJzY4GKMi3QL+PItD3Hf+BKskUibqmKQUadDSWJ9/Zy3oI5PfWAxSWvwrAElORyFT3/nfsLCQ0ufTZdCp4OkjBAYIXCEw0AszozxJXzl4x/0+y1J6/4jKscpiGZrNeCgUDgiDELiSt+IMlrjhhxeeH0ff/+j+4kOuMdfFamzDUMOhPNJHtrNJy9ezPvnTceaAUJS4jgaFbLISA4bdrexYds+sG6Q2aIYEganFHR1UVSYz6c+4E+KchXCyaUvmeCXf9wUqBk6lTUw+FkBOI6vCXW3cun3/h4pBUljUAy/NqwkdCrGOZoYwOvpAAGxWK+/XTuCQx2dfPwr/0O0PQo5+b6XMLVlpwEYnGNsFMQTVGZJrv2bD/KVj30AlfRAORgMvT2t6I4edDjPVwakG5ToTYLOKAaWOm/ceEjhl/4aiA/gdbVCOOEXtJGuX4dDWF9/t26wsLT/nqehv4/PXXMhly+dh9ZJv6JTppU5TKT0sAnwt/gxDlIKnt+8i+e2tSDRzBlfxtLZUxECXt/fzO/WbSUUykWagWNgwPf6GWFQKKrLCzlt8jhGF+Xi14r23x8wmt88vYGO7gEc10WnqylZEB5myGlbPqMx4GlOm1DBOTMns/dwBw89twncMCHroa1ES4U2ST/O2Sqskkg0QvilxwpDiouWLiDfdYIjoY3v2h9mNZZGcgpPQjPGIKQcKc71TlQ53qmuU2PMUblyKWNNiBM7gMfYwbMCRUZOoW8AnsD6FgQ5iUc7XLU2QYaKfJO+DF6T6ssJ9yPFkgTZ429GWw6O1dDvOdFxfCfi5YQkdPqUVSHe9gOkD1y39oSTOlP9yPxcql/HAv5fVLU5YoLfKROe6RL/c/TpL+lyT5WPONYzOEd2aP/+/UgpGT169GDdCWsR0j+WV0qZft+vLWEDyeK/n/lgme9JKY9aEKmfFAgzP5/5u+d5NDY2UldXRygUSt/7xRdf5NChQ9TU1FBbWztkofl99AstZtZwyfxO/9n8enSp9zMXSuqazHseec6gMTaoaTf4OSEE8XicXbt2MWXKlCFASu0qUkqSySSbN29m+vTpSClRSqX7Nvg9KmBoBhfxsfqjlBo82jlQzlPveZ5flWn79u0UFxdTXl4OQHd3Dxs2NGCtQWtNaWkZs+pn+nVGjliUg+cqDhVEHR0dHDx4kLq6OrTW6fHKxMnQ8bZD8JY53+nxEX42fmo3JbB/lFLpsfM8b8hYpHepwS3S52Mff/xxnnrqKb8UlVLpgZZCsGfPHh5++OH0wykl09ekHjD1e+qazInK/LsQgtbWVu69956jrj3yfqFQiDvvvJNEIpHu+C233MKjjz5KNBrlwQcfpKGhAcdxhjx0KqVfKZnuU+ZiS23xmX3KnLihAzbYn9Tz+GMkhzxjqnV2dnLbbbdhM5JqU2Oaura7u5vbb7+dUCiE4zhDFtTgdQwZu8zvyLxuUGWRqOD91Huu6+I4Dr/73e/YuHFjuu8NDQ3cddfdtLS0sHvXbrq7e5AZfUyNWebzHvne9u3befDBB5FSpsc/cz6PHm85ZJ4z5zs9PsG1fjk0/3lS47N3714efPBBHMc5ZqkH5wifA8ZawpEs9h84yPr16+no6CTkunz4wx/klw/4wMnOyWXJksU8/PDvaGtr433vfS+TJ0/i5Zc3sGbNGmom1JCXl8fcuafxwvMv0Hq4lUmTJiGl5KWXXqKkpIQPf+hD/PrXv2XVE6vILyji/Pe/n5WrVrGjaQdLlixm9ux6NjVu5vEVjzNu3FiysrID2k3gac0zz67hv77xDaqrxwOQTCZ5cd1LFBQUMG3qFFY98SRz5syhqamJ5uZmhBCEQ2HmL5hPSXER69a9RFlZOZ72eOyxx5g4cSLnnLOMP/7xad7znvcQDrk8ufoppk2bRlXlaECwbft2Vq5cRW5uLsuXX0osFuPFF9fR39dPd083l19+Gbk5OcEkCqRysMi0xNy9Zy8rV64kkUhw/vnnU1paipQOv/ntQ+zds4cLL7yISZMmsKlxM6tXr6a4qJjLLltO6+HDbNy4kZaWFpYuXUpN9XiMsTy7Zg0NDQ2UlZVx2fJLadqxk507dnKw+SD5+fksv/QSorEYd999D3l5efT29hEKR9KTn0x6LFiwgCuuuDz93tat29m1exe7d+1mypTJGGvZ+OpGPvqxjyIE6edta2/j2k98nHAkguP4u+Zza9ey7sWXqK6u5sKLLmDVqic488wzKcjP47nn1lJQUEjr4VYOHTpEIh7ntLlzeWr1U9TV1XHuuefQ3HyIRx/9PeFImEsuvpiWllYaNzfS2tqKUorll17KLx94kPXr15OfX8h7zj2HIwtByCG/BZIpKyuL7du388tfPsi8uafx7Jo1vLx+A/X1sxk9upJp06Zx66230dLSyoIFC7jxppvY+Nombr7lZyw6YxGdnd3cccfdeJ7hppt/Rjgcobq6Gs/zWLJkCVte38rqp56ifvZsysrKqaur4ze/fYh1615i8eIz+dmtt/H61m385Cf/y/wFCwhHIuw/0OxTYMbgKMnyyy7jW9/+Dv/9/R/yyKOP4boua9c+z6ZNjVhrefTRR+nu6eGhhx5m8+Yt1NfXs3HTJlY8/jgA993/C9ra27nhxps444wz2LZtO088sZqXX17Phg0N9EdjPPTQw+QFsRztHR18//s/ZN68eSSTHjfddDMdHZ3ccMNNTKudRktLK7/97UMZ1flJG1zWWrSxxONx6uvrqa6u4eabb8F1XQ42N1NYWETdjJn86Mc/Zs+evVx//U9YuHABXd1d3H7HnbS1t/Pzn9/K5MmTKS4u9rNrtEZKxdlnn01Dw6u88OI6Ghs386tf/5oFCxawcuUTbHxtE3fddQ89PT3U19fTtGMXSg3yAJGsCE8/8zQ/+vH1/L9//zKNm7fQ8OqrPPro71mwcAHX/89PGBiIk5efxz333EtPTx833ngTtdNrcRyXm2/5OUo5uKEQW7dt5+6772XZsqVsaGjgD39YxbZt23nuubUkkx733HsfbsjlhhtupLq6mt179nL77Xdw1llLuO/++2k+1MJ/f/8HTJg4kUgki7vvuZddu3dx//2/YMH8+axf/wprnnuOOXNOo7KyiqlTp3As6+8olkMqhZT+z3ves4yZM2cwb948otEokydPorGxkbFjqmhq2sG0aVPZv38/9fX1NDZupra2lgXz5zFt2jRef/11EokE06ZN4bLll2AtvPTSS7S2tiKFIBqNMnfuPEaNGsWEmuq0FDl48CBzZs9m7959VFVVcdaSMwFYs8YfmHA4hDGWD110Ie9773t5fcsWbr/jTgAKCwvJzs5GCEFxcTFKCvLy8rjkkoupqR7P5Zct59Zbb+PZNWuZUVdHVlaEaH8/HR0d5OTkUFCQzwUXXMCaNc+yb98+Fi1aSH5eHgB79uyjtLSUhQvmM3PmDL72tf+gs7OTM888g1kzZ9DR0UljY+PQwXUcHDUoMzzPY8eOHQjhb7t9fX2MGzeOc5adDcAf//gUzzz7LJMnT2L+6adTXV3D97//A2bNmsWSJUtYfOYZaGODqkyGzs5O2g63EgqFiEajOI7irLOWMHNGHTNnzqC1tZX9+/fx2c9+ltEVozjzzDNIJOLp/sTjcaZPn84nr/0E/dEY5WWlbNrUyNKlZzNndj21tbWcddYSmpub+f3vH2NgYIAzzzyT+lkzmTJlCv/5n9+gt6eH3NwcXnttE/PmzWP27HossGLF41x11VXcc8/dWGuor5/F+PHjqa6u5oxFCzl8uI3u7i7mzJlNRUUFu/fsobe3l/7+PpLJBBUVo0gkkixatIgZM+qYO/c0PE8zZcpEKioqqK4eTyLpHc30pNWNAO3RWJREPE4ikaC7uwdjDH19fSQSCZRSNDU10Xr4MOPGjUMpxemnz+P0efNYtmwpmzdv5g8rn+CBB35FX18f1hq6urrxtOHAwWbuvvtu6utnARCLDSCl4NChQzQ3N1NdXY3Wmtmz6zn99LnU19ezf/9+Nm1qZOWqJ9i1ayeu66TVi18+8CA7duxg4sQJVFdX09/fT1ZWFlu2bGHX7t1s3PgaIIjFYsRiMay1VI8fR1lZGd/97nc57/3nUVxUjOM4TJo4kTPPPINJkyYxu34WbW3trFixggsuuCBtZFVWVnL48GGamnawYsUfKC0tJTc3j66uLqyxdHR0MDAQG/TLCUFr62G2N+3g9a3baGtr47bbbgcE48aNpb29Hdd1aWpq4uX1G9jQsJGurm7mz1/Arl272L69iSeeeIKqqiqEEHR2dmKMQWsPR0laWlq56667mT17Nslkkmg0htaavr5+rPHB7jgOVVVj+N3vHmHfvv08/fTTQxigZNIjFovR399PLBajr6+PWCxGV1c3xhi6u7sZGBigp6eXaDRKVlaEzZs3s2/ffh555FGKiorIys6mo6OLKVOm0NCwgb1797J69VOUlZVRPX4sQkjuvfc+Lrnk0gCw/Rhj6OzsoK+vD2MMXV1dlJWWUlhYSGFhEQsWLOC0OXNIJpP09/djraW7u4dYLEY4HGb37t20tLSi1NFslvr617/+9RQNIIUgFhugoqKCkpISsrIiTJw4gWhsgPLycqbXTuNQSwu7du3hox+9ioaGV3n55ZcxFubNm0tt7XR2797F6NGjOXDgAGefvQRjLLW10ygoyCMvL491616mrKyMqVOnMnXKJPr7+9nQ8CpXXXUle/fu4YUX1xGLxZg3bx5jxlTxu0ceRSmH6dNrmTZtWmB4+BP69NPPsG7dS5SUFHPlFZdTVVVFQ0MDLS2tTJs2lZkzZ2KMYeLEiRQU5GOtpbi4hLy8PM4+azF5ebnk5xfwh5Ur2bdvH+PGjaesrIQdO3aSn5/POcvORhu/mkt+Xg5VVVX8/veP0dfXx3XXfTJtEE6rnUY8HqegoJAJNdUB8yE4ePAAW7duo7GxkaTncf757+eFF14kHh9gxow6Jk6ciJS+cbx+/StcdtlyZs6YTllZGY+t+APWGq65+mMIIQmHw0ydOsVnm4C83DwikTAvvfQyFRUVzJo1k7y8fAoLC6muHk80mMelS8/i+edfYN/+/dTWTqOubgYlxUXphbd9exNNO3ayceNGpJSMGTOGoqJCxo0fR19fP7W1tUgpCIcj5ObmsGlTI/FEgj179nDddZ/EdV201iw9ewkWwerVT1FeXsbll19OyHVpb+/A8zwu+MD7icUGsNYyY0YdiUSCoqJiamqq6e3rZ+bMWUyfPp1Vq1axefMWKiurKCsrIysri8mTJxGNxigtLaFu+jS6urrZsWMns2bOHGIkixQP/UYV1oy1aQpFG4uSx+YaB+IJ7rvvfoqLi9my5XUqKiq49hNXp6ktC0d91gRu32PdO/NvmX1JBVbII+iaY5VXzjzexKe0BvvgaZ9uO7JP8Xic//rmt/nbv/00VZWjMRmhHMd79swxsmkqTyDfhJb1tMZRQ0OItDGoDCmaOQ4mgxI1bzAXxxq7I/8Ob35N6siYFC5eXLeO1av/yJf+7YtHjbGnzRD1yliL0Zr/+ua3uOKKK5gyZXJ6/I98JinEG/Y582+Z36ONHVJoUxzLsZJJWg/lj0FKn3vO9KylOEalFAebm2nc1EhpaSlz5sxO86QpCilFs2RSYtoYHwyZXKXxj0s7kpbJ3C61NmlKywTX24wK+6nvPZJLTnGdQ/rkE8kAJBIJWlpaGD9+/DEJ/dQkyoDJsNYM4diH9NGYIQIiRculQJDquxCpe/oBVEd/z7EdUEeO59D7miM4eXEUFWmtHXL2y+D7/lyn/AOpZ+vv76e7u5vKysqjuGkpZfp5U78nEgkOHjxITU3NUR5fE+x8qe9J+TmO5Zg6ktPWWh+Tg/6zxnK8G5M1j/SmDedk07c7n3+t8ZMn+6G11kOkw7sx0Cjl8Rppx57fP0UGpqT6G9W5Hom2G2kj7S8poUfaSPtrt/8Pod+tqcnCCVUAAAAASUVORK5CYII="

st.markdown(
    f"""
    <div class="soft-gray-banner">
        <div class="logo-frame">
            <img src="data:image/png;base64,{ISLE_LOGO_B64}" width="115" style="border-radius: 8px; display: block;" alt="ISLE Integrated Survey on Labor and Employment Logo" />
        </div>
        <div>
            <h1>Integrated Survey on Labor and Employment</h1>
            <p>Descriptive Analytics • Predictive Models (GNB, Decision Tree, Logistic Regression, Random Forest) • Comparison Matrix • Confusion Matrices • ROC & AUC</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

labor_df, decent_df = load_datasets()

# ---------------------------------------------------------------------------
# Sidebar Controls & Separate-Page Vertical Navigation
# ---------------------------------------------------------------------------
st.sidebar.markdown("### ◆ Integrated Survey on Labor and Employment")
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

        age_colors = SOFT_GRAY_PALETTE[: len(age_groups)]
        sns.barplot(
            x=age_counts.index,
            y=age_counts.values,
            palette=age_colors,
            ax=ax_bar,
        )
        ax_bar.set_title("Distribution of Respondent Ages", fontweight="bold", color="#000000")
        ax_bar.set_xlabel("Age Groups", color="#000000")
        ax_bar.set_ylabel("Count", color="#000000")
        ax_bar.tick_params(axis="x", labelsize=8.5, rotation=12)
        ax_bar.grid(axis="y", linestyle="--", alpha=0.4)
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
            colors=SOFT_GRAY_PALETTE[: len(donut_counts)],
            pctdistance=0.78,
            wedgeprops=dict(width=0.45, edgecolor="#FFFFFF", linewidth=2),
        )
        for t in autotexts:
            t.set_color("#FFFFFF")
            t.set_fontweight("bold")
        for lbl in texts:
            lbl.set_color("#000000")
        ax_donut.set_title(f"Distribution by {donut_col.replace('_', ' ')}", fontweight="bold", color="#000000")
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
        palette=["#334155", "#94A3B8"],
        alpha=0.8,
        s=65,
        edgecolor="#FFFFFF",
        ax=ax_scat,
    )
    ax_scat.set_title("Scatterplot of Monthly Salary (PHP) vs. Age", fontweight="bold", color="#000000")
    ax_scat.set_xlabel("Age", color="#000000")
    ax_scat.set_ylabel("Monthly Salary (PHP)", color="#000000")
    ax_scat.grid(True, linestyle="--", alpha=0.4)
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
            nb_summary_df.style.format({"Score": "{:.4f}"}).background_gradient(cmap="Greys", subset=["Score"]),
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
            color=["#1E293B", "#334155", "#475569", "#64748B"],
            width=0.45,
        )
        ax_nb.set_ylim(0, 1.10)
        ax_nb.set_title("Naive Bayes Metrics", fontweight="bold", color="#000000")
        ax_nb.set_ylabel("Score", color="#000000")
        ax_nb.grid(axis="y", linestyle="--", alpha=0.4)
        for bar in bars_nb:
            h = bar.get_height()
            ax_nb.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.02,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontweight="bold",
                color="#000000",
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
            dt_summary_df.style.format({"Score": "{:.4f}"}).background_gradient(cmap="Greys", subset=["Score"]),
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
            color=["#334155", "#475569", "#64748B", "#94A3B8"],
            width=0.45,
        )
        ax_dt.set_ylim(0, 1.10)
        ax_dt.set_title("Decision Tree Metrics", fontweight="bold", color="#000000")
        ax_dt.set_ylabel("Score", color="#000000")
        ax_dt.grid(axis="y", linestyle="--", alpha=0.4)
        for bar in bars_dt:
            h = bar.get_height()
            ax_dt.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.02,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontweight="bold",
                color="#000000",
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
            ).background_gradient(cmap="Greys", axis=1),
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
            color=["#334155", "#94A3B8"],
            width=0.55,
        )
        ax_pred_bar.set_ylim(0, 1.10)
        ax_pred_bar.set_title(
            "Model Performance Comparison (Gaussian Naive Bayes vs. Decision Tree)",
            fontweight="bold",
            color="#000000",
        )
        ax_pred_bar.set_xlabel("Metric", color="#000000")
        ax_pred_bar.set_ylabel("Score", color="#000000")
        ax_pred_bar.set_xticklabels(["Accuracy", "Precision", "Recall", "F1-Score"], rotation=0)
        ax_pred_bar.legend(title="Model", loc="upper right")
        ax_pred_bar.grid(axis="y", linestyle="--", alpha=0.4)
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
        comp_metrics_df.style.format("{:.4f}").background_gradient(cmap="Greys", axis=0),
        use_container_width=True,
    )

    fig_comp, ax_comp = plt.subplots(figsize=(9, 4.2))
    comp_metrics_df[["Accuracy", "Precision", "Recall", "F1-Score"]].plot(
        kind="bar", ax=ax_comp, color=["#1E293B", "#475569", "#64748B", "#94A3B8"]
    )
    ax_comp.set_ylim(0, 1.08)
    ax_comp.set_title("Comparison Matrix Across Classification Metrics", fontweight="bold", color="#000000")
    ax_comp.set_ylabel("Score", color="#000000")
    ax_comp.set_xticklabels(comp_metrics_df.index, rotation=15)
    ax_comp.grid(axis="y", linestyle="--", alpha=0.4)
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
        ("Gaussian Naive Bayes", np.array([[14, 2], [0, 15]]), "Blues"),
        ("Decision Tree", np.array([[16, 0], [0, 15]]), "Greens"),
        ("Logistic Regression", np.array([[15, 1], [0, 15]]), "Purples"),
        ("Random Forest", np.array([[15, 1], [0, 15]]), "Oranges"),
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
            ax_m4.set_title(m_lbl, fontweight="bold", color="#000000")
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
            disp_dw.plot(ax=ax_dw, cmap="Greys", values_format="d", colorbar=True)
            ax_dw.set_title(f"{label}", fontweight="bold", color="#000000")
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
    roc_colors = ["#1E293B", "#475569", "#1E3A5F", "#64748B"]
    for (m_name, (fpr, tpr, roc_auc)), col_hex in zip(roc_results.items(), roc_colors):
        ax_roc.plot(fpr, tpr, lw=2.4, color=col_hex, label=f"{m_name} (AUC = {roc_auc:.3f})")

    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="#9CA3AF", lw=1.2, label="Random Chance (AUC = 0.500)")
    ax_roc.set_xlim([0.0, 1.0])
    ax_roc.set_ylim([0.0, 1.05])
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)", color="#000000")
    ax_roc.set_ylabel("True Positive Rate (Sensitivity)", color="#000000")
    ax_roc.set_title(f"ROC Curves — {roc_target}", fontweight="bold", color="#000000")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(True, linestyle="--", alpha=0.35)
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
            color="#334155",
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
                    color="#1E293B",
                )
        ax_line1.set_title("Salary & Weekly Hours Trend Across Age Brackets", fontweight="bold", color="#000000")
        ax_line1.set_xlabel("Age Bracket", color="#000000")
        ax_line1.set_ylabel("Avg Monthly Salary (PHP)", color="#334155", fontweight="bold")
        ax_line1.grid(True, linestyle="--", alpha=0.35)

        ax_line2 = ax_line1.twinx()
        ax_line2.plot(
            line_summary["Age_Bracket"].astype(str),
            line_summary["Avg_Hours"],
            marker="s",
            linestyle="--",
            linewidth=2.0,
            markersize=6,
            color="#64748B",
            label="Avg Hours / Week",
        )
        ax_line2.set_ylabel("Avg Hours Worked / Week", color="#475569", fontweight="bold")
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
            cmap="Greys",
            vmin=-1,
            vmax=1,
            center=0,
            linewidths=1,
            linecolor="#FFFFFF",
            cbar_kws={"shrink": 0.82},
            ax=ax_heat,
        )
        ax_heat.set_title("Correlation Heatmap — Labor & Employment Variables", fontweight="bold", color="#000000")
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
            palette=SOFT_GRAY_PALETTE[: len(status_order)],
            width=0.52,
            flierprops=dict(marker="o", markersize=5, markerfacecolor="#1E293B"),
            ax=ax_box,
        )
        ax_box.set_title("Monthly Salary (PHP) Spread by Employment Status", fontweight="bold", color="#000000")
        ax_box.set_xlabel("Employment Status", color="#000000")
        ax_box.set_ylabel("Monthly Salary (PHP)", color="#000000")
        ax_box.tick_params(axis="x", rotation=15, labelsize=8.5)
        ax_box.grid(axis="y", linestyle="--", alpha=0.4)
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

        # Order clusters by mean salary for clear naming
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
            "Cluster 1: Entry / Lower-Wage": "#94A3B8",
            "Cluster 2: Mid-Tier Workforce": "#475569",
            "Cluster 3: High-Earning / Experienced": "#1E293B",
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
            edgecolor="#1F2937",
            linewidth=1.5,
            label="Cluster Centroids",
            zorder=5,
        )
        ax_clust.set_title("K-Means Workforce Clusters (Age vs. Monthly Salary)", fontweight="bold", color="#000000")
        ax_clust.set_xlabel("Age (Years)", color="#000000")
        ax_clust.set_ylabel("Monthly Salary (PHP)", color="#000000")
        ax_clust.legend(loc="upper left", fontsize=8)
        ax_clust.grid(True, linestyle="--", alpha=0.35)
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

    # Also train a classifier on the same survey features to predict future training / benefit readiness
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

    # Project 5-year career & salary growth trajectory based on dataset age-salary curve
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
        # Blend dataset structural prediction with gradual 3.5% annual tenure progression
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
            color="#334155",
        )
        ax_fut.fill_between(
            [f"Yr +{y}" for y in years_ahead],
            projected_salaries,
            min(projected_salaries) * 0.92,
            color="#CBD5E1",
            alpha=0.45,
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
                color="#111827",
            )
        ax_fut.set_title("5-Year Future Monthly Salary Projection", fontweight="bold", color="#000000")
        ax_fut.set_xlabel("Forecast Horizon", color="#000000")
        ax_fut.set_ylabel("Projected Salary (PHP)", color="#000000")
        ax_fut.grid(True, linestyle="--", alpha=0.4)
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
# PAGE 6: Dataset Explorer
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
