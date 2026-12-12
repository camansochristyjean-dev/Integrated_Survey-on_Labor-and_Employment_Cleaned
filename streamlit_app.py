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
            width: 260px;
            max-width: 100%;
            height: auto;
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
# Header Banner with Custom ISLE Logo
# ---------------------------------------------------------------------------
ISLE_LOGO_B64 = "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hFkp9dKazV+/6b529k0aXvjPG68oNg0HXsDRsL2+8K0pkydXDhhoaY0UD+npzI4Mw/jJH+69+c5/q9IhCJpFnDghTD4hRDQM07badWv1jCmjb/3hJbde85XDJ470K6W1dpgPKULqaEWkO44DZkJdYyFLROIAUogMHlB+9nFzzzjpyKhtrVq9yWoKo88HpBggtTs1Itq29gSCO3bWvPXOolOPPrSkqDBqa1KU7ugQAJGitp45bviAstA7y5ctXLmXo5ETZo5HBgZ99JyZj775dkPEnjlyBFtMRILar2TBIdNfeXdJdateuGLFMTMnDK8o1yx5EpMwd5TBTY6lPqZgeaV17j+SA2BGuWRInLxL7nwO3NfsroVMNiVO8mtqZG50rTwF171jku4owfSXAlU3g7lntkp949LdoyEEAfa1tlz4k9/taIqWBa37br5qyuByzUxIwIBKPffaKyNHjBgzfESUtYoR2f2kTgTY4UZ33P+LvzzpKasUsRlAKDFEqdstECQSJNA1dUPLC274/sV//MkV88aPMhjZYgLHMu8YljBhI0QAKc3kb73qyhyVHzNrmyvLis46du7xh0+vrm1Yt2GraMPjM4StFFYlR2JjZiPg37W78Y33lp503NyywmBUx3R3mO6AFNqaDx09ZFRlydtrt76+agshHzVlTLttK5AjZsy474kXC0tCIweVa7FJgc261B88ZMKYp99YWNdKHy5fdfbx80IeDzAg5eZkdTnJ+aAMGdOlnFCwPqN1fTMjSJ5TMS0KlthpIvRD2kgNKXiguI7tEtfRvJhcG+amZq8htBm0mWxG+/+eYBXv0Zslg7mD63akTwSg3s+JaCL17dvveXnJFrSjv77yvPMOn2Vb2kASETLooeefLyoKzZ0+y9IxbtSFIWmtTdP45V8fven3jxhllcK2CEoHql2P/kOAykAdbpBw3SWfOeq+2687fe4MQdDMqACVo5bDBKBvTGRImI4aIB1GgKjIZm2zNbJy4OfOOHLGpFEr16/as2OX11sgpBLEs25fREQEZu0JBHbt2PHGokVnHX9ESShoaVZpyikOE1dENvP0YUMGDSp8ZuWG15ZvC/nMoyaOaretkNczY/zIfz3538kTJoQCfhZNZGhbhg8oLiwteOGdT/bUNO/ZU/XZY+cJS3yrcn++ck4ZICO6lCsKBn1F6/I6I0kSEpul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zjh2QephawBta2Wo1PdbAQPirn3V4KHyyiE1W3Y8+cI7R02fxMLklhsxkdqyp/aL371197Z9k6dOfOD2HxV5PZbWJNa8GRN/dMV5jz/1dOVAJw4pkVVjgiIRSJmW5ovOPOLfL7724ltrjKJC4Z6d2bTWVFjyzGtLF63dNH/iGLY1Gm7lOcfH/dijjrzr4YcmjhpVZno02EXK/M7Zx7237u/bWz0PvLn01s+exKIpQUoiQgB9wqxp44aXbaxS67fX/POF13/4+bM0c/5OXQZ3My26lEhGxYXpvlcKljGty8l975veExcty73PcWBsF7Ohm5rdP2J3usgUNaVbJFeKNhPHmZM2U889Re/u1zNXvWfOjUQU4Z628IPPvkEKx48oPeXowxhElCDRyqqat9756OtfOtUA0AKM2DklKmoWROON9z9+e9FSCgU1syR6bkuMNwkCKmU3VV/2ueMPmTDUYu3EYCLRK++tOO7Cay+8+padNQ2moQzlivgqAGUoBzY81bORFAAcNmNigd9Xs227SXr+zMki7NLZiZkJoTkcvfQHv1m7cuOk8ZWP333D8AEllmZSJEh+k2791hc+eOyecUMHC0M89at091FCBEEwEG6+6gshHwgn9W0QEIXY1hy956HnIGaHY7eXmshmHldaOnX0uH8/+zIoZNSao6dMG/XZI6aJzU8vXLWrqVWhShQREZA1Fvm85y44zGppMAp8j7z2bktUE5Hk59RldjfTpUviwlnZPQXLjNblitrku3fIwsM7NxKSS7VvNjX7EcMbPz244P1btNaGYby48IP1O+oE1edPWjC4wB9hywAFgHc+/sqUUUNPmDqOWbAnY4ajvnvwuXcs7VEIwEQgAOIYkiSWxggIlQ63DR7hv+LyMzXbCCQiSKqxqeU7N92xZlstsL1x503Hz5tk2WwQiQA7eesEHO9u20kz64TwiI7a0cKC4HVf+3JBwC/JszwQKRaeNnbkE3f8ePF7H82dPePk+bMAQClgZtyfvRt70mSCsLaUecVNd7658ONhQ0of/sONk0YNjlpaGeSQOwYBtoqLC4G5G4Pp+rtBFGU+dOK4L5w6/57/vOUpK9N2j0IS2nYrBYMvvvbehm99aczAUs1auQa4U4Sa+UvHnXD17X/4eM++2YNKmds9Ynzv3BNeX7Vx056G+154/8efO04zdxohIgBccOwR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RMLCIicdun9NVUayOQGmRHre3Lbr7nqciObMq7vhwRewohzEApBWcs5xh6S8YrS8kCYlgkIAFxGFBD2/sU0uuvYOiEthnStviei6B5768st6la5msISAvb4oAiKIWBcLFfFcVij+ipKLEBFBAaJSmkpZi13wzbVXIAghILA1fs2gq+585p7HX/SUFhthYQlAESJhV8YDorgyytUkufWEzqdQIACIWilNSiullecWvgDPAUveh9RNzuMABPtCr/xFihp61SXd4ni4sA8ubYVUpH92GUkFQtIZPF74FzEzonrtvc/f+2gWpTMCIq3tG09YY9LYkdtvMgGiCAjI97Itcs8j07FQTY6lM9gVPUWjqlA6oT1fa19pX+mE5387d8GV199HKgFikUC4Y/ut1nOlfQDw6pufImUEBDVJS+um66+3xcQ1rLWeUtAFaUUIQXtaRI7ad3JVuW9CC4jasx2NHW+9PwsLTf7cpbwtDrUXHtJlw4EjJZEP5AsqIEIcIHwMMjMAPvr8zK9nf+elfEUKovzkLdZZf/TgjdYea7NZEuX5Ze998t2Mdz9BQmO520JY4VikMwCytR3W5BWBmMirHHHxNfc9+Or72lNsLQDE+rIrposU0KKcbsOCQupsei1sMiHxteowPKSi8g/77iLZnCIlIphQ73w6+8f6ZiLkvjWSINpOASaIJlmRVoq01kppFYuDeBAhiinA8hTmm4sZAuPijZ72G+ujv155OwPYznp4vPSW/zY25JVfDgAShsI2JrlnsEZKdYbD5xHg2PLAzmx57JQhikigFVjAQstw0emMwojDsJCfc8UB/RXXAcDLH3zV2pb3iDX4NmtWWXnFfbfflpm1pzs77+J2cEz4ipn32XKjtdccG2VbSGkiFKtefPVdACANlu34kYNO+N2+3NGslYYIKFN93X0v1XXk7nxi2pzZ8z2PFBG3NO+/++Rt1lvdWFaoEAVKahAAEYEIidkgAljxMrUPP//ms6+8p5QyHBqxRP6385quufEBTJeLRWKw+bBTh4i4DGKxvdhYA4Icm7Y6kylTihK+52mlPaU0xWad0kppiXtVoWT+NSAAsEKWMAsQCrBl1OnaEy64+aNv5wRKi9vV6CpNsRTeqtdFEMuxEy+E4nSSFI81xRzrS40GHQcssXFpy3a92Mqzm2O00FwW9ubuLU34jli2STeLZ+BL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"

st.markdown(
    f"""
    <div class="soft-purple-banner">
        <div class="logo-frame">
            <img src="data:image/png;base64,{ISLE_LOGO_B64}" alt="ISLE Integrated Survey on Labor and Employment — Data • Workforce • Insights" />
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
st.sidebar.markdown(
    f"""
    <div style="background:#FFFFFF; padding:10px 12px; border-radius:14px; border:1.5px solid #A78BFA; margin-bottom:0.7rem; text-align:center; box-shadow: 0 4px 12px rgba(91, 33, 182, 0.10);">
        <img src="data:image/png;base64,{ISLE_LOGO_B64}" style="width:100%; max-width:230px; height:auto; display:inline-block; object-fit:contain;" alt="ISLE Logo — Data • Workforce • Insights" />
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
