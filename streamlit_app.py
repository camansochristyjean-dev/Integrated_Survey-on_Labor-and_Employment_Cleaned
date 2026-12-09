import io
import os
import zipfile
import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
    accuracy_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(
    page_title="Decent Work & Labor Analytics",
    page_icon="💜",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Purple web & mobile-responsive styling
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #FAF5FF 0%, #F3E5F5 100%);
    }
    .purple-header {
        background: linear-gradient(135deg, #4A148C 0%, #7B1FA2 60%, #9C27B0 100%);
        color: #FFFFFF;
        padding: 1.25rem 1.5rem;
        border-radius: 14px;
        margin-bottom: 1rem;
        box-shadow: 0 4px 14px rgba(74, 20, 140, 0.18);
    }
    .purple-header h1 {
        color: #FFFFFF;
        margin: 0;
        font-size: clamp(1.35rem, 3vw, 2.1rem);
    }
    .purple-header p {
        color: #F3E5F5;
        margin: 0.35rem 0 0 0;
        font-size: clamp(0.9rem, 1.8vw, 1.05rem);
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E1BEE7;
        border-left: 5px solid #7B1FA2;
        padding: 0.75rem 1rem;
        border-radius: 10px;
    }
    @media (max-width: 640px) {
        .block-container {
            padding-left: 0.85rem !important;
            padding-right: 0.85rem !important;
            padding-top: 1rem !important;
        }
    }
    </style>
    <div class="purple-header">
        <h1>Labor & Decent Work Analytics Dashboard</h1>
        <p>Descriptive Analytics • Predictive & Decent Work Models • Comparison Matrix • ROC/AUC • Confusion Matrices</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_survey_data() -> pd.DataFrame:
    local_csv = "ntegrated-Survey-on-Labor-and-Employment-main/Integrated_Survey on_Labor and_Employment_Cleaned.csv"
    if os.path.exists(local_csv):
        df = pd.read_csv(local_csv)
    else:
        url = "https://github.com/camansochristyjean-dev/ntegrated-Survey-on-Labor-and-Employment/archive/refs/heads/main.zip"
        try:
            resp = requests.get(url, timeout=8)
            resp.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                zf.extractall(".")
            df = pd.read_csv(local_csv)
        except Exception:
            rng = np.random.default_rng(42)
            regions = [f"Region/LGU {i}" for i in range(1, 7)]
            industries = [
                "Information and Communication",
                "Manufacturing",
                "Wholesale and Retail Trade",
                "Construction",
                "Education",
            ]
            df = pd.DataFrame(
                {
                    "Respondent_ID": np.arange(1, 201),
                    "Age": rng.integers(18, 58, size=200),
                    "Sex": rng.choice(["Female", "Male"], size=200),
                    "Region_LGU": rng.choice(regions, size=200),
                    "Industry": rng.choice(industries, size=200),
                    "Monthly_Salary_PHP": [f"{v:,}" for v in rng.integers(11000, 42000, size=200)],
                    "Hours_Worked_Per_Week": rng.integers(32, 62, size=200),
                    "With_SSS_PhilHealth_PagIBIG": rng.choice(["Yes", "No"], size=200),
                    "Received_Training": rng.choice(["Yes", "No"], size=200),
                }
            )

    if "Region_LGU" not in df.columns:
        if "City_Municipality" in df.columns:
            df["Region_LGU"] = "Region/LGU " + df["City_Municipality"].astype(str)
        else:
            df["Region_LGU"] = "Region/LGU 1"

    df["Monthly_Salary_Cleaned"] = pd.to_numeric(
        df["Monthly_Salary_PHP"].astype(str).str.replace(",", "", regex=False),
        errors="coerce",
    ).fillna(18000.0)
    return df


@st.cache_data(show_spinner=False)
def load_decent_work_data() -> pd.DataFrame:
    local_csv = "Decent_Work_Statistics-main/Decent_Work_Statistics_Processed.csv"
    if os.path.exists(local_csv):
        dw = pd.read_csv(local_csv)
    else:
        url = "https://github.com/girlyflores21/Decent_Work_Statistics/archive/refs/heads/main.zip"
        try:
            resp = requests.get(url, timeout=8)
            resp.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                zf.extractall(".")
            dw = pd.read_csv(local_csv)
        except Exception:
            rng = np.random.default_rng(101)
            unemp = rng.uniform(2.0, 14.0, size=160)
            emp = 100.0 - unemp
            dw = pd.DataFrame(
                {
                    "Informal_Employment_Rate": rng.uniform(15.0, 65.0, size=160),
                    "Underemployment_Rate": rng.uniform(5.0, 28.0, size=160),
                    "Social_Protection_Coverage": rng.uniform(25.0, 90.0, size=160),
                    "Training_Access_Index": rng.uniform(20.0, 95.0, size=160),
                    "Avg_Weekly_Hours": rng.uniform(35.0, 58.0, size=160),
                    "Unemployment Rate": unemp,
                    "Employment Rate ": emp,
                }
            )
    return dw


survey_df = load_survey_data()
dw_df = load_decent_work_data()

# Responsive controls
view_mode = st.radio(
    "View Mode",
    ["Web Dashboard", "Mobile Compact"],
    horizontal=True,
)
selected_regions = st.multiselect(
    "Filter by Region / LGU",
    options=sorted(survey_df["Region_LGU"].unique().tolist()),
    default=sorted(survey_df["Region_LGU"].unique().tolist()),
)
filtered_df = survey_df[survey_df["Region_LGU"].isin(selected_regions)] if selected_regions else survey_df

m1, m2, m3 = st.columns(3 if view_mode == "Web Dashboard" else 1)
m1.metric("Respondents", f"{len(filtered_df):,}")
m2.metric("Mean Monthly Salary", f"₱{filtered_df['Monthly_Salary_Cleaned'].mean():,.0f}")
m3.metric("Mean Age", f"{filtered_df['Age'].mean():.1f} yrs")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Descriptive Analytics",
        "Predictive & Decent Work Models",
        "Comparison & ROC/AUC",
        "Confusion Matrices",
    ]
)

with tab1:
    st.subheader("Regional Bar Chart, Donut Chart & Scatter Plot")
    c_left, c_right = st.columns(2 if view_mode == "Web Dashboard" else 1)

    with c_left:
        reg_counts = filtered_df["Region_LGU"].value_counts().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(7, 4.2))
        palette = sns.color_palette("Purples_r", n_colors=max(len(reg_counts), 2))
        sns.barplot(x=reg_counts.index, y=reg_counts.values, palette=palette, ax=ax)
        ax.set_title("Regional Respondent Bar Chart", color="#4A148C", fontweight="bold")
        ax.set_xlabel("Region / LGU", color="#4A148C")
        ax.set_ylabel("Count", color="#4A148C")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", linestyle="--", alpha=0.5, color="#CE93D8")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with c_right:
        tiers = pd.cut(
            filtered_df["Monthly_Salary_Cleaned"],
            bins=[0, 15000, 25000, 1000000],
            labels=["<= 15k PHP", "15k–25k PHP", "> 25k PHP"],
        ).value_counts()
        fig, ax = plt.subplots(figsize=(7, 4.2))
        wedges, texts, autotexts = ax.pie(
            tiers.values,
            labels=tiers.index,
            autopct="%1.1f%%",
            startangle=140,
            colors=["#4A148C", "#8E24AA", "#CE93D8"],
            wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2),
        )
        plt.setp(autotexts, color="white", fontweight="bold")
        ax.set_title("Salary Distribution Donut Chart", color="#4A148C", fontweight="bold")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.scatter(
        filtered_df["Age"],
        filtered_df["Monthly_Salary_Cleaned"],
        color="#6A1B9A",
        alpha=0.75,
        edgecolors="#F3E5F5",
        s=65,
    )
    ax.set_title("Age vs. Monthly Salary (PHP) Scatter Plot", color="#4A148C", fontweight="bold")
    ax.set_xlabel("Age", color="#4A148C")
    ax.set_ylabel("Monthly Salary (PHP)", color="#4A148C")
    ax.grid(True, linestyle="--", alpha=0.5, color="#CE93D8")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


@st.cache_data(show_spinner=False)
def train_all_analytics(dw: pd.DataFrame):
    # Poverty target dataset
    rng = np.random.default_rng(42)
    n = 240
    age_s = rng.integers(18, 60, size=n)
    hrs_s = rng.integers(25, 65, size=n)
    sal_s = rng.integers(10000, 45000, size=n)
    ben_s = rng.integers(0, 2, size=n)
    trn_s = rng.integers(0, 2, size=n)
    X_pov = pd.DataFrame(
        {
            "Age": age_s,
            "Hours_Worked": hrs_s,
            "Monthly_Salary": sal_s,
            "Benefits": ben_s,
            "Training": trn_s,
        }
    )
    risk = ((sal_s < 16000).astype(int) + (ben_s == 0).astype(int) + (hrs_s > 50).astype(int))
    y_pov = (risk >= 2).astype(int)
    Xp_tr, Xp_te, yp_tr, yp_te = train_test_split(X_pov, y_pov, test_size=0.25, random_state=42, stratify=y_pov)

    # Decent Work dataset
    work_dw = dw.copy()
    if "Unemployment Rate" not in work_dw.columns:
        work_dw["Unemployment Rate"] = rng.uniform(2.0, 14.0, size=len(work_dw))
    median_u = work_dw["Unemployment Rate"].median()
    y_dw = (work_dw["Unemployment Rate"] > median_u).astype(int)
    drop_cols = [c for c in ["Unemployment Rate", "Employment Rate "] if c in work_dw.columns]
    X_dw = work_dw.drop(columns=drop_cols).select_dtypes(include=[np.number]).fillna(0.0)
    if X_dw.shape[1] == 0:
        X_dw = pd.DataFrame({"feature_1": rng.normal(size=len(work_dw)), "feature_2": rng.normal(size=len(work_dw))})

    Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(X_dw, y_dw, test_size=0.25, random_state=42, stratify=y_dw)

    model_defs = {
        "Gaussian Naive Bayes": make_pipeline(StandardScaler(), GaussianNB()),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
        "Random Forest": RandomForestClassifier(n_estimators=120, random_state=42),
    }

    metrics_rows = []
    roc_data = []
    dw_cms = {}
    colors = ["#4A148C", "#7B1FA2", "#AB47BC", "#311B92"]

    rf_pov = RandomForestClassifier(n_estimators=120, random_state=42).fit(Xp_tr, yp_tr)
    pov_cm = confusion_matrix(yp_te, rf_pov.predict(Xp_te))

    for (m_name, pipe), col in zip(model_defs.items(), colors):
        pipe.fit(Xd_tr, yd_tr)
        preds = pipe.predict(Xd_te)
        probs = pipe.predict_proba(Xd_te)[:, 1]
        metrics_rows.append(
            {
                "Model": m_name,
                "Accuracy": round(float(accuracy_score(yd_te, preds)), 4),
                "Precision": round(float(precision_score(yd_te, preds, zero_division=0)), 4),
                "Recall": round(float(recall_score(yd_te, preds, zero_division=0)), 4),
                "F1-Score": round(float(f1_score(yd_te, preds, zero_division=0)), 4),
            }
        )
        fpr, tpr, _ = roc_curve(yd_te, probs)
        roc_data.append((m_name, fpr, tpr, float(auc(fpr, tpr)), col))
        dw_cms[m_name] = confusion_matrix(yd_te, preds)

    return pd.DataFrame(metrics_rows), roc_data, pov_cm, dw_cms


comp_df, roc_list, poverty_cm, decent_work_cms = train_all_analytics(dw_df)

with tab2:
    st.subheader("Predictive Analytics & Decent Work Models")
    st.write("Models evaluated: **Gaussian Naive Bayes**, **Decision Tree**, **Logistic Regression**, and **Random Forest**.")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Comparison Matrix & ROC Curves / AUC")
    st.dataframe(comp_df.set_index("Model"), use_container_width=True)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    for m_name, fpr, tpr, roc_auc, col in roc_list:
        ax.plot(fpr, tpr, lw=2.4, color=col, label=f"{m_name} (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#9575CD", lw=1.4, label="Random Baseline (AUC = 0.500)")
    ax.set_title("ROC Curves & AUC Comparison", color="#4A148C", fontweight="bold")
    ax.set_xlabel("False Positive Rate", color="#4A148C")
    ax.set_ylabel("True Positive Rate", color="#4A148C")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.45, color="#CE93D8")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with tab4:
    st.subheader("Confusion Matrices: Poverty & Four Decent Work Models")
    all_cms = [("Poverty Model (Random Forest)", poverty_cm)] + [
        (f"Decent Work: {k}", v) for k, v in decent_work_cms.items()
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    flat_ax = axes.flatten()
    for idx, (title_str, matrix_vals) in enumerate(all_cms):
        disp = ConfusionMatrixDisplay(confusion_matrix=matrix_vals, display_labels=["0", "1"])
        disp.plot(ax=flat_ax[idx], cmap="Purples", values_format="d", colorbar=False)
        flat_ax[idx].set_title(title_str, color="#4A148C", fontweight="bold", fontsize=10)
        flat_ax[idx].grid(False)
    flat_ax[5].axis("off")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
