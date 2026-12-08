import os
import io
import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc,
    confusion_matrix,
)

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION (Web & Mobile Friendly)
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Labor & Decent Work Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom CSS for mobile & web responsiveness and clean dashboard cards
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        padding-left: 1rem;
        padding-right: 1rem;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        padding: 14px 16px;
        border-radius: 12px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        flex-wrap: wrap;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #FFFFFF;
        border-radius: 8px;
        padding: 8px 14px;
        border: 1px solid #E2E8F0;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0F4C81 !important;
        color: #FFFFFF !important;
    }
    @media (max-width: 768px) {
        .block-container {
            padding-left: 0.6rem;
            padding-right: 0.6rem;
        }
        h1 {
            font-size: 1.55rem !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

GITHUB_CSV_URL = (
    "https://raw.githubusercontent.com/camansochristyjean-dev/"
    "ntegrated-Survey-on-Labor-and-Employment/main/"
    "Integrated_Survey%20on_Labor%20and_Employment_Cleaned.csv"
)
LOCAL_CSV_PATH = os.path.join("data", "Integrated_Survey_on_Labor_and_Employment_Cleaned.csv")


# -----------------------------------------------------------------------------
# DATA LOADING & FEATURE ENGINEERING
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_and_prepare_data(uploaded_bytes=None):
    if uploaded_bytes is not None:
        df = pd.read_csv(io.BytesIO(uploaded_bytes))
    else:
        try:
            resp = requests.get(GITHUB_CSV_URL, timeout=10)
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text))
        except Exception:
            if os.path.exists(LOCAL_CSV_PATH):
                df = pd.read_csv(LOCAL_CSV_PATH)
            else:
                st.error("Unable to load dataset from GitHub or local fallback. Please upload the CSV.")
                st.stop()

    # Clean Monthly_Salary_PHP
    df["Monthly_Salary_Cleaned"] = (
        df["Monthly_Salary_PHP"].astype(str).str.replace(",", "", regex=False).str.strip().astype(float)
    )

    # Regional mapping for City_Municipality (1-10)
    region_names = {
        1: "City/Mun 1 (Metro Core)",
        2: "City/Mun 2 (North District)",
        3: "City/Mun 3 (South District)",
        4: "City/Mun 4 (East Bay)",
        5: "City/Mun 5 (West Valley)",
        6: "City/Mun 6 (Central Plain)",
        7: "City/Mun 7 (Highland North)",
        8: "City/Mun 8 (Coastal East)",
        9: "City/Mun 9 (Industrial Zone)",
        10: "City/Mun 10 (Agro-Port South)",
    }
    df["Region_Label"] = df["City_Municipality"].map(region_names).fillna(
        "City/Mun " + df["City_Municipality"].astype(str)
    )

    # Age Groups
    df["Age_Group"] = pd.cut(
        df["Age"],
        bins=[0, 18, 30, 45, 60, 100],
        labels=["<18", "18-30", "31-45", "46-60", ">60"],
    ).astype(str)

    # Target Definitions aligned with ILO Decent Work & Philippine Poverty Thresholds:
    # 1. Poverty Status (1 = Below Poverty / Low-Income Threshold < PHP 16,500/mo, 0 = Above Threshold)
    salary_threshold = 16500.0
    df["Poverty_Status"] = (df["Monthly_Salary_Cleaned"] < salary_threshold).astype(int)

    # 2. Four Decent Work Dimensions (ILO Decent Work Indicators):
    # Dimension 1: Adequate Earnings (Salary >= PHP 16,500)
    df["DW_Adequate_Earnings"] = (df["Monthly_Salary_Cleaned"] >= salary_threshold).astype(int)

    # Dimension 2: Social Protection Coverage (With SSS, PhilHealth, Pag-IBIG == Yes)
    df["DW_Social_Protection"] = (df["With_SSS_PhilHealth_PagIBIG"].str.strip().str.lower() == "yes").astype(int)

    # Dimension 3: Decent Working Hours (Standard <= 48 hrs/week per Philippine Labor Code)
    df["DW_Decent_Hours"] = (df["Hours_Worked_Per_Week"] <= 48).astype(int)

    # Dimension 4: Skills & Training Development (Received_Training == Yes)
    df["DW_Skills_Training"] = (df["Received_Training"].str.strip().str.lower() == "yes").astype(int)

    # Composite Decent Work Index (Score 0 to 4) & Overall Decent Work Binary (>= 3 dimensions met)
    df["Decent_Work_Score"] = (
        df["DW_Adequate_Earnings"]
        + df["DW_Social_Protection"]
        + df["DW_Decent_Hours"]
        + df["DW_Skills_Training"]
    )
    df["Decent_Work_Overall"] = (df["Decent_Work_Score"] >= 3).astype(int)

    return df


# -----------------------------------------------------------------------------
# MODEL TRAINING & EVALUATION ENGINE
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def train_and_evaluate_models(df, test_size=0.25, random_state=42):
    feature_cols = [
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

    targets = {
        "Poverty Status (Low Income)": {
            "col": "Poverty_Status",
            "drop_features": [],
            "desc": "Predicts vulnerability to income poverty (< PHP 16,500/month).",
        },
        "DW 1: Adequate Earnings": {
            "col": "DW_Adequate_Earnings",
            "drop_features": [],
            "desc": "Decent Work Pillar 1: Fair & adequate monthly compensation.",
        },
        "DW 2: Social Protection": {
            "col": "DW_Social_Protection",
            "drop_features": ["With_SSS_PhilHealth_PagIBIG"],
            "desc": "Decent Work Pillar 2: Coverage under SSS, PhilHealth, and Pag-IBIG.",
        },
        "DW 3: Decent Working Hours": {
            "col": "DW_Decent_Hours",
            "drop_features": ["Hours_Worked_Per_Week"],
            "desc": "Decent Work Pillar 3: Non-excessive weekly hours (<= 48 hrs/week).",
        },
        "DW 4: Skills & Training": {
            "col": "DW_Skills_Training",
            "drop_features": ["Received_Training"],
            "desc": "Decent Work Pillar 4: Access to workplace skills & training.",
        },
    }

    model_builders = {
        "Gaussian Naive Bayes": lambda: GaussianNB(),
        "Decision Tree": lambda: DecisionTreeClassifier(max_depth=5, random_state=random_state),
        "Logistic Regression": lambda: LogisticRegression(max_iter=1000, random_state=random_state),
        "Random Forest": lambda: RandomForestClassifier(n_estimators=150, max_depth=6, random_state=random_state),
    }

    metrics_rows = []
    roc_data = {}
    cm_data = {}
    trained_pipelines = {}

    for target_label, cfg in targets.items():
        target_col = cfg["col"]
        active_features = [c for c in feature_cols if c not in cfg["drop_features"]]

        X = df[active_features].copy()
        y = df[target_col].copy()

        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = [c for c in active_features if c not in num_cols]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        roc_data[target_label] = {}
        cm_data[target_label] = {}
        trained_pipelines[target_label] = {}

        for model_name, builder in model_builders.items():
            preprocessor = ColumnTransformer(
                transformers=[
                    ("num", StandardScaler(), num_cols),
                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
                ]
            )
            clf = Pipeline(steps=[("prep", preprocessor), ("model", builder())])
            clf.fit(X_train, y_train)

            y_pred = clf.predict(X_test)
            if hasattr(clf, "predict_proba"):
                y_prob = clf.predict_proba(X_test)[:, 1]
            else:
                y_prob = y_pred.astype(float)

            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_auc = auc(fpr, tpr)
            cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

            metrics_rows.append(
                {
                    "Target Domain": target_label,
                    "Model": model_name,
                    "Accuracy": round(acc, 4),
                    "Precision": round(prec, 4),
                    "Recall": round(rec, 4),
                    "F1-Score": round(f1, 4),
                    "ROC AUC": round(roc_auc, 4),
                }
            )

            roc_data[target_label][model_name] = {
                "fpr": fpr,
                "tpr": tpr,
                "auc": roc_auc,
            }
            cm_data[target_label][model_name] = cm
            trained_pipelines[target_label][model_name] = (clf, active_features)

    metrics_df = pd.DataFrame(metrics_rows)
    return metrics_df, roc_data, cm_data, trained_pipelines, targets


# -----------------------------------------------------------------------------
# HEADER & SIDEBAR CONTROLS
# -----------------------------------------------------------------------------
st.title("📊 Integrated Survey on Labor & Employment Analytics")
st.caption(
    "Web & Mobile Interactive Dashboard — Descriptive Analytics, Predictive Modeling "
    "(Gaussian NB, Decision Tree, Logistic Regression, Random Forest), ROC-AUC & Decent Work Evaluation"
)

with st.sidebar:
    st.header("⚙️ Settings & Data Source")
    uploaded_file = st.file_uploader("Upload Custom Cleaned CSV (Optional)", type=["csv"])
    test_split_pct = st.slider("Test Split Ratio (%)", min_value=15, max_value=40, value=25, step=5)
    random_seed = st.number_input("Random Seed", min_value=1, max_value=999, value=42)
    st.markdown("---")
    st.info(
        "**Models Included:**\n"
        "- Gaussian Naive Bayes\n"
        "- Decision Tree\n"
        "- Logistic Regression\n"
        "- Random Forest\n\n"
        "**Targets Evaluated (5):**\n"
        "1. Poverty Status\n"
        "2. DW 1: Adequate Earnings\n"
        "3. DW 2: Social Protection\n"
        "4. DW 3: Decent Hours\n"
        "5. DW 4: Skills & Training"
    )

df = load_and_prepare_data(uploaded_file.getvalue() if uploaded_file else None)

# Top Filter Bar (Responsive across Mobile & Desktop)
with st.expander("🔍 Filter Dataset (Region, Sex, Industry)", expanded=False):
    f1, f2, f3 = st.columns(3)
    with f1:
        selected_regions = st.multiselect(
            "City / Municipality",
            options=sorted(df["Region_Label"].unique()),
            default=sorted(df["Region_Label"].unique()),
        )
    with f2:
        selected_sex = st.multiselect(
            "Sex",
            options=sorted(df["Sex"].unique()),
            default=sorted(df["Sex"].unique()),
        )
    with f3:
        selected_industries = st.multiselect(
            "Industry",
            options=sorted(df["Industry"].unique()),
            default=sorted(df["Industry"].unique()),
        )

filtered_df = df[
    (df["Region_Label"].isin(selected_regions))
    & (df["Sex"].isin(selected_sex))
    & (df["Industry"].isin(selected_industries))
]
if filtered_df.empty:
    st.warning("No records match your active filter selection. Showing full dataset.")
    filtered_df = df.copy()

# KPI Summary Row
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Respondents", f"{len(filtered_df):,}")
k2.metric("Avg Monthly Salary", f"₱{filtered_df['Monthly_Salary_Cleaned'].mean():,.0f}")
k3.metric("Poverty Incidence (<₱16.5k)", f"{filtered_df['Poverty_Status'].mean() * 100:.1f}%")
k4.metric("Decent Work Attainment", f"{filtered_df['Decent_Work_Overall'].mean() * 100:.1f}%")

# Train all models
metrics_df, roc_data, cm_data, trained_pipelines, targets_meta = train_and_evaluate_models(
    df, test_size=test_split_pct / 100.0, random_state=int(random_seed)
)

# -----------------------------------------------------------------------------
# NAVIGATION TABS
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1️⃣ Descriptive Analytics",
        "2️⃣ Predictive & Decent Work",
        "3️⃣ Comparison Matrix",
        "4️⃣ ROC Curves & AUC",
        "5️⃣ Confusion Matrices",
        "6️⃣ Live Predictor",
    ]
)

# =============================================================================
# TAB 1: DESCRIPTIVE ANALYTICS (Regional Bar Chart, Donut Chart, Scatter Plot)
# =============================================================================
with tab1:
    st.subheader("Descriptive Analytics: Regional, Demographic & Wage Distributions")

    # 1. Regional Bar Chart
    reg_summary = (
        filtered_df.groupby("Region_Label", as_index=False)
        .agg(
            Respondents=("Respondent_ID", "count"),
            Avg_Salary=("Monthly_Salary_Cleaned", "mean"),
            Decent_Work_Rate=("Decent_Work_Overall", lambda s: round(s.mean() * 100, 1)),
        )
        .sort_values("Respondents", ascending=False)
    )

    bar_metric = st.radio(
        "Select Regional Bar Chart Metric:",
        ["Respondents Count by Region", "Average Monthly Salary (PHP) by Region", "Decent Work Attainment (%) by Region"],
        horizontal=True,
    )

    if bar_metric == "Respondents Count by Region":
        y_col, y_title = "Respondents", "Number of Respondents"
    elif bar_metric == "Average Monthly Salary (PHP) by Region":
        y_col, y_title = "Avg_Salary", "Average Monthly Salary (PHP)"
    else:
        y_col, y_title = "Decent_Work_Rate", "Decent Work Attainment (%)"

    fig_bar = px.bar(
        reg_summary,
        x="Region_Label",
        y=y_col,
        color=y_col,
        text_auto=True,
        color_continuous_scale="Blues",
        title=f"Regional Bar Chart — {bar_metric}",
        labels={"Region_Label": "City / Municipality Region", y_col: y_title},
    )
    fig_bar.update_layout(xaxis_tickangle=-25, height=430, margin=dict(l=20, r=20, t=50, b=20))
    st.plotly_chart(fig_bar, use_container_width=True)

    c_left, c_right = st.columns(2)

    # 2. Donut Chart
    with c_left:
        donut_dim = st.selectbox(
            "Donut Chart Dimension:",
            ["Employment_Status", "Sex", "Industry", "Educational_Attainment", "With_SSS_PhilHealth_PagIBIG"],
        )
        donut_counts = filtered_df[donut_dim].value_counts().reset_index()
        donut_counts.columns = [donut_dim, "Count"]

        fig_donut = px.pie(
            donut_counts,
            names=donut_dim,
            values="Count",
            hole=0.52,
            title=f"Donut Chart — Distribution by {donut_dim.replace('_', ' ')}",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig_donut.update_traces(textposition="inside", textinfo="percent+label")
        fig_donut.update_layout(height=420, margin=dict(l=15, r=15, t=50, b=15), showlegend=False)
        st.plotly_chart(fig_donut, use_container_width=True)

    # 3. Scatter Plot
    with c_right:
        scatter_color = st.selectbox(
            "Scatter Plot Color Grouping:",
            ["Employment_Status", "Sex", "With_SSS_PhilHealth_PagIBIG", "Received_Training"],
        )
        fig_scatter = px.scatter(
            filtered_df,
            x="Age",
            y="Monthly_Salary_Cleaned",
            color=scatter_color,
            size="Hours_Worked_Per_Week",
            hover_data=["Industry", "Occupation", "Region_Label"],
            title="Scatter Plot — Age vs. Monthly Salary (PHP)",
            labels={
                "Age": "Respondent Age (Years)",
                "Monthly_Salary_Cleaned": "Monthly Salary (PHP)",
                "Hours_Worked_Per_Week": "Hours/Week",
            },
        )
        fig_scatter.update_layout(height=420, margin=dict(l=15, r=15, t=50, b=15))
        st.plotly_chart(fig_scatter, use_container_width=True)

    with st.expander("📋 View Cleaned Survey Dataset Preview"):
        st.dataframe(filtered_df.head(50), use_container_width=True)


# =============================================================================
# TAB 2: PREDICTIVE ANALYTICS & DECENT WORK ANALYTICS
# =============================================================================
with tab2:
    st.subheader("Predictive Analytics & Four Decent Work Pillar Models")
    st.markdown(
        "Evaluates **Gaussian Naive Bayes**, **Decision Tree**, **Logistic Regression**, and **Random Forest** "
        "across **Poverty Status** and the **four ILO Decent Work indicators**."
    )

    p_col1, p_col2, p_col3, p_col4 = st.columns(4)
    p_col1.metric("DW 1: Adequate Earnings", f"{df['DW_Adequate_Earnings'].mean()*100:.1f}%")
    p_col2.metric("DW 2: Social Protection", f"{df['DW_Social_Protection'].mean()*100:.1f}%")
    p_col3.metric("DW 3: Decent Hours (<=48h)", f"{df['DW_Decent_Hours'].mean()*100:.1f}%")
    p_col4.metric("DW 4: Skills & Training", f"{df['DW_Skills_Training'].mean()*100:.1f}%")

    selected_domain_tab2 = st.selectbox(
        "Select Target Domain to Inspect Model Performance:",
        list(targets_meta.keys()),
        key="tab2_domain",
    )
    st.caption(targets_meta[selected_domain_tab2]["desc"])

    st.markdown(f"### Classification Benchmark: {selected_domain_tab2}")
    st.markdown(f"**Target Variable:** `{targets_meta[selected_domain_tab2]['col']}` — {targets_meta[selected_domain_tab2]['desc']}")

    domain_metrics = (
        metrics_df[metrics_df["Target Domain"] == selected_domain_tab2][
            ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC AUC"]
        ]
        .rename(columns={"ROC AUC": "AUC"})
        .reset_index(drop=True)
    )

    st.dataframe(
        domain_metrics.style.format(
            {
                "Accuracy": "{:.2%}",
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "F1-Score": "{:.2%}",
                "AUC": "{:.3f}",
            }
        ),
        use_container_width=True,
    )

    with st.expander("📊 View Bar Chart Comparison (Optional)", expanded=False):
        melted_domain = domain_metrics.melt(
            id_vars=["Model"],
            value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "AUC"],
            var_name="Metric",
            value_name="Score",
        )
        fig_domain = px.bar(
            melted_domain,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            text_auto=".2f",
            title=f"Model Benchmark for {selected_domain_tab2}",
            color_discrete_sequence=["#0F4C81", "#E07A5F", "#2A9D8F", "#6D597A"],
        )
        fig_domain.update_layout(yaxis_range=[0, 1.12], height=400)
        st.plotly_chart(fig_domain, use_container_width=True)

    # Feature Importance from Random Forest
    rf_pipe, rf_feats = trained_pipelines[selected_domain_tab2]["Random Forest"]
    prep = rf_pipe.named_steps["prep"]
    rf_model = rf_pipe.named_steps["model"]
    feature_names = prep.get_feature_names_out()
    importances = pd.DataFrame(
        {"Feature": feature_names, "Importance": rf_model.feature_importances_}
    ).sort_values("Importance", ascending=False).head(10)
    importances["Feature"] = (
        importances["Feature"].str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False)
    )

    fig_imp = px.bar(
        importances.iloc[::-1],
        x="Importance",
        y="Feature",
        orientation="h",
        title=f"Top 10 Predictive Drivers (Random Forest) — {selected_domain_tab2}",
        color="Importance",
        color_continuous_scale="Teal",
    )
    fig_imp.update_layout(height=380, showlegend=False)
    st.plotly_chart(fig_imp, use_container_width=True)


# =============================================================================
# TAB 3: COMPARISON MATRIX (Accuracy, Precision, Recall, F1-Score)
# =============================================================================
with tab3:
    st.subheader("Comparison Matrix: Accuracy, Precision, Recall & F1-Score")

    filter_target_cm = st.multiselect(
        "Filter Comparison Matrix by Target Domain:",
        options=list(targets_meta.keys()),
        default=list(targets_meta.keys()),
    )

    comp_filtered = metrics_df[metrics_df["Target Domain"].isin(filter_target_cm)].copy()

    st.dataframe(
        comp_filtered.style.format(
            {
                "Accuracy": "{:.2%}",
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "F1-Score": "{:.2%}",
                "ROC AUC": "{:.3f}",
            }
        ).background_gradient(cmap="Blues", subset=["Accuracy", "Precision", "Recall", "F1-Score"]),
        use_container_width=True,
        height=460,
    )

    # Heatmap Summary across all 5 targets & 4 algorithms
    metric_for_heat = st.selectbox(
        "Heatmap Comparison Metric:",
        ["Accuracy", "Precision", "Recall", "F1-Score", "ROC AUC"],
    )
    pivot_heat = comp_filtered.pivot(index="Target Domain", columns="Model", values=metric_for_heat)
    fig_heat = px.imshow(
        pivot_heat,
        text_auto=".3f",
        aspect="auto",
        color_continuous_scale="YlGnBu",
        title=f"Cross-Model {metric_for_heat} Matrix (Poverty & 4 Decent Work Models)",
    )
    fig_heat.update_layout(height=400)
    st.plotly_chart(fig_heat, use_container_width=True)


# =============================================================================
# TAB 4: ROC CURVE & AUC
# =============================================================================
with tab4:
    st.subheader("ROC Curves & Area Under the Curve (AUC)")

    roc_domain = st.selectbox(
        "Select Model Target for ROC-AUC Analysis:",
        list(targets_meta.keys()),
        key="tab4_domain",
    )

    fig_roc = go.Figure()
    colors = ["#0F4C81", "#E07A5F", "#2A9D8F", "#6D597A"]

    for idx, (model_name, r_info) in enumerate(roc_data[roc_domain].items()):
        fig_roc.add_trace(
            go.Scatter(
                x=r_info["fpr"],
                y=r_info["tpr"],
                mode="lines",
                name=f"{model_name} (AUC = {r_info['auc']:.3f})",
                line=dict(width=3, color=colors[idx % len(colors)]),
            )
        )

    fig_roc.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Classifier (AUC = 0.500)",
            line=dict(dash="dash", color="#94A3B8", width=2),
        )
    )

    fig_roc.update_layout(
        title=f"ROC Curves — {roc_domain}",
        xaxis_title="False Positive Rate (1 - Specificity)",
        yaxis_title="True Positive Rate (Sensitivity / Recall)",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1.03]),
        legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5),
        height=490,
    )
    st.plotly_chart(fig_roc, use_container_width=True)


# =============================================================================
# TAB 5: CONFUSION MATRIX (Poverty + Four Decent Work Models)
# =============================================================================
with tab5:
    st.subheader("Confusion Matrices: Poverty & Four Decent Work Models")

    cm_domain = st.selectbox(
        "Select Target Domain:",
        list(targets_meta.keys()),
        key="tab5_domain",
    )

    models_list = ["Gaussian Naive Bayes", "Decision Tree", "Logistic Regression", "Random Forest"]
    fig_cms = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=models_list,
        horizontal_spacing=0.14,
        vertical_spacing=0.20,
    )

    positions = [(1, 1), (1, 2), (2, 1), (2, 2)]
    for (r, c), m_name in zip(positions, models_list):
        cm = cm_data[cm_domain][m_name]
        fig_cms.add_trace(
            go.Heatmap(
                z=cm,
                x=["Pred: 0 (No)", "Pred: 1 (Yes)"],
                y=["Actual: 0 (No)", "Actual: 1 (Yes)"],
                text=cm,
                texttemplate="%{text}",
                textfont={"size": 16},
                colorscale="Blues",
                showscale=False,
            ),
            row=r,
            col=c,
        )

    fig_cms.update_layout(
        title_text=f"2x2 Confusion Matrices — {cm_domain}",
        height=600,
    )
    st.plotly_chart(fig_cms, use_container_width=True)


# =============================================================================
# TAB 6: INTERACTIVE LIVE PREDICTOR (Mobile & Web Form)
# =============================================================================
with tab6:
    st.subheader("📱 Interactive Worker Poverty & Decent Work Predictor")
    st.markdown("Enter worker profile parameters below to predict **Poverty Risk** and **Decent Work Outcomes**.")

    with st.form("live_prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            in_age = st.number_input("Age", min_value=15, max_value=75, value=28)
            in_sex = st.selectbox("Sex", sorted(df["Sex"].unique()))
            in_city = st.selectbox("City / Municipality (1-10)", sorted(df["City_Municipality"].unique()))
        with c2:
            in_industry = st.selectbox("Industry", sorted(df["Industry"].unique()))
            in_occupation = st.selectbox("Occupation", sorted(df["Occupation"].unique()))
            in_edu = st.selectbox("Educational Attainment", sorted(df["Educational_Attainment"].unique()))
        with c3:
            in_emp = st.selectbox("Employment Status", sorted(df["Employment_Status"].unique()))
            in_hours = st.slider("Hours Worked Per Week", min_value=20, max_value=80, value=40)
            in_sss = st.selectbox("With SSS / PhilHealth / Pag-IBIG?", ["Yes", "No"])
            in_train = st.selectbox("Received Workplace Training?", ["Yes", "No"])

        pred_model_choice = st.selectbox(
            "Select Classification Algorithm:",
            ["Random Forest", "Logistic Regression", "Decision Tree", "Gaussian Naive Bayes"],
        )
        submitted = st.form_submit_button("Run Prediction", use_container_width=True)

    if submitted:
        sample_row = pd.DataFrame(
            [
                {
                    "Age": in_age,
                    "Sex": in_sex,
                    "City_Municipality": in_city,
                    "Industry": in_industry,
                    "Occupation": in_occupation,
                    "Educational_Attainment": in_edu,
                    "Employment_Status": in_emp,
                    "Hours_Worked_Per_Week": in_hours,
                    "With_SSS_PhilHealth_PagIBIG": in_sss,
                    "Received_Training": in_train,
                }
            ]
        )

        st.markdown("### Prediction Results")
        res_cols = st.columns(5)
        for idx, (t_label, _) in enumerate(targets_meta.items()):
            pipe, req_feats = trained_pipelines[t_label][pred_model_choice]
            pred_val = pipe.predict(sample_row[req_feats])[0]
            prob_val = pipe.predict_proba(sample_row[req_feats])[0][1] if hasattr(pipe, "predict_proba") else float(pred_val)

            if "Poverty" in t_label:
                status_str = "At Risk (1)" if pred_val == 1 else "Low Risk (0)"
            else:
                status_str = "Attained (1)" if pred_val == 1 else "Deficit (0)"

            res_cols[idx].metric(
                label=t_label,
                value=status_str,
                delta=f"Prob: {prob_val*100:.1f}%",
            )
