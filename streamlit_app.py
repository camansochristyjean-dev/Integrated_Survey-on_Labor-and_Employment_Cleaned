import io
import zipfile
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Labor & Employment Predictive Analytics",
    layout="wide",
)

# Colab visual benchmark numbers from the provided charts
COLAB_BENCHMARKS = {
    "total_rows": 200,
    "age_bins": {
        "Child/Teen (<18)": 22,
        "Young Adult (18-30)": 42,
        "Middle-Aged (31-45)": 136,
        "Senior Adult (46-60)": 0,
        "Elderly (>60)": 0,
    },
    "sex_pct": {
        "Male": 53.0,
        "Female": 47.0,
    },
    "salary_min_php": 10000,
    "salary_max_php": 35000,
}

ZIP_URL = (
    "https://github.com/camansochristyjean-dev/"
    "ntegrated-Survey-on-Labor-and-Employment/archive/refs/heads/main.zip"
)
CSV_INNER_PATH = (
    "ntegrated-Survey-on-Labor-and-Employment-main/"
    "Integrated_Survey on_Labor and_Employment_Cleaned.csv"
)


@st.cache_data(show_spinner="Loading and cleaning dataset...")
def load_and_clean_data() -> pd.DataFrame:
    response = requests.get(ZIP_URL, timeout=30)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        with zf.open(CSV_INNER_PATH) as csv_file:
            df = pd.read_csv(csv_file)

    df.columns = [c.strip() for c in df.columns]

    # Clean salary string with commas into float
    df["Monthly_Salary_Cleaned"] = (
        df["Monthly_Salary_PHP"]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["Monthly_Salary_Cleaned"] = pd.to_numeric(
        df["Monthly_Salary_Cleaned"], errors="coerce"
    )

    df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
    df["Hours_Worked_Per_Week"] = pd.to_numeric(
        df["Hours_Worked_Per_Week"], errors="coerce"
    )
    df["City_Municipality"] = df["City_Municipality"].astype(str)

    age_order = [
        "Child/Teen (<18)",
        "Young Adult (18-30)",
        "Middle-Aged (31-45)",
        "Senior Adult (46-60)",
        "Elderly (>60)",
    ]
    df["Age_Group"] = pd.cut(
        df["Age"],
        bins=[0, 18, 30, 45, 60, 100],
        labels=age_order,
    )

    return df.dropna(subset=["Age", "Monthly_Salary_Cleaned"]).copy()


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ]
    )


@st.cache_resource(show_spinner="Training salary regression model...")
def train_salary_model(df: pd.DataFrame, random_state: int = 42):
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
    X = df[feature_cols].copy()
    y = df["Monthly_Salary_Cleaned"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    model = Pipeline(
        steps=[
            ("prep", build_preprocessor(X)),
            (
                "reg",
                RandomForestRegressor(
                    n_estimators=200, random_state=random_state
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    metrics = {
        "mae": mean_absolute_error(y_test, preds),
        "rmse": root_mean_squared_error(y_test, preds),
        "r2": r2_score(y_test, preds),
        "y_test": y_test,
        "preds": preds,
    }
    return model, metrics, feature_cols


@st.cache_resource(show_spinner="Training classification model...")
def train_classifier_model(
    df: pd.DataFrame, target_col: str, random_state: int = 42
):
    feature_cols = [
        "Age",
        "Sex",
        "City_Municipality",
        "Industry",
        "Occupation",
        "Educational_Attainment",
        "Employment_Status",
        "Monthly_Salary_Cleaned",
        "Hours_Worked_Per_Week",
    ]
    X = df[feature_cols].copy()
    y = df[target_col].astype(str).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y if y.nunique() > 1 else None,
    )

    model = Pipeline(
        steps=[
            ("prep", build_preprocessor(X)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200, random_state=random_state
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "report": classification_report(y_test, preds, zero_division=0),
    }
    return model, metrics, feature_cols


st.title("Integrated Survey on Labor & Employment — Predictive Analytics")
st.caption(
    "Aligned with Google Colab outcomes and configured for deterministic results on Streamlit Community Cloud."
)

df = load_and_clean_data()

# Sidebar controls
st.sidebar.header("Model & Comparison Settings")
random_state = st.sidebar.number_input(
    "Random Seed (random_state)", min_value=0, max_value=9999, value=42, step=1
)
clf_target = st.sidebar.selectbox(
    "Classification Target",
    options=["With_SSS_PhilHealth_PagIBIG", "Received_Training"],
)

# Top KPIs comparing Colab reference figures vs Streamlit live data
actual_male_pct = round((df["Sex"] == "Male").mean() * 100, 1)
actual_female_pct = round((df["Sex"] == "Female").mean() * 100, 1)

c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "Respondents",
    len(df),
    delta=f"Colab ref: {COLAB_BENCHMARKS['total_rows']}",
)
c2.metric(
    "Male Share (%)",
    f"{actual_male_pct}%",
    delta=f"{actual_male_pct - COLAB_BENCHMARKS['sex_pct']['Male']:+.1f}% vs Colab (~53%)",
)
c3.metric(
    "Female Share (%)",
    f"{actual_female_pct}%",
    delta=f"{actual_female_pct - COLAB_BENCHMARKS['sex_pct']['Female']:+.1f}% vs Colab (~47%)",
)
c4.metric(
    "Median Salary (PHP)",
    f"₱{df['Monthly_Salary_Cleaned'].median():,.0f}",
    delta=f"Range: ₱{df['Monthly_Salary_Cleaned'].min():,.0f}–₱{df['Monthly_Salary_Cleaned'].max():,.0f}",
)

st.divider()

# Section 1: Colab Outcome Numbers vs Streamlit Data
st.subheader("1. Colab Chart Numbers vs. Streamlit Live Outcome")
col_left, col_right = st.columns(2)

with col_left:
    age_order = list(COLAB_BENCHMARKS["age_bins"].keys())
    live_age_counts = (
        df["Age_Group"].value_counts().reindex(age_order, fill_value=0)
    )
    age_compare_df = pd.DataFrame(
        {
            "Age Group": age_order,
            "Colab Chart (~)": [COLAB_BENCHMARKS["age_bins"][k] for k in age_order],
            "Streamlit Live": live_age_counts.values,
        }
    )
    st.dataframe(age_compare_df, use_container_width=True, hide_index=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(
        x=live_age_counts.index,
        y=live_age_counts.values,
        hue=live_age_counts.index,
        palette="viridis",
        legend=False,
        ax=ax,
    )
    ax.set_title("Distribution of Respondent Ages (Streamlit)", fontweight="bold")
    ax.set_xlabel("Age Groups")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    st.pyplot(fig)

with col_right:
    sex_compare_df = pd.DataFrame(
        {
            "Sex": ["Male", "Female"],
            "Colab Pie (~%)": [
                COLAB_BENCHMARKS["sex_pct"]["Male"],
                COLAB_BENCHMARKS["sex_pct"]["Female"],
            ],
            "Streamlit Live (%)": [actual_male_pct, actual_female_pct],
        }
    )
    st.dataframe(sex_compare_df, use_container_width=True, hide_index=True)

    fig2, ax2 = plt.subplots(figsize=(8, 4))
    sns.scatterplot(
        data=df,
        x="Age",
        y="Monthly_Salary_Cleaned",
        alpha=0.75,
        color="coral",
        edgecolor="w",
        s=60,
        ax=ax2,
    )
    ax2.set_title(
        "Scatterplot of Monthly Salary (PHP) vs Age", fontweight="bold"
    )
    ax2.set_xlabel("Age")
    ax2.set_ylabel("Monthly Salary (PHP)")
    ax2.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    st.pyplot(fig2)

st.divider()

# Section 2: Predictive Analytics Models
st.subheader("2. Predictive Analytics — Model Performance")
reg_model, reg_metrics, reg_features = train_salary_model(df, random_state)
clf_model, clf_metrics, clf_features = train_classifier_model(
    df, clf_target, random_state
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Salary MAE (PHP)", f"₱{reg_metrics['mae']:,.0f}")
m2.metric("Salary RMSE (PHP)", f"₱{reg_metrics['rmse']:,.0f}")
m3.metric("Salary R² Score", f"{reg_metrics['r2']:.3f}")
m4.metric(f"{clf_target} Accuracy", f"{clf_metrics['accuracy']:.1%}")

with st.expander("View Classification Report"):
    st.code(clf_metrics["report"], language="text")

st.divider()

# Section 3: Interactive What-If Prediction Simulator
st.subheader("3. Interactive Predictive Simulator")

with st.form("prediction_form"):
    p1, p2, p3 = st.columns(3)
    with p1:
        in_age = st.slider(
            "Age",
            min_value=int(df["Age"].min()),
            max_value=int(df["Age"].max()),
            value=28,
        )
        in_sex = st.selectbox("Sex", sorted(df["Sex"].dropna().unique()))
        in_city = st.selectbox(
            "City_Municipality",
            sorted(df["City_Municipality"].dropna().unique()),
        )
        in_hours = st.slider(
            "Hours_Worked_Per_Week",
            min_value=int(df["Hours_Worked_Per_Week"].min()),
            max_value=int(df["Hours_Worked_Per_Week"].max()),
            value=40,
        )

    with p2:
        in_industry = st.selectbox(
            "Industry", sorted(df["Industry"].dropna().unique())
        )
        in_occupation = st.selectbox(
            "Occupation", sorted(df["Occupation"].dropna().unique())
        )
        in_edu = st.selectbox(
            "Educational_Attainment",
            sorted(df["Educational_Attainment"].dropna().unique()),
        )

    with p3:
        in_emp_status = st.selectbox(
            "Employment_Status",
            sorted(df["Employment_Status"].dropna().unique()),
        )
        in_sss = st.selectbox(
            "With_SSS_PhilHealth_PagIBIG",
            sorted(df["With_SSS_PhilHealth_PagIBIG"].dropna().unique()),
        )
        in_training = st.selectbox(
            "Received_Training",
            sorted(df["Received_Training"].dropna().unique()),
        )
        in_salary_for_clf = st.number_input(
            "Monthly Salary (PHP) for Classification Input",
            min_value=0.0,
            max_value=200000.0,
            value=float(df["Monthly_Salary_Cleaned"].median()),
            step=500.0,
        )

    submitted = st.form_submit_button("Run Predictions")

if submitted:
    reg_input = pd.DataFrame(
        [
            {
                "Age": in_age,
                "Sex": in_sex,
                "City_Municipality": in_city,
                "Industry": in_industry,
                "Occupation": in_occupation,
                "Educational_Attainment": in_edu,
                "Employment_Status": in_emp_status,
                "Hours_Worked_Per_Week": in_hours,
                "With_SSS_PhilHealth_PagIBIG": in_sss,
                "Received_Training": in_training,
            }
        ]
    )[reg_features]

    clf_input = pd.DataFrame(
        [
            {
                "Age": in_age,
                "Sex": in_sex,
                "City_Municipality": in_city,
                "Industry": in_industry,
                "Occupation": in_occupation,
                "Educational_Attainment": in_edu,
                "Employment_Status": in_emp_status,
                "Monthly_Salary_Cleaned": in_salary_for_clf,
                "Hours_Worked_Per_Week": in_hours,
            }
        ]
    )[clf_features]

    pred_salary = float(reg_model.predict(reg_input)[0])
    pred_class = str(clf_model.predict(clf_input)[0])
    pred_proba = clf_model.predict_proba(clf_input)[0]
    classes = clf_model.classes_
    proba_dict = {str(cls): f"{prob:.1%}" for cls, prob in zip(classes, pred_proba)}

    r1, r2 = st.columns(2)
    r1.success(f"**Predicted Monthly Salary:** ₱{pred_salary:,.2f}")
    r2.info(
        f"**Predicted {clf_target}:** {pred_class} "
        f"(Probabilities: {proba_dict})"
    )
