# Integrated Survey on Labor and Employment — Web & Mobile Analytics App

Interactive Streamlit web and mobile dashboard analyzing the **Integrated Survey on Labor and Employment** dataset.

## Features Included
1. **Descriptive Analytics**:
   - Regional Bar Chart (Respondents, Average Monthly Salary PHP, Decent Work Attainment %)
   - Interactive Donut Chart (Employment Status, Sex, Industry, Education, Social Protection)
   - Multi-dimensional Scatter Plot (Age vs. Monthly Salary scaled by Weekly Hours)
2. **Predictive Analytics & Decent Work Models**:
   - Models: **Gaussian Naive Bayes**, **Decision Tree**, **Logistic Regression**, and **Random Forest**
   - Targets: **Poverty Status** + **Four ILO Decent Work Dimensions** (Adequate Earnings, Social Protection, Decent Working Hours, Skills & Training)
3. **Comparison Matrix**:
   - Full evaluation table and heatmap for **Accuracy, Precision, Recall, F1-Score, and ROC AUC**
4. **ROC Curves & AUC**:
   - Multi-model ROC curves with AUC scores across all 5 target outcomes
5. **Confusion Matrices**:
   - Side-by-side 2×2 confusion matrices across all algorithms for Poverty and the 4 Decent Work models
6. **Interactive Mobile & Web Predictor**:
   - Real-time worker assessment form

## Deploy to GitHub & Streamlit Community Cloud
1. Create a new GitHub repository and upload all files inside this ZIP archive (`app.py`, `requirements.txt`, `.streamlit/config.toml`, `data/`, `README.md`).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repository, branch (`main`), and main file path (`app.py`), then click **Deploy**.
