# Integrated Survey on Labor & Employment — Predictive Analytics App

A Streamlit Community Cloud web application that replicates your Google Colab Exploratory Data Analysis (EDA) outputs and adds deterministic predictive analytics (Monthly Salary regression and Benefits/Training classification).

## Included Files
- `app.py` — Full Streamlit application with Colab benchmark comparisons, charts, model evaluation metrics, and an interactive prediction simulator.
- `requirements.txt` — Pinned dependencies to ensure identical behavior on Streamlit Community Cloud and Google Colab.
- `README.md` — Deployment and setup guide.

## Quick Start (Local)
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud
1. Upload `app.py`, `requirements.txt`, and `README.md` to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository, branch (`main`), and main file path (`app.py`), then click **Deploy**.
