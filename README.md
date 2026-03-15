# Zerve Hackathon 2026: Predicting Long-Term User Success

**Author:** Sibaram Moharana  
**Core Question:** Which user behaviors and workflows are most predictive of long-term success?

## Project Structure

```
zerve-hackathon/
├── streamlit_app.py        # Interactive dashboard (deploy on Zerve as Streamlit)
├── zerve_analysis.py       # Full analysis pipeline (run on Zerve as Python block)
├── lr_params.json          # Embedded LR model parameters (reference copy)
├── requirements.txt        # Python dependencies
├── SUMMARY.md              # Written summary of findings
├── README.md               # This file
└── outputs/                # Generated visualization PNGs
    ├── 01_top30_events.png
    ├── 02_event_categories.png
    ├── ...
    └── 17_summary_dashboard.png
```

## How to Run on Zerve

### Step 1: Analysis
1. Upload the CSV dataset to your Zerve project
2. Create a Python block named `load_csv_data`, paste `zerve_analysis.py`
3. Run it — generates plots and trains models

### Step 2: Dashboard Deployment
1. Create a Streamlit deployment on Zerve
2. Paste the contents of `streamlit_app.py`
3. Deploy — the dashboard is fully self-contained (model embedded as coefficients)

## Deployed Model

The live predictor uses a **Logistic Regression** model with:
- **AUC = 0.948** on the full dataset
- **35 first-week behavioral features**
- `class_weight="balanced"` to handle 98.2%/1.8% class imbalance
- `StandardScaler` normalization, `C=0.5` regularization
- Pure NumPy inference — no sklearn needed at runtime

Model coefficients are embedded directly in `streamlit_app.py` for zero-dependency deployment.

## Results Summary

- **5,407 users** analyzed across 408K+ events over 98 days (Sep–Dec 2025)
- **98 users (1.8%)** qualified as "long-term successful"
- **Logistic Regression AUC = 0.948** — strong predictive power from first-week behavior alone
- **Top predictor:** Being active 3+ days in first week → **+2,213% lift** in success rate

## Key Findings

| # | Finding |
|---|---------|
| 1 | **Consistency > Intensity** — 3+ active days in week 1 is the #1 predictor |
| 2 | **Agent adoption** is the strongest behavioral differentiator (+769% lift) |
| 3 | **Block create → run** loop is the critical activation moment (+1,127% lift) |
| 4 | **Onboarding completion** (not skipping) lifts success +39% |
| 5 | **Credit exhaustion** = upgrade candidate, not churn risk (+376% lift) |
| 6 | **Feature breadth** in week 1 predicts long-term commitment |

## Tech Stack

- **Analysis:** pandas, scikit-learn, matplotlib, seaborn
- **Dashboard:** Streamlit, Plotly, NumPy
- **Platform:** Zerve (notebook + deployment)

## License

© 2026 Sibaram Moharana. All rights reserved.
