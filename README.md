# Customer Churn Prediction

**Author:** Obinna Ani · **GitHub:** [@mrbenzeal](https://github.com/mrbenzeal)  
**Programme:** Tech4Youth AI & Machine Learning — TechQuest STEM Academy

## Project goal
Predict telecom customers likely to churn based on tenure, contract, and monthly charges. Help teams prioritize customer-retention review rather than treat an estimate as a certain outcome.

## Dataset
**IBM Telco Customer Churn (original Kaggle reference)** — https://www.kaggle.com/datasets/blastchar/telco-customer-churn

This project uses the prescribed source dataset, not randomly generated training data. The dataset is downloaded on first training or can be placed in `data/` manually. Models and evaluation reports are created locally by `train.py` and must be committed to the deployment repository.

## Workflow
1. Load and audit data dimensions, missing values, target or feature distributions.
2. Clean, encode and scale appropriately with leakage-safe preprocessing.
3. Compare two candidate models, evaluate on held-out data where applicable.
4. Save `artifacts/model.joblib`, metrics and charts.
5. Start Streamlit; submit the form to see a prediction or segment.

**Primary metric:** Churn-class recall and accuracy

## Reproduce locally
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py
streamlit run streamlit_app.py
```

Open `analysis.ipynb` from this folder for a guided and executable record of exploration, training and analysis. Run `train.py` before deploying, then **commit the generated `artifacts/model.joblib`**, `artifacts/metrics.json`, and evidence charts. These are not fabricated or bundled without verified training.

## Deploy on Streamlit Community Cloud
1. Push this project as a public GitHub repository under [@mrbenzeal](https://github.com/mrbenzeal).
2. Sign in at https://share.streamlit.io/ and choose **Create app** → GitHub repository → `streamlit_app.py`.
3. Deploy and verify the app loads the committed model and returns an output for a sample input.
4. Record your actual live `.streamlit.app` URL below (never invent it).

**Public repository:**  [Link](https://github.com/mrbenzeal/Customer-Churn-Prediction)

**Live Streamlit app:** [Link](https://customer-churn-prediction-by-mrbenzeal.streamlit.app/)

## Limitations and ethics
The three inputs intentionally limit predictive power; TotalCharges is cleaned for source-data quality checks but excluded from training to match the app. A probability is not evidence of why a person leaves.

## Evaluation evidence
`artifacts/metrics.json` will contain precise measured results after training. `artifacts/` PNG plots visualize exploratory data and model diagnostics. Never claim unrun scores as achieved outcomes.
