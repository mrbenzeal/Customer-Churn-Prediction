# Customer Churn Prediction Using Machine Learning

![Python](https://img.shields.io/badge/Python-ML-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-App-red) ![License](https://img.shields.io/badge/License-MIT-green)

**Author:** Obinna Ani · [@mrbenzeal](https://github.com/mrbenzeal)  
**Programme:** Tech4Youth AI & Machine Learning — TechQuest STEM Academy  
**Category:** Binary classification

[Application demo](https://customer-churn-prediction-by-mrbenzeal.streamlit.app) · [Training code](https://github.com/mrbenzeal/Customer-Churn-Prediction/blob/main/train.py) · [Evaluation evidence](https://github.com/mrbenzeal/Customer-Churn-Prediction/blob/main/artifacts/metrics.json)

## Project overview

A machine learning screening application that estimates churn using customer tenure, contract type and monthly charges.

## Business problem

Telecom providers lose recurring revenue when subscribers leave. Identifying customers at elevated risk can help retention teams prioritize outreach.

## Objectives

- Identify at-risk customers.
- Compare classification models.
- Prioritize churn recall.
- Provide an interactive retention screening tool..

## Dataset and features

- Source: [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- Records used: 7,043
- Inputs: Tenure (months), contract category and monthly charges.
- Target: churn (Yes/No).

## Technology stack

Python, pandas, NumPy, scikit-learn, Matplotlib, Joblib, Jupyter Notebook, Streamlit and GitHub.

## Methodology

Audit and deduplicate customer records; convert numeric fields; impute missing numeric values using medians and categorical values using the mode; standardize numeric inputs and one-hot encode contracts. Use an 80/20 stratified split with seed 42 and class-balanced models. TotalCharges is inspected but excluded from model inputs.

The training script generates reusable model artifacts and evaluation evidence. The Streamlit interface loads the saved model for interactive inference.

## Model comparison and results

| Model | Accuracy | Positive-class precision | Positive-class recall |
| --- | --- | --- | --- |
| Logistic Regression | 71.89% accuracy | 48.20% precision | 78.61% recall |
| Random Forest | 74.31% accuracy | 51.23% precision | 66.84% recall |

**Selected model:** Logistic Regression.

Recall is prioritized, with precision breaking ties. The selected model correctly identifies 294 of 374 churn cases, while flagging 316 non-churn cases. This trade-off supports screening but requires human review.

Results are from the repository's [saved evaluation report](artifacts/metrics.json). For supervised models, the holdout was also used to compare candidates; an independent final test or cross-validation would provide stronger evidence.

## Visualization

![Project analysis](artifacts/eda_churn.png)

## Application demonstration

[Open Streamlit application](https://customer-churn-prediction-by-mrbenzeal.streamlit.app). Enter tenure, contract type and monthly charges, then submit the form to review the churn estimate.

The URL is listed in the original repository; I checked public access before sharing.

## Repository structure

```text
Customer-Churn-Prediction/
├── analysis.ipynb       # Exploratory analysis and workflow
├── train.py             # Preprocessing, model fitting and evaluation
├── streamlit_app.py     # Interactive application
├── requirements.txt     # Python dependencies
├── artifacts/           # Saved model, metrics and figures
├── data/                # Downloaded telco customer churn dataset
├── README.md            # Project documentation
└── LICENSE              # MIT license
```

## Run locally

```bash
git clone https://github.com/mrbenzeal/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
python -m venv .venv
```

Activate the environment (Windows PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

On macOS/Linux use `source .venv/bin/activate`. Then:

```bash
python -m pip install -r requirements.txt
python train.py
py -m streamlit run streamlit_app.py
```

Open `analysis.ipynb` in Jupyter to explore the workflow. If dataset retrieval fails, consult the dataset source and training script for the expected file location. Only load trusted Joblib artifacts.

## Deployment

In Streamlit Community Cloud, select this repository, the `main` branch and `streamlit_app.py`. Ensure dependencies and generated model artifacts are present. Verify public permissions and test a sample input.

## Limitations and responsible use

The model uses only three features; probabilities are not causal explanations or guaranteed outcomes.

## Future improvements

Add more relevant features, cross-validation, probability calibration and cost-sensitive threshold selection.

##  :movie_camera: Video Demo
- After a brief introduction, let's dive a little deeper into the project.
- Here is the walkthrough of the Telco Customer Churn project.

https://github.com/user-attachments/assets/e5818fdf-a7f9-41b3-95ce-d0a8d866170f

<p align="center">Video Demonstration</p>

## Author and license

I am **Obinna Ani**, an aspiring AI/ML practitioner seeking internship opportunities to apply and strengthen my skills in data analysis, model development and practical AI solutions.

GitHub: [mrbenzeal](https://github.com/mrbenzeal). 
Code is licensed under the [MIT License](LICENSE); dataset terms are separate.
