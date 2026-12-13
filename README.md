# Wellness Tourism Package Prediction

## Project Overview

"Visit with Us" is a travel company introducing a new **Wellness Tourism Package**. This repository contains an end-to-end Machine Learning Operations (MLOps) pipeline that predicts whether a customer will purchase the package before being contacted.

The project demonstrates:

1. **Data Registration** - validate the dataset and generate a summary.
2. **Data Preparation** - clean, encode and split the data.
3. **Model Building** - tune candidate classifiers with `GridSearchCV` and track experiments with MLflow.
4. **Model Evaluation** - persist Accuracy, Precision, Recall, F1 and ROC-AUC.
5. **Model Deployment** - serve predictions with Streamlit.
6. **CI/CD** - automate the pipeline with GitHub Actions.

## Problem Statement

The "Visit with Us" travel company is introducing a new Wellness Tourism Package and needs a scalable, automated system to predict which customers are likely to purchase it before contacting them. Manual targeting is inconsistent, time-consuming and error-prone, leading to missed opportunities and suboptimal campaign performance.

## Repository Structure

```text
.
├── .github/workflows/pipeline.yml
├── .streamlit/config.toml
├── .gitignore
├── README.md
├── app.py
├── data/tourism.csv
├── deliverables/
├── models/
├── notebooks/
├── requirements.txt
└── src/
    ├── __init__.py
    ├── config.py
    ├── evaluate_model.py
    ├── predict.py
    ├── prepare_data.py
    ├── register_data.py
    ├── train_model.py
    └── utils.py
```

## Architecture

```mermaid
flowchart TD
    A["data/tourism.csv"] --> B["Data Registration"]
    B --> C["Data Preparation"]
    C -->|"artifacts/train.csv, artifacts/test.csv"| D["Model Training + MLflow"]
    D --> E["Model Evaluation"]
    E --> F["models/best_model.pkl, models/metrics.json"]
    F --> G["Streamlit App"]
    G --> H["Streamlit Community Cloud"]
    I["Push to main"] --> J["GitHub Actions"]
    J --> B
```

## Dataset

The dataset is stored at `data/tourism.csv` and contains 4,128 customer records with 21 columns. The target is `ProdTaken` (0 = no purchase, 1 = purchase).

## Local Setup

```bash
git clone https://github.com/subhasish1982-hue/Project-10-Tourism-Package-Prediction
cd Project-10-Tourism-Package-Prediction
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

## Pipeline Execution

```bash
python src/register_data.py
python src/prepare_data.py
python src/train_model.py
python src/evaluate_model.py
```

The pipeline writes:

- `artifacts/dataset_summary.json`
- `artifacts/train.csv`
- `artifacts/test.csv`
- `models/best_model.pkl`
- `models/metrics.json`

## Streamlit Application

```bash
streamlit run app.py
```

The app loads `models/best_model.pkl`, collects customer inputs, builds a model-ready dataframe and displays the purchase prediction and probability.
Choose Light, Dark, Ocean, Forest or Sunset from the sidebar's **App theme** selector; your selection remains active as you interact with the app.

## GitHub Actions Workflow

`.github/workflows/pipeline.yml` runs five jobs on every push to `main` and on manual dispatch:

1. Data Registration
2. Data Preparation
3. Model Training
4. Model Evaluation
5. Commit Updated Artifacts

Artifacts are passed between jobs with `actions/upload-artifact` and `actions/download-artifact`.

## Results

- **Best model:** selected from XGBoost, Random Forest, Decision Tree, AdaBoost, Gradient Boosting and Bagging.
- **Tuning metric:** ROC-AUC with 3-fold cross-validation.
- **Evaluation metrics:** Accuracy, Precision, Recall, F1 and ROC-AUC in `models/metrics.json`.

## Deliverables

- `deliverables/folder_structure.png`
- `deliverables/workflow_success.png`
- `deliverables/streamlit_app.png`

## Useful Links

- GitHub Repository: https://github.com/subhasish1982-hue/Project-10-Tourism-Package-Prediction
- Streamlit App: https://project-10-tourism-package-prediction-ymhkrero85xvmarjdotcow.streamlit.app/

## Rubric Mapping

| Criterion | Evidence |
|---|---|
| Data Registration | `src/register_data.py`, `artifacts/dataset_summary.json` |
| Data Preparation | `src/prepare_data.py`, `artifacts/train.csv`, `artifacts/test.csv` |
| Model Building with Experimentation Tracking | `src/train_model.py`, MLflow runs, `models/best_model.pkl` |
| Model Deployment | `app.py`, `requirements.txt`, Streamlit Community Cloud |
| MLOps Pipeline with GitHub Actions | `.github/workflows/pipeline.yml` |
| Output Evaluation | GitHub and Streamlit links, screenshots in `deliverables/` |
| Notebook Overall Quality | Executed Colab notebook with visible outputs |
