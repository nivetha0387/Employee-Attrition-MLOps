# Employee Attrition Prediction – End-to-End MLOps Project

An end-to-end Machine Learning and MLOps project that predicts employee attrition using multiple machine learning algorithms. The project integrates data processing, model training, multi-criteria model selection, experiment tracking, model evaluation, data drift monitoring, and Docker-based deployment.

---
## 🚀 Live Application

**Try the Employee Attrition Prediction App:**

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://employee-attrition-mlops-nivetha.streamlit.app/)

[**Launch Employee Attrition MLOps Dashboard**](https://employee-attrition-mlops-nivetha.streamlit.app/)

Explore employee attrition predictions, model performance, model lineage, and data drift monitoring through the interactive Streamlit dashboard.

---
## 1. Project Overview

Employee attrition is an important challenge for organizations because employee turnover can affect productivity, recruitment costs, and business performance.

This project develops a machine learning solution to predict whether an employee is likely to stay or leave an organization. It follows an end-to-end MLOps workflow to make the machine learning process reproducible, measurable, and deployable.

## 2. Project Objectives

- Build an end-to-end employee attrition prediction pipeline.
- Perform data ingestion, preprocessing, and feature engineering.
- Train and evaluate multiple machine learning algorithms.
- Select a champion model using performance and computational criteria.
- Track experiments and model artifacts using MLflow.
- Manage pipeline stages and dependencies using DVC.
- Develop an interactive Streamlit dashboard.
- Monitor production predictions and feature drift.
- Containerize the application using Docker.

## 3. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.11 |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Experiment Tracking | MLflow |
| Pipeline Management | DVC |
| Visualization | Plotly |
| Web Application | Streamlit |
| Containerization | Docker |
| Data Storage | CSV, JSON |
| Version Control | Git, GitHub |

## 4. Machine Learning Models

Seven machine learning algorithms are trained and evaluated.

| No. | Algorithm | Purpose |
|---:|---|---|
| 1 | Logistic Regression | Classification |
| 2 | K-Nearest Neighbors (KNN) | Classification |
| 3 | Decision Tree | Classification |
| 4 | Gaussian Naive Bayes | Classification |
| 5 | Random Forest | Ensemble Classification |
| 6 | Gradient Boosting | Ensemble Classification |
| 7 | Support Vector Machine (SVM) | Classification |

## 5. Multi-Criteria Model Selection

The project does not select a model based only on accuracy. It uses a multi-criteria selection strategy that considers:

- Validation accuracy
- Generalization gap
- Model size
- Training time
- Prediction time

### 5.1 Selection Configuration

| Parameter | Value |
|---|---:|
| Maximum accuracy gap | 5% |
| Accuracy tolerance | 1 percentage point |
| Model size weight | 0.3 |
| Training time weight | 0.3 |
| Prediction time weight | 0.4 |
| Cross-validation folds | 5 |

### 5.2 Model Comparison

The following validation accuracy results were observed during the project run.

| Algorithm | Validation Accuracy |
|---|---:|
| Logistic Regression | 75.15% |
| KNN | 71.52% |
| Decision Tree | 72.77% |
| Gaussian Naive Bayes | 72.23% |
| Random Forest | 75.32% |
| Gradient Boosting | 76.05% |
| SVM | 63.78% |

**Selected Champion Model: Logistic Regression**

Although Gradient Boosting achieved the highest validation accuracy in this run, Logistic Regression was selected based on the project's accuracy tolerance, generalization-gap constraint, and computational-cost criteria.

## 6. DVC Pipeline

The project uses Data Version Control (DVC) to organize and reproduce the machine learning workflow.

### 6.1 Pipeline Stages

| Stage | Description |
|---|---|
| Data Ingestion | Loads the raw employee attrition dataset |
| Data Preprocessing | Cleans the dataset and prepares training and testing data |
| Feature Engineering | Separates input features and target variables |
| Model Building | Trains candidate models and selects the champion |
| Model Evaluation | Evaluates the selected model and generates reports |

### 6.2 Run the Pipeline

```bash
dvc repro
```

Check pipeline status:

```bash
dvc status
```

**DVC data sharing note:** The project currently uses local DVC storage. A shared DVC remote must be configured and the tracked objects uploaded before another user can retrieve them using `dvc pull`.

## 7. MLflow Experiment Tracking

MLflow is used to track machine learning experiments and model artifacts.

The project records experiment information and supports model comparison and artifact management.

### Start the MLflow UI

```bash
mlflow ui
```

Open the following address in your browser:

```text
http://127.0.0.1:5000
```

## 8. Streamlit Application

The interactive Streamlit dashboard provides three main functionalities.

### 8.1 Live Inference

- Enter employee details.
- Generate employee attrition predictions.
- View prediction probabilities.
- Visualize attrition risk.
- Record inference results.

### 8.2 Model Lineage and Metrics

- Compare candidate machine learning models.
- View validation performance.
- Review champion model selection.
- Explore model evaluation metrics.

### 8.3 Data Drift and Monitoring

- Monitor production inference records.
- Analyze numerical features using the Kolmogorov–Smirnov test.
- Analyze categorical features using the Chi-Square test.
- Identify potentially drifted features.
- Visualize drift monitoring results.

**Note:** Drift statistics require sufficient production observations. Very small inference samples should not be treated as reliable evidence of data drift.

## 9. Project Structure

```text
employee-attrition-mlops/
│
├── app.py
├── check_models.py
├── employee_hpt.py
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
├── dvc.yaml
├── dvc.lock
├── params.yaml
├── README.md
│
├── data/
│   ├── raw/
│   ├── ingested/
│   └── processed/
│       ├── train.csv
│       ├── test.csv
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       └── y_test.csv
│
├── src/
│   ├── data_ingestion.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_building.py
│   ├── model_evaluation.py
│   └── monitor_drift.py
│
├── models/
│   └── model.pkl
│
├── reports/
│   ├── metrics.json
│   ├── model_comparison.csv
│   └── model_selection.json
│
└── tests/
    ├── __init__.py
    ├── test_data.py
    ├── test_model.py
    └── test_monitoring.py
```

## 10. Installation and Local Execution

### 10.1 Prerequisites

Install the following software before running the project:

| Software | Purpose |
|---|---|
| Python 3.11 | Application development |
| Git | Version control |
| DVC | Pipeline and data versioning |
| Docker Desktop | Container deployment |

### 10.2 Clone the Repository

```bash
git clone https://github.com/nivetha0387/Employee-Attrition-MLOps.git
cd Employee-Attrition-MLOps
```

### 10.3 Create a Virtual Environment

```bash
python -m venv myenv
```

Activate the environment on Windows:

```cmd
myenv\Scripts\activate
```

### 10.4 Install Dependencies

```bash
pip install -r requirements.txt
```

Install DVC if it is not already included in the environment:

```bash
pip install dvc
```

### 10.5 Retrieve DVC Data

For a fresh clone, after the project's DVC remote has been configured and populated:

```bash
dvc pull
```

### 10.6 Reproduce the Pipeline

```bash
dvc repro
```

### 10.7 Run the Streamlit Application

```bash
streamlit run app.py
```

Open the application:

```text
http://localhost:8501
```

## 11. Docker Deployment

The project includes a Dockerfile to package the Streamlit application and its required files.

### 11.1 Build the Docker Image

```bash
docker build -t employee-attrition-app:latest .
```

### 11.2 Run the Container

```bash
docker run -d -p 8502:8501 --name employee-attrition-container employee-attrition-app:latest
```

### 11.3 Access the Application

```text
http://localhost:8502
```

### 11.4 Check Running Containers

```bash
docker ps
```

### 11.5 View Container Logs

```bash
docker logs employee-attrition-container
```

### 11.6 Stop the Container

```bash
docker stop employee-attrition-container
```

### 11.7 Remove the Container

```bash
docker rm employee-attrition-container
```

## 12. Results

The project demonstrates:

- An end-to-end DVC machine learning pipeline.
- Training and comparison of seven machine learning algorithms.
- Multi-criteria champion model selection.
- MLflow experiment and model artifact tracking.
- Interactive employee attrition prediction.
- Production inference logging.
- Statistical feature drift monitoring.
- Docker-based Streamlit application deployment.

The observed champion model in the current experiment is Logistic Regression, with approximately **75.15% validation accuracy**.

## 13. Future Improvements

- Configure a shared DVC remote for reproducible data and model sharing.
- Improve model performance through additional feature engineering and hyperparameter optimization.
- Collect more production observations for reliable drift analysis.
- Automate model retraining when significant drift is detected.
- Integrate automated testing and CI/CD workflows.
- Deploy the container to a cloud platform.

## 14. Disclaimer

This project is intended for educational and demonstration purposes. Employee attrition predictions should not be used as the sole basis for employment decisions.

## 15. Author

**Project:** Employee Attrition Prediction – End-to-End MLOps

**Technologies:** Python | Machine Learning | DVC | MLflow | Streamlit | Docker

**GitHub Repository:** [Employee-Attrition-MLOps](https://github.com/nivetha0387/Employee-Attrition-MLOps)