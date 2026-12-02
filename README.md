\# Employee Attrition Prediction – End-to-End MLOps Project



An end-to-end Machine Learning and MLOps project that predicts employee attrition using multiple machine learning algorithms. The project integrates data processing, model training, multi-criteria model selection, experiment tracking, model evaluation, drift monitoring, and Docker-based deployment.



\## Project Overview



Employee attrition is an important challenge for organizations because employee turnover can affect productivity, recruitment costs, and business performance.



This project develops a machine learning solution to predict whether an employee is likely to stay or leave an organization. It follows an end-to-end MLOps workflow to make the machine learning process reproducible, measurable, and deployable.



\## Project Objectives



\- Build an end-to-end employee attrition prediction pipeline.

\- Perform data ingestion, preprocessing, and feature engineering.

\- Train and evaluate multiple machine learning algorithms.

\- Select a champion model using multiple performance and computational criteria.

\- Track experiments and model artifacts using MLflow.

\- Manage pipeline stages and dependencies using DVC.

\- Develop an interactive Streamlit dashboard.

\- Monitor production predictions and feature drift.

\- Containerize the application using Docker.



\## Technology Stack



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



\## Machine Learning Models



Seven machine learning algorithms are trained and evaluated:



1\. Logistic Regression

2\. K-Nearest Neighbors (KNN)

3\. Decision Tree

4\. Gaussian Naive Bayes

5\. Random Forest

6\. Gradient Boosting

7\. Support Vector Machine (SVM)



\## Multi-Criteria Model Selection



The project does not select a model based only on accuracy. It uses a multi-criteria selection strategy that considers:



\- Validation accuracy

\- Generalization gap

\- Model size

\- Training time

\- Prediction time



\### Selection Configuration



| Parameter | Value |

|---|---:|

| Maximum accuracy gap | 5% |

| Accuracy tolerance | 1 percentage point |

| Model size weight | 0.3 |

| Training time weight | 0.3 |

| Prediction time weight | 0.4 |

| Cross-validation folds | 5 |



\### Model Comparison



The following validation accuracy results were observed during the project run:



| Algorithm | Validation Accuracy |

|---|---:|

| Logistic Regression | 75.15% |

| KNN | 71.52% |

| Decision Tree | 72.77% |

| Gaussian Naive Bayes | 72.23% |

| Random Forest | 75.32% |

| Gradient Boosting | 76.05% |

| SVM | 63.78% |



\*\*Selected Champion Model: Logistic Regression\*\*



Although Gradient Boosting achieved the highest validation accuracy in this run, Logistic Regression was selected based on the project's accuracy tolerance, generalization-gap constraint, and computational-cost criteria.



\## DVC Pipeline



The project uses Data Version Control (DVC) to organize and reproduce the machine learning workflow.



\### Pipeline Stages



| Stage | Description |

|---|---|

| Data Ingestion | Loads the raw employee attrition dataset |

| Data Preprocessing | Cleans the dataset and prepares training and testing data |

| Feature Engineering | Separates input features and target variables |

| Model Building | Trains candidate models and selects the champion |

| Model Evaluation | Evaluates the selected model and generates reports |



\### Run the Pipeline



```bash

dvc repro

```



Check pipeline status:



```bash

dvc status

```



Note: The project currently uses local DVC storage. A DVC remote must be configured to share tracked dataset and model contents with other users.



\## MLflow Experiment Tracking



MLflow is used to track machine learning experiments and model artifacts.



The project records experiment information and supports model comparison and artifact management.



Start the MLflow UI:



```bash

mlflow ui

```



Open:



```text

http://127.0.0.1:5000

```



\## Streamlit Application



The interactive Streamlit dashboard provides three main functionalities.



\### 1. Live Inference



\- Enter employee details.

\- Generate employee attrition predictions.

\- View prediction probabilities.

\- Visualize attrition risk.

\- Record inference results.



\### 2. Model Lineage and Metrics



\- Compare candidate machine learning models.

\- View validation performance.

\- Review champion model selection.

\- Explore model evaluation metrics.



\### 3. Data Drift and Monitoring



\- Monitor production inference records.

\- Analyze numerical features using the Kolmogorov–Smirnov test.

\- Analyze categorical features using the Chi-Square test.

\- Identify potentially drifted features.

\- Visualize drift monitoring results.



Note: Drift statistics require sufficient production observations. Very small inference samples should not be treated as reliable evidence of data drift.



\## Project Structure



```text

employee-attrition-mlops/

│

├── app.py

├── check\_models.py

├── employee\_hpt.py

├── Dockerfile

├── .dockerignore

├── .gitignore

├── requirements.txt

├── dvc.yaml

├── dvc.lock

├── params.yaml

│

├── data/

│   ├── raw/

│   ├── ingested/

│   └── processed/

│

├── src/

│   ├── data\_ingestion.py

│   ├── data\_preprocessing.py

│   ├── feature\_engineering.py

│   ├── model\_building.py

│   └── model\_evaluation.py

│

├── models/

│   ├── model.pkl

│   ├── LogisticRegression.pkl

│   ├── KNN.pkl

│   ├── DecisionTree.pkl

│   ├── GaussianNB.pkl

│   ├── RandomForest.pkl

│   ├── GradientBoosting.pkl

│   └── SVM.pkl

│

├── reports/

│   ├── metrics.json

│   ├── evaluation\_details.json

│   ├── model\_comparison.csv

│   ├── model\_comparison.md

│   └── model\_selection.json

│

├── logs/

└── tests/

```



\## Installation and Local Execution



\### Prerequisites



\- Python 3.11

\- Git

\- DVC

\- Docker Desktop (for container deployment)



\### 1. Clone the Repository



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

cd employee-attrition-mlops

```



\### 2. Create a Virtual Environment



```bash

python -m venv myenv

```



Activate on Windows:



```cmd

myenv\\Scripts\\activate

```



\### 3. Install Dependencies



```bash

pip install -r requirements.txt

```



\### 4. Reproduce the DVC Pipeline



```bash

dvc repro

```



For a fresh clone, retrieve the DVC-tracked data and artifacts after configuring the project's DVC remote:



```bash

dvc pull

```



\### 5. Run the Streamlit Application



```bash

streamlit run app.py

```



Open:



```text

http://localhost:8501

```



\## Docker Deployment



The project includes a Dockerfile to package the Streamlit application and its required files.



\### 1. Build the Docker Image



```bash

docker build -t employee-attrition-app:latest .

```



\### 2. Run the Container



```bash

docker run -d -p 8502:8501 --name employee-attrition-container employee-attrition-app:latest

```



\### 3. Access the Application



```text

http://localhost:8502

```



\### 4. Check Running Containers



```bash

docker ps

```



\### 5. View Container Logs



```bash

docker logs employee-attrition-container

```



\### 6. Stop the Container



```bash

docker stop employee-attrition-container

```



\### 7. Remove the Container



```bash

docker rm employee-attrition-container

```



\## Results



The project successfully demonstrates:



\- An end-to-end DVC machine learning pipeline.

\- Training and comparison of seven machine learning algorithms.

\- Multi-criteria champion model selection.

\- MLflow experiment and model artifact tracking.

\- Interactive employee attrition prediction.

\- Production inference logging.

\- Statistical feature drift monitoring.

\- Docker-based Streamlit application deployment.



The observed champion model in the current experiment is Logistic Regression, with approximately 75.15% validation accuracy.



\## Future Improvements



\- Configure a shared DVC remote for reproducible data and model sharing.

\- Improve model performance through additional feature engineering and hyperparameter optimization.

\- Collect more production observations for reliable drift analysis.

\- Automate model retraining when significant drift is detected.

\- Integrate automated testing and CI/CD workflows.

\- Deploy the container to a cloud platform.



\## Disclaimer



This project is intended for educational and demonstration purposes. Employee attrition predictions should not be used as the sole basis for employment decisions.



\## Author



\*\*Project:\*\* Employee Attrition Prediction – End-to-End MLOps



\*\*Technologies:\*\* Python | Machine Learning | DVC | MLflow | Streamlit | Docker



