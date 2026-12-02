import os
import time
import warnings
import joblib
import numpy as np
import pandas as pd

import mlflow
import mlflow.sklearn
import optuna
from optuna.integration.mlflow import MLflowCallback

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

os.environ["LOKY_MAX_CPU_COUNT"] = "4"
warnings.filterwarnings("ignore")

# ==========================================
# 1. Load & Clean Dataset (From Sprint 1 & 2)
# ==========================================
# Update the path if running locally instead of Google Colab
df = pd.read_csv('Employee Attrition (1).csv')

# Standardize column names (fixing the double-space typo from notebook so names are clean)
df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

# Remove duplicates and drop rows where target ('attrition') is missing
df = df.drop_duplicates()
df = df.dropna(subset=['attrition'])

# Drop 'employee_id' as it is a unique identifier and not predictive
if 'employee_id' in df.columns:
    df = df.drop(columns=['employee_id'])

# Encode Target Variable: 'Left' -> 1, 'Stayed' -> 0
df['attrition'] = df['attrition'].map({'Left': 1, 'Stayed': 0})

# Segregate Features and Target
X = df.drop(columns=['attrition'])
y = df['attrition']

# Identify numerical and categorical columns
num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_cols = X.select_dtypes(include=['object']).columns.tolist()

# Train / Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# ==========================================
# 2. Define Preprocessing & Pipeline
# ==========================================
def build_preprocessor(scaler_type='standard'):
    scaler = StandardScaler() if scaler_type == 'standard' else MinMaxScaler()
    
    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', scaler)
    ])
    
    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    return ColumnTransformer(
        transformers=[
            ('num', num_transformer, num_cols),
            ('cat', cat_transformer, cat_cols)
        ]
    )

# Base Pipeline
pipeline = Pipeline([
    ('Preprocessor', build_preprocessor('standard')),
    ('Model', KNeighborsClassifier())
])

# ==========================================
# 3. Optuna Objective Functions
# ==========================================

# KNN Objective
def objective_knn(trial):
    scaler_type = trial.suggest_categorical('scaler_type', ['standard', 'minmax'])
    pipeline.set_params(
        Preprocessor=build_preprocessor(scaler_type),
        Model=KNeighborsClassifier(
            n_neighbors=trial.suggest_int('n_neighbors', 3, 21, step=2),
            weights=trial.suggest_categorical('weights', ['uniform', 'distance']),
            p=trial.suggest_int('p', 1, 2),
            n_jobs=-1
        )
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    return cross_val_score(pipeline, X_train, y_train, scoring='accuracy', cv=skf).mean()

# Decision Tree Objective
def objective_dt(trial):
    scaler_type = trial.suggest_categorical('scaler_type', ['standard', 'minmax'])
    pipeline.set_params(
        Preprocessor=build_preprocessor(scaler_type),
        Model=DecisionTreeClassifier(
            criterion=trial.suggest_categorical('criterion', ['gini', 'entropy', 'log_loss']),
            max_depth=trial.suggest_int('max_depth', 2, 30),
            min_samples_split=trial.suggest_int('min_samples_split', 2, 20),
            min_samples_leaf=trial.suggest_int('min_samples_leaf', 1, 20),
            max_features=trial.suggest_categorical('max_features', [None, 'sqrt', 'log2']),
            random_state=42
        )
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    return cross_val_score(pipeline, X_train, y_train, scoring='accuracy', cv=skf).mean()

# Logistic Regression Objective (Great baseline for tabular attrition data)
def objective_lr(trial):
    scaler_type = trial.suggest_categorical('scaler_type', ['standard', 'minmax'])
    pipeline.set_params(
        Preprocessor=build_preprocessor(scaler_type),
        Model=LogisticRegression(
            C=trial.suggest_float('C', 1e-3, 1e2, log=True),
            max_iter=1000,
            random_state=42
        )
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    return cross_val_score(pipeline, X_train, y_train, scoring='accuracy', cv=skf).mean()

# SVM Objective
# 1. Faster SVM Objective
def objective_svm(trial):
    scaler_type = trial.suggest_categorical('scaler_type', ['standard', 'minmax'])
    kernel = trial.suggest_categorical('kernel', ['linear', 'rbf'])
    
    params = {
        'C': trial.suggest_float('C', 1e-2, 10.0, log=True),
        'kernel': kernel,
        'max_iter': 1500,       # Prevents hanging on non-converging trials
        'cache_size': 1000,     # Speeds up kernel matrix caching (in MB)
        'random_state': 42
    }
    if kernel == 'rbf':
        params['gamma'] = trial.suggest_float('gamma', 1e-3, 1e-1, log=True)

    pipeline.set_params(
        Preprocessor=build_preprocessor(scaler_type),
        Model=SVC(**params)
    )
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    return cross_val_score(pipeline, X_train, y_train, scoring='accuracy', cv=skf, n_jobs=-1).mean()

# GaussianNB Objective
def objective_gnb(trial):
    scaler_type = trial.suggest_categorical('scaler_type', ['standard', 'minmax'])
    pipeline.set_params(
        Preprocessor=build_preprocessor(scaler_type),
        Model=GaussianNB(
            var_smoothing=trial.suggest_float('var_smoothing', 1e-11, 1e-7, log=True)
        )
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    return cross_val_score(pipeline, X_train, y_train, scoring='accuracy', cv=skf).mean()

# Random Forest Objective
def objective_rf(trial):
    scaler_type = trial.suggest_categorical('scaler_type', ['standard', 'minmax'])
    pipeline.set_params(
        Preprocessor=build_preprocessor(scaler_type),
        Model=RandomForestClassifier(
            n_estimators=trial.suggest_int('n_estimators', 100, 400, step=50),
            criterion=trial.suggest_categorical('criterion', ['gini', 'entropy', 'log_loss']),
            max_depth=trial.suggest_int('max_depth', 5, 30),
            min_samples_split=trial.suggest_int('min_samples_split', 2, 20),
            min_samples_leaf=trial.suggest_int('min_samples_leaf', 1, 20),
            max_features=trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
            bootstrap=trial.suggest_categorical('bootstrap', [True, False]),
            random_state=42,
            n_jobs=-1
        )
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    return cross_val_score(pipeline, X_train, y_train, scoring='accuracy', cv=skf).mean()

# Gradient Boosting Objective
def objective_gb(trial):
    scaler_type = trial.suggest_categorical('scaler_type', ['standard', 'minmax'])
    pipeline.set_params(
        Preprocessor=build_preprocessor(scaler_type),
        Model=GradientBoostingClassifier(
            n_estimators=trial.suggest_int('n_estimators', 100, 400, step=50),
            learning_rate=trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            max_depth=trial.suggest_int('max_depth', 2, 8),
            min_samples_split=trial.suggest_int('min_samples_split', 2, 20),
            min_samples_leaf=trial.suggest_int('min_samples_leaf', 1, 20),
            max_features=trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
            subsample=trial.suggest_float('subsample', 0.5, 1.0),
            random_state=42
        )
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    return cross_val_score(pipeline, X_train, y_train, scoring='accuracy', cv=skf).mean()

# Map model names to objective functions
objectives = {
    "LogisticRegression": objective_lr,
    "KNN": objective_knn,
    "DecisionTree": objective_dt,
    "GaussianNB": objective_gnb,
    "RandomForest": objective_rf,
    "GradientBoosting": objective_gb,
    "SVM": objective_svm
}

# ==========================================
# 4. Run Optuna Optimization & MLflow Logging
# ==========================================
mlflow.set_experiment("EMPLOYEE_ATTRITION_PL_RUNS")

results = {}
model_dict = {model: i for i, model in enumerate(objectives.keys())}
scaler_dict = {'standard': 0, 'minmax': 1}

for model_name, obj_fn in objectives.items():
    print(f"\n--- Optimizing {model_name} ---")

    mlflow_cb = MLflowCallback(
        tracking_uri=None,
        metric_name="cv_accuracy",
        mlflow_kwargs={"nested": True}
    )

    study = optuna.create_study(direction="maximize")

    start_fit = time.time()
    # Adjust n_trials as needed (e.g., 20 trials per algorithm)
    trials = 5 if model_name == "SVM" else 20
    study.optimize(obj_fn, n_trials=trials, callbacks=[mlflow_cb])
    fit_time = time.time() - start_fit
    print(f"Best CV accuracy for {model_name}: {study.best_value:.4f}")
    best_params = study.best_params
    results[model_name] = {"best_params": best_params, "best_cv_accuracy": study.best_value}

    # Reconstruct the pipeline with the best hyperparameters
    best_preprocessor = build_preprocessor(best_params["scaler_type"])
    
    if model_name == "LogisticRegression":
        best_model = LogisticRegression(C=best_params["C"], max_iter=1000, random_state=42)
    elif model_name == "KNN":
        best_model = KNeighborsClassifier(
            n_neighbors=best_params["n_neighbors"],
            weights=best_params["weights"],
            p=best_params["p"],
            n_jobs=-1
        )
    elif model_name == "DecisionTree":
        best_model = DecisionTreeClassifier(
            criterion=best_params["criterion"],
            max_depth=best_params["max_depth"],
            min_samples_split=best_params["min_samples_split"],
            min_samples_leaf=best_params["min_samples_leaf"],
            max_features=best_params["max_features"],
            random_state=42
        )
    elif model_name == "SVM":
        params = {"kernel": best_params["kernel"], "C": best_params["C"], "random_state": 42}
        if best_params["kernel"] in ["rbf", "poly", "sigmoid"]:
            params["gamma"] = best_params["gamma"]
        if best_params["kernel"] == "poly":
            params["degree"] = best_params["degree"]
        best_model = SVC(**params)
    elif model_name == "GaussianNB":
        best_model = GaussianNB(var_smoothing=best_params["var_smoothing"])
    elif model_name == "RandomForest":
        best_model = RandomForestClassifier(
            n_estimators=best_params["n_estimators"],
            criterion=best_params["criterion"],
            max_depth=best_params["max_depth"],
            min_samples_split=best_params["min_samples_split"],
            min_samples_leaf=best_params["min_samples_leaf"],
            max_features=best_params["max_features"],
            bootstrap=best_params["bootstrap"],
            random_state=42,
            n_jobs=-1
        )
    elif model_name == "GradientBoosting":
        best_model = GradientBoostingClassifier(
            n_estimators=best_params["n_estimators"],
            learning_rate=best_params["learning_rate"],
            max_depth=best_params["max_depth"],
            min_samples_split=best_params["min_samples_split"],
            min_samples_leaf=best_params["min_samples_leaf"],
            max_features=best_params["max_features"],
            subsample=best_params["subsample"],
            random_state=42
        )

    pipeline.set_params(Preprocessor=best_preprocessor, Model=best_model)

    # Train final model on full training set
    pipeline.fit(X_train, y_train)

    # Evaluate on test data
    start_test = time.time()
    y_pred = pipeline.predict(X_test)
    test_time = time.time() - start_test

    train_acc = pipeline.score(X_train, y_train)
    test_acc = accuracy_score(y_test, y_pred)

    print(f"{model_name} Training Accuracy: {train_acc:.4f}, Testing Accuracy: {test_acc:.4f}")
    print(f"{model_name} Fit Time: {fit_time:.2f}s, Test Time: {test_time:.2f}s")

    # Track model size
    model_path = f"{model_name}_attrition_model.pkl"
    joblib.dump(pipeline, model_path)
    model_size = os.path.getsize(model_path)

    # Log metrics and model to MLflow
    mlflow.log_metric("model_id", model_dict[model_name])
    mlflow.log_metric("Scaler_id", scaler_dict[best_params["scaler_type"]])
    mlflow.log_metric("train_accuracy", train_acc)
    mlflow.log_metric("test_accuracy", test_acc)
    mlflow.log_metric("train_time", fit_time)
    mlflow.log_metric("test_time", test_time)
    mlflow.log_metric("model_size", model_size)
    mlflow.sklearn.log_model(
        pipeline,
        artifact_path=f"{model_name}_attrition_model",
        serialization_format="cloudpickle"
    )
    os.remove(model_path)

    results[model_name].update({
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "fit_time": fit_time,
        "test_time": test_time,
        "model_size_bytes": model_size
    })
    mlflow.end_run()

# ==========================================
# 5. Summary
# ==========================================
print("\n--- Final Summary ---")
for model_name, res in results.items():
    print(f"{model_name}: CV Acc={res['best_cv_accuracy']:.4f}, Train Acc={res['train_accuracy']:.4f}, "
          f"Test Acc={res['test_accuracy']:.4f}, Fit Time={res['fit_time']:.2f}s, "
          f"Model Size={res['model_size_bytes']} bytes")