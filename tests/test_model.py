from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

MODEL_PATH = Path("models/model.pkl")
X_TEST_PATH = Path("data/processed/X_test.csv")
VALID_CLASSES = {0, 1}


@pytest.fixture(scope="module")
def model():
    assert MODEL_PATH.exists(), f"Champion model not found at {MODEL_PATH}"
    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def sample_features():
    assert X_TEST_PATH.exists(), f"Test features not found at {X_TEST_PATH}"
    return pd.read_csv(X_TEST_PATH)


def test_model_pipeline_structure(model):
    """Ensure the champion is a Pipeline with Preprocessor and Model stages."""
    assert hasattr(model, "steps"), "Model should be a scikit-learn Pipeline"
    step_names = [name for name, _ in model.steps]
    assert "Preprocessor" in step_names, "Pipeline missing 'Preprocessor' stage"
    assert "Model" in step_names, "Pipeline missing 'Model' stage"


def test_single_row_inference(model, sample_features):
    """Test inference on a single employee record."""
    sample = sample_features.iloc[[0]]
    pred = model.predict(sample)
    assert len(pred) == 1
    assert int(pred[0]) in VALID_CLASSES


def test_batch_inference_and_probabilities(model, sample_features):
    """Test batch inference and verify probability distributions sum to ~1.0."""
    batch = sample_features.iloc[:5]
    preds = model.predict(batch)
    assert len(preds) == 5
    for p in preds:
        assert int(p) in VALID_CLASSES

    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(batch)
        assert probas.shape == (5, 2)
        for row in probas:
            assert np.isclose(np.sum(row), 1.0, atol=1e-5)


def test_prediction_determinism(model, sample_features):
    """Ensure identical employee inputs yield identical outputs (deterministic)."""
    sample = sample_features.iloc[[0]]
    pred_1 = model.predict(sample)[0]
    pred_2 = model.predict(sample)[0]
    assert pred_1 == pred_2
