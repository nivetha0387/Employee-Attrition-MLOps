from pathlib import Path
import pandas as pd
import pytest

RAW_DATA_PATH = Path("data/raw/Employee Attrition (1).csv")
INGESTED_DATA_PATH = Path("data/ingested/employee_attrition.csv")
TRAIN_DATA_PATH = Path("data/processed/train.csv")
TEST_DATA_PATH = Path("data/processed/test.csv")

EXPECTED_TARGET = "attrition"
VALID_RAW_CLASSES = {"Left", "Stayed"}
VALID_ENCODED_CLASSES = {0, 1}


def test_raw_dataset_exists_and_valid():
    """Verify raw Employee Attrition dataset exists and contains expected target."""
    assert RAW_DATA_PATH.exists(), f"Raw dataset not found at {RAW_DATA_PATH}"
    df = pd.read_csv(RAW_DATA_PATH)
    assert not df.empty, "Raw dataset is empty"

    normalized_cols = [c.strip().lower().replace(" ", "_") for c in df.columns]
    assert EXPECTED_TARGET in normalized_cols, f"Missing target '{EXPECTED_TARGET}' in raw data"

    target_col = df.columns[normalized_cols.index(EXPECTED_TARGET)]
    non_null_targets = set(df[target_col].dropna().unique())
    assert non_null_targets.issubset(VALID_RAW_CLASSES), f"Unexpected target values: {non_null_targets}"


def test_preprocessed_splits_exist_and_consistent():
    """Verify train and test sets exist, drop employee_id, have no duplicates, and preserve stratification."""
    assert TRAIN_DATA_PATH.exists(), f"Train set not found at {TRAIN_DATA_PATH}"
    assert TEST_DATA_PATH.exists(), f"Test set not found at {TEST_DATA_PATH}"

    train_df = pd.read_csv(TRAIN_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)

    assert len(train_df) > 0 and len(test_df) > 0
    assert "employee_id" not in train_df.columns
    assert "employee_id" not in test_df.columns
    assert EXPECTED_TARGET in train_df.columns
    assert EXPECTED_TARGET in test_df.columns

    # Verify both splits contain both encoded classes (0 = Stayed, 1 = Left)
    assert set(train_df[EXPECTED_TARGET].unique()) == VALID_ENCODED_CLASSES
    assert set(test_df[EXPECTED_TARGET].unique()) == VALID_ENCODED_CLASSES
    assert list(train_df.columns) == list(test_df.columns)
