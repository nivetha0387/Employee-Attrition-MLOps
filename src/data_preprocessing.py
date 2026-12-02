from pathlib import Path
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

INPUT_PATH = Path("data/ingested/employee_attrition.csv")
TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")
TARGET = "attrition"


def main():
    with open("params.yaml", "r", encoding="utf-8") as file:
        params = yaml.safe_load(file)

    data = pd.read_csv(INPUT_PATH)

    # Remove exact duplicate records and rows missing target before splitting
    before = len(data)
    data = data.drop_duplicates().dropna(subset=[TARGET]).reset_index(drop=True)
    print(f"Removed {before - len(data)} duplicate or target-missing rows.")

    if TARGET not in data.columns:
        raise ValueError(f"Target column '{TARGET}' is missing.")

    # Encode target variable: 'Left' -> 1, 'Stayed' -> 0
    if pd.api.types.is_string_dtype(data[TARGET]):
        data[TARGET] = data[TARGET].astype(str).str.strip().map({"Left": 1, "Stayed": 0})
        if data[TARGET].isna().any():
            raise ValueError("Unexpected values found in target column 'attrition'.")

    X = data.drop(columns=[TARGET])
    y = data[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=float(params["test_size"]),
        random_state=int(params["random_state"]),
        stratify=y,
    )

    train = X_train.copy()
    train[TARGET] = y_train
    test = X_test.copy()
    test[TARGET] = y_test

    TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)

    print(f"Training data: {train.shape}")
    print(f"Testing data: {test.shape}")
    print(f"Saved: {TRAIN_PATH} and {TEST_PATH}")


if __name__ == "__main__":
    main()
