from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/raw/Employee Attrition (1).csv")
OUTPUT_PATH = Path("data/ingested/employee_attrition.csv")

def main():
    if not RAW_PATH.exists():
        # Fallback if CSV is still in the root directory
        root_csv = Path("Employee Attrition (1).csv")
        if root_csv.exists():
            RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
            import shutil
            shutil.copy2(root_csv, RAW_PATH)
        else:
            raise FileNotFoundError(
                f"Dataset not found: {RAW_PATH}. Put 'Employee Attrition (1).csv' at this location."
            )

    data = pd.read_csv(RAW_PATH)

    # Standardize column names
    data.columns = (
        data.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    if "attrition" not in data.columns:
        raise ValueError("Target column 'attrition' is missing from dataset.")

    # Drop identifier column if present
    if "employee_id" in data.columns:
        data = data.drop(columns=["employee_id"])

    if data.empty:
        raise ValueError("The input dataset is empty.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT_PATH, index=False)

    print(f"Data ingestion completed: {data.shape[0]} rows, {data.shape[1]} columns")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
