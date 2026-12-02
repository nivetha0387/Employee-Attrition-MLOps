
from pathlib import Path
from mlflow.tracking import MlflowClient

client = MlflowClient(tracking_uri="sqlite:///mlflow.db")

models_folder = Path("mlruns/9/models")

print("\nMODEL NAME | MODEL ID | VALIDATION ACCURACY")
print("-" * 75)

for model_folder in sorted(models_folder.iterdir()):

    mlmodel_file = model_folder / "artifacts" / "MLmodel"

    if not mlmodel_file.exists():
        continue

    content = mlmodel_file.read_text(encoding="utf-8")

    run_id = None

    for line in content.splitlines():
        if line.startswith("run_id:"):
            run_id = line.split(":", 1)[1].strip()
            break

    if not run_id:
        continue

    try:
        run = client.get_run(run_id)

        model_name = run.data.params.get(
            "model_name",
            run.info.run_name
        )

        accuracy = run.data.metrics.get(
            "validation_accuracy_pct",
            "N/A"
        )

        print(
            f"{model_name} | "
            f"{model_folder.name} | "
            f"{accuracy}"
        )

    except Exception as error:
        print(f"{model_folder.name} | Error: {error}")
