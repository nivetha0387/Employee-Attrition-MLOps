from datetime import datetime, timezone
from pathlib import Path
import json
import urllib.request
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp


def get_feature_columns(reference_path=Path("data/processed/X_train.csv")):
    if Path(reference_path).exists():
        return pd.read_csv(reference_path, nrows=1).columns.tolist()
    return []


def log_inference(input_df, predicted_label, probabilities, log_path=Path("logs/inference_logs.csv")):
    """Append a single prediction record and class probabilities to CSV log."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    record = input_df.iloc[0].to_dict()
    record["timestamp"] = datetime.now(timezone.utc).isoformat()
    record["predicted_class"] = predicted_label
    for cls_name, prob in probabilities.items():
        record[f"prob_{cls_name}"] = float(prob)

    row_df = pd.DataFrame([record])
    row_df.to_csv(log_path, mode="a", header=not log_path.exists(), index=False)


def analyze_drift(reference_df, current_df, p_threshold=0.05, drift_share_threshold=0.3):
    """Detect covariate drift across numeric (KS test) and categorical (Chi-square) features."""
    common_cols = [c for c in reference_df.columns if c in current_df.columns]
    feature_results = {}
    drifted_count = 0

    for col in common_cols:
        ref_series = reference_df[col].dropna()
        curr_series = current_df[col].dropna()

        if len(ref_series) == 0 or len(curr_series) == 0:
            feature_results[col] = {"test": "skipped", "p_value": 1.0, "drifted": False}
            continue

        if pd.api.types.is_numeric_dtype(ref_series):
            stat, p_val = ks_2samp(ref_series, curr_series)
            test_name = "Kolmogorov-Smirnov"
        else:
            ref_counts = ref_series.astype(str).value_counts()
            curr_counts = curr_series.astype(str).value_counts()
            contingency = pd.DataFrame({"ref": ref_counts, "curr": curr_counts}).fillna(0)
            if contingency.shape[0] < 2:
                stat, p_val = 0.0, 1.0
            else:
                stat, p_val, _, _ = chi2_contingency(contingency.T)
            test_name = "Chi-Square"

        is_drifted = bool(p_val < p_threshold)
        if is_drifted:
            drifted_count += 1

        feature_results[col] = {
            "test": test_name,
            "statistic": float(stat),
            "p_value": float(p_val),
            "drifted": is_drifted,
        }

    total_features = len(common_cols)
    drift_share_pct = (drifted_count / total_features * 100.0) if total_features > 0 else 0.0
    dataset_drift_detected = (
        bool((drifted_count / total_features) >= drift_share_threshold)
        if total_features > 0
        else False
    )

    return {
        "dataset_drift_detected": dataset_drift_detected,
        "drifted_features": drifted_count,
        "total_features": total_features,
        "drift_share_pct": round(drift_share_pct, 2),
        "p_threshold": p_threshold,
        "feature_results": feature_results,
    }


def generate_alert_markdown(report, output_path=Path("reports/drift_alert.md")):
    """Generate a structured Markdown drift summary report."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    status = (
        "DATA DRIFT DETECTED - Continuous Training Required"
        if report["dataset_drift_detected"]
        else "NO SIGNIFICANT DRIFT DETECTED"
    )
    lines = [
        "# Employee Attrition Drift Report",
        "",
        f"**Status:** {status}",
        f"**Drifted Features:** {report['drifted_features']} / {report['total_features']} ({report['drift_share_pct']}%)",
        "",
        "| Feature | Statistical Test | Statistic | p-value | Drifted |",
        "|---|---|---|---|---|",
    ]
    for feat, res in report["feature_results"].items():
        lines.append(
            f"| {feat} | {res['test']} | {res.get('statistic', 0.0):.4f} | {res['p_value']:.4e} | {'Yes' if res['drifted'] else 'No'} |"
        )

    md_text = "\n".join(lines) + "\n"
    output_path.write_text(md_text, encoding="utf-8")
    return md_text


def send_drift_alert(report, webhook_url=None):
    """Send drift notification to a webhook if drift is detected and URL is configured."""
    if not webhook_url or not report.get("dataset_drift_detected"):
        return False

    payload = json.dumps({
        "text": (
            f"Employee Attrition Drift Alert: {report['drifted_features']}/{report['total_features']} "
            f"features drifted ({report['drift_share_pct']}%). Retraining triggered."
        )
    }).encode("utf-8")

    req = urllib.request.Request(
        webhook_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return 200 <= resp.status < 300