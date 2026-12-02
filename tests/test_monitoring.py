from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.monitor_drift import (
    analyze_drift,
    generate_alert_markdown,
    log_inference,
    send_drift_alert,
)

SAMPLE_FEATURES = [
    "age",
    "monthly_income",
    "years_at_company",
    "job_role",
    "overtime",
]


def test_log_inference_writes_record(tmp_path):
    """Verify that logging inference appends a valid structured record."""
    test_log = tmp_path / "test_logs.csv"
    input_sample = pd.DataFrame(
        [[34, 6500, 5, "Data Analyst", "No"]],
        columns=SAMPLE_FEATURES,
    )

    log_inference(
        input_sample,
        "Stayed",
        {"Stayed": 0.88, "Left": 0.12},
        log_path=test_log,
    )

    assert test_log.exists()
    logged_df = pd.read_csv(test_log)
    assert len(logged_df) == 1
    assert logged_df.iloc[0]["predicted_class"] == "Stayed"
    assert "timestamp" in logged_df.columns
    assert logged_df.iloc[0]["prob_Stayed"] == 0.88
    assert logged_df.iloc[0]["prob_Left"] == 0.12


def test_analyze_drift_no_drift_when_identical():
    """Verify that identical mixed numeric/categorical distributions report no drift."""
    rng = np.random.RandomState(42)
    data = {
        "age": rng.normal(35.0, 8.0, 150),
        "monthly_income": rng.normal(6000.0, 1500.0, 150),
        "years_at_company": rng.normal(6.0, 3.0, 150),
        "job_role": rng.choice(["Analyst", "Manager", "Engineer"], 150),
        "overtime": rng.choice(["Yes", "No"], 150),
    }
    ref_df = pd.DataFrame(data)
    curr_df = pd.DataFrame(data)

    report = analyze_drift(ref_df, curr_df)
    assert report["dataset_drift_detected"] is False
    assert report["drifted_features"] == 0
    assert report["drift_share_pct"] == 0.0


def test_analyze_drift_detects_distribution_shift():
    """Verify that significant distribution shifts are detected."""
    rng = np.random.RandomState(42)
    ref_df = pd.DataFrame({
        "age": rng.normal(35.0, 2.0, 150),
        "monthly_income": rng.normal(6000.0, 500.0, 150),
        "years_at_company": rng.normal(6.0, 1.0, 150),
        "job_role": ["Analyst"] * 120 + ["Manager"] * 30,
        "overtime": ["No"] * 130 + ["Yes"] * 20,
    })
    curr_df = pd.DataFrame({
        "age": rng.normal(55.0, 2.0, 150),
        "monthly_income": rng.normal(14000.0, 500.0, 150),
        "years_at_company": rng.normal(20.0, 1.0, 150),
        "job_role": ["Analyst"] * 20 + ["Manager"] * 130,
        "overtime": ["No"] * 20 + ["Yes"] * 130,
    })

    report = analyze_drift(ref_df, curr_df)
    assert report["dataset_drift_detected"] is True
    assert report["drifted_features"] == len(SAMPLE_FEATURES)


def test_generate_alert_markdown_creates_valid_report(tmp_path):
    """Verify that alert markdown is written with all tables and headers."""
    alert_path = tmp_path / "test_alert.md"
    rng = np.random.RandomState(42)
    ref_df = pd.DataFrame({
        "age": rng.normal(35.0, 2.0, 100),
        "monthly_income": rng.normal(6000.0, 500.0, 100),
    })
    curr_df = pd.DataFrame({
        "age": rng.normal(55.0, 2.0, 100),
        "monthly_income": rng.normal(15000.0, 500.0, 100),
    })

    report = analyze_drift(ref_df, curr_df)
    md_text = generate_alert_markdown(report, output_path=alert_path)

    assert alert_path.exists()
    assert "DATA DRIFT DETECTED" in md_text
    assert "Continuous Training Required" in md_text
    assert "Kolmogorov-Smirnov" in md_text


def test_send_drift_alert_graceful_without_webhook():
    """Verify send_drift_alert handles missing webhook without crashing."""
    report = {
        "dataset_drift_detected": True,
        "drifted_features": 5,
        "total_features": 5,
        "drift_share_pct": 100.0,
    }
    result = send_drift_alert(report, webhook_url=None)
    assert result is False
