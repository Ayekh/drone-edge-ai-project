import glob
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Drone Edge AI Monitor", layout="wide")

LOG_DIR = Path("logs")
MODEL_DIR = Path("models")


def load_latest_log() -> tuple[pd.DataFrame, str]:
    log_files = glob.glob(str(LOG_DIR / "*.csv"))
    if not log_files:
        return pd.DataFrame(), ""

    latest_file = max(log_files, key=lambda x: x)
    df = pd.read_csv(latest_file)

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    return df, latest_file


def load_evaluation_text() -> str:
    metrics_file = MODEL_DIR / "evaluation_metrics.txt"
    if metrics_file.exists():
        return metrics_file.read_text(encoding="utf-8")
    return "Evaluation metrics file not found. Run src/evaluate_model.py first."


def safe_mean(df: pd.DataFrame, column: str) -> float:
    if column in df.columns and not df.empty:
        return float(df[column].mean())
    return 0.0


def safe_max(df: pd.DataFrame, column: str) -> float:
    if column in df.columns and not df.empty:
        return float(df[column].max())
    return 0.0


def safe_last(df: pd.DataFrame, column: str, default=0.0):
    if column in df.columns and not df.empty:
        return df.iloc[-1][column]
    return default


def classify_health(prediction: str, confidence: float) -> str:
    if prediction == "normal":
        return "Stable"
    if prediction == "cyber_anomaly" and confidence >= 0.85:
        return "Critical"
    if prediction == "environment_anomaly" and confidence >= 0.85:
        return "Degraded"
    return "Warning"


def explain_status(row: pd.Series) -> str:
    prediction = str(row.get("prediction", "unknown"))
    action = str(row.get("action", "unknown"))
    confidence = float(row.get("confidence", 0.0))
    command_rate = float(row.get("command_rate", 0.0))
    packet_loss = float(row.get("packet_loss", 0.0))
    gps_jump = float(row.get("gps_jump_distance", 0.0))
    wind_estimate = float(row.get("wind_estimate", 0.0))
    gyro_variance = float(row.get("gyro_variance", 0.0))
    accel_variance = float(row.get("accel_variance", 0.0))
    battery_drain = float(row.get("battery_drain_rate", 0.0))
    active_cores = float(row.get("active_cores_est", 0.0))
    core_usage_ratio = float(row.get("active_core_ratio", 0.0)) * 100

    if prediction == "normal":
        return (
            f"The drone is operating within expected limits. Command rate is {command_rate:.1f}, "
            f"packet loss is {packet_loss:.1f}%, and the system chose {action}. "
            f"Estimated active CPU cores: {active_cores:.1f} ({core_usage_ratio:.1f}% of available cores)."
        )

    if prediction == "cyber_anomaly":
        return (
            f"A cyber anomaly is being handled with confidence {confidence:.3f}. "
            f"Likely indicators include elevated command traffic ({command_rate:.1f}), "
            f"packet loss ({packet_loss:.1f}%), or GPS jump behaviour ({gps_jump:.1f}). "
            f"The mitigation response is {action}."
        )

    if prediction == "environment_anomaly":
        return (
            f"An environmental anomaly is being handled with confidence {confidence:.3f}. "
            f"Wind estimate is {wind_estimate:.1f}, gyro variance is {gyro_variance:.2f}, "
            f"accel variance is {accel_variance:.2f}, and battery drain rate is {battery_drain:.2f}. "
            f"The mitigation response is {action}."
        )

    return "System state could not be interpreted from the latest telemetry."


def assess_energy_efficiency(row: pd.Series) -> str:
    power = float(row.get("estimated_power_watts", 0.0))
    energy = float(row.get("estimated_energy_wh_per_hour", 0.0))
    cpu = float(row.get("cpu_percent", 0.0))
    active_cores = float(row.get("active_cores_est", 0.0))

    if power <= 4.5 and cpu <= 25:
        rating = "High"
    elif power <= 7.0 and cpu <= 45:
        rating = "Moderate"
    else:
        rating = "Low"

    return (
        f"Energy efficiency rating: {rating}. Estimated device power draw is {power:.2f} W, "
        f"equivalent to roughly {energy:.2f} Wh over one hour at the current load. "
        f"Estimated active CPU cores: {active_cores:.1f}."
    )


def build_summary(df: pd.DataFrame) -> dict:
    total_records = len(df)
    cyber_count = int((df["prediction"] == "cyber_anomaly").sum()) if "prediction" in df.columns else 0
    env_count = int((df["prediction"] == "environment_anomaly").sum()) if "prediction" in df.columns else 0
    normal_count = int((df["prediction"] == "normal").sum()) if "prediction" in df.columns else 0
    total_anomalies = cyber_count + env_count
    anomaly_rate = (total_anomalies / total_records * 100) if total_records > 0 else 0.0

    return {
        "total_records": total_records,
        "normal_count": normal_count,
        "cyber_count": cyber_count,
        "env_count": env_count,
        "total_anomalies": total_anomalies,
        "anomaly_rate": anomaly_rate,
        "avg_cpu": safe_mean(df, "cpu_percent"),
        "avg_memory": safe_mean(df, "memory_percent"),
        "avg_confidence": safe_mean(df, "confidence"),
        "avg_inference_ms": safe_mean(df, "inference_ms"),
        "peak_inference_ms": safe_max(df, "inference_ms"),
        "avg_power_watts": safe_mean(df, "estimated_power_watts"),
        "avg_energy_wh_per_hour": safe_mean(df, "estimated_energy_wh_per_hour"),
        "avg_active_cores": safe_mean(df, "active_cores_est"),
        "latest_inference_ms": safe_last(df, "inference_ms", 0.0),
    }


st.title("Edge AI Drone Security System (Simulated Raspberry Pi)")
st.caption(
    "Deployment simulation for a local drone anomaly detection node with live telemetry, mitigation, and resource-awareness."
)

show_recent_events = st.sidebar.slider("Recent events to display", min_value=10, max_value=100, value=20)
show_recent_alerts = st.sidebar.slider("Recent alerts to display", min_value=5, max_value=50, value=15)

selected_telemetry = st.multiselect(
    "Select telemetry fields",
    [
        "gps_speed",
        "gps_jump_distance",
        "command_rate",
        "packet_loss",
        "signal_strength",
        "gyro_variance",
        "accel_variance",
        "battery_drain_rate",
        "wind_estimate",
        "temperature",
    ],
    default=["gps_speed", "packet_loss", "wind_estimate", "battery_drain_rate"],
    key="telemetry_selector_main",
)

if st.button("Refresh now"):
    st.rerun()


@st.fragment(run_every="2s")
def live_dashboard() -> None:
    df, latest_file = load_latest_log()

    if df.empty:
        st.warning("No log files found. Run src/run_edge_monitor.py first.")
        return

    summary = build_summary(df)
    last_row = df.iloc[-1]
    health = classify_health(str(last_row["prediction"]), float(last_row["confidence"]))

    st.subheader("Log Source")
    st.code(latest_file)

    top1, top2, top3, top4, top5 = st.columns(5)
    top1.metric("Current State", str(last_row["prediction"]))
    top2.metric("Operational Health", health)
    top3.metric("Confidence", f"{float(last_row['confidence']):.3f}")
    top4.metric("Action", str(last_row["action"]))
    top5.metric("Latest Inference", f"{float(last_row.get('inference_ms', 0.0)):.3f} ms")

    st.subheader("Mission and Safety Summary")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Records", summary["total_records"])
    m2.metric("Total Anomalies", summary["total_anomalies"])
    m3.metric("Cyber Alerts", summary["cyber_count"])
    m4.metric("Environmental Alerts", summary["env_count"])
    m5.metric("Anomaly Rate", f"{summary['anomaly_rate']:.2f}%")

    st.info(explain_status(last_row))
    st.info(assess_energy_efficiency(last_row))

    st.subheader("Resource and Efficiency Summary")
    r1, r2, r3, r4, r5 = st.columns(5)
    r1.metric("Average CPU Usage", f"{summary['avg_cpu']:.2f}%")
    r2.metric("Average Memory Usage", f"{summary['avg_memory']:.2f}%")
    r3.metric("Average Active Cores", f"{summary['avg_active_cores']:.2f}")
    r4.metric("Average Power", f"{summary['avg_power_watts']:.2f} W")
    r5.metric("Average Energy per Hour", f"{summary['avg_energy_wh_per_hour']:.2f} Wh")

    r6, r7, r8 = st.columns(3)
    r6.metric("Average Confidence", f"{summary['avg_confidence']:.3f}")
    r7.metric("Average Inference Time", f"{summary['avg_inference_ms']:.3f} ms")
    r8.metric("Peak Inference Time", f"{summary['peak_inference_ms']:.3f} ms")

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.subheader("Prediction Distribution")
        prediction_counts = df["prediction"].value_counts().rename_axis("prediction").reset_index(name="count")
        st.bar_chart(prediction_counts.set_index("prediction"))

    with chart_col2:
        st.subheader("Mitigation Action Distribution")
        action_counts = df["action"].value_counts().rename_axis("action").reset_index(name="count")
        st.bar_chart(action_counts.set_index("action"))

    st.subheader("Performance Over Time")
    perf_col1, perf_col2 = st.columns(2)

    with perf_col1:
        st.write("CPU Usage")
        st.line_chart(df["cpu_percent"])

        st.write("Inference Time (ms)")
        if "inference_ms" in df.columns:
            st.line_chart(df["inference_ms"])

        st.write("Estimated Active Cores")
        if "active_cores_est" in df.columns:
            st.line_chart(df["active_cores_est"])

    with perf_col2:
        st.write("Memory Usage")
        st.line_chart(df["memory_percent"])

        st.write("Confidence")
        st.line_chart(df["confidence"])

        st.write("Estimated Power Draw (W)")
        if "estimated_power_watts" in df.columns:
            st.line_chart(df["estimated_power_watts"])

    st.subheader("Drone Telemetry Over Time")
    if selected_telemetry:
        st.line_chart(df[selected_telemetry])

    st.subheader("Current Telemetry Snapshot")
    telemetry_columns = [col for col in selected_telemetry if col in df.columns]
    if not telemetry_columns:
        telemetry_columns = [
            "gps_speed",
            "gps_jump_distance",
            "command_rate",
            "packet_loss",
            "signal_strength",
            "gyro_variance",
            "accel_variance",
            "battery_drain_rate",
            "wind_estimate",
            "temperature",
        ]
        telemetry_columns = [col for col in telemetry_columns if col in df.columns]

    telemetry_df = pd.DataFrame(
        {"feature": telemetry_columns, "value": [last_row[col] for col in telemetry_columns]}
    )
    st.dataframe(telemetry_df, width="stretch")

    st.subheader("Recent Alerts")
    alerts = df[df["prediction"] != "normal"].tail(show_recent_alerts)
    st.dataframe(alerts, width="stretch")

    st.subheader("Recent Events")
    st.dataframe(df.tail(show_recent_events), width="stretch")

    with st.expander("Model Evaluation Summary"):
        st.text(load_evaluation_text())


live_dashboard()