from __future__ import annotations

import csv
import os
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import psutil

from config import FEATURE_COLUMNS, MODEL_PATH, LOG_DIR


def mitigation_action(prediction: str, confidence: float) -> str:
    if prediction == "normal":
        return "continue_flight"

    if prediction == "cyber_anomaly":
        if confidence >= 0.85:
            return "return_to_home"
        return "safe_mode"

    if prediction == "environment_anomaly":
        if confidence >= 0.85:
            return "hover_and_stabilise"
        return "warning_only"

    return "manual_review"


def simulate_live_sample(rng: np.random.Generator) -> dict[str, float]:
    scenario = rng.choice(
        ["normal", "cyber_anomaly", "environment_anomaly"],
        p=[0.72, 0.14, 0.14],
    )

    if scenario == "normal":
        values = {
            "gps_speed": rng.normal(12, 2.0),
            "gps_jump_distance": rng.normal(0.8, 0.4),
            "command_rate": rng.normal(18, 4.0),
            "packet_loss": rng.normal(1.5, 1.0),
            "signal_strength": rng.normal(78, 6.0),
            "gyro_variance": rng.normal(0.20, 0.06),
            "accel_variance": rng.normal(0.30, 0.08),
            "battery_drain_rate": rng.normal(2.8, 0.5),
            "wind_estimate": rng.normal(8, 3.0),
            "temperature": rng.normal(24, 5.0),
        }
    elif scenario == "cyber_anomaly":
        values = {
            "gps_speed": rng.normal(16, 4.0),
            "gps_jump_distance": rng.normal(18, 10.0),
            "command_rate": rng.normal(65, 18.0),
            "packet_loss": rng.normal(16, 8.0),
            "signal_strength": rng.normal(48, 15.0),
            "gyro_variance": rng.normal(0.45, 0.15),
            "accel_variance": rng.normal(0.55, 0.20),
            "battery_drain_rate": rng.normal(4.8, 1.0),
            "wind_estimate": rng.normal(10, 4.0),
            "temperature": rng.normal(26, 6.0),
        }
    else:
        values = {
            "gps_speed": rng.normal(10, 3.0),
            "gps_jump_distance": rng.normal(3.0, 2.0),
            "command_rate": rng.normal(20, 5.0),
            "packet_loss": rng.normal(4, 2.5),
            "signal_strength": rng.normal(70, 8.0),
            "gyro_variance": rng.normal(1.8, 0.55),
            "accel_variance": rng.normal(2.4, 0.75),
            "battery_drain_rate": rng.normal(5.6, 1.2),
            "wind_estimate": rng.normal(28, 8.0),
            "temperature": rng.normal(38, 10.0),
        }

    cleaned = {k: float(max(0.0, v)) for k, v in values.items()}
    return cleaned


def estimate_active_cores(cpu_percent: float, total_cores: int) -> float:
    return max(0.1, round((cpu_percent / 100.0) * total_cores, 2))


def estimate_power_watts(cpu_percent: float, memory_percent: float, total_cores: int) -> float:
    idle_power = 2.7
    cpu_component = (cpu_percent / 100.0) * (0.9 * total_cores)
    memory_component = (memory_percent / 100.0) * 1.2
    return round(idle_power + cpu_component + memory_component, 3)


def classify_alert_level(prediction: str) -> str:
    return "INFO" if prediction == "normal" else "ALERT"


def anomaly_reason(sample: dict[str, float], prediction: str) -> str:
    if prediction == "cyber_anomaly":
        return (
            f"Potential cyber issue detected from command_rate={sample['command_rate']:.1f}, "
            f"packet_loss={sample['packet_loss']:.1f}, gps_jump_distance={sample['gps_jump_distance']:.1f}"
        )
    if prediction == "environment_anomaly":
        return (
            f"Potential environmental issue detected from wind_estimate={sample['wind_estimate']:.1f}, "
            f"gyro_variance={sample['gyro_variance']:.2f}, accel_variance={sample['accel_variance']:.2f}"
        )
    return "Telemetry remains within expected operating limits."


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    model = joblib.load(MODEL_PATH)
    rng = np.random.default_rng(42)

    total_cores = os.cpu_count() or 1
    log_file = LOG_DIR / f"edge_monitor_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

    with log_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "timestamp",
            "prediction",
            "confidence",
            "action",
            "alert_level",
            "reason",
            "inference_ms",
            "cpu_percent",
            "memory_percent",
            "total_cores",
            "active_cores_est",
            "active_core_ratio",
            "estimated_power_watts",
            "estimated_energy_wh_per_hour",
            *FEATURE_COLUMNS,
        ])

        print("Starting live edge monitor. Press Ctrl+C to stop.\n")

        try:
            while True:
                sample = simulate_live_sample(rng)
                frame = pd.DataFrame([sample], columns=FEATURE_COLUMNS)

                start = time.perf_counter()
                prediction = model.predict(frame)[0]
                probabilities = model.predict_proba(frame)[0]
                inference_ms = (time.perf_counter() - start) * 1000

                confidence = float(np.max(probabilities))
                action = mitigation_action(prediction, confidence)

                cpu = psutil.cpu_percent(interval=None)
                memory = psutil.virtual_memory().percent
                active_cores = estimate_active_cores(cpu, total_cores)
                active_core_ratio = active_cores / total_cores
                power_watts = estimate_power_watts(cpu, memory, total_cores)
                energy_wh_per_hour = power_watts * 1.0
                alert_level = classify_alert_level(prediction)
                reason = anomaly_reason(sample, prediction)

                timestamp = datetime.now().isoformat(timespec="seconds")
                writer.writerow([
                    timestamp,
                    prediction,
                    round(confidence, 4),
                    action,
                    alert_level,
                    reason,
                    round(inference_ms, 4),
                    cpu,
                    memory,
                    total_cores,
                    active_cores,
                    round(active_core_ratio, 4),
                    power_watts,
                    round(energy_wh_per_hour, 3),
                    *[sample[col] for col in FEATURE_COLUMNS],
                ])
                f.flush()

                print(
                    f"[{alert_level}] {timestamp} | "
                    f"class={prediction:<21} | "
                    f"conf={confidence:.3f} | "
                    f"action={action:<20} | "
                    f"inference={inference_ms:.3f} ms | "
                    f"cpu={cpu:>5.1f}% | mem={memory:>5.1f}% | "
                    f"cores={active_cores:.2f}/{total_cores} | "
                    f"power={power_watts:.2f}W"
                )

                time.sleep(1.0)

        except KeyboardInterrupt:
            print(f"\nStopped. Log saved to: {log_file}")


if __name__ == "__main__":
    main()
