from __future__ import annotations

import numpy as np
import pandas as pd

from config import DATASET_PATH, DATA_DIR, FEATURE_COLUMNS, RANDOM_STATE


def _clip(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        df[col] = df[col].clip(lower=0)
    return df


def generate_normal(n: int, rng: np.random.Generator) -> pd.DataFrame:
    df = pd.DataFrame({
        "gps_speed": rng.normal(12, 2.0, n),
        "gps_jump_distance": rng.normal(0.8, 0.4, n),
        "command_rate": rng.normal(18, 4.0, n),
        "packet_loss": rng.normal(1.5, 1.0, n),
        "signal_strength": rng.normal(78, 6.0, n),
        "gyro_variance": rng.normal(0.20, 0.06, n),
        "accel_variance": rng.normal(0.30, 0.08, n),
        "battery_drain_rate": rng.normal(2.8, 0.5, n),
        "wind_estimate": rng.normal(8, 3.0, n),
        "temperature": rng.normal(24, 5.0, n),
    })
    df = _clip(df)
    df["label"] = "normal"
    return df


def generate_cyber(n: int, rng: np.random.Generator) -> pd.DataFrame:
    df = pd.DataFrame({
        "gps_speed": rng.normal(16, 4.0, n),
        "gps_jump_distance": rng.normal(18, 10.0, n),
        "command_rate": rng.normal(65, 18.0, n),
        "packet_loss": rng.normal(16, 8.0, n),
        "signal_strength": rng.normal(48, 15.0, n),
        "gyro_variance": rng.normal(0.45, 0.15, n),
        "accel_variance": rng.normal(0.55, 0.20, n),
        "battery_drain_rate": rng.normal(4.8, 1.0, n),
        "wind_estimate": rng.normal(10, 4.0, n),
        "temperature": rng.normal(26, 6.0, n),
    })
    df = _clip(df)
    df["label"] = "cyber_anomaly"
    return df


def generate_environment(n: int, rng: np.random.Generator) -> pd.DataFrame:
    df = pd.DataFrame({
        "gps_speed": rng.normal(10, 3.0, n),
        "gps_jump_distance": rng.normal(3.0, 2.0, n),
        "command_rate": rng.normal(20, 5.0, n),
        "packet_loss": rng.normal(4, 2.5, n),
        "signal_strength": rng.normal(70, 8.0, n),
        "gyro_variance": rng.normal(1.8, 0.55, n),
        "accel_variance": rng.normal(2.4, 0.75, n),
        "battery_drain_rate": rng.normal(5.6, 1.2, n),
        "wind_estimate": rng.normal(28, 8.0, n),
        "temperature": rng.normal(38, 10.0, n),
    })
    df = _clip(df)
    df["label"] = "environment_anomaly"
    return df


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_STATE)

    normal_df = generate_normal(2500, rng)
    cyber_df = generate_cyber(1800, rng)
    env_df = generate_environment(1800, rng)

    dataset = pd.concat([normal_df, cyber_df, env_df], ignore_index=True)
    dataset = dataset.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    assert set(FEATURE_COLUMNS).issubset(dataset.columns)

    dataset.to_csv(DATASET_PATH, index=False)
    print(f"Saved dataset to: {DATASET_PATH}")
    print(dataset["label"].value_counts())
    print(dataset.head())


if __name__ == "__main__":
    main()
