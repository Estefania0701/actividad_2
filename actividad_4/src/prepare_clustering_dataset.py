"""Synthetic dataset generator for NEXUS Metro unsupervised clustering.

This module generates a 365-day hourly synthetic operational dataset across
the three NEXUS Metro lines defined in ``actividad_2.src.knowledge_base.LINES``
and exports ``actividad_4/data/nexus_metro_clustering_dataset.csv``.

All records are synthetically simulated for educational purposes and do not
represent real-world transport measurements. Supervised labels such as
``congestion_level`` and non-clustering fields like ``date`` are expressly
excluded.
"""

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from actividad_2.src.knowledge_base import LINES

RANDOM_STATE = 42
SIMULATION_DAYS = 365
START_DATE = "2025-01-01"

WEATHER_CONDITIONS = ("sunny", "cloudy", "rainy")

CLUSTERING_COLUMNS = [
    "line",
    "hour",
    "is_weekend",
    "passenger_demand",
    "station_occupancy",
    "incident_count",
    "weather_condition",
]

EXCLUDED_COLUMNS = ("congestion_level", "date", "day_of_week")

LINE_PROFILES: Dict[str, Dict[str, float]] = {
    "Línea Central": {
        "base_demand": 430.0,
        "capacity": 1150.0,
        "weekday_factor": 1.18,
        "weekend_factor": 0.68,
        "peak_sensitivity": 1.12,
    },
    "Línea Costera": {
        "base_demand": 310.0,
        "capacity": 980.0,
        "weekday_factor": 1.00,
        "weekend_factor": 0.96,
        "peak_sensitivity": 0.94,
    },
    "Línea Universitaria": {
        "base_demand": 355.0,
        "capacity": 1020.0,
        "weekday_factor": 1.12,
        "weekend_factor": 0.56,
        "peak_sensitivity": 1.10,
    },
}

ACTIVITY_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DATA_PATH = ACTIVITY_ROOT / "data" / "nexus_metro_clustering_dataset.csv"


def get_hourly_demand_multiplier(hour: int, is_weekend: int, line_name: str) -> float:
    """Return a synthetic demand multiplier based on hour, weekend flag, and line."""
    if is_weekend == 0:
        weekday_curve = {
            0: 0.14, 1: 0.10, 2: 0.08, 3: 0.09, 4: 0.18, 5: 0.48,
            6: 0.88, 7: 1.52, 8: 1.78, 9: 1.38, 10: 0.96, 11: 1.02,
            12: 1.24, 13: 1.22, 14: 1.04, 15: 1.02, 16: 1.18, 17: 1.64,
            18: 1.84, 19: 1.44, 20: 0.92, 21: 0.62, 22: 0.38, 23: 0.22,
        }
        multiplier = weekday_curve[hour]
        if line_name == "Línea Universitaria" and hour in (12, 13, 14):
            multiplier *= 1.12
        return multiplier

    weekend_curve = {
        0: 0.18, 1: 0.12, 2: 0.09, 3: 0.08, 4: 0.11, 5: 0.22,
        6: 0.36, 7: 0.52, 8: 0.72, 9: 0.90, 10: 1.08, 11: 1.20,
        12: 1.28, 13: 1.30, 14: 1.26, 15: 1.24, 16: 1.22, 17: 1.18,
        18: 1.10, 19: 0.96, 20: 0.78, 21: 0.58, 22: 0.42, 23: 0.28,
    }
    multiplier = weekend_curve[hour]
    if line_name == "Línea Costera" and 11 <= hour <= 18:
        multiplier *= 1.15
    return multiplier


def generate_hourly_weather(
    dates: pd.DatetimeIndex,
    rng: np.random.Generator,
) -> Dict[Tuple[str, int], str]:
    """Generate synthetic hourly weather shared across all metro lines at each timestamp."""
    daily_regimes = rng.choice(
        ["dry", "mixed", "wet"],
        size=len(dates),
        p=[0.52, 0.33, 0.15],
    )
    regime_probs = {
        "dry": [0.78, 0.18, 0.04],
        "mixed": [0.38, 0.44, 0.18],
        "wet": [0.12, 0.35, 0.53],
    }

    weather_map: Dict[Tuple[str, int], str] = {}
    for date_val, regime in zip(dates, daily_regimes):
        date_str = date_val.strftime("%Y-%m-%d")
        hourly_weather = rng.choice(WEATHER_CONDITIONS, size=24, p=regime_probs[regime])
        for hour, condition in enumerate(hourly_weather):
            weather_map[(date_str, hour)] = str(condition)
    return weather_map


def simulate_operational_metrics(
    base_df: pd.DataFrame,
    day_of_week_series: pd.Series,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Simulate synthetic passenger demand, station occupancy, and incident counts."""
    df = base_df.copy()

    weather_demand_factor = df["weather_condition"].map(
        {"sunny": 1.00, "cloudy": 1.02, "rainy": 1.08}
    ).to_numpy()

    day_of_week_factor = day_of_week_series.map(
        {
            "Monday": 1.04,
            "Tuesday": 1.05,
            "Wednesday": 1.05,
            "Thursday": 1.04,
            "Friday": 1.08,
            "Saturday": 1.00,
            "Sunday": 0.88,
        }
    ).to_numpy()

    demands = np.zeros(len(df), dtype=int)
    capacities = np.zeros(len(df), dtype=float)

    for idx, row in enumerate(df.itertuples(index=False)):
        profile = LINE_PROFILES[row.line]
        hourly_mult = get_hourly_demand_multiplier(row.hour, row.is_weekend, row.line)
        effective_mult = hourly_mult ** profile["peak_sensitivity"]
        regime_factor = (
            profile["weekend_factor"] if row.is_weekend == 1 else profile["weekday_factor"]
        )
        noise = rng.normal(loc=1.0, scale=0.09)
        raw_demand = (
            profile["base_demand"]
            * regime_factor
            * effective_mult
            * day_of_week_factor[idx]
            * weather_demand_factor[idx]
            * noise
        )
        demands[idx] = max(10, int(round(raw_demand)))
        capacities[idx] = profile["capacity"]

    df["passenger_demand"] = demands

    load_ratio = np.clip(demands / capacities, 0.0, 1.5)
    rain_penalty = np.where(df["weather_condition"] == "rainy", 0.06, 0.0)
    incident_lambda = np.clip(0.03 + 0.14 * load_ratio + rain_penalty, 0.02, 0.45)
    df["incident_count"] = rng.poisson(lam=incident_lambda).astype(int)

    weather_occ_shift = df["weather_condition"].map(
        {"sunny": 0.0, "cloudy": 1.2, "rainy": 3.5}
    ).to_numpy()
    occupancy_noise = rng.normal(loc=0.0, scale=4.2, size=len(df))
    raw_occupancy = (
        (demands / capacities) * 86.0
        + df["incident_count"].to_numpy() * 5.0
        + weather_occ_shift
        + occupancy_noise
    )
    df["station_occupancy"] = np.round(np.clip(raw_occupancy, 0.0, 100.0), 2)

    return df[CLUSTERING_COLUMNS]


def generate_clustering_dataset(random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate the synthetic 365-day hourly dataset for unsupervised clustering."""
    rng = np.random.default_rng(random_state)
    dates = pd.date_range(start=START_DATE, periods=SIMULATION_DAYS, freq="D")
    lines = list(LINES.keys())
    weather_map = generate_hourly_weather(dates, rng)

    records = []
    day_names = []
    for date_val in dates:
        date_str = date_val.strftime("%Y-%m-%d")
        day_name = date_val.strftime("%A")
        is_weekend = 1 if date_val.day_of_week >= 5 else 0

        for hour in range(24):
            weather = weather_map[(date_str, hour)]
            for line_name in lines:
                records.append(
                    {
                        "line": line_name,
                        "hour": hour,
                        "is_weekend": is_weekend,
                        "weather_condition": weather,
                    }
                )
                day_names.append(day_name)

    base_df = pd.DataFrame(records)
    day_series = pd.Series(day_names, index=base_df.index)
    return simulate_operational_metrics(base_df, day_series, rng)


def validate_clustering_dataset(df: pd.DataFrame) -> None:
    """Validate required columns, absence of nulls, excluded fields, and value ranges."""
    missing_cols = [col for col in CLUSTERING_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    if list(df.columns) != CLUSTERING_COLUMNS:
        raise ValueError(
            f"Unexpected columns found. Expected {CLUSTERING_COLUMNS}, got {list(df.columns)}"
        )

    for excluded in EXCLUDED_COLUMNS:
        if excluded in df.columns:
            raise ValueError(f"Excluded column '{excluded}' must not be present.")

    null_count = int(df.isna().sum().sum())
    if null_count > 0:
        raise ValueError(f"Dataset contains {null_count} null values.")

    if not df["hour"].between(0, 23).all():
        raise ValueError("Invalid hour values outside [0, 23].")

    if not set(df["is_weekend"].unique()).issubset({0, 1}):
        raise ValueError("is_weekend must contain only 0 or 1.")

    if not (df["passenger_demand"] > 0).all():
        raise ValueError("passenger_demand must be positive.")

    if not df["station_occupancy"].between(0.0, 100.0).all():
        raise ValueError("station_occupancy must be within [0, 100].")

    if not (df["incident_count"] >= 0).all():
        raise ValueError("incident_count cannot be negative.")


def prepare_and_save_dataset(
    output_path: Path = OUTPUT_DATA_PATH,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Generate, validate, and save the synthetic clustering dataset to CSV."""
    df = generate_clustering_dataset(random_state=random_state)
    validate_clustering_dataset(df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")

    if not output_path.exists() or output_path.stat().st_size == 0:
        raise IOError(f"Failed to save clustering dataset to {output_path}")

    return df


def main() -> None:
    """CLI entry point to generate and validate the clustering dataset."""
    df = prepare_and_save_dataset()
    print("=== Preparacion de Dataset para Agrupamiento (NEXUS Metro) ===")
    print("Nota: Los datos generados son 100% sinteticos para fines academicos.")
    print(f"Archivo generado: {OUTPUT_DATA_PATH}")
    print(f"Total de registros: {len(df)}")
    print(f"Columnas incluidas ({len(df.columns)}): {list(df.columns)}")
    print(f"Valores nulos totales: {int(df.isna().sum().sum())}")


if __name__ == "__main__":
    main()
