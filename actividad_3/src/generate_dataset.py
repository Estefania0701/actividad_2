"""Synthetic dataset generator for the NEXUS Metro congestion prediction task.

This module generates a 365-day hourly operational dataset across the three
NEXUS Metro lines defined in ``actividad_2.src.knowledge_base.LINES``, performs a temporal
80/20 train/test split, validates data integrity, and exports CSV files to
``actividad_3/data/``.
"""

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from actividad_2.src.knowledge_base import LINES

RANDOM_STATE = 42
SIMULATION_DAYS = 365
TRAIN_DAYS = 292  # 292 / 365 = 80.0% temporal split
START_DATE = "2025-01-01"

WEATHER_CONDITIONS = ("sunny", "cloudy", "rainy")
CONGESTION_LEVELS = ("low", "medium", "high")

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

EXPECTED_COLUMNS = [
    "date",
    "line",
    "hour",
    "day_of_week",
    "is_weekend",
    "passenger_demand",
    "station_occupancy",
    "incident_count",
    "weather_condition",
    "congestion_level",
]


def get_hourly_demand_multiplier(hour: int, is_weekend: int, line_name: str) -> float:
    """Return a realistic demand multiplier based on hour, weekend flag, and line."""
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
    """Generate coherent hourly weather shared across all metro lines at each timestamp."""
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
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Simulate passenger demand, station occupancy, and incident counts."""
    df = base_df.copy()

    weather_demand_factor = df["weather_condition"].map(
        {"sunny": 1.00, "cloudy": 1.02, "rainy": 1.08}
    ).to_numpy()

    day_of_week_factor = df["day_of_week"].map(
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
        # Apply peak sensitivity primarily during higher-demand hours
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

    # Incident count: majority are 0, with higher probability under high load or rain
    load_ratio = np.clip(demands / capacities, 0.0, 1.5)
    rain_penalty = np.where(df["weather_condition"] == "rainy", 0.06, 0.0)
    incident_lambda = np.clip(0.03 + 0.14 * load_ratio + rain_penalty, 0.02, 0.45)
    df["incident_count"] = rng.poisson(lam=incident_lambda).astype(int)

    # Station occupancy: positively correlated with demand, bounded in [0, 100]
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

    return df


def assign_congestion_level(
    df: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.Series:
    """Compute congestion_level from an internal composite index with controlled noise.

    The internal index combines normalized demand, station occupancy, incident
    count, weather friction, and Gaussian variability, and is intentionally
    excluded from the exported dataset.
    """
    capacities = df["line"].map({k: v["capacity"] for k, v in LINE_PROFILES.items()}).to_numpy()
    norm_demand = np.clip(df["passenger_demand"].to_numpy() / capacities, 0.0, 1.25)
    norm_occupancy = df["station_occupancy"].to_numpy() / 100.0
    norm_incidents = np.clip(df["incident_count"].to_numpy(), 0, 3) / 3.0
    weather_friction = df["weather_condition"].map(
        {"sunny": 0.00, "cloudy": 0.02, "rainy": 0.06}
    ).to_numpy()
    controlled_variability = rng.normal(loc=0.0, scale=0.045, size=len(df))

    congestion_index = (
        0.42 * norm_demand
        + 0.40 * norm_occupancy
        + 0.12 * norm_incidents
        + weather_friction
        + controlled_variability
    )

    conditions = [
        congestion_index < 0.30,
        (congestion_index >= 0.30) & (congestion_index < 0.54),
        congestion_index >= 0.54,
    ]
    return pd.Series(
        np.select(conditions, CONGESTION_LEVELS, default="medium"),
        index=df.index,
        name="congestion_level",
    )


def generate_nexus_metro_dataset(random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate the complete 365-day hourly synthetic dataset for NEXUS Metro."""
    rng = np.random.default_rng(random_state)
    dates = pd.date_range(start=START_DATE, periods=SIMULATION_DAYS, freq="D")
    lines = list(LINES.keys())
    weather_map = generate_hourly_weather(dates, rng)

    records = []
    for date_val in dates:
        date_str = date_val.strftime("%Y-%m-%d")
        day_name = date_val.strftime("%A")
        is_weekend = 1 if date_val.day_of_week >= 5 else 0

        for hour in range(24):
            weather = weather_map[(date_str, hour)]
            for line_name in lines:
                records.append(
                    {
                        "date": date_str,
                        "line": line_name,
                        "hour": hour,
                        "day_of_week": day_name,
                        "is_weekend": is_weekend,
                        "weather_condition": weather,
                    }
                )

    base_df = pd.DataFrame(records)
    df = simulate_operational_metrics(base_df, rng)
    df["congestion_level"] = assign_congestion_level(df, rng)
    return df[EXPECTED_COLUMNS]


def split_dataset_temporally(
    df: pd.DataFrame,
    train_days: int = TRAIN_DAYS,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split the dataset chronologically into 80% train and 20% test partitions."""
    unique_dates = sorted(df["date"].unique())
    if train_days <= 0 or train_days >= len(unique_dates):
        raise ValueError("train_days must be between 1 and total simulated days - 1.")

    train_dates = set(unique_dates[:train_days])
    train_df = df[df["date"].isin(train_dates)].reset_index(drop=True)
    test_df = df[~df["date"].isin(train_dates)].reset_index(drop=True)
    return train_df, test_df


def validate_datasets(
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Dict[str, object]:
    """Validate integrity, domain constraints, and temporal split requirements."""
    expected_lines = set(LINES.keys())
    expected_full_rows = SIMULATION_DAYS * 24 * len(expected_lines)
    expected_train_rows = TRAIN_DAYS * 24 * len(expected_lines)
    expected_test_rows = (SIMULATION_DAYS - TRAIN_DAYS) * 24 * len(expected_lines)

    assert list(full_df.columns) == EXPECTED_COLUMNS, "Unexpected columns in full dataset."
    assert int(full_df.isna().sum().sum()) == 0, "Null values detected in full dataset."
    assert int(full_df.duplicated().sum()) == 0, "Duplicate rows detected in full dataset."
    assert full_df["hour"].between(0, 23).all(), "Invalid hour values found."
    assert full_df["station_occupancy"].between(0.0, 100.0).all(), "Occupancy out of [0, 100]."
    assert (full_df["incident_count"] >= 0).all(), "Negative incident counts found."
    assert set(full_df["congestion_level"].unique()).issubset(set(CONGESTION_LEVELS)), (
        "Invalid congestion_level values found."
    )

    train_dates = set(train_df["date"].unique())
    test_dates = set(test_df["date"].unique())
    assert train_dates.isdisjoint(test_dates), "Shared dates found between train and test."

    assert set(train_df["line"].unique()) == expected_lines, "Missing lines in train set."
    assert set(test_df["line"].unique()) == expected_lines, "Missing lines in test set."

    assert set(train_df["congestion_level"].unique()) == set(CONGESTION_LEVELS), (
        "Not all congestion levels are represented in train set."
    )
    assert set(test_df["congestion_level"].unique()) == set(CONGESTION_LEVELS), (
        "Not all congestion levels are represented in test set."
    )

    assert len(full_df) == expected_full_rows, f"Expected {expected_full_rows} rows, got {len(full_df)}."
    assert len(train_df) == expected_train_rows, f"Expected {expected_train_rows} train rows, got {len(train_df)}."
    assert len(test_df) == expected_test_rows, f"Expected {expected_test_rows} test rows, got {len(test_df)}."
    assert len(train_df) + len(test_df) == len(full_df), "Partition sizes do not sum to full dataset."

    return {
        "null_count": int(full_df.isna().sum().sum()),
        "duplicate_count": int(full_df.duplicated().sum()),
        "shared_dates": len(train_dates & test_dates),
        "full_rows": len(full_df),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "train_date_range": (train_df["date"].min(), train_df["date"].max()),
        "test_date_range": (test_df["date"].min(), test_df["date"].max()),
        "zero_incident_pct": round(float((full_df["incident_count"] == 0).mean() * 100.0), 2),
    }


def save_datasets(
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Create output directory if needed and export full, train, and test CSVs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(output_dir / "nexus_metro_dataset.csv", index=False)
    train_df.to_csv(output_dir / "nexus_metro_train.csv", index=False)
    test_df.to_csv(output_dir / "nexus_metro_test.csv", index=False)


def print_summary(
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    validation_results: Dict[str, object],
) -> None:
    """Print dataset generation, split, and validation summary to stdout."""
    print("=== NEXUS Metro Synthetic Dataset Summary ===")
    print(f"Total records: {validation_results['full_rows']}")
    print(
        f"Train records: {validation_results['train_rows']} "
        f"({validation_results['train_rows'] / validation_results['full_rows']:.1%}) | "
        f"Dates: {validation_results['train_date_range'][0]} to {validation_results['train_date_range'][1]}"
    )
    print(
        f"Test records:  {validation_results['test_rows']} "
        f"({validation_results['test_rows'] / validation_results['full_rows']:.1%}) | "
        f"Dates: {validation_results['test_date_range'][0]} to {validation_results['test_date_range'][1]}"
    )
    print(
        f"Validations: nulls={validation_results['null_count']}, "
        f"duplicates={validation_results['duplicate_count']}, "
        f"shared_dates={validation_results['shared_dates']}, "
        f"zero_incidents={validation_results['zero_incident_pct']}%"
    )

    for label, subset in (("Full", full_df), ("Train", train_df), ("Test", test_df)):
        counts = subset["congestion_level"].value_counts()
        pcts = subset["congestion_level"].value_counts(normalize=True) * 100.0
        dist_str = ", ".join(
            f"{lvl}: {counts.get(lvl, 0)} ({pcts.get(lvl, 0.0):.2f}%)"
            for lvl in CONGESTION_LEVELS
        )
        print(f"Congestion [{label}]: {dist_str}")


def main() -> None:
    """Run dataset generation, temporal splitting, validation, and export."""
    activity_root = Path(__file__).resolve().parent.parent
    output_dir = activity_root / "data"

    full_df = generate_nexus_metro_dataset(random_state=RANDOM_STATE)
    train_df, test_df = split_dataset_temporally(full_df, train_days=TRAIN_DAYS)
    validation_results = validate_datasets(full_df, train_df, test_df)
    save_datasets(full_df, train_df, test_df, output_dir=output_dir)
    print_summary(full_df, train_df, test_df, validation_results)


if __name__ == "__main__":
    main()
