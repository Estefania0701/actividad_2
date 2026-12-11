"""Interactive CLI script to predict NEXUS Metro congestion levels.

Loads the trained DecisionTreeClassifier pipeline and runs an interactive
while-loop allowing users to enter operational, temporal, and weather
conditions to obtain real-time congestion predictions and class probabilities.
"""

from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import joblib
import pandas as pd

from actividad_3.src.train_model import FEATURE_COLUMNS, MODEL_OUTPUT_PATH

VALID_LINES = ("Línea Central", "Línea Costera", "Línea Universitaria")
VALID_DAYS = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
WEEKEND_DAYS = {"Saturday", "Sunday"}
VALID_WEATHER = ("sunny", "cloudy", "rainy")


def load_trained_model(model_path: Path = MODEL_OUTPUT_PATH) -> Any:
    """Load the persisted Scikit-learn pipeline from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo entrenado en '{model_path}'. "
            "Ejecute primero: python -m actividad_3.src.train_model"
        )
    return joblib.load(model_path)


def build_input_dataframe(
    line: str,
    hour: int,
    day_of_week: str,
    passenger_demand: int,
    station_occupancy: float,
    incident_count: int,
    weather_condition: str,
) -> pd.DataFrame:
    """Build a single-row DataFrame matching the pipeline's expected columns."""
    is_weekend = 1 if day_of_week in WEEKEND_DAYS else 0
    row = {
        "line": line,
        "day_of_week": day_of_week,
        "weather_condition": weather_condition,
        "hour": hour,
        "is_weekend": is_weekend,
        "passenger_demand": passenger_demand,
        "station_occupancy": station_occupancy,
        "incident_count": incident_count,
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def predict_congestion_level(
    model: Any,
    input_df: pd.DataFrame,
) -> Tuple[str, Dict[str, float]]:
    """Return the predicted congestion label and per-class probabilities."""
    prediction = str(model.predict(input_df)[0])
    probabilities: Dict[str, float] = {}
    if hasattr(model, "predict_proba"):
        proba_values = model.predict_proba(input_df)[0]
        probabilities = {
            str(label): float(prob)
            for label, prob in zip(model.classes_, proba_values)
        }
    return prediction, probabilities


def prompt_choice(prompt_label: str, options: Sequence[str]) -> str:
    """Prompt the user to select an option by number or exact/case-insensitive name."""
    print(f"\n{prompt_label}:")
    for idx, option in enumerate(options, start=1):
        print(f"  {idx}. {option}")

    normalized_map = {opt.lower(): opt for opt in options}
    while True:
        raw_value = input(f"Seleccione una opción (1-{len(options)} o nombre): ").strip()
        if raw_value.isdigit():
            index = int(raw_value)
            if 1 <= index <= len(options):
                return options[index - 1]
        if raw_value.lower() in normalized_map:
            return normalized_map[raw_value.lower()]
        print(f"Entrada inválida. Elija un número entre 1 y {len(options)} o un nombre válido.")


def prompt_int(prompt_text: str, min_value: int, max_value: int | None = None) -> int:
    """Prompt the user for an integer within [min_value, max_value]."""
    while True:
        raw_value = input(prompt_text).strip()
        try:
            value = int(raw_value)
        except ValueError:
            print("Entrada inválida. Ingrese un número entero.")
            continue

        if value < min_value or (max_value is not None and value > max_value):
            bound_msg = f"entre {min_value} y {max_value}" if max_value is not None else f">= {min_value}"
            print(f"Valor fuera de rango. Ingrese un entero {bound_msg}.")
            continue
        return value


def prompt_float(prompt_text: str, min_value: float, max_value: float) -> float:
    """Prompt the user for a float within [min_value, max_value]."""
    while True:
        raw_value = input(prompt_text).strip().replace(",", ".")
        try:
            value = float(raw_value)
        except ValueError:
            print("Entrada inválida. Ingrese un número decimal válido.")
            continue

        if value < min_value or value > max_value:
            print(f"Valor fuera de rango. Ingrese un número entre {min_value} y {max_value}.")
            continue
        return value


def collect_observation() -> pd.DataFrame:
    """Collect one complete observation from user input."""
    line = prompt_choice("Línea del sistema NEXUS Metro", VALID_LINES)
    day_of_week = prompt_choice("Día de la semana", VALID_DAYS)
    hour = prompt_int("\nHora del día (0 a 23): ", min_value=0, max_value=23)
    passenger_demand = prompt_int("Demanda de pasajeros por hora (>= 0): ", min_value=0)
    station_occupancy = prompt_float("Ocupación de estaciones en % (0 a 100): ", min_value=0.0, max_value=100.0)
    incident_count = prompt_int("Cantidad de incidentes operativos (>= 0): ", min_value=0)
    weather_condition = prompt_choice("Condición climática", VALID_WEATHER)

    return build_input_dataframe(
        line=line,
        hour=hour,
        day_of_week=day_of_week,
        passenger_demand=passenger_demand,
        station_occupancy=station_occupancy,
        incident_count=incident_count,
        weather_condition=weather_condition,
    )


def display_prediction(
    input_df: pd.DataFrame,
    prediction: str,
    probabilities: Dict[str, float],
) -> None:
    """Display the entered observation and the model's prediction."""
    row = input_df.iloc[0]
    print("\n========== PREDICCIÓN DE CONGESTIÓN ==========")
    print(f"Línea              : {row['line']}")
    print(f"Día / Fin de sem.  : {row['day_of_week']} (is_weekend={row['is_weekend']})")
    print(f"Hora               : {row['hour']:02d}:00")
    print(f"Demanda pasajeros  : {row['passenger_demand']}")
    print(f"Ocupación (%)      : {row['station_occupancy']:.2f}%")
    print(f"Incidentes         : {row['incident_count']}")
    print(f"Clima              : {row['weather_condition']}")
    print("-" * 46)
    print(f"Nivel de congestión predicho: {prediction.upper()}")
    if probabilities:
        probs_text = ", ".join(
            f"{label}: {probabilities.get(label, 0.0) * 100:.1f}%"
            for label in ("low", "medium", "high")
        )
        print(f"Probabilidades              : {probs_text}")
    print("==============================================")


def main() -> None:
    """Run the interactive congestion prediction loop."""
    try:
        model = load_trained_model()
    except FileNotFoundError as error:
        print(f"\nError: {error}")
        return

    print("==============================================")
    print(" NEXUS METRO - PREDICTOR DE CONGESTIÓN (ML)")
    print("==============================================")

    while True:
        try:
            input_df = collect_observation()
            prediction, probabilities = predict_congestion_level(model, input_df)
            display_prediction(input_df, prediction, probabilities)

            again = input("\n¿Desea realizar otra predicción? (s/n): ").strip().lower()
            if again not in ("s", "si", "sí", "y", "yes"):
                print("\nFinalizando predictor de congestión. ¡Hasta luego!")
                break
        except (KeyboardInterrupt, EOFError):
            print("\n\nEjecución interrumpida por el usuario. ¡Hasta luego!")
            break


if __name__ == "__main__":
    main()
