# Descripción de los Datos — NEXUS Metro

## 1. Objetivo del dataset

Este dataset tiene como objetivo servir como base de entrenamiento y evaluación para un modelo de aprendizaje supervisado basado en un **árbol de decisión de clasificación**, encargado de predecir el nivel de congestión (`congestion_level`: `low`, `medium` o `high`) en las tres líneas del sistema ficticio **NEXUS Metro**.

## 2. Origen sintético

Los datos no provienen de mediciones reales ni de sistemas en producción; fueron generados de forma **100 % sintética** mediante el script [`actividad_3/src/generate_dataset.py`](../src/generate_dataset.py) con una semilla fija (`random_state=42`) para garantizar reproducibilidad.

La simulación modela 365 días calendario consecutivos (`2025-01-01` a `2025-12-31`), con una observación por hora (`0` a `23`) para cada una de las tres líneas definidas en [`actividad_2/src/knowledge_base.py`](../../actividad_2/src/knowledge_base.py):

- `Línea Central`
- `Línea Costera`
- `Línea Universitaria`

En total se generan **26.280 registros** ($365 \times 24 \times 3$).

## 3. Descripción de las variables

| Variable | Tipo | Valores / Rango | Descripción |
|---|---|---|---|
| `date` | `string` | `2025-01-01` a `2025-12-31` | Fecha de la observación en formato `YYYY-MM-DD`. |
| `line` | `string` | `Línea Central`, `Línea Costera`, `Línea Universitaria` | Línea del sistema NEXUS Metro. |
| `hour` | `int` | `0` a `23` | Hora del día correspondiente a la observación. |
| `day_of_week` | `string` | `Monday` a `Sunday` | Día de la semana en inglés. |
| `is_weekend` | `int` | `0` (entre semana) o `1` (fin de semana) | Indicador binario de fin de semana (sábado o domingo). |
| `passenger_demand` | `int` | $\ge 10$ | Demanda estimada de pasajeros por hora en la línea. |
| `station_occupancy` | `float` | `0.00` a `100.00` | Porcentaje estimado de ocupación de la línea/estaciones. |
| `incident_count` | `int` | $\ge 0$ | Cantidad de incidentes operativos registrados en la hora. |
| `weather_condition` | `string` | `sunny`, `cloudy`, `rainy` | Condición climática de la hora simulada. |
| `congestion_level` | `string` | `low`, `medium`, `high` | Variable objetivo que representa el nivel de congestión. |

## 4. Criterios de generación y reglas de simulación

Para evitar registros puramente aleatorios e independientes, la simulación incorpora relaciones coherentes entre variables:

1. **Perfiles por línea (`LINE_PROFILES`)**:
   - `Línea Central`: mayor demanda base (`430`) y mayor capacidad (`1150`), con fuerte actividad laboral entre semana (`weekday_factor=1.18`).
   - `Línea Costera`: demanda base moderada (`310`, capacidad `980`), con mayor estabilidad en fines de semana (`weekend_factor=0.96`) y repunte recreativo entre las 11:00 y las 18:00.
   - `Línea Universitaria`: demanda base media-alta (`355`, capacidad `1020`), con picos académicos entre semana (mañana, mediodía 12:00–14:00 y tarde) y caída marcada los fines de semana (`weekend_factor=0.56`).

2. **Patrones horarios y semanales**:
   - Entre semana (`is_weekend=0`) se simulan picos pronunciados en horas punta de la mañana (`7`–`9`) y de la tarde (`17`–`19`), además de un repunte moderado al mediodía (`12`–`13`).
   - En fines de semana (`is_weekend=1`) desaparecen los picos laborales tempranos y se concentra una meseta moderada entre las `10` y las `18` horas.
   - La demanda incluye un factor por día de la semana (mayor actividad de lunes a viernes, menor los domingos) y ruido gaussiano multiplicativo ($\mu=1.0$, $\sigma=0.09$).

3. **Clima (`weather_condition`)**:
   - Cada día adopta un régimen climático (`dry`, `mixed` o `wet`), a partir del cual se muestrean las condiciones horarias (`sunny`, `cloudy`, `rainy`) compartidas por las tres líneas en la misma fecha y hora.
   - La lluvia (`rainy`) incrementa moderadamente la demanda (`+8 %`), la ocupación (`+3.5` puntos porcentuales) y la probabilidad de incidentes.

4. **Ocupación (`station_occupancy`) e incidentes (`incident_count`)**:
   - `incident_count` se genera mediante una distribución de Poisson cuya tasa crece ligeramente con la carga relativa de demanda y con clima lluvioso, manteniendo más del 90 % de los registros con `0` incidentes.
   - `station_occupancy` mantiene una relación positiva directa con la razón `passenger_demand / capacity`, sumando el impacto de los incidentes (`+5.0` por incidente), un desplazamiento por clima y ruido gaussiano ($\sigma=4.2$), acotado estrictamente al intervalo `[0.0, 100.0]`.

5. **Criterios de asignación de `congestion_level`**:
   - La etiqueta objetivo se calcula a partir de un **índice interno compuesto** (no incluido como columna en los archivos exportados para evitar fuga de datos):
     $$\text{congestion\_index} = 0.42 \cdot \text{norm\_demand} + 0.40 \cdot \text{norm\_occupancy} + 0.12 \cdot \text{norm\_incidents} + \text{weather\_friction} + \epsilon$$
     donde:
     - `norm_demand = clip(passenger_demand / capacity, 0.0, 1.25)`
     - `norm_occupancy = station_occupancy / 100.0`
     - `norm_incidents = min(incident_count, 3) / 3.0`
     - `weather_friction`: `0.00` (`sunny`), `0.02` (`cloudy`), `0.06` (`rainy`)
     - $\epsilon \sim \mathcal{N}(0, 0.045)$ aporta variabilidad controlada para que ninguna variable individual determine de manera rígida la categoría.
   - Umbrales de clasificación:
     - `low`: $\text{congestion\_index} < 0.30$
     - `medium`: $0.30 \le \text{congestion\_index} < 0.54$
     - `high`: $\text{congestion\_index} \ge 0.54$

## 5. División temporal de los datos

El dataset completo se divide cronológicamente en proporción **80 % entrenamiento / 20 % prueba**:

- **Entrenamiento (`actividad_3/data/nexus_metro_train.csv`)**: primeros **292 días** (`2025-01-01` a `2025-10-19`), equivalentes a **21.024 registros**.
- **Prueba (`actividad_3/data/nexus_metro_test.csv`)**: últimos **73 días** (`2025-10-20` a `2025-12-31`), equivalentes a **5.256 registros**.

No existen fechas compartidas entre ambos conjuntos, las tres líneas y las tres categorías de congestión están representadas en ambas particiones, y no se aplica balanceo artificial de clases.

## 6. Validaciones ejecutadas

Antes de escribir los archivos CSV, el script verifica automáticamente:

- Ausencia de valores nulos y filas duplicadas.
- Horas válidas en el rango `0`–`23`.
- Porcentajes de ocupación en `[0, 100]`.
- Incidentes no negativos.
- Categorías válidas en `congestion_level`.
- Conjuntos de fechas disjuntos entre entrenamiento y prueba.
- Presencia de las 3 líneas y las 3 categorías en entrenamiento y prueba.
- Conteo exacto de registros en el dataset completo y en ambas particiones.

## 7. Limitaciones de los datos

- **Naturaleza sintética**: los patrones horarios, capacidades y pesos del índice de congestión son aproximaciones diseñadas con fines académicos y no reflejan mediciones reales de afluencia ni telemetría ferroviaria.
- **Estacionalidad simplificada**: aunque la partición es temporal y el clima varía día a día, la simulación no modela feriados específicos, eventos masivos extraordinarios ni variaciones estacionales de largo plazo (vacaciones escolares o meses de invierno/verano).
- **Granularidad por línea**: las métricas se agregan por línea y por hora, por lo que no capturan cuellos de botella puntuales en estaciones individuales ni retrasos propagados minuto a minuto.
