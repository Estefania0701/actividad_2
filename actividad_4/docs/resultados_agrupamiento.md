# Resultados del agrupamiento no supervisado – NEXUS Metro

> **Nota importante sobre los datos:** Todos los registros utilizados en este ejercicio son **sintéticos**, generados mediante simulación computacional para fines académicos. Los resultados obtenidos describen el comportamiento del conjunto de datos simulado y **no representan patrones comprobados de un sistema de transporte real**.

---

## 1. Problema que se busca resolver

En esta etapa del proyecto NEXUS Metro se busca identificar grupos de observaciones operativas con características similares dentro del sistema de transporte ficticio (demanda de pasajeros, ocupación de estaciones, incidentes, franja horaria, día hábil o fin de semana, línea y clima), **sin partir de categorías predefinidas** de congestión.

A diferencia de la actividad anterior (enfoque supervisado), aquí no se intenta predecir una etiqueta conocida, sino descubrir si existen patrones naturales o segmentos operativos diferenciados en los registros del sistema. Este componente complementa el proyecto sin modificar el buscador de rutas con Dijkstra ni el modelo supervisado previo.

---

## 2. ¿Qué es el aprendizaje no supervisado?

El **aprendizaje no supervisado** es un paradigma del aprendizaje automático en el que el algoritmo analiza datos **sin etiquetas de salida** (sin respuestas previas que indiquen a qué categoría pertenece cada registro). Su objetivo es encontrar estructuras, similitudes o agrupaciones ocultas directamente a partir de las características observadas.

En este ejercicio, los grupos (identificados inicialmente solo con números como `0`, `1`, `2`, `3`) son descubiertos automáticamente por el algoritmo. Cualquier nombre o interpretación descriptiva se asigna **posteriormente** mediante el análisis de las características estadísticas de cada grupo.

---

## 3. ¿Qué es K-Means y por qué se eligió?

**K-Means** (`KMeans` de Scikit-learn) es un algoritmo de agrupamiento particional que divide un conjunto de datos en *K* grupos disjuntos. Funciona asignando cada registro al centroide (punto promedio) más cercano según la distancia euclidiana y recalculando dichos centroides de forma iterativa hasta estabilizar las asignaciones.

Se eligió K-Means porque:

1. **Sencillez e interpretabilidad:** permite analizar fácilmente cada grupo a partir de los promedios de sus variables numéricas.
2. **Escalabilidad:** procesa de manera eficiente conjuntos de decenas de miles de registros (26,280 observaciones en este proyecto).
3. **Integración estándar:** se combina de forma directa en un `Pipeline` de Scikit-learn junto con herramientas de escalado y codificación.

---

## 4. Datos y variables utilizadas

El conjunto de datos fue generado mediante [`actividad_4/src/prepare_clustering_dataset.py`](../src/prepare_clustering_dataset.py) y almacenado en [`actividad_4/data/nexus_metro_clustering_dataset.csv`](../data/nexus_metro_clustering_dataset.csv). Contiene **26,280 registros sintéticos** correspondientes a 365 días de operación por hora en las tres líneas de NEXUS Metro (`Línea Central`, `Línea Costera` y `Línea Universitaria`).

Se utilizaron exactamente 7 variables de entrada:

| Variable | Tipo | Descripción |
|---|---|---|
| `line` | Categórica | Línea de transporte (`Línea Central`, `Línea Costera`, `Línea Universitaria`). |
| `hour` | Numérica | Hora del día (0 a 23). |
| `is_weekend` | Numérica binaria | Indica si el registro corresponde a fin de semana (`1`) o día hábil (`0`). |
| `passenger_demand` | Numérica | Demanda sintética de pasajeros en la hora observada. |
| `station_occupancy` | Numérica | Porcentaje sintético de ocupación de estaciones (0 a 100). |
| `incident_count` | Numérica | Cantidad sintética de incidentes operativos registrados. |
| `weather_condition` | Categórica | Condición climática simulada (`sunny`, `cloudy`, `rainy`). |

Se excluyeron expresamente `congestion_level` (para no introducir etiquetas supervisadas), `date` y `day_of_week`.

---

## 5. Preparación de los datos

Dado que K-Means se basa en distancias entre puntos, las variables con escalas grandes (como `passenger_demand`) dominarían el cálculo frente a variables con rangos pequeños (como `incident_count` o `is_weekend`) si no se normalizan.

Por ello, en [`actividad_4/src/train_clustering.py`](../src/train_clustering.py) se construyó un `Pipeline` con `ColumnTransformer`:

- **Variables numéricas (`hour`, `is_weekend`, `passenger_demand`, `station_occupancy`, `incident_count`):** estandarizadas con `StandardScaler` (media 0 y desviación estándar 1) para que todas tengan escalas comparables.
- **Variables categóricas (`line`, `weather_condition`):** transformadas mediante `OneHotEncoder(handle_unknown="ignore")` en columnas binarias.

Se fijó la semilla `random_state=42` para garantizar la reproducibilidad de los resultados.

---

## 6. Selección de K y significado del coeficiente de Silhouette

Para determinar la cantidad de grupos (*K*) sin asumir un número previo, se evaluaron valores de **K entre 2 y 6** utilizando el **coeficiente de Silhouette**.

### ¿Qué significa el coeficiente de Silhouette?

El coeficiente de Silhouette mide qué tan bien agrupado está cada registro combinando dos criterios:

- **Cohesión:** qué tan cerca está un punto de los demás puntos de su propio grupo.
- **Separación:** qué tan lejos está ese punto de los puntos del grupo vecino más cercano.

Su valor varía entre **-1 y 1**: valores cercanos a 1 indican grupos bien definidos y separados; valores cercanos a 0 indican superposición entre grupos; valores negativos sugieren asignaciones incorrectas.

---

## 7. Resultados obtenidos

Al ejecutar `python -m actividad_4.src.train_clustering` sobre los **26,280 registros**, se obtuvieron los siguientes valores del coeficiente de Silhouette:

| Valor de K | Coeficiente de Silhouette |
|---:|---:|
| 2 | 0.2542 |
| 3 | 0.2643 |
| **4** | **0.2984** |
| 5 | 0.2820 |
| 6 | 0.2865 |

El valor seleccionado automáticamente fue **K = 4**, al alcanzar el mayor coeficiente de Silhouette (`0.2984`).

Los resultados fueron almacenados en:

- [`actividad_4/data/nexus_metro_clustered.csv`](../data/nexus_metro_clustered.csv) (registros originales más la columna `cluster`).
- [`actividad_4/models/kmeans_model.joblib`](../models/kmeans_model.joblib) (pipeline completo entrenado).

### Distribución y características de cada grupo

| Grupo (`cluster`) | Registros asignados | `hour` (prom.) | `is_weekend` (prom.) | `passenger_demand` (prom.) | `station_occupancy` (prom.) | `incident_count` (prom.) |
|---:|---:|---:|---:|---:|---:|---:|
| **0** | 10,014 | 13.01 | 0.00 | 576.39 | 47.69 | 0.00 |
| **1** | 7,023 | 17.77 | 0.65 | 226.86 | 19.45 | 0.00 |
| **2** | 7,169 | 3.02 | 0.34 | 71.76 | 7.02 | 0.00 |
| **3** | 2,074 | 12.28 | 0.22 | 430.53 | 41.15 | 1.05 |

### Interpretación posterior de los grupos descubiertos

Analizando las estadísticas posteriores (sin haber usado etiquetas previas):

- **Grupo 0 (10,014 registros):** corresponde exclusivamente a días hábiles (`is_weekend = 0.00`) en horario diurno/pico (promedio 13:01 h), con la demanda promedio más alta (576.39 pasajeros) y mayor ocupación (47.69%), sin incidentes registrados.
- **Grupo 1 (7,023 registros):** agrupa principalmente operaciones vespertinas y de fin de semana (`is_weekend = 0.65`, hora promedio 17:77 h), con demanda moderada-baja (226.86 pasajeros) y ocupación baja (19.45%), sin incidentes.
- **Grupo 2 (7,169 registros):** representa horarios de madrugada o muy baja afluencia (hora promedio 3.02 h), con demanda mínima (71.76 pasajeros) y ocupación promedio de apenas 7.02%, sin incidentes.
- **Grupo 3 (2,074 registros):** reúne las observaciones en las que ocurrieron incidentes operativos (`incident_count` promedio de 1.05), acompañadas de demanda y ocupación medias-altas (430.53 pasajeros y 41.15% de ocupación).

---

## 8. Limitaciones del ejercicio

1. **Datos sintéticos:** al ser generados por reglas simuladas, los grupos reflejan la estructura del simulador y no fenómenos reales de movilidad urbana.
2. **Supuesto de grupos esféricos:** K-Means asume grupos de forma aproximadamente esférica y de varianza similar en el espacio transformado, lo que explica un Silhouette moderado (`0.2984`) cuando las fronteras entre horarios y niveles de demanda son continuas.
3. **Variables discretas y categóricas:** la inclusión de variables binarias y codificadas mediante *one-hot encoding* junto con distancia euclidiana puede influir en la separación medida por el algoritmo.
4. **Sensibilidad al escalado:** cualquier cambio en las variables incluidas o en su método de escalado podría producir particiones distintas.
