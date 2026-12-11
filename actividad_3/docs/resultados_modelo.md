# Resultados del modelo de clasificación – NEXUS Metro

## 1. Objetivo del modelo

En esta etapa del proyecto NEXUS Metro incorporamos un modelo de aprendizaje automático para identificar el nivel de congestión de las líneas de transporte.

El objetivo es que, a partir de información como la cantidad de pasajeros, la ocupación de las estaciones, la hora y las condiciones climáticas, el modelo pueda clasificar el estado de una línea en una de estas tres categorías:

- `low`: congestión baja.
- `medium`: congestión media.
- `high`: congestión alta.

Por ejemplo, si el sistema recibe información sobre una línea que presenta una alta demanda de pasajeros y una ocupación elevada, el modelo analizará esas condiciones y realizará una predicción sobre su nivel de congestión.

Este componente complementa el proyecto anterior, pero no reemplaza ni modifica el algoritmo Dijkstra, que continúa siendo el encargado de encontrar las rutas de menor tiempo entre estaciones.

---

## 2. Modelo utilizado: árbol de decisión

Para realizar la clasificación se utilizó un **árbol de decisión**, mediante la herramienta `DecisionTreeClassifier` de la biblioteca Scikit-learn de Python.

Un árbol de decisión es un modelo que aprende a tomar decisiones a partir de preguntas sobre los datos. Por ejemplo:

- ¿La demanda de pasajeros es alta?
- ¿La ocupación de las estaciones supera determinado porcentaje?
- ¿Se han presentado incidentes?

A partir de las respuestas, el modelo establece diferentes caminos hasta llegar a una clasificación.

En este proyecto, el resultado final será uno de los tres niveles de congestión: bajo, medio o alto.

Se eligió este modelo por tres razones principales:

1. **Es fácil de comprender:** permite representar las decisiones mediante preguntas y condiciones, por lo que resulta sencillo explicar cómo se realiza una clasificación.
2. **Puede analizar diferentes tipos de información:** trabaja con variables numéricas, como la cantidad de pasajeros, y categóricas, como la línea de transporte o el clima.
3. **Se relaciona con el tema de estudio:** los árboles de decisión hacen parte de los métodos de aprendizaje supervisado abordados en la actividad.

---

## 3. Información utilizada para realizar las predicciones

Para entrenar el modelo se utilizaron ocho variables que describen las condiciones de operación del sistema de transporte.

| Variable | Descripción |
|---|---|
| `line` | Línea de transporte a la que pertenece el registro: Central, Costera o Universitaria. |
| `hour` | Hora del día en la que se registra la observación, de 0 a 23. |
| `day_of_week` | Día de la semana. |
| `is_weekend` | Indica si la observación corresponde a un sábado o domingo. |
| `passenger_demand` | Cantidad estimada de pasajeros durante esa hora. |
| `station_occupancy` | Porcentaje de ocupación de las estaciones. |
| `incident_count` | Cantidad de incidentes operativos registrados. |
| `weather_condition` | Condición climática: soleado, nublado o lluvioso. |

La información anterior se utiliza para que el modelo pueda identificar relaciones entre las condiciones de operación y el nivel de congestión.

La variable que queremos predecir se llama `congestion_level`. A diferencia de las ocho variables anteriores, esta no se utiliza como información de entrada, sino como el resultado que el modelo debe aprender a identificar.

### Preparación de la información

Antes del entrenamiento fue necesario preparar los datos para que el modelo pudiera procesarlos correctamente.

Por ejemplo, algunas variables contienen categorías o palabras, como el nombre de la línea y las condiciones climáticas. Estas se convierten en valores numéricos mediante `OneHotEncoder`, una herramienta que representa cada categoría mediante columnas binarias.

Las variables que ya contienen números, como la hora, la demanda y la ocupación, se conservan en su formato original.

También se excluyó la fecha de las variables utilizadas para predecir y se evitó incluir el cálculo interno que se utilizó para generar los niveles de congestión. De esta manera, el modelo debe aprender a partir de las condiciones de operación y no recibir directamente la respuesta que debe predecir.

---

## 4. Proceso de entrenamiento y evaluación

La implementación del modelo se encuentra en [`actividad_3/src/train_model.py`](../src/train_model.py).

Para evaluar su funcionamiento, el conjunto de datos se dividió en dos partes:

| Conjunto | Cantidad de registros | Uso |
|---|---:|---|
| Entrenamiento | 21.024 | Información utilizada para que el modelo aprenda. |
| Prueba | 5.256 | Información utilizada para comprobar qué tan bien realiza nuevas predicciones. |
| **Total** | **26.280** | **Registros generados para el proyecto.** |

La división se realizó teniendo en cuenta el tiempo: los primeros 292 días se utilizaron para entrenar y los últimos 73 días para evaluar.

Esto permite comprobar el comportamiento del modelo con registros de un periodo posterior al utilizado durante su entrenamiento.

El proceso se desarrolló de la siguiente manera:

1. Se cargaron los archivos de entrenamiento y prueba.
2. Se prepararon las variables para que pudieran ser procesadas por el modelo.
3. Se entrenó el árbol de decisión utilizando los datos de entrenamiento.
4. Se realizaron predicciones sobre los datos de prueba.
5. Se compararon las predicciones con los resultados esperados para calcular las métricas de evaluación.
6. Se guardó el modelo entrenado en `actividad_3/models/decision_tree_model.joblib`, para poder reutilizarlo posteriormente.

Para que los resultados puedan reproducirse, se configuró una semilla fija (`random_state=42`). Además, se limitaron las decisiones que puede realizar el árbol, evitando que se vuelva demasiado complejo y aprenda detalles específicos de los datos de entrenamiento que no necesariamente se repiten en otros registros.

### Comparación con un modelo de referencia

También se utilizó un clasificador sencillo llamado `DummyClassifier`.

Este modelo funciona como punto de comparación: en nuestro caso, siempre predice la categoría que aparece con mayor frecuencia en los datos de entrenamiento.

La comparación permite comprobar si el árbol de decisión realmente identifica patrones en las variables o si sus resultados son similares a los que se obtendrían haciendo siempre la misma predicción.

---

## 5. Resultados obtenidos

### 5.1. Comparación entre los modelos

Después de entrenar y evaluar ambos modelos, se obtuvieron los siguientes resultados:

| Modelo | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Clasificador de referencia (`DummyClassifier`) | 0.5856 | 0.3429 | 0.5856 | 0.4326 |
| Árbol de decisión (`DecisionTreeClassifier`) | **0.9108** | **0.9116** | **0.9108** | **0.9110** |

Para comprender estos resultados, es importante conocer qué mide cada indicador:

- **Accuracy:** indica qué proporción de todas las predicciones fue correcta.
- **Precision:** indica qué tan confiables fueron las predicciones de cada categoría. Por ejemplo, de todas las veces que el modelo predijo congestión alta, ¿cuántas realmente correspondían a esa categoría?
- **Recall:** indica qué proporción de los casos reales de una categoría logró identificar correctamente el modelo.
- **F1-score:** combina precision y recall en un solo indicador, permitiendo evaluar el equilibrio entre ambos.

En este caso, el árbol de decisión obtuvo un accuracy de `0.9108`, equivalente al **91,08 % de predicciones correctas**.

Esto representa un resultado considerablemente superior al del clasificador de referencia, que obtuvo un 58,56 %.

La comparación muestra que el árbol de decisión logra aprovechar la información disponible para distinguir entre los diferentes niveles de congestión, en lugar de limitarse a predecir siempre la categoría más frecuente.

### 5.2. Matriz de confusión

La matriz de confusión permite observar con mayor detalle los aciertos y errores del modelo.

En la siguiente tabla se comparan los niveles de congestión reales con los que predijo el modelo:

| Categoría real / Predicción | Baja (`low`) | Media (`medium`) | Alta (`high`) |
|---|---:|---:|---:|
| **Baja (`low`)** | 2903 | 175 | 0 |
| **Media (`medium`)** | 147 | 1448 | 56 |
| **Alta (`high`)** | 0 | 91 | 436 |

La interpretación es sencilla:

- Los valores de la diagonal principal representan las predicciones correctas.
- Los demás valores representan los casos en los que el modelo se equivocó.

Por ejemplo, de los 3.078 registros que realmente correspondían a congestión baja, el modelo clasificó correctamente 2.903. Los otros 175 fueron clasificados como congestión media.

De los 527 registros de congestión alta, identificó correctamente 436 y clasificó los otros 91 como congestión media.

No se presentaron casos en los que una congestión baja fuera clasificada directamente como alta, ni casos en los que una congestión alta fuera clasificada directamente como baja.

### 5.3. Resultados por categoría

También se evaluó el desempeño del modelo para cada nivel de congestión:

| Categoría | Precision | Recall | F1-score | Cantidad de registros |
|---|---:|---:|---:|---:|
| Baja (`low`) | 0.9518 | 0.9431 | 0.9475 | 3078 |
| Media (`medium`) | 0.8448 | 0.8770 | 0.8606 | 1651 |
| Alta (`high`) | 0.8862 | 0.8273 | 0.8557 | 527 |

Estos resultados muestran que:

- **Congestión baja:** fue la categoría con mejor desempeño. El modelo logró identificar correctamente la mayoría de sus registros.
- **Congestión media:** presentó un desempeño ligeramente menor, principalmente porque algunos registros cercanos a los límites entre categorías fueron confundidos con congestión baja o alta.
- **Congestión alta:** aunque fue la categoría con menor cantidad de registros, el modelo logró identificar correctamente una proporción importante de ellos.

En general, el modelo obtuvo resultados positivos en las tres categorías, aunque todavía presenta algunas dificultades para distinguir entre niveles de congestión cercanos.

---

## 6. Limitaciones del modelo

Aunque los resultados son favorables, es importante tener en cuenta algunas limitaciones:

1. **Datos simulados:** el modelo fue entrenado con información generada artificialmente. Para utilizarlo en un sistema real sería necesario contar con registros históricos y ajustar el modelo a las condiciones reales del transporte.
2. **Situaciones no contempladas:** la simulación no representa necesariamente todos los eventos que pueden afectar el transporte, como conciertos, manifestaciones, fallas prolongadas o días festivos especiales.
3. **Información general por línea:** las predicciones representan el estado de una línea durante una hora determinada. No permiten identificar exactamente qué estación presenta mayor congestión ni en qué momento específico ocurre.
4. **Dependencia de las condiciones simuladas:** el modelo aprende a partir de los patrones definidos al generar el dataset. Si las condiciones reales fueran diferentes, sus predicciones podrían no ser acertadas.

---

## 7. Conclusión

Con el desarrollo de este componente se logró implementar un modelo de aprendizaje supervisado capaz de clasificar los niveles de congestión de las líneas de NEXUS Metro.

El árbol de decisión obtuvo un 91,08 % de accuracy sobre los datos de prueba y superó al clasificador de referencia utilizado para la comparación.

Este ejercicio permitió aplicar conceptos de inteligencia artificial y aprendizaje automático, comprendiendo cómo se preparan los datos, cómo se entrena un modelo y cómo se evalúan sus resultados.

Finalmente, aunque el modelo trabaja con datos sintéticos y no puede considerarse una solución validada para un sistema de transporte real, constituye una demostración práctica de cómo el aprendizaje automático puede utilizarse para analizar condiciones operativas y apoyar la toma de decisiones en un sistema de transporte.