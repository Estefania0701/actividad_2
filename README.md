# NEXUS Metro – Proyecto de Inteligencia Artificial

**Estudiante:** Estefanía Aguas Sánchez  
**Programa:** Ingeniería en Ciencia de Datos  
**Asignatura:** Inteligencia Artificial

---

## 1. Descripción del proyecto

**NEXUS Metro** es un sistema ficticio de transporte masivo ubicado en Nova City, desarrollado como proyecto académico para aplicar diferentes conceptos y técnicas de inteligencia artificial mediante Python.

El proyecto representa una red de transporte compuesta por tres líneas y diferentes estaciones conectadas entre sí. A partir de este escenario se han desarrollado componentes que permiten resolver problemas relacionados con la búsqueda de rutas y el análisis de las condiciones operativas del sistema.

El desarrollo se divide en tres enfoques principales:

- **Búsqueda inteligente de rutas:** utiliza una base de conocimiento, reglas lógicas y el algoritmo de Dijkstra para encontrar recorridos con el menor tiempo estimado.
- **Aprendizaje supervisado:** utiliza un árbol de decisión para clasificar los niveles de congestión de las líneas a partir de información operativa.
- **Aprendizaje no supervisado:** utiliza el algoritmo K-Means para identificar agrupaciones de observaciones con características similares, sin proporcionar categorías previamente definidas.

Los componentes se desarrollan de manera independiente y utilizan un escenario común: la red de transporte NEXUS Metro.

> **Nota sobre los datos:** NEXUS Metro es un sistema ficticio. Debido a que no existen registros reales de operación, las actividades de aprendizaje automático utilizan datos sintéticos generados para fines académicos. Por lo tanto, los resultados permiten demostrar el funcionamiento de los algoritmos, pero no representan predicciones validadas sobre un sistema de transporte real.

---

## 2. Características del sistema

La red de transporte está conformada por tres líneas:

| Línea | Recorrido |
|---|---|
| Central | Aurora → Central Park → Distrito Financiero → Plaza Mayor → Universidad → Puerto Norte |
| Costera | Bahía Sur → Jardines → Plaza Mayor → Museo → Estadio → Puerto Norte |
| Universitaria | Bosque Este → Universidad → Mercado Central → Museo → Aeropuerto → Colinas |

El sistema contempla las siguientes características:

- Conexiones entre estaciones consecutivas.
- Estaciones compartidas que permiten realizar transbordos entre líneas.
- Tiempos estimados de desplazamiento entre estaciones.
- Tiempo adicional asociado a los transbordos.
- Información operativa simulada para desarrollar modelos de aprendizaje automático.

### Mapa de NEXUS Metro

Como complemento visual del proyecto, se desarrolló un script utilizando Matplotlib y NumPy para generar una representación gráfica de la red de transporte.

Esta visualización permite identificar las líneas, estaciones y conexiones del sistema. Es un componente independiente de los algoritmos de búsqueda y aprendizaje automático.

![Mapa de NEXUS Metro](actividad_2/assets/nexus_metro_map.png)

---

## 3. Actividades desarrolladas

### Actividad 2 – Búsqueda inteligente de rutas

Se desarrolló un buscador de rutas basado en una representación de la red mediante un grafo ponderado.

La información de las líneas, estaciones, conexiones y tiempos de desplazamiento se organiza en una base de conocimiento. A partir de esta información, el sistema construye el grafo y aplica el algoritmo de Dijkstra para encontrar la ruta con el menor tiempo estimado de viaje.

El cálculo considera tanto el tiempo de recorrido entre estaciones como el tiempo adicional de los transbordos.

**Tecnologías y técnicas utilizadas:**
- Python.
- Grafos ponderados.
- Base de conocimiento y reglas lógicas.
- Algoritmo de Dijkstra.
- Pytest para pruebas automatizadas.

**Funcionalidades principales:**
- Consultar estaciones disponibles.
- Identificar las líneas a las que pertenece cada estación.
- Reconocer estaciones de transbordo.
- Encontrar la ruta de menor tiempo entre un origen y un destino.
- Mostrar el recorrido, los transbordos y el tiempo estimado.

**Ejecución:**

```bash
python -m actividad_2.src.main
```

**Generación opcional del mapa:**

```bash
python -m actividad_2.map.nexus_metro_map
```

### Actividad 3 – Aprendizaje supervisado

Se incorporó un modelo de clasificación para identificar el nivel de congestión de las líneas de NEXUS Metro.

Debido a que el sistema es ficticio, se desarrolló un generador de datos sintéticos que simula diferentes condiciones de operación, como la demanda de pasajeros, la ocupación de las estaciones, los incidentes, la hora y las condiciones climáticas.

A partir de estos datos se entrenó un árbol de decisión capaz de clasificar cada observación en una de tres categorías:

- `low`: congestión baja.
- `medium`: congestión media.
- `high`: congestión alta.

Los datos se dividieron en conjuntos de entrenamiento y prueba para evaluar el desempeño del modelo sobre registros que no participaron en su entrenamiento.

**Tecnologías y técnicas utilizadas:**
- Python.
- Pandas y NumPy.
- Scikit-learn.
- Árbol de decisión (`DecisionTreeClassifier`).
- Métricas de evaluación y matriz de confusión.
- Pytest para pruebas automatizadas.

**Ejecución:**

Generar el dataset sintético:

```bash
python -m actividad_3.src.generate_dataset
```

Entrenar y evaluar el modelo:

```bash
python -m actividad_3.src.train_model
```

Ejecutar el predictor interactivo:

```bash
python -m actividad_3.src.predict_congestion
```

### Actividad 4 – Aprendizaje no supervisado

Se incorporó un modelo de agrupamiento para identificar patrones de operación dentro de los datos de NEXUS Metro.

Para esta actividad se generó otro dataset sintético, preparando una versión específica para el aprendizaje no supervisado.

Se utilizó el algoritmo K-Means, que permite organizar observaciones en grupos según la similitud de sus características, sin proporcionarle previamente categorías o respuestas esperadas.

Para determinar la cantidad de grupos se compararon diferentes valores de K mediante el coeficiente de Silhouette. Posteriormente, se analizaron las características de las agrupaciones obtenidas para comprender sus diferencias.

**Tecnologías y técnicas utilizadas:**
- Python.
- Pandas y NumPy.
- Scikit-learn.
- Algoritmo K-Means.
- Estandarización y transformación de variables.
- Coeficiente de Silhouette.
- Pytest para pruebas automatizadas.

**Ejecución:**

Preparar el dataset para el agrupamiento:

```bash
python -m actividad_4.src.prepare_clustering_dataset
```

Entrenar el modelo y generar las agrupaciones:

```bash
python -m actividad_4.src.train_clustering
```

---

## 4. Tecnologías y herramientas

| Tecnología | Utilización |
|---|---|
| Python 3.10 o superior | Lenguaje de programación del proyecto. |
| Pandas | Lectura, preparación y manipulación de datos. |
| NumPy | Operaciones numéricas y generación de datos sintéticos. |
| Scikit-learn | Implementación de modelos de aprendizaje automático. |
| Matplotlib | Generación del mapa de la red de transporte. |
| Pytest | Ejecución de pruebas automatizadas. |
| Joblib | Persistencia de los modelos entrenados. |

---

## 5. Requisitos e instalación

### Requisitos previos

- Python 3.10 o superior.
- pip.
- Git.

### Clonar el repositorio

```bash
git clone <repository-url>
```

Ingresar al directorio del proyecto:

```bash
cd inteligencia_artificial
```

### Crear un entorno virtual

```bash
python -m venv .venv
```

Activar el entorno virtual en Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

En Linux o macOS:

```bash
source .venv/bin/activate
```

### Instalar dependencias

```bash
python -m pip install -r requirements.txt
```

---

## 6. Ejecución de pruebas

El proyecto incluye pruebas automatizadas para verificar el funcionamiento de los diferentes componentes.

Para ejecutar todas las pruebas desde la raíz del repositorio:

```bash
python -m pytest -v
```

También es posible ejecutar las pruebas de cada actividad de manera independiente:

**Actividad 2 – Búsqueda de rutas**

```bash
python -m pytest actividad_2/tests -v
```

**Actividad 3 – Aprendizaje supervisado**

```bash
python -m pytest actividad_3/tests -v
```

**Actividad 4 – Aprendizaje no supervisado**

```bash
python -m pytest actividad_4/tests -v
```

---

## 7. Estructura del proyecto

El repositorio se organiza por actividades para mantener separados los componentes, datos, modelos, pruebas y documentos desarrollados en cada una.

```text
inteligencia_artificial/
│
├── actividad_2/
│   ├── assets/
│   │   └── nexus_metro_map.png
│   ├── map/
│   │   └── nexus_metro_map.py
│   ├── src/
│   │   ├── knowledge_base.py
│   │   ├── route_engine.py
│   │   └── main.py
│   └── tests/
│       └── test_routes.py
│
├── actividad_3/
│   ├── data/
│   ├── docs/
│   │   ├── descripcion_datos.md
│   │   ├── resultados_modelo.md
│   │   └── pruebas.md
│   ├── models/
│   │   └── decision_tree_model.joblib
│   ├── src/
│   │   ├── generate_dataset.py
│   │   ├── train_model.py
│   │   └── predict_congestion.py
│   └── tests/
│       └── test_model.py
│
├── actividad_4/
│   ├── data/
│   ├── docs/
│   │   ├── resultados_agrupamiento.md
│   │   └── pruebas_agrupamiento.md
│   ├── models/
│   │   └── kmeans_model.joblib
│   ├── src/
│   │   ├── prepare_clustering_dataset.py
│   │   └── train_clustering.py
│   └── tests/
│       └── test_clustering.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 8. Documentación

Cada actividad cuenta con documentos que describen su implementación, los datos utilizados, los resultados obtenidos y las pruebas realizadas.

Los documentos se encuentran organizados en los directorios `docs/` de cada actividad.

- **Actividad 2:** documentación del sistema de transporte, su base de conocimiento, el algoritmo de búsqueda y las pruebas realizadas.
- **Actividad 3:** descripción del dataset sintético, resultados del árbol de decisión y pruebas del componente supervisado.
- **Actividad 4:** resultados del agrupamiento K-Means y pruebas del componente no supervisado.