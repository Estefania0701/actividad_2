# NEXUS Metro - Inteligencia Artificial

## Estefanía Aguas Sánchez - Inteligencia Artificial - Ingeniería en Ciencia de Datos

## Descripción

NEXUS Metro es un sistema ficticio de transporte masivo ubicado en Nova City.

Este proyecto implementa un buscador inteligente de rutas utilizando una base de conocimiento basada en reglas lógicas y el algoritmo de Dijkstra para encontrar el camino más corto.

El sistema encuentra la ruta con el menor tiempo estimado de viaje, considerando las conexiones entre estaciones y el costo de tiempo asociado a los transbordos.

Adicionalmente, a modo de aprendizaje personal, el proyecto incluye un script (`actividad_2/map/nexus_metro_map.py`) para la generación de la imagen con el mapa del sistema de transporte, usando **Matplotlib** y **NumPy**, que queda almacenada en `actividad_2/assets/nexus_metro_map.png` . Cabe resaltar que este componente no hace parte del funcionamiento del algoritmo de búsqueda y fue desarrollado únicamente para ayudar en la comprensión del sistema de transporte a partir de su representación visual.

## Características

- Tres líneas de metro ficticias.
- Cuatro estaciones de transbordo.
- Representación mediante grafo ponderado.
- Reglas lógicas para las conexiones entre estaciones.
- Algoritmo de Dijkstra para la ruta más corta.
- Cálculo de tiempos de viaje y transbordo.
- Pruebas automatizadas con pytest.

## Requisitos

- Python 3.10 o superior.
- pip.

## Instalación

Clonar el repositorio:

    git clone <repository-url>

Ingresar al directorio del proyecto:

    cd inteligencia_artificial

Crear un entorno virtual:

    python -m venv .venv

Activarlo en Windows PowerShell:

    .\.venv\Scripts\Activate.ps1

Instalar dependencias:

    python -m pip install -r requirements.txt

## Ejecución

Ejecutar la aplicación del buscador inteligente de rutas (Actividad 2) desde la raíz del proyecto:

    python -m actividad_2.src.main

Ingrese las estaciones de origen y destino cuando el sistema se lo solicite.

Para generar el dataset sintético de la Actividad 3 (aprendizaje supervisado):

    python -m actividad_3.src.generate_dataset

Para entrenar y evaluar el modelo supervisado de clasificación de congestión (Actividad 3):

    python -m actividad_3.src.train_model

Para ejecutar el predictor interactivo de congestión en consola (permite ingresar observaciones en bucle para probar el modelo en acción):

    python -m actividad_3.src.predict_congestion

Para preparar el dataset sintético de la Actividad 4 (aprendizaje no supervisado):

    python -m actividad_4.src.prepare_clustering_dataset

Para entrenar el modelo de agrupamiento K-Means y generar los clusters (Actividad 4):

    python -m actividad_4.src.train_clustering

De forma opcional, para visualizar y generar el mapa del sistema (Actividad 2):

    python -m actividad_2.map.nexus_metro_map

## Ejecución de pruebas

Ejecutar todas las pruebas desde la raíz del proyecto:

    python -m pytest -v

Para ejecutar únicamente las pruebas de la Actividad 2:

    python -m pytest actividad_2/tests -v

Para ejecutar únicamente las pruebas de la Actividad 3:

    python -m pytest actividad_3/tests -v

Para ejecutar únicamente las pruebas de la Actividad 4:

    python -m pytest actividad_4/tests -v

## Estructura del proyecto

- actividad_2/map/nexus_metro_map.py: Script para generar y visualizar el mapa (Matplotlib y NumPy).
- actividad_2/src/knowledge_base.py: Base de conocimiento y reglas lógicas.
- actividad_2/src/route_engine.py: Construcción del grafo y algoritmo de búsqueda de rutas.
- actividad_2/src/main.py: Interfaz de usuario por consola.
- actividad_2/tests/test_routes.py: Pruebas automatizadas de búsqueda de rutas.
- actividad_2/assets/nexus_metro_map.png: Mapa del sistema de transporte.
- actividad_3/data/: Datasets sintéticos de congestión (`nexus_metro_dataset.csv`, `nexus_metro_train.csv`, `nexus_metro_test.csv`).
- actividad_3/docs/descripcion_datos.md: Descripción del dataset sintético y reglas de simulación.
- actividad_3/docs/resultados_modelo.md: Documentación de resultados y limitaciones del modelo supervisado.
- actividad_3/models/decision_tree_model.joblib: Modelo de árbol de decisión entrenado.
- actividad_3/src/generate_dataset.py: Generación del dataset sintético de congestión.
- actividad_3/src/train_model.py: Entrenamiento y evaluación del modelo supervisado de congestión.
- actividad_3/src/predict_congestion.py: Script interactivo por consola para predecir el nivel de congestión.
- actividad_3/tests/test_model.py: Pruebas automatizadas del modelo supervisado.
- actividad_4/data/: Datasets sintéticos de agrupamiento (`nexus_metro_clustering_dataset.csv`, `nexus_metro_clustered.csv`).
- actividad_4/docs/resultados_agrupamiento.md: Documentación del enfoque no supervisado, resultados y limitaciones.
- actividad_4/models/kmeans_model.joblib: Pipeline entrenado con preprocesamiento y modelo K-Means.
- actividad_4/src/prepare_clustering_dataset.py: Generación del dataset sintético para agrupamiento.
- actividad_4/src/train_clustering.py: Entrenamiento, selección de K mediante Silhouette y asignación de grupos.
- actividad_4/tests/test_clustering.py: Pruebas automatizadas del modelo de agrupamiento.

## Algoritmo

El proyecto utiliza el algoritmo de Dijkstra para encontrar la ruta de menor costo.

El costo total incluye el tiempo de viaje entre estaciones consecutivas y el tiempo adicional correspondiente a los transbordos.
