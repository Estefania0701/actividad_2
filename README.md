# Actividad 2 - NEXUS Metro - Buscador Inteligente de Rutas

## Estefanía Aguas Sánchez - Inteligencia Artificial - Ingeniería en Ciencia de Datos

## Descripción

NEXUS Metro es un sistema ficticio de transporte masivo ubicado en Nova City.

Este proyecto implementa un buscador inteligente de rutas utilizando una base de conocimiento basada en reglas lógicas y el algoritmo de Dijkstra para encontrar el camino más corto.

El sistema encuentra la ruta con el menor tiempo estimado de viaje, considerando las conexiones entre estaciones y el costo de tiempo asociado a los transbordos.

Adicionalmente, a modo de aprendizaje personal, el proyecto incluye un script (`map/nexus_metro_map.py`) para la generación de la imagen con el mapa del sistema de transporte, usando **Matplotlib** y **NumPy**, que queda almacenada en `assets/nexus_metro_map.png` . Cabe resaltar que este componente no hace parte del funcionamiento del algoritmo de búsqueda y fue desarrollado únicamente para ayudar en la comprensión del sistema de transporte a partir de su representación visual.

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

    cd actividad_2

Crear un entorno virtual:

    python -m venv .venv

Activarlo en Windows PowerShell:

    .\.venv\Scripts\Activate.ps1

Instalar dependencias:

    python -m pip install -r requirements.txt

## Ejecución

Ejecutar la aplicación desde la raíz del proyecto:

    python -m src.main

Ingrese las estaciones de origen y destino cuando el sistema se lo solicite.

Para entrenar y evaluar el modelo supervisado de clasificación de congestión:

    python -m src.train_model

Para ejecutar el predictor interactivo de congestión en consola (permite ingresar observaciones en bucle para probar el modelo en acción):

    python -m src.predict_congestion

De forma opcional, para visualizar y generar el mapa del sistema:

    python -m map.nexus_metro_map

## Ejecución de pruebas

Ejecutar:

    python -m pytest -v

## Estructura del proyecto

- map/nexus_metro_map.py: Script para generar y visualizar el mapa (Matplotlib y NumPy).
- src/knowledge_base.py: Base de conocimiento y reglas lógicas.
- src/route_engine.py: Construcción del grafo y algoritmo de búsqueda de rutas.
- src/main.py: Interfaz de usuario por consola.
- src/train_model.py: Entrenamiento y evaluación del modelo supervisado de congestión.
- src/predict_congestion.py: Script interactivo por consola para predecir el nivel de congestión.
- tests/test_routes.py: Pruebas automatizadas de búsqueda de rutas.
- tests/test_model.py: Pruebas automatizadas del modelo supervisado.
- docs/resultados_modelo.md: Documentación de resultados y limitaciones del modelo.
- assets/nexus_metro_map.png: Mapa del sistema de transporte.

## Algoritmo

El proyecto utiliza el algoritmo de Dijkstra para encontrar la ruta de menor costo.

El costo total incluye el tiempo de viaje entre estaciones consecutivas y el tiempo adicional correspondiente a los transbordos.
