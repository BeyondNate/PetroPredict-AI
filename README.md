# PetroPredict AI

### Sistema de clasificación de eventos operativos en pozos petroleros mediante Machine Learning

**Proyecto Final — Curso de Machine Learning | UPCH 2026-2**

---

## 1. Descripción del proyecto:

PetroPredict AI es un prototipo de inteligencia artificial desarrollado para clasificar eventos operativos en pozos petroleros a partir de variables de presión.

El sistema utiliza algoritmos de Machine Learning supervisado para identificar cinco condiciones operativas, empleando las variables P-PDG y P-TPT del dataset 3W.

El proyecto integra procesamiento de datos, entrenamiento y evaluación de modelos, y una aplicación web desarrollada con Streamlit para realizar predicciones.

## 2. Descripción del problema

Durante la operación de pozos petroleros pueden presentarse diferentes eventos que afectan su comportamiento y productividad.

El análisis de las variables de presión permite obtener información sobre las condiciones operativas. Sin embargo, identificar patrones en grandes cantidades de registros puede requerir tiempo y análisis especializado.

PetroPredict AI propone utilizar Machine Learning como herramienta de apoyo para clasificar registros de presión e identificar posibles eventos operativos.

**Usuarios potenciales:**
- Ingenieros de producción.
- Personal de supervisión de operaciones.
- Estudiantes e investigadores del sector petrolero.

## 3. Objetivo del proyecto

Desarrollar un prototipo de clasificación supervisada que permita identificar eventos operativos en pozos petroleros utilizando variables de presión del dataset 3W y presentar sus resultados mediante una aplicación web.

## 4. Dataset utilizado

Se utilizó el dataset **3W**, que contiene registros relacionados con el comportamiento operativo de pozos petroleros.

Para mantener el proyecto manejable en términos de procesamiento y tiempo, se seleccionó un subconjunto de cinco clases.

| Clase | Evento |
|---|---|
| 0 | Operación normal |
| 1 | Incremento abrupto de BSW |
| 3 | Slugging severo |
| 5 | Pérdida rápida de productividad |
| 6 | Restricción rápida en PCK |

**Características del subconjunto:**
- Registros iniciales: 490,000.
- Clases seleccionadas: 5.
- Variables predictoras: P-PDG y P-TPT.
- Archivos de origen: 89.

### Distribución de registros

| Clase | Registros |
|---|---:|
| 0 | 90,000 |
| 1 | 100,000 |
| 3 | 100,000 |
| 5 | 100,000 |
| 6 | 100,000 |
| **Total** | **490,000** |

## 5. Metodología de Machine Learning

Se desarrolló un flujo de trabajo que comprende las siguientes etapas:

1. Descarga e inspección del dataset 3W.
2. Selección de cinco clases representativas.
3. Análisis exploratorio de datos.
4. Limpieza de valores no disponibles y no válidos.
5. Separación de entrenamiento, validación y prueba.
6. Entrenamiento de modelos de clasificación.
7. Optimización de hiperparámetros.
8. Evaluación y selección del modelo final.
9. Integración del modelo en una aplicación web.

### Variables utilizadas

| Variable | Descripción |
|---|---|
| P-PDG | Presión de fondo de pozo |
| P-TPT | Presión en el árbol de producción submarino |

Los valores de P-PDG iguales o inferiores a cero se trataron como mediciones no disponibles. La imputación se realiza mediante el pipeline entrenado, evitando ajustar el imputador con los datos de prueba.

### División de datos

| Conjunto | Registros |
|---|---:|
| Entrenamiento | 310,000 |
| Validación | 80,000 |
| Prueba | 100,000 |
| **Total** | **490,000** |

La separación se realizó agrupando archivos de origen para evitar que registros del mismo archivo aparezcan en diferentes conjuntos.

## 6. Modelos utilizados

Se evaluaron tres algoritmos supervisados:

- **Logistic Regression:** modelo de referencia.
- **Decision Tree:** modelo basado en reglas de decisión.
- **Random Forest:** conjunto de árboles de decisión.

También se realizó una búsqueda de hiperparámetros mediante RandomizedSearchCV para Decision Tree y Random Forest.

La búsqueda no produjo mejoras respecto a las configuraciones iniciales. Por ello, se seleccionó Decision Tree con profundidad máxima de 12 como modelo final.

## 7. Resultados obtenidos

El modelo final se evaluó utilizando el conjunto de prueba, compuesto por 100,000 registros.

| Métrica | Resultado |
|---|---:|
| Accuracy | 75.76 % |
| F1 Macro | 72.67 % |

### F1-score por clase

| Clase | F1-score |
|---|---:|
| Operación normal (0) | 1.00 |
| Incremento BSW (1) | 0.77 |
| Slugging severo (3) | 0.69 |
| Pérdida de productividad (5) | 0.78 |
| Restricción PCK (6) | 0.39 |

El modelo presenta dificultades para identificar la clase 6, cuyo recall es del 24 %. Esta limitación debe considerarse al interpretar sus predicciones.

## 8. Aplicación web

PetroPredict AI cuenta con una interfaz desarrollada mediante Streamlit.

Sus funcionalidades principales son:

- Ingreso de las presiones P-PDG y P-TPT.
- Posibilidad de indicar que P-PDG no está disponible.
- Clasificación del evento operativo.
- Visualización de las puntuaciones del modelo para las cinco clases.
- Presentación de resultados mediante gráficos y tablas.

La aplicación funciona como un prototipo académico y no sustituye la supervisión de especialistas.

## 9. Tecnologías utilizadas

| Tecnología | Aplicación |
|---|---|
| Python | Lenguaje principal |
| Pandas | Manipulación de datos |
| NumPy | Operaciones numéricas |
| Scikit-learn | Modelos y evaluación |
| PyArrow | Lectura y escritura Parquet |
| Matplotlib | Visualización |
| Seaborn | Gráficos estadísticos |
| Jupyter Notebook | Análisis exploratorio |
| Streamlit | Aplicación web |
| Joblib | Serialización del modelo |
| Git y GitHub | Control de versiones |

## 10. Estructura del proyecto

```text
proyectofinalmachine/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│   ├── impacto_potencial.md
│   └── limitaciones_viabilidad.md
│
├── models/
│   └── final_model.pkl
│
├── notebooks/
│   └── 01_analisis_exploratorio.ipynb
│
├── reports/
│   └── figures/
│
├── src/
│   ├── clean.py
│   ├── preprocess.py
│   ├── split_data.py
│   ├── train.py
│   ├── tune.py
│   ├── evaluate.py
│   └── predict.py
│
├── tests/
│   └── test_predict.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 11. Instalación y ejecución

### Requisitos

- Python.
- Git.
- Visual Studio Code (recomendado).

### Crear entorno virtual

```powershell
python -m venv .venv
```

Activar el entorno:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Instalar dependencias

```powershell
python -m pip install -r requirements.txt
```

### Ejecutar la aplicación

Se requiere disponer del modelo final en `models/final_model.pkl`.

```powershell
python -m streamlit run app/app.py
```

La aplicación estará disponible normalmente en:

```text
http://localhost:8501
```

### Ejecutar las pruebas

```powershell
python -m unittest discover -s tests -v
```

## 12. Validación del sistema

Se realizaron cinco pruebas automatizadas para verificar:

- Predicción con valores válidos.
- Tratamiento de P-PDG no disponible.
- Tratamiento de P-PDG igual a cero.
- Rechazo de valores inválidos de P-TPT.
- Consistencia de las puntuaciones del modelo.

**Resultado: 5 de 5 pruebas superadas.**

## 13. Impacto potencial

El proyecto busca demostrar cómo Machine Learning puede apoyar el análisis de condiciones operativas en pozos petroleros.

Entre sus posibles aplicaciones se encuentran la clasificación inicial de eventos, el análisis de registros de presión y el apoyo a la supervisión de operaciones.

Su impacto real todavía requiere validación con datos adicionales y condiciones de operación reales.

## 14. Limitaciones y mejoras futuras

Las principales limitaciones identificadas son:

- Uso de solamente dos variables predictoras.
- Selección de cinco clases del dataset original.
- Bajo recall en la clase 6.
- Puntuaciones del modelo no calibradas.
- Ausencia de conexión con sensores en tiempo real.

Como mejoras futuras se propone incorporar más variables, probar nuevos modelos, mejorar la identificación de eventos y realizar validaciones con datos independientes.

## 15. Conclusión

PetroPredict AI demuestra la aplicación de técnicas de Machine Learning supervisado para clasificar eventos operativos en pozos petroleros.

El proyecto integra un flujo de procesamiento de datos, entrenamiento y evaluación de modelos, y una aplicación web funcional.

Aunque los resultados muestran oportunidades de mejora, se establece una base técnica para continuar desarrollando herramientas de apoyo al análisis de operaciones petroleras.

---

**PetroPredict AI — Proyecto Final de Machine Learning, UPCH 2026-2.**
