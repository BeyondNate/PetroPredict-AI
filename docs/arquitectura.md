# Arquitectura del sistema — PetroPredict AI

## 1. Descripción general

PetroPredict AI utiliza una arquitectura modular que separa el procesamiento de datos, el entrenamiento de modelos, la evaluación, la predicción y la interfaz web.

El objetivo es facilitar el mantenimiento del proyecto y permitir que cada componente pueda modificarse sin afectar completamente al resto del sistema.

La solución está desarrollada principalmente en Python y utiliza Scikit-learn para los modelos de Machine Learning y Streamlit para la interfaz web.

## 2. Arquitectura general

El flujo principal del sistema es el siguiente:

```mermaid
flowchart TD
    A["Dataset 3W"] --> B["Selección y preprocesamiento"]
    B --> C["Análisis y limpieza"]
    C --> D["Separación de datos"]
    D --> E["Entrenamiento de modelos"]
    E --> F["Comparación y optimización"]
    F --> G["Evaluación final"]
    G --> H["Modelo final: Decision Tree"]
    H --> I["models/final_model.pkl"]
    I --> J["src/predict.py"]
    J --> K["app/app.py - Streamlit"]
    K --> L["Clasificación y gráficos"]
```

## 3. Componentes del sistema

### 3.1. Datos

La carpeta `data/` almacena los datos originales y procesados.

- `data/raw/`: contiene el dataset 3W descargado.
- `data/processed/`: almacena el subconjunto seleccionado, los datos limpios y los conjuntos de entrenamiento, validación y prueba.

Se seleccionaron 490,000 registros correspondientes a cinco clases y dos variables predictoras: P-PDG y P-TPT.

### 3.2. Preprocesamiento

El procesamiento de los datos se realiza mediante scripts ubicados en `src/`.

Sus principales responsabilidades son:

- Seleccionar registros de las clases elegidas.
- Analizar la disponibilidad de las variables.
- Tratar mediciones no válidas.
- Preparar los datos para el entrenamiento.
- Separar los conjuntos de entrenamiento, validación y prueba.

Los valores no disponibles de P-PDG se conservan para que puedan ser tratados posteriormente mediante imputación.

### 3.3. Entrenamiento de modelos

El archivo `src/train.py` implementa el entrenamiento y comparación de tres algoritmos:

- Logistic Regression.
- Decision Tree.
- Random Forest.

Los modelos utilizan un pipeline de Scikit-learn que incorpora imputación por mediana. Para Logistic Regression también se utiliza StandardScaler.

La comparación se realiza mediante Accuracy, F1 Macro y F1 Weighted, utilizando los conjuntos de entrenamiento y validación.

Los modelos entrenados se almacenan en la carpeta `models/`.

### 3.4. Evaluación final

El archivo `src/evaluate.py` implementa la evaluación final.

Primero combina los conjuntos de entrenamiento y validación para construir el conjunto de desarrollo.

Posteriormente verifica que los archivos de origen no estén compartidos con el conjunto de prueba.

El modelo final utiliza:

- Algoritmo: Decision Tree.
- Profundidad máxima: 12.
- Imputación: mediana.
- Semilla aleatoria: 42.

El modelo se entrena con los datos de desarrollo y se evalúa con los 100,000 registros del conjunto de prueba.

Los resultados se almacenan en `reports/`, incluyendo la matriz de confusión y el reporte de clasificación.

El modelo final se guarda en:

`models/final_model.pkl`

### 3.5. Módulo de predicción

El archivo `src/predict.py` contiene las funciones encargadas de utilizar el modelo entrenado.

Sus principales funciones son:

- `cargar_modelo()`: carga el modelo final desde la carpeta models.
- `predecir_evento()`: recibe las variables P-PDG y P-TPT, valida los valores y genera la clasificación.

El módulo devuelve:

- Clase identificada.
- Nombre del evento.
- Puntuación del modelo.
- Puntuaciones correspondientes a las cinco clases.
- Valores de presión utilizados.

Cuando P-PDG no está disponible o es menor o igual a cero, se representa como un valor faltante y el pipeline aplica la imputación aprendida durante el entrenamiento.

### 3.6. Aplicación web

La interfaz se encuentra en `app/app.py` y utiliza Streamlit.

Permite que el usuario introduzca las presiones del pozo, indique si P-PDG está disponible y ejecute una predicción.

Los resultados se presentan mediante indicadores, gráficos y tablas.

La aplicación utiliza el módulo `src/predict.py`, evitando duplicar la lógica de clasificación.

## 4. Tecnologías utilizadas

| Tecnología | Función |
|---|---|
| Python | Desarrollo general |
| Pandas | Procesamiento de datos |
| NumPy | Operaciones numéricas |
| Scikit-learn | Entrenamiento y evaluación |
| PyArrow | Archivos Parquet |
| Joblib | Guardado y carga de modelos |
| Streamlit | Interfaz web |
| Matplotlib | Visualización |
| Seaborn | Análisis gráfico |
| Git | Control de versiones |
| GitHub | Repositorio del proyecto |

## 5. Flujo de funcionamiento de una predicción

El proceso de predicción sigue estas etapas:

1. El usuario ingresa P-PDG y P-TPT en la aplicación.
2. Streamlit envía los valores al módulo de predicción.
3. El módulo verifica que los valores sean válidos.
4. Los valores se organizan en un DataFrame.
5. El pipeline carga el modelo y realiza la imputación cuando es necesario.
6. El Decision Tree genera la clasificación.
7. Se obtienen las puntuaciones correspondientes a las cinco clases.
8. La aplicación presenta el evento identificado y sus resultados.

## 6. Resultados de la arquitectura implementada

La arquitectura permite ejecutar el proceso completo desde el análisis de datos hasta la predicción mediante una interfaz web.

El modelo final obtuvo los siguientes resultados en el conjunto de prueba:

| Métrica | Resultado |
|---|---:|
| Accuracy | 75.76 % |
| F1 Macro | 72.67 % |

Además, se implementaron cinco pruebas automatizadas para verificar el comportamiento del módulo de predicción, todas ellas satisfactorias.

## 7. Consideraciones y limitaciones técnicas

La solución presenta algunas limitaciones:

- Utiliza solamente dos variables predictoras.
- El modelo trabaja con cinco clases seleccionadas.
- No existe conexión con sensores en tiempo real.
- Las puntuaciones del modelo no están calibradas.
- El rendimiento varía según el evento identificado.

La arquitectura permite incorporar nuevas variables, modelos y funcionalidades en futuras versiones.

## 8. Viabilidad técnica

El proyecto demuestra viabilidad técnica como prototipo académico porque integra las etapas principales de un sistema de Machine Learning:

- Adquisición y preparación de datos.
- Entrenamiento de modelos.
- Evaluación mediante métricas.
- Serialización del modelo.
- Integración con una aplicación web.
- Pruebas automatizadas.

La separación por módulos facilita su mantenimiento y permite realizar mejoras sin reconstruir todo el proyecto.

## 9. Optimización y selección del modelo

Durante el desarrollo se evaluaron diferentes algoritmos de clasificación: Logistic Regression, Decision Tree y Random Forest.

Posteriormente, se realizó una búsqueda de hiperparámetros utilizando RandomizedSearchCV y validación cruzada mediante StratifiedGroupKFold.

Se probaron diferentes configuraciones relacionadas con la profundidad de los árboles, el número de estimadores y el tamaño mínimo de las muestras por nodo y hoja.

La métrica utilizada para orientar la búsqueda fue F1 Macro.

Para la evaluación final se seleccionó Decision Tree con una profundidad máxima de 12, imputación por mediana y semilla aleatoria de 42.

La selección consideró los resultados de la comparación inicial y la facilidad de interpretación del modelo.

## 10. Desafíos técnicos y soluciones implementadas

Durante el desarrollo se identificaron diferentes dificultades:

- **Valores faltantes:** se encontraron mediciones no disponibles en P-PDG. Se utilizó imputación por mediana dentro del pipeline.
- **Disponibilidad desigual:** se analizaron las variables del dataset 3W para seleccionar aquellas con mayor disponibilidad conjunta.
- **Separación de datos:** se agruparon los registros por archivo de origen para evitar compartir archivos entre entrenamiento, validación y prueba.
- **Diferencias entre eventos:** se analizaron métricas individuales y matrices de confusión para identificar las clases con menor rendimiento.
- **Integración del modelo:** se separó la lógica de predicción de la interfaz web para facilitar el mantenimiento y las pruebas.

## 11. Escenario de utilización del producto

PetroPredict AI está diseñado como una herramienta experimental de apoyo para el análisis de condiciones operativas en pozos petroleros.

Un posible escenario de utilización sería:

1. El usuario ingresa los valores de presión P-PDG y P-TPT.
2. La aplicación verifica que los datos sean válidos.
3. El modelo procesa las variables y realiza la clasificación.
4. El sistema presenta el evento identificado y las puntuaciones de las cinco clases.
5. El usuario utiliza esta información como referencia inicial para continuar con el análisis técnico.

La aplicación puede servir como herramienta educativa y de demostración para explorar el uso de Machine Learning en operaciones petroleras.

No está diseñada para realizar diagnósticos autónomos ni sustituir la supervisión de especialistas.

## 9. Conclusión

PetroPredict AI cuenta con una arquitectura modular que integra procesamiento de datos, Machine Learning y desarrollo web.

La separación de responsabilidades facilita comprender el funcionamiento del sistema, identificar posibles errores y ampliar sus funcionalidades.

Aunque todavía requiere mejoras antes de una posible aplicación industrial, la arquitectura implementada permite demostrar el funcionamiento de un prototipo de clasificación de eventos operativos en pozos petroleros.