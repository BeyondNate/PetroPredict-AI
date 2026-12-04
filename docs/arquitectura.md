# Arquitectura del sistema — PetroPredict AI

## 1. Descripción general

PetroPredict AI utiliza una arquitectura modular que separa el procesamiento de datos, el entrenamiento de modelos, la evaluación, la predicción y la interfaz web.

El objetivo es facilitar el mantenimiento del proyecto y permitir que cada componente pueda modificarse sin afectar completamente al resto del sistema.

La solución está desarrollada principalmente en Python y utiliza Scikit-learn para los modelos de Machine Learning y Streamlit para la interfaz web.

El proyecto utiliza **aprendizaje supervisado**, específicamente clasificación multiclase, debido a que los registros del dataset cuentan con etiquetas que identifican los eventos operativos. Estas etiquetas permiten entrenar los modelos para reconocer y clasificar nuevas observaciones.

## 2. Arquitectura general

El flujo principal del sistema es el siguiente:

```mermaid
flowchart TD
    A["Dataset 3W"] --> B["Selección y preprocesamiento"]
    B --> C["Análisis y limpieza"]
    C --> D["Separación de datos"]
    D --> E["Entrenamiento supervisado"]
    E --> F["Comparación y optimización"]
    F --> G["Evaluación final"]
    G --> H["Modelo final: Decision Tree"]
    H --> I["models/final_model.pkl"]
    I --> J["src/predict.py"]
    J --> K["app/app.py - Streamlit"]
    K --> L["Clasificación y gráficos"]
```

## 3. Enfoque de aprendizaje automático

### 3.1. Tipo de aprendizaje utilizado

Para desarrollar PetroPredict AI se utilizó aprendizaje supervisado.

Este enfoque consiste en entrenar un modelo utilizando ejemplos que contienen variables predictoras y una etiqueta conocida. Durante el entrenamiento, el algoritmo aprende patrones que relacionan las variables de entrada con las categorías correspondientes.

En nuestro proyecto:

- **Variables de entrada:** P-PDG y P-TPT.
- **Variable objetivo:** `clase_objetivo`.
- **Tipo de tarea:** clasificación multiclase.
- **Número de categorías:** cinco clases.

El modelo aprende a identificar las relaciones entre las mediciones de presión y los eventos operativos registrados en el dataset.

### 3.2. ¿Por qué no utilizamos aprendizaje no supervisado?

No utilizamos aprendizaje no supervisado porque nuestro objetivo no era descubrir agrupaciones desconocidas en los datos, sino aprender a identificar eventos operativos previamente etiquetados.

Por ello, la clasificación supervisada resulta más apropiada para el objetivo planteado.

### 3.3. Algoritmos implementados

Se entrenaron y compararon tres algoritmos:

- **Logistic Regression:** modelo de clasificación utilizado como referencia inicial.
- **Decision Tree:** algoritmo que aprende reglas de decisión y permite interpretar sus predicciones.
- **Random Forest:** método de ensamblado que combina múltiples árboles de decisión.

La comparación permitió analizar el rendimiento de diferentes enfoques de clasificación supervisada.

## 4. Componentes del sistema

### 4.1. Datos

La carpeta `data/` almacena los datos originales y procesados.

- `data/raw/`: contiene el dataset 3W descargado.
- `data/processed/`: almacena el subconjunto seleccionado, los datos limpios y los conjuntos de entrenamiento, validación y prueba.

Se seleccionaron 490,000 registros correspondientes a cinco clases y dos variables predictoras: P-PDG y P-TPT.

### 4.2. Preprocesamiento

El procesamiento de los datos se realiza mediante scripts ubicados en `src/`.

Sus principales responsabilidades son:

- Seleccionar registros de las clases elegidas.
- Analizar la disponibilidad de las variables.
- Tratar mediciones no válidas.
- Preparar los datos para el entrenamiento.
- Separar los conjuntos de entrenamiento, validación y prueba.

Los valores no disponibles de P-PDG se conservan para que puedan ser tratados posteriormente mediante imputación.

### 4.3. Entrenamiento de modelos

El archivo `src/train.py` implementa el entrenamiento y comparación de tres algoritmos:

- Logistic Regression.
- Decision Tree.
- Random Forest.

Los modelos utilizan un pipeline de Scikit-learn que incorpora imputación por mediana. Para Logistic Regression también se utiliza StandardScaler.

La comparación se realiza mediante Accuracy, F1 Macro y F1 Weighted, utilizando los conjuntos de entrenamiento y validación.

Los modelos entrenados se almacenan en la carpeta `models/`.

### 4.4. Evaluación final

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

### 4.5. Módulo de predicción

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

### 4.6. Aplicación web

La interfaz se encuentra en `app/app.py` y utiliza Streamlit.

Permite que el usuario introduzca las presiones del pozo, indique si P-PDG está disponible y ejecute una predicción.

Los resultados se presentan mediante indicadores, gráficos y tablas.

La aplicación utiliza el módulo `src/predict.py`, evitando duplicar la lógica de clasificación.

## 5. Tecnologías utilizadas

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

## 6. Flujo de funcionamiento de una predicción

El proceso de predicción sigue estas etapas:

1. El usuario ingresa P-PDG y P-TPT en la aplicación.
2. Streamlit envía los valores al módulo de predicción.
3. El módulo verifica que los valores sean válidos.
4. Los valores se organizan en un DataFrame.
5. La función `cargar_modelo()` obtiene el modelo previamente entrenado.
6. El pipeline aplica la imputación por mediana cuando corresponde.
7. El Decision Tree genera la clasificación.
8. Se obtienen las puntuaciones correspondientes a las cinco clases.
9. La aplicación presenta el evento identificado y sus resultados.

## 7. Resultados de la arquitectura implementada

La arquitectura permite ejecutar el proceso completo desde el análisis de datos hasta la predicción mediante una interfaz web.

El modelo final obtuvo los siguientes resultados en el conjunto de prueba:

| Métrica | Resultado |
|---|---:|
| Accuracy | 75.76 % |
| F1 Macro | 72.67 % |

Además, se implementaron cinco pruebas automatizadas para verificar el comportamiento del módulo de predicción, todas ellas satisfactorias.

## 8. Consideraciones y limitaciones técnicas

La solución presenta algunas limitaciones:

- Utiliza solamente dos variables predictoras.
- El modelo trabaja con cinco clases seleccionadas.
- No existe conexión con sensores en tiempo real.
- Las puntuaciones del modelo no están calibradas.
- El rendimiento varía según el evento identificado.

La arquitectura permite incorporar nuevas variables, modelos y funcionalidades en futuras versiones.

## 9. Optimización y selección del modelo

Durante el desarrollo se evaluaron diferentes algoritmos de clasificación: Logistic Regression, Decision Tree y Random Forest.

Posteriormente, se realizó una búsqueda de hiperparámetros utilizando RandomizedSearchCV y validación cruzada mediante StratifiedGroupKFold.

Se probaron diferentes configuraciones relacionadas con la profundidad de los árboles, el número de estimadores y el tamaño mínimo de las muestras por nodo y hoja.

La métrica utilizada para orientar la búsqueda fue F1 Macro.

Para la evaluación final se seleccionó Decision Tree con una profundidad máxima de 12, imputación por mediana y semilla aleatoria de 42.

Aunque Random Forest optimizado obtuvo mejores resultados durante la validación, se seleccionó el Decision Tree inicial considerando su rendimiento en la comparación original, su menor complejidad y su facilidad de interpretación.

Esta decisión permitió mantener un equilibrio entre rendimiento predictivo, interpretabilidad y facilidad de integración en la aplicación.

## 10. Desafíos técnicos y soluciones implementadas

Durante el desarrollo se identificaron diferentes dificultades:

- **Valores faltantes:** se encontraron mediciones no disponibles en P-PDG. Se utilizó imputación por mediana dentro del pipeline.
- **Disponibilidad desigual:** se analizaron las variables del dataset 3W para seleccionar aquellas con mayor disponibilidad conjunta.
- **Separación de datos:** se agruparon los registros por archivo de origen para evitar compartir archivos entre entrenamiento, validación y prueba.
- **Diferencias entre eventos:** se analizaron métricas individuales y matrices de confusión para identificar las clases con menor rendimiento.
- **Integración del modelo:** se separó la lógica de predicción de la interfaz web para facilitar el mantenimiento y las pruebas.

También se identificó como desafío el rendimiento desigual entre las clases. El análisis del recall permitió observar que la clase 6 presenta dificultades de detección. Por ello, se considera necesario incorporar más variables y explorar nuevas estrategias de clasificación en futuras versiones.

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

## 12. Conclusión

PetroPredict AI cuenta con una arquitectura modular que integra procesamiento de datos, aprendizaje supervisado, evaluación de modelos y desarrollo web.

La separación de responsabilidades facilita comprender el funcionamiento del sistema, identificar posibles errores y ampliar sus funcionalidades.

El uso de clasificación supervisada permitió entrenar modelos a partir de registros previamente etiquetados para identificar cinco condiciones operativas.

Aunque todavía requiere mejoras antes de una posible aplicación industrial, la arquitectura implementada permite demostrar el funcionamiento de un prototipo de clasificación de eventos operativos en pozos petroleros.