# Limitaciones y viabilidad de PetroPredict AI

## 1. Limitaciones del modelo

El modelo desarrollado presenta algunas limitaciones que deben considerarse al interpretar sus resultados:

- Utiliza solamente dos variables de entrada: P-PDG y P-TPT.
- Trabaja con cinco clases seleccionadas del dataset 3W, por lo que no representa todos los eventos disponibles.
- El desempeño varía dependiendo del tipo de evento.
- La clase 6 (Restricción rápida en PCK) presenta dificultades para identificar todos sus casos.
- Los datos utilizados pertenecen a un dataset de investigación y no representan necesariamente todas las condiciones reales de operación.

Además, el proyecto utiliza aprendizaje supervisado, por lo que el entrenamiento depende de las etiquetas disponibles en los registros. La calidad y representatividad de estas etiquetas influyen en la capacidad del modelo para reconocer correctamente los eventos.

## 2. Resultados y desempeño

En la evaluación realizada con el conjunto de prueba se obtuvieron los siguientes resultados:

| Métrica | Resultado |
|---|---:|
| Accuracy | 75.76 % |
| F1 Macro | 72.67 % |

El análisis individual de las clases permite identificar diferencias importantes en el rendimiento:

| Clase | Evento | Recall |
|---|---|---:|
| 0 | Operación normal | 100 % |
| 1 | Incremento abrupto de BSW | 95 % |
| 3 | Slugging severo | 60 % |
| 5 | Pérdida rápida de productividad | 99 % |
| 6 | Restricción rápida en PCK | 24 % |

Una limitación importante se observa en la clase 6, cuyo recall fue de 24 %. Esto significa que el modelo no logra identificar una proporción considerable de los casos pertenecientes a este evento.

Esta situación representa un riesgo si el sistema se utilizara para apoyar la identificación de condiciones operativas, ya que algunos eventos podrían pasar desapercibidos.

Por esta razón, las predicciones deben considerarse resultados experimentales y no diagnósticos definitivos.

## 3. Limitaciones de la aplicación

La aplicación web desarrollada con Streamlit presenta las siguientes limitaciones:

- Utiliza un modelo previamente entrenado y almacenado mediante Joblib.
- Las predicciones dependen únicamente de las dos variables disponibles.
- No existe conexión con sensores o sistemas de monitoreo en tiempo real.
- Las puntuaciones del modelo no están calibradas como probabilidades reales.
- La aplicación no reemplaza la supervisión de especialistas.
- No cuenta con un sistema de actualización automática del modelo.

La aplicación funciona como una interfaz de demostración que permite introducir valores de presión y obtener una clasificación mediante el modelo entrenado.

Por lo tanto, su alcance actual está limitado a la experimentación y demostración académica.

## 4. Viabilidad técnica

El proyecto demuestra viabilidad técnica como prototipo académico, debido a que integra diferentes componentes de un sistema de Machine Learning:

- Un conjunto de datos petroleros en formato Parquet.
- Procesamiento y limpieza de datos con Python.
- Entrenamiento de modelos de clasificación supervisada mediante Scikit-learn.
- Comparación y optimización de algoritmos.
- Evaluación mediante métricas de Machine Learning.
- Guardado y carga del modelo mediante Joblib.
- Una aplicación web desarrollada con Streamlit.
- Pruebas automatizadas del módulo de predicción.

La arquitectura modular permite modificar los componentes de procesamiento, entrenamiento y predicción sin reconstruir completamente el sistema.

Además, el despliegue mediante Streamlit Community Cloud permite acceder a la aplicación desde un navegador web.

Estos elementos demuestran que el prototipo es técnicamente funcional y que puede servir como base para futuras mejoras.

## 5. Viabilidad operativa y riesgos

Aunque el proyecto funciona como prototipo académico, todavía existen aspectos que deben evaluarse antes de considerar su utilización en operaciones petroleras reales.

Entre los principales riesgos se encuentran:

- **Identificación incorrecta de eventos:** algunas condiciones operativas podrían clasificarse equivocadamente.
- **Eventos no detectados:** el bajo recall de la clase 6 representa una limitación importante.
- **Información insuficiente:** utilizar solamente dos variables puede impedir que el modelo identifique patrones que requieren otras mediciones.
- **Diferencias operativas:** el comportamiento de los pozos reales podría variar respecto a los registros utilizados durante el entrenamiento.
- **Dependencia de los datos:** las predicciones están condicionadas por la calidad y disponibilidad de las mediciones ingresadas.

Por estas razones, cualquier futura aplicación operativa requeriría validación con especialistas y pruebas adicionales utilizando información independiente.

## 6. Mejoras futuras

Para mejorar el rendimiento y ampliar las posibilidades de utilización de PetroPredict AI se proponen las siguientes acciones:

### 6.1. Mejoras del modelo

- Incorporar más variables operativas de los pozos petroleros.
- Evaluar otros algoritmos de clasificación.
- Mejorar la identificación de las clases con menor recall.
- Experimentar con técnicas de balanceo de clases cuando corresponda.
- Evaluar estrategias de calibración de las puntuaciones del modelo.

### 6.2. Mejoras en los datos

- Ampliar la cantidad de variables disponibles.
- Evaluar registros de diferentes condiciones operativas.
- Realizar pruebas con datos independientes.
- Verificar la calidad y consistencia de las etiquetas.

### 6.3. Mejoras de la aplicación

- Explorar una futura integración con sistemas de monitoreo.
- Incorporar nuevas variables de entrada.
- Mejorar la visualización de los resultados.
- Implementar mecanismos para registrar y analizar predicciones.
- Facilitar la actualización del modelo cuando se disponga de nuevos datos validados.

Estas mejoras permitirían ampliar las capacidades del prototipo y evaluar su posible adaptación a escenarios más cercanos a las necesidades de la industria.

## 7. Conclusión

PetroPredict AI es técnicamente viable como prototipo académico de clasificación de eventos operativos en pozos petroleros.

El proyecto demuestra que es posible integrar aprendizaje supervisado, procesamiento de datos, evaluación de modelos y desarrollo de una aplicación web para analizar variables de presión e identificar diferentes condiciones operativas.

Sin embargo, el desempeño actual y las limitaciones identificadas indican que se necesitan mejoras y validaciones adicionales antes de considerar su utilización en operaciones petroleras reales.

En particular, resulta prioritario mejorar la identificación de la clase 6, incorporar más variables y evaluar el comportamiento del modelo con datos independientes.

De esta manera, PetroPredict AI constituye una base tecnológica y académica para futuras investigaciones y desarrollos de herramientas de apoyo al análisis de operaciones petroleras.