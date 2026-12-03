
# Limitaciones y viabilidad de PetroPredict AI

## 1. Limitaciones del modelo

El modelo presenta algunas limitaciones que deben considerarse:

- Utiliza solamente dos variables de entrada: P-PDG y P-TPT.
- Trabaja con cinco clases seleccionadas del dataset 3W, por lo que no representa todos los eventos disponibles.
- El desempeño varía dependiendo del tipo de evento.
- La clase 6 (Restricción rápida en PCK) presenta dificultades para identificar todos sus casos.
- Los datos utilizados pertenecen a un dataset de investigación y no representan necesariamente todas las condiciones reales de operación.

## 2. Resultados y desempeño

En la evaluación realizada con el conjunto de prueba se obtuvieron los siguientes resultados:

| Métrica | Resultado |
|---|---:|
| Accuracy | 75.76 % |
| F1 Macro | 72.67 % |

Una limitación importante se observa en la clase 6, cuyo recall fue de 24 %. Esto significa que el modelo no logra identificar una proporción considerable de los casos pertenecientes a este evento.

Por esta razón, sus predicciones deben considerarse resultados experimentales y no diagnósticos definitivos.

## 3. Limitaciones de la aplicación

- La aplicación utiliza un modelo previamente entrenado.
- Las predicciones dependen únicamente de las dos variables disponibles.
- No existe conexión con sensores o sistemas de monitoreo en tiempo real.
- Las puntuaciones del modelo no están calibradas como probabilidades reales.
- La aplicación no reemplaza la supervisión de especialistas.

## 4. Viabilidad técnica

El proyecto demuestra viabilidad técnica como prototipo académico, debido a que integra:

- Un conjunto de datos petroleros en formato Parquet.
- Procesamiento y limpieza de datos con Python.
- Modelos de clasificación mediante Scikit-learn.
- Evaluación mediante métricas de Machine Learning.
- Una aplicación web desarrollada con Streamlit.

La arquitectura permite realizar pruebas y futuras mejoras sin reconstruir completamente el sistema.

## 5. Mejoras futuras

Para mejorar el proyecto se proponen las siguientes acciones:

- Incorporar más variables de los pozos petroleros.
- Evaluar otros algoritmos de clasificación.
- Mejorar la identificación de las clases con menor recall.
- Ampliar las pruebas con datos independientes.
- Calibrar las puntuaciones de confianza.
- Explorar una futura integración con sistemas de monitoreo.

## 6. Conclusión

PetroPredict AI es técnicamente viable como prototipo académico de clasificación de eventos operativos en pozos petroleros.

Los resultados demuestran que Machine Learning puede utilizarse para analizar variables de presión e identificar diferentes condiciones operativas.

Sin embargo, el desempeño actual y las limitaciones identificadas indican que se necesitan mejoras y validaciones adicionales antes de considerar su utilización en operaciones petroleras reales.
