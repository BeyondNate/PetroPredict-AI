# PETROPREDICT AI
## Sistema de clasificación de eventos operativos en pozos petroleros mediante Machine Learning

**Universidad Peruana Cayetano Heredia (UPCH)**  
**Curso:** Machine Learning  
**Periodo:** 2026-2  
**Proyecto Final Grupal**

---

# 1. Introducción

La industria petrolera utiliza diferentes instrumentos y sistemas de medición para supervisar las condiciones operativas de los pozos. Entre las variables más importantes se encuentran las presiones, temperaturas y caudales, que permiten analizar el comportamiento de los sistemas de producción.

La aparición de eventos anormales puede afectar la productividad y las condiciones de operación de los pozos. Por ello, contar con herramientas que faciliten el análisis de los registros operativos representa una oportunidad para aplicar técnicas de inteligencia artificial.

En este contexto se desarrolla PetroPredict AI, un prototipo de Machine Learning orientado a clasificar eventos operativos en pozos petroleros utilizando variables de presión del dataset 3W.

El proyecto integra técnicas de procesamiento de datos, aprendizaje supervisado, evaluación de modelos y desarrollo de una aplicación web para presentar predicciones.

# 2. Descripción del problema

El problema abordado consiste en identificar diferentes condiciones operativas de los pozos petroleros a partir de sus registros de presión.

El análisis manual de grandes cantidades de registros puede requerir tiempo y conocimientos especializados. El Machine Learning permite identificar patrones presentes en los datos y utilizarlos para clasificar nuevas observaciones.

PetroPredict AI busca demostrar cómo un modelo de clasificación puede apoyar este proceso mediante la identificación de cinco condiciones:

- Operación normal.
- Incremento abrupto de BSW.
- Slugging severo.
- Pérdida rápida de productividad.
- Restricción rápida en PCK.

Los usuarios potenciales son ingenieros de producción, personal de supervisión e investigadores interesados en el análisis de datos petroleros.

La solución se plantea como una herramienta experimental de apoyo, no como un sistema que sustituya la evaluación de especialistas.

# 3. Objetivos

## 3.1. Objetivo general

Desarrollar un prototipo basado en Machine Learning que permita clasificar eventos operativos en pozos petroleros utilizando variables de presión del dataset 3W y presentar los resultados mediante una aplicación web.

## 3.2. Objetivos específicos

- Explorar y analizar los registros del dataset 3W.
- Seleccionar un subconjunto representativo de datos.
- Realizar limpieza y preparación de las variables.
- Entrenar diferentes modelos de clasificación supervisada.
- Comparar los resultados mediante métricas de evaluación.
- Optimizar los modelos seleccionados.
- Integrar el modelo final en una aplicación web.
- Evaluar el funcionamiento y las limitaciones del sistema.

# 4. Dataset y preparación de datos

Para el desarrollo del proyecto se utilizó el dataset 3W, que contiene registros relacionados con eventos operativos en pozos petroleros.

Debido al tamaño del conjunto original, se decidió trabajar con cinco clases representativas para reducir el coste computacional y facilitar el desarrollo.

## 4.1. Clases seleccionadas

| Clase | Evento | Registros |
|---|---|---:|
| 0 | Operación normal | 90,000 |
| 1 | Incremento abrupto de BSW | 100,000 |
| 3 | Slugging severo | 100,000 |
| 5 | Pérdida rápida de productividad | 100,000 |
| 6 | Restricción rápida en PCK | 100,000 |
| **Total** | | **490,000** |

## 4.2. Variables predictoras

Se seleccionaron dos variables:

- **P-PDG:** presión de fondo de pozo.
- **P-TPT:** presión medida en el transductor de presión y temperatura del árbol de producción submarino.

La selección se realizó considerando la disponibilidad conjunta de ambas variables en las clases elegidas.

## 4.3. Limpieza y transformación

Durante el análisis se identificaron valores faltantes y mediciones no válidas.

Los valores de P-PDG iguales o inferiores a cero fueron tratados como mediciones no disponibles. También se verificaron los valores infinitos.

Los registros no se eliminaron por tener una medición faltante. La imputación se realiza dentro del flujo de procesamiento del modelo, utilizando los datos de entrenamiento.

## 4.4. División de los datos

Se utilizaron tres conjuntos:

| Conjunto | Registros |
|---|---:|
| Entrenamiento | 310,000 |
| Validación | 80,000 |
| Prueba | 100,000 |
| **Total** | **490,000** |

La separación se realizó agrupando los archivos de origen para evitar compartir archivos entre entrenamiento, validación y prueba.

# 5. Desarrollo de los modelos de Machine Learning

Se utilizó aprendizaje supervisado, debido a que los registros cuentan con etiquetas que identifican las condiciones operativas.

Se evaluaron tres algoritmos:

**Regresión logística:** utilizada como modelo de referencia para establecer un punto de comparación.

**Árbol de decisión:** permite clasificar observaciones mediante reglas basadas en las variables de entrada.

**Random Forest:** combina múltiples árboles de decisión para obtener una clasificación conjunta.

## 5.1. Comparación inicial

Los resultados obtenidos durante la evaluación con el conjunto de validación fueron:

| Modelo | Accuracy | F1 Macro |
|---|---:|---:|
| Logistic Regression | 66.67 % | 63.62 % |
| Decision Tree | 81.62 % | 82.68 % |
| Random Forest | 80.92 % | 82.07 % |

Los resultados mostraron que los modelos basados en árboles presentaron un mejor desempeño inicial que la regresión logística.

## 5.2. Optimización de hiperparámetros

Posteriormente, se realizó una búsqueda de hiperparámetros mediante RandomizedSearchCV para los modelos Decision Tree y Random Forest.

Se utilizó una validación cruzada de tres particiones mediante StratifiedGroupKFold, agrupando los registros por archivo de origen para reducir el riesgo de que observaciones relacionadas aparezcan simultáneamente en entrenamiento y validación.

Los principales resultados fueron:

| Modelo | F1 Macro CV | F1 Macro validación |
|---|---:|---:|
| Decision Tree optimizado | 63.28 % | 75.98 % |
| Random Forest optimizado | 64.75 % | 81.97 % |

Aunque Random Forest optimizado obtuvo el mejor resultado entre los modelos ajustados, se consideraron también los resultados de la comparación inicial.

El Decision Tree inicial había alcanzado un F1 Macro de 82.68 % en validación, superando los resultados de los modelos optimizados.

Por este motivo, se seleccionó el Decision Tree inicial con una profundidad máxima de 12 como modelo final del proyecto.

Esta decisión permitió conservar la alternativa con mejor resultado en la comparación inicial y una estructura más sencilla de interpretar.

# 6. Evaluación del modelo final

El modelo seleccionado fue un Decision Tree con profundidad máxima de 12 y semilla aleatoria 42.

Para la evaluación final se combinaron los conjuntos de entrenamiento y validación, obteniendo 390,000 registros para entrenar nuevamente el modelo.

Posteriormente, se evaluó su desempeño utilizando un conjunto de prueba independiente de 100,000 registros, manteniendo la separación por archivos de origen.

## 6.1. Resultados generales

| Métrica | Resultado |
|---|---:|
| Accuracy | 75.76 % |
| F1 Macro | 72.67 % |
| F1 Weighted | 72.67 % |

## 6.2. Resultados por clase

| Clase | Precision | Recall | F1-score |
|---|---:|---:|---:|
| 0 | 1.00 | 1.00 | 1.00 |
| 1 | 0.65 | 0.95 | 0.77 |
| 3 | 0.82 | 0.60 | 0.69 |
| 5 | 0.64 | 0.99 | 0.78 |
| 6 | 0.98 | 0.24 | 0.39 |

Los resultados muestran que el modelo presenta un desempeño diferente dependiendo del evento operativo.

La clase 0 obtuvo una clasificación correcta en todos los registros de prueba, mientras que las clases 1 y 5 también presentaron niveles elevados de recall.

Por otro lado, la clase 6 presentó un recall de solamente 24 %. Esto significa que el modelo identificó correctamente 4,895 de los 20,000 registros correspondientes a esta categoría.

Esta dificultad evidencia que el modelo todavía presenta problemas para distinguir determinados eventos operativos.

## 6.3. Selección del modelo final

Aunque Random Forest optimizado obtuvo un F1 Macro de 81.97 % en validación, su evaluación posterior en el conjunto de prueba alcanzó 71.54 %.

El Decision Tree seleccionado obtuvo un F1 Macro de 72.67 % en prueba.

Por tanto, se conservó el Decision Tree como modelo definitivo, considerando su mejor resultado en la comparación inicial de validación, su menor complejidad y su facilidad de interpretación.

Los resultados demuestran que el rendimiento obtenido en validación no garantiza necesariamente el mismo comportamiento en datos independientes.

# 7. Arquitectura de la solución

PetroPredict AI está organizado en módulos que permiten separar el procesamiento de datos, el entrenamiento del modelo y la aplicación web.

La arquitectura comprende los siguientes componentes:

1. **Dataset:** contiene los registros originales y el subconjunto procesado.
2. **Preprocesamiento:** realiza la limpieza y preparación de los datos.
3. **Entrenamiento:** permite entrenar y comparar los modelos.
4. **Modelo final:** almacena el modelo entrenado para utilizarlo posteriormente.
5. **Módulo de predicción:** recibe las presiones de entrada y genera la clasificación.
6. **Aplicación web:** permite interactuar con el sistema mediante Streamlit.
7. **Pruebas:** verifica el funcionamiento del módulo de predicción.

El flujo de funcionamiento comienza con el ingreso de P-PDG y P-TPT. Posteriormente, los datos son procesados por el modelo y se obtiene una clasificación junto con las puntuaciones correspondientes a las cinco clases.

# 8. Aplicación web

Se desarrolló una interfaz mediante Streamlit para facilitar el uso del modelo.

La aplicación permite:

- Ingresar valores de P-PDG y P-TPT.
- Indicar si la medición P-PDG está disponible.
- Ejecutar el modelo de clasificación.
- Mostrar el evento identificado.
- Presentar la puntuación correspondiente al resultado.
- Visualizar las puntuaciones de las cinco clases mediante gráficos y tablas.

La interfaz permite demostrar el funcionamiento del modelo sin necesidad de ejecutar manualmente los scripts de entrenamiento.

# 9. Validación y pruebas del sistema

Se desarrollaron pruebas automatizadas utilizando unittest.

Se verificaron cinco situaciones:

1. Predicción con valores válidos.
2. Predicción cuando P-PDG no está disponible.
3. Tratamiento de P-PDG igual a cero.
4. Rechazo de valores inválidos de P-TPT.
5. Verificación de la suma de las puntuaciones del modelo.

El resultado fue de cinco pruebas satisfactorias de cinco ejecutadas.

Esto demuestra que las funcionalidades evaluadas del módulo de predicción responden correctamente ante los escenarios probados.

# 10. Impacto potencial

PetroPredict AI busca demostrar el potencial del Machine Learning aplicado al análisis de operaciones petroleras.

Entre sus posibles beneficios se encuentran:

- Facilitar la clasificación inicial de eventos operativos.
- Reducir el tiempo de análisis de registros de presión.
- Apoyar la supervisión de condiciones operativas.
- Facilitar la experimentación con técnicas de inteligencia artificial en el sector petrolero.

Los beneficiarios potenciales incluyen ingenieros de producción, supervisores e investigadores.

Sin embargo, estos beneficios representan un impacto potencial y no resultados de una implementación industrial real.

# 11. Limitaciones y viabilidad

El proyecto presenta algunas limitaciones:

- Utiliza solamente dos variables predictoras.
- Trabaja con cinco clases del dataset original.
- El desempeño es desigual entre las categorías.
- La clase 6 presenta un recall reducido.
- Las puntuaciones del modelo no están calibradas.
- No existe conexión con sensores o sistemas de monitoreo en tiempo real.

Desde el punto de vista técnico, el prototipo es viable porque integra procesamiento de datos, entrenamiento de modelos, evaluación y una aplicación web funcional.

Para una futura implementación sería necesario incorporar más variables, mejorar el desempeño de las clases con menor recall y validar el modelo con datos independientes y condiciones reales de operación.

# 12. Conclusiones

PetroPredict AI permitió desarrollar un prototipo de clasificación de eventos operativos en pozos petroleros mediante técnicas de Machine Learning supervisado.

El proyecto comprendió la selección y preparación de datos, comparación de modelos, optimización, evaluación y desarrollo de una aplicación web.

Se obtuvo un Accuracy de 75.76 % y un F1 Macro de 72.67 % en el conjunto de prueba. Estos resultados demuestran que es posible identificar diferentes condiciones operativas utilizando variables de presión, aunque también evidencian oportunidades de mejora.

La principal limitación encontrada corresponde a la identificación de la clase 6, lo que demuestra la importancia de analizar las métricas por categoría y no solamente el rendimiento general.

En conclusión, PetroPredict AI constituye una base experimental para explorar la aplicación de inteligencia artificial en el análisis de pozos petroleros.

# 13. Material complementario y enlaces

- **Repositorio GitHub:** https://github.com/BeyondNate/PetroPredict-AI
- **Dataset:** https://github.com/petrobras/3W.
- **Demostración web:** https://petropredict-ai-2g9twht5ydajboigwpvslx.streamlit.app/.
- **Demostración en video:**https://drive.google.com/file/d/1vZ7lil4PMtBoSpzQ34Tjcu53GAz7uGxT/view?usp=sharing
- **Documentación de impacto:** `docs/impacto_potencial.md`.
- **Limitaciones y viabilidad:** `docs/limitaciones_viabilidad.md`.

---

**PetroPredict AI — Proyecto Final de Machine Learning, UPCH 2026-2.**
