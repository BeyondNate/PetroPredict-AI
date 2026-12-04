# PETROPREDICT AI
## Desarrollo de un sistema inteligente para la clasificación de eventos operativos en pozos petroleros mediante Machine Learning

**Universidad:** Universidad Peruana Cayetano Heredia (UPCH)\
**Curso:** Machine Learning\
**Docente:** Dr. Yannick Patrick Carrasco Merma\
**Periodo académico:** 2026-2\
**Modalidad:** Proyecto Final Grupal\

---

# RESUMEN EJECUTIVO

PetroPredict AI es un prototipo de Machine Learning desarrollado para clasificar eventos operativos en pozos petroleros a partir de variables de presión obtenidas del dataset 3W de Petrobras.

El proyecto surge de la necesidad de explorar alternativas que faciliten el análisis de grandes cantidades de información operativa. Los registros de presión contienen información relevante sobre las condiciones de funcionamiento de los pozos y pueden utilizarse para identificar diferentes comportamientos operativos.

Para desarrollar la solución se seleccionaron 490,000 registros correspondientes a cinco categorías: operación normal, incremento abrupto de BSW, slugging severo, pérdida rápida de productividad y restricción rápida en PCK.

Se implementó un enfoque de aprendizaje supervisado, utilizando dos variables predictoras: P-PDG y P-TPT. Se entrenaron y compararon tres algoritmos: Logistic Regression, Decision Tree y Random Forest. También se realizó una búsqueda de hiperparámetros mediante RandomizedSearchCV.

El modelo seleccionado fue un Decision Tree con profundidad máxima de 12. Durante la evaluación con datos de prueba obtuvo un Accuracy de 75.76 % y un F1 Macro de 72.67 %.

Finalmente, el modelo fue integrado en una aplicación web desarrollada con Streamlit, que permite ingresar valores de presión y visualizar la clasificación obtenida.

El resultado es un prototipo funcional que demuestra la aplicación de Machine Learning en el análisis de operaciones petroleras. Sin embargo, también se identificaron limitaciones, principalmente en la clasificación de la restricción rápida en PCK, que obtuvo un recall de 24 %.

# 1. INTRODUCCIÓN

La industria petrolera utiliza instrumentos y sistemas de medición para supervisar continuamente las condiciones de operación de los pozos. Entre las variables registradas se encuentran las presiones, temperaturas y caudales, que permiten analizar el comportamiento de los sistemas de producción.

Durante la operación pueden presentarse diferentes eventos que afectan la productividad, la estabilidad y las condiciones de funcionamiento de los pozos. La identificación de estos comportamientos requiere analizar información operativa que puede ser extensa y presentar características complejas.

En este escenario, las técnicas de Machine Learning ofrecen la posibilidad de identificar patrones a partir de datos históricos y utilizarlos para clasificar nuevas observaciones.

A partir de esta oportunidad se desarrolló PetroPredict AI, una solución experimental orientada a la clasificación de eventos operativos mediante algoritmos de aprendizaje automático.

El proyecto integra las principales etapas de un flujo de trabajo de ciencia de datos: adquisición de información, análisis exploratorio, limpieza, preparación de variables, entrenamiento, optimización, evaluación e implementación de una aplicación web.

El propósito no es reemplazar el trabajo de los especialistas petroleros, sino demostrar cómo una herramienta basada en datos puede contribuir al análisis inicial de las condiciones operativas.

# 2. DESCRIPCIÓN Y JUSTIFICACIÓN DEL PROBLEMA

## 2.1. Problema identificado

El problema abordado consiste en clasificar diferentes condiciones operativas de los pozos petroleros utilizando información registrada por sus instrumentos de medición.

El análisis de registros puede resultar complejo cuando se trabaja con grandes volúmenes de información, especialmente cuando existen valores faltantes, variaciones en las mediciones y diferentes tipos de eventos.

Una identificación incorrecta o tardía de determinadas condiciones puede dificultar el análisis operativo y la toma de decisiones.

Por ello, resulta pertinente explorar modelos capaces de aprender patrones presentes en registros históricos y proporcionar una clasificación inicial de las observaciones.

## 2.2. ¿Por qué utilizar Machine Learning?

El Machine Learning permite construir modelos que identifican relaciones entre variables de entrada y categorías previamente conocidas.

En este proyecto se dispone de registros etiquetados del dataset 3W, lo que permite formular el problema como una tarea de clasificación supervisada.

A diferencia de una clasificación basada exclusivamente en reglas manuales, el modelo aprende patrones a partir de ejemplos existentes.

Esta aproximación permite:

- Analizar simultáneamente diferentes observaciones.
- Identificar relaciones entre variables de presión y eventos operativos.
- Automatizar una clasificación inicial.
- Comparar el rendimiento de diferentes algoritmos.
- Evaluar objetivamente los errores mediante métricas.

## 2.3. Usuarios potenciales

PetroPredict AI está orientado principalmente a:

| Usuario | Posible utilidad |
|---|---|
| Ingenieros de producción | Apoyar el análisis inicial de condiciones operativas |
| Personal de supervisión | Consultar una clasificación de los registros |
| Investigadores | Experimentar con modelos de Machine Learning aplicados al petróleo |
| Estudiantes | Comprender la aplicación de algoritmos de clasificación en datos industriales |

La herramienta está concebida como un prototipo académico. Su utilización no sustituye la interpretación técnica ni los procedimientos de seguridad de la industria.

# 3. OBJETIVOS DEL PROYECTO

## 3.1. Objetivo general

Desarrollar un prototipo basado en Machine Learning que permita clasificar eventos operativos en pozos petroleros utilizando variables de presión del dataset 3W de Petrobras e integrar el modelo seleccionado en una aplicación web interactiva.

## 3.2. Objetivos específicos

1. Explorar y analizar los registros del dataset 3W.
2. Seleccionar variables relevantes para la clasificación.
3. Preparar un subconjunto de datos representativo.
4. Realizar limpieza y tratamiento de valores faltantes.
5. Implementar modelos de clasificación supervisada.
6. Comparar algoritmos mediante métricas de evaluación.
7. Optimizar hiperparámetros de los modelos seleccionados.
8. Evaluar el modelo definitivo con datos independientes.
9. Desarrollar una aplicación web para realizar predicciones.
10. Documentar las limitaciones, la arquitectura y la viabilidad del producto.

## 3.3. Alcance

El proyecto comprende la clasificación de cinco categorías utilizando dos variables predictoras.

La aplicación recibe valores de presión ingresados por el usuario y presenta el evento identificado junto con las puntuaciones correspondientes a las categorías.

No se implementó una conexión directa con sensores, una plataforma de monitoreo en tiempo real ni un mecanismo de pronóstico de eventos futuros. Por tanto, el alcance actual corresponde a la clasificación de observaciones y no a la predicción temporal anticipada de fallas.

# 4. DATASET Y CARACTERÍSTICAS DE LOS DATOS

## 4.1. Fuente de información

Para desarrollar el proyecto se utilizó el dataset 3W de Petrobras, un conjunto de datos de investigación orientado al análisis y clasificación de eventos no deseados en pozos petroleros.

El repositorio oficial proporciona información estructurada en archivos Parquet, además de documentación sobre las variables y las categorías de eventos.

El dataset permite experimentar con técnicas de Machine Learning aplicadas a situaciones relacionadas con la operación de pozos.

**Fuente oficial:** https://github.com/petrobras/3W

## 4.2. Selección de clases

Debido al tamaño y las características del conjunto original, se seleccionaron cinco clases para construir el problema de clasificación.

| Clase | Evento operativo | Registros |
|---|---|---:|
| 0 | Operación normal | 90,000 |
| 1 | Incremento abrupto de BSW | 100,000 |
| 3 | Slugging severo | 100,000 |
| 5 | Pérdida rápida de productividad | 100,000 |
| 6 | Restricción rápida en PCK | 100,000 |
| **Total** | | **490,000** |

La selección permitió trabajar con un conjunto de datos manejable y mantener una cantidad de observaciones relativamente equilibrada entre las categorías.

## 4.3. Variables predictoras

Se seleccionaron dos variables de presión:

**P-PDG:** representa la presión de fondo del pozo registrada mediante el Permanent Downhole Gauge.

**P-TPT:** representa la presión registrada mediante el transductor de presión y temperatura ubicado en el árbol de producción submarino.

Ambas variables se encuentran expresadas en pascales (Pa).

La selección consideró la disponibilidad de información y su utilidad para representar las condiciones operativas de los pozos.

## 4.4. Variable objetivo

La variable objetivo es `clase_objetivo`, que contiene las etiquetas de los eventos que el modelo debe identificar.

Se trata de una variable categórica con cinco valores: 0, 1, 3, 5 y 6.

Por lo tanto, el problema se formuló como una clasificación multiclase supervisada.

# 5. ANÁLISIS EXPLORATORIO Y PREPROCESAMIENTO

## 5.1. Análisis exploratorio

Antes de entrenar los modelos se realizó un análisis exploratorio utilizando Python, Pandas, Matplotlib y Seaborn.

Se analizaron principalmente:

- Dimensiones del conjunto de datos.
- Distribución de las clases.
- Disponibilidad de las variables.
- Valores faltantes.
- Comportamiento y distribución de las presiones.
- Diferencias entre las categorías seleccionadas.

También se elaboraron gráficos para facilitar la interpretación de los datos y reconocer posibles dificultades durante el procesamiento.

El análisis permitió identificar que la disponibilidad de las mediciones no era uniforme y que era necesario establecer un tratamiento adecuado para los valores no disponibles.

## 5.2. Limpieza de datos

Durante la preparación se identificaron valores faltantes y mediciones no válidas.

Se aplicaron las siguientes operaciones:

1. Identificación de valores no disponibles en P-PDG y P-TPT.
2. Conversión de mediciones de P-PDG iguales o inferiores a cero en valores faltantes.
3. Identificación y tratamiento de valores infinitos.
4. Conservación de los registros para evitar una eliminación innecesaria de observaciones.
5. Preparación de las variables para la imputación posterior.

Esta estrategia permitió conservar información que podía seguir siendo útil para la clasificación.

## 5.3. Tratamiento de valores faltantes

Para tratar los valores faltantes se utilizó `SimpleImputer` con estrategia de mediana.

La imputación se incorporó dentro de un pipeline de Scikit-learn, de manera que el valor utilizado se aprende durante el entrenamiento y se aplica posteriormente a los datos de validación, prueba y predicción.

Esto permite evitar que la información del conjunto de prueba intervenga en el cálculo de los parámetros de preprocesamiento.

Además, se mantuvo la posibilidad de realizar predicciones cuando P-PDG no está disponible, siempre que P-TPT sea válida.

## 5.4. División de los datos

Los registros se distribuyeron en tres conjuntos:

| Conjunto | Registros | Proporción |
|---|---:|---:|
| Entrenamiento | 310,000 | 63.27 % |
| Validación | 80,000 | 16.33 % |
| Prueba | 100,000 | 20.40 % |
| **Total** | **490,000** | **100 %** |

La separación se realizó agrupando los registros mediante los archivos de origen.

Esta decisión es importante porque los registros de un mismo archivo pueden estar relacionados temporalmente. Una separación aleatoria por filas podría colocar observaciones relacionadas en diferentes conjuntos y generar una evaluación demasiado optimista.

Al utilizar los archivos de origen como grupos se buscó reducir este riesgo y evaluar la capacidad de generalización del modelo frente a registros independientes.

# 6. METODOLOGÍA DE MACHINE LEARNING

## 6.1. Tipo de aprendizaje utilizado

El proyecto utiliza **aprendizaje supervisado (Supervised Learning)**.

Esta elección se debe a que los registros del dataset contienen etiquetas que identifican las condiciones operativas correspondientes.

El modelo aprende la relación entre las variables predictoras P-PDG y P-TPT y la variable objetivo `clase_objetivo`.

Una vez entrenado, puede utilizar esa relación para asignar una categoría a nuevas observaciones.

No se implementaron algoritmos de clustering ni técnicas de aprendizaje no supervisado en la solución final.

## 6.2. Formulación del problema

El problema se representa mediante:

- Entradas: P-PDG y P-TPT.
- Salida: una de las cinco categorías operativas.
- Tipo de tarea: clasificación multiclase.
- Objetivo: identificar la categoría correspondiente a cada observación.

El modelo recibe los valores de presión y genera una etiqueta de clasificación.

## 6.3. Modelos evaluados

Se implementaron tres algoritmos.

### Logistic Regression

Se utilizó como modelo de referencia.

Este algoritmo permite establecer una comparación inicial mediante una función de decisión basada en una combinación de las variables predictoras.

Se incorporó estandarización de variables dentro del pipeline.

### Decision Tree

Este algoritmo clasifica las observaciones mediante una estructura de decisiones jerárquicas.

Su principal ventaja es la interpretabilidad, ya que permite representar las condiciones de clasificación mediante reglas.

También facilita analizar cómo las variables de presión intervienen en las decisiones del modelo.

### Random Forest

Es un método de ensamblado que combina múltiples árboles de decisión.

Su objetivo es obtener una clasificación conjunta a partir de diferentes árboles, buscando mejorar la capacidad predictiva y reducir la dependencia de un único árbol.

Se utilizó como alternativa para comparar rendimiento y complejidad frente a Decision Tree.

# 7. ENTRENAMIENTO Y COMPARACIÓN DE MODELOS

## 7.1. Comparación inicial

Los tres algoritmos se entrenaron utilizando el conjunto de entrenamiento y se evaluaron mediante el conjunto de validación.

Se utilizaron las métricas Accuracy, F1 Macro y F1 Weighted.

Los resultados de Accuracy y F1 Macro fueron:

| Modelo | Accuracy | F1 Macro |
|---|---:|---:|
| Logistic Regression | 66.67 % | 63.62 % |
| Decision Tree | 81.62 % | 82.68 % |
| Random Forest | 80.92 % | 82.07 % |

Los resultados muestran que los modelos basados en árboles presentaron un rendimiento superior al de la regresión logística durante esta comparación.

Decision Tree obtuvo el mayor F1 Macro inicial, mientras que Random Forest presentó un rendimiento cercano.

Estos resultados permitieron establecer una primera referencia para continuar con la optimización.

## 7.2. Optimización de hiperparámetros

Posteriormente se realizó un proceso de ajuste de hiperparámetros mediante `RandomizedSearchCV`.

En este proyecto, el ajuste fino corresponde a la búsqueda de configuraciones de los algoritmos clásicos de Machine Learning, no al entrenamiento adicional de una red neuronal preentrenada.

Se optimizaron Decision Tree y Random Forest.

La búsqueda consideró parámetros como:

- Profundidad máxima de los árboles.
- Cantidad mínima de muestras para dividir un nodo.
- Cantidad mínima de muestras por hoja.
- Número de estimadores en Random Forest.
- Número de variables consideradas en cada división.
- Estrategias de ponderación de clases.

Se utilizaron cinco configuraciones muestreadas por modelo, con tres particiones de validación cruzada.

## 7.3. Validación cruzada agrupada

Para la búsqueda se utilizó `StratifiedGroupKFold`.

Esta estrategia permite mantener una distribución razonable de las clases y respetar los grupos definidos por los archivos de origen.

Su utilización resulta relevante porque se trabaja con registros que pueden compartir características temporales y operativas.

La métrica principal de optimización fue F1 Macro, debido a que permite analizar el rendimiento de todas las clases con el mismo peso, evitando que las categorías con mayor cantidad de observaciones dominen completamente la evaluación.

## 7.4. Resultados de la optimización

Los resultados obtenidos fueron:

| Modelo | F1 Macro CV | F1 Macro validación |
|---|---:|---:|
| Decision Tree optimizado | 63.28 % | 75.98 % |
| Random Forest optimizado | 64.75 % | 81.97 % |

Aunque Random Forest optimizado obtuvo el mejor resultado entre las alternativas ajustadas, el Decision Tree inicial había obtenido un F1 Macro de 82.68 % durante la comparación inicial.

Por este motivo se mantuvo el Decision Tree inicial como candidato final.

Esta decisión se fundamentó en el resultado de validación, la menor complejidad del algoritmo y su facilidad de interpretación.

# 8. EVALUACIÓN DEL MODELO DEFINITIVO

## 8.1. Configuración seleccionada

El modelo final utiliza un Decision Tree con la siguiente configuración:

| Componente | Configuración |
|---|---|
| Algoritmo | Decision Tree |
| Profundidad máxima | 12 |
| Imputación | Mediana |
| Semilla aleatoria | 42 |
| Variables predictoras | P-PDG y P-TPT |
| Clases | 0, 1, 3, 5 y 6 |

## 8.2. Protocolo de evaluación

Para realizar la evaluación definitiva se combinaron los conjuntos de entrenamiento y validación.

De esta manera se obtuvo un conjunto de desarrollo de 390,000 registros.

El modelo fue entrenado nuevamente utilizando estos datos y posteriormente evaluado con los 100,000 registros del conjunto de prueba.

El conjunto de prueba se mantuvo separado durante las etapas anteriores para proporcionar una evaluación independiente.

## 8.3. Resultados generales

Los resultados obtenidos fueron:

| Métrica | Resultado |
|---|---:|
| Accuracy | 75.76 % |
| F1 Macro | 72.67 % |
| F1 Weighted | 72.67 % |

El Accuracy indica que el modelo clasificó correctamente aproximadamente tres cuartas partes de las observaciones del conjunto de prueba.

El F1 Macro permite observar el equilibrio del rendimiento entre las diferentes categorías.

En este caso, el resultado refleja que, aunque el modelo tiene una capacidad de clasificación general aceptable para el prototipo, existen diferencias importantes entre los eventos.

El F1 Macro y el F1 Weighted coinciden porque las cinco clases tienen la misma cantidad de registros en el conjunto de prueba.

## 8.4. Evaluación por clase

| Clase | Evento | Precision | Recall | F1-score |
|---|---|---:|---:|---:|
| 0 | Operación normal | 1.00 | 1.00 | 1.00 |
| 1 | Incremento abrupto de BSW | 0.65 | 0.95 | 0.77 |
| 3 | Slugging severo | 0.82 | 0.60 | 0.69 |
| 5 | Pérdida rápida de productividad | 0.64 | 0.99 | 0.78 |
| 6 | Restricción rápida en PCK | 0.98 | 0.24 | 0.39 |

Los resultados muestran que el modelo reconoce correctamente todos los registros de operación normal del conjunto de prueba.

También presenta un recall elevado en las clases 1 y 5.

Sin embargo, la clase 3 presenta dificultades moderadas y la clase 6 evidencia la principal limitación del modelo.

## 8.5. Matriz de confusión

La matriz de confusión obtenida fue:

| Real / Predicha | Clase 0 | Clase 1 | Clase 3 | Clase 5 | Clase 6 |
|---|---:|---:|---:|---:|---:|
| Clase 0 | 20,000 | 0 | 0 | 0 | 0 |
| Clase 1 | 1 | 19,062 | 880 | 57 | 0 |
| Clase 3 | 0 | 6,940 | 12,010 | 1,050 | 0 |
| Clase 5 | 0 | 0 | 135 | 19,789 | 76 |
| Clase 6 | 0 | 3,458 | 1,567 | 10,080 | 4,895 |

La matriz permite identificar los tipos de errores que comete el modelo.

La clase 3 presenta confusiones principalmente con la clase 1.

Por otro lado, la clase 6 presenta una confusión importante con la clase 5: de los 20,000 registros reales de restricción rápida en PCK, 10,080 fueron clasificados como pérdida rápida de productividad.

Este comportamiento explica su bajo recall y evidencia que las dos variables de presión utilizadas no son suficientes para distinguir adecuadamente todos los casos.

## 8.6. Comparación de la evaluación final

Como parte del proceso experimental también se evaluó Random Forest optimizado utilizando el conjunto de prueba.

La comparación final fue:

| Modelo | Accuracy en prueba | F1 Macro en prueba |
|---|---:|---:|
| Decision Tree | 75.76 % | 72.67 % |
| Random Forest optimizado | 74.98 % | 71.54 % |

El Decision Tree presentó un rendimiento ligeramente superior en esta evaluación.

Además, su menor complejidad facilita explicar las decisiones de clasificación.

Por estas razones se conservó como modelo definitivo.

Es importante destacar que los resultados de validación y prueba no deben confundirse: el rendimiento obtenido durante el ajuste de un modelo no garantiza el mismo resultado ante observaciones independientes.

# 9. ARQUITECTURA DE LA SOLUCIÓN

## 9.1. Descripción general

PetroPredict AI utiliza una arquitectura modular que separa las tareas de procesamiento, entrenamiento, evaluación, predicción e interacción con el usuario.

Esta organización facilita el mantenimiento y permite actualizar componentes sin modificar necesariamente todo el sistema.

La arquitectura utiliza Python como lenguaje principal, Scikit-learn para el aprendizaje automático y Streamlit para la interfaz web.

## 9.2. Flujo general

El proceso implementado sigue esta secuencia:

1. Obtención del dataset 3W.
2. Análisis exploratorio.
3. Limpieza y preparación de datos.
4. Separación por archivos de origen.
5. Entrenamiento y comparación de modelos.
6. Optimización de hiperparámetros.
7. Evaluación final.
8. Almacenamiento del modelo.
9. Integración con el módulo de predicción.
10. Presentación de resultados mediante Streamlit.

## 9.3. Componentes principales

| Componente | Responsabilidad |
|---|---|
| `notebooks/` | Análisis exploratorio y gráficos |
| `src/preprocess.py` | Preparación de los datos |
| `src/clean.py` | Limpieza de mediciones |
| `src/split_data.py` | Separación de conjuntos |
| `src/train.py` | Entrenamiento y comparación |
| `src/tune.py` | Optimización de hiperparámetros |
| `src/evaluate.py` | Evaluación definitiva |
| `src/predict.py` | Predicción de eventos |
| `models/final_model.pkl` | Modelo entrenado |
| `app/app.py` | Interfaz web |
| `tests/` | Pruebas automatizadas |
| `reports/` | Reportes y métricas |
| `docs/` | Documentación técnica |

## 9.4. Flujo de predicción

El funcionamiento de una predicción se desarrolla de la siguiente manera:

1. El usuario ingresa P-PDG y P-TPT.
2. La aplicación verifica la disponibilidad de P-PDG.
3. Se validan los valores ingresados.
4. Los datos se organizan en un DataFrame.
5. El módulo de predicción carga el pipeline entrenado.
6. El pipeline realiza la imputación cuando corresponde.
7. El Decision Tree genera la clasificación.
8. Se obtienen las puntuaciones de las cinco categorías.
9. Streamlit presenta los resultados.

El modelo se almacena mediante Joblib para facilitar su reutilización sin necesidad de entrenarlo cada vez que se inicia la aplicación.

## 9.5. Arquitectura orientada al usuario

La interfaz web actúa como punto de interacción entre el usuario y el modelo.

Su diseño busca reducir la complejidad técnica del proceso de clasificación, permitiendo realizar una prueba sin necesidad de utilizar directamente Python o ejecutar scripts de entrenamiento.

El usuario solo necesita ingresar las variables requeridas y solicitar el análisis.

La aplicación se encarga de ejecutar la lógica de predicción y presentar el resultado.

# 10. DESARROLLO DE LA APLICACIÓN WEB

## 10.1. Tecnologías utilizadas

| Tecnología | Aplicación |
|---|---|
| Python | Lenguaje de desarrollo |
| Pandas | Manipulación de datos |
| NumPy | Operaciones numéricas |
| Scikit-learn | Modelos y pipelines |
| PyArrow | Lectura y escritura de Parquet |
| Joblib | Serialización del modelo |
| Matplotlib | Visualización |
| Seaborn | Análisis exploratorio |
| Streamlit | Aplicación web |
| Git | Control de versiones |
| GitHub | Repositorio del proyecto |

## 10.2. Funcionalidades implementadas

La aplicación permite:

- Introducir valores de presión P-PDG.
- Introducir valores de presión P-TPT.
- Indicar si P-PDG se encuentra disponible.
- Ejecutar una clasificación mediante el modelo final.
- Visualizar el evento identificado.
- Consultar la puntuación del modelo.
- Observar las puntuaciones de las cinco clases.
- Consultar gráficos y tablas de resultados.

## 10.3. Despliegue

La aplicación fue desarrollada con Streamlit y preparada para su publicación mediante Streamlit Community Cloud.

El despliegue público permite acceder al prototipo desde un navegador web sin necesidad de instalar el entorno de desarrollo local.

El sistema utiliza el modelo previamente entrenado y almacenado en el repositorio.

La publicación representa una demostración funcional del producto y no una integración con infraestructura industrial.

# 11. VALIDACIÓN Y PRUEBAS DEL SISTEMA

## 11.1. Pruebas automatizadas

Se implementaron pruebas mediante el módulo `unittest` de Python.

El objetivo fue comprobar que las funciones de predicción respondieran correctamente ante diferentes entradas.

Se evaluaron cinco situaciones:

| Prueba | Comportamiento esperado |
|---|---|
| Predicción normal | Generar una clasificación válida |
| P-PDG igual a cero | Tratar el valor como no disponible |
| P-PDG no disponible | Permitir la predicción con imputación |
| P-TPT inválida | Rechazar valores no válidos |
| Probabilidades | Verificar la generación y consistencia de las puntuaciones |

## 11.2. Resultados

Las cinco pruebas automatizadas finalizaron correctamente.

```text
Ran 5 tests

OK
```

Esto demuestra que las funcionalidades evaluadas del módulo de predicción responden de acuerdo con los escenarios definidos.

Sin embargo, estas pruebas verifican principalmente el comportamiento funcional del código. No sustituyen una validación industrial del modelo ni garantizan que todas las predicciones sean correctas.

# 12. IMPACTO POTENCIAL

## 12.1. Impacto esperado

PetroPredict AI busca demostrar cómo las técnicas de aprendizaje automático pueden contribuir al análisis de información operativa de pozos petroleros.

Su principal aporte potencial es facilitar una clasificación inicial de registros mediante un sistema accesible desde una aplicación web.

Entre los beneficios que podrían obtenerse se encuentran:

- Reducir el trabajo manual de clasificación de registros.
- Facilitar la identificación inicial de condiciones operativas.
- Proporcionar información complementaria para el análisis técnico.
- Permitir la experimentación con modelos de Machine Learning.
- Facilitar el desarrollo de futuras herramientas de supervisión.

Estos beneficios son potenciales y no deben interpretarse como resultados económicos u operativos ya demostrados.

## 12.2. Beneficiarios

Los principales beneficiarios potenciales son los ingenieros de producción, el personal de supervisión y los investigadores que trabajan con información relacionada con pozos petroleros.

La aplicación también puede utilizarse como herramienta académica para demostrar la aplicación de algoritmos de clasificación en un contexto industrial.

## 12.3. Propuesta de medición del impacto

Para evaluar si PetroPredict AI reduce el tiempo necesario para clasificar registros, se propone realizar una prueba controlada.

El procedimiento consistiría en:

1. Seleccionar un conjunto de registros.
2. Medir el tiempo necesario para clasificarlos manualmente.
3. Medir el tiempo requerido utilizando la aplicación.
4. Comparar ambos resultados.
5. Analizar si la clasificación automática coincide con la evaluación de especialistas.

La fórmula propuesta es:

**Ahorro de tiempo (%) = ((Tiempo manual - Tiempo con sistema) / Tiempo manual) × 100**

También sería necesario evaluar:

- Tiempo promedio por registro.
- Cantidad de registros procesados.
- Concordancia con la clasificación de especialistas.
- Recall por categoría.
- Cantidad de eventos no identificados correctamente.

Esta evaluación todavía no se ha realizado, por lo que no se presentan porcentajes de ahorro como resultados comprobados.

## 12.4. Consideraciones sobre el impacto

El bajo recall de la clase 6 constituye una limitación importante para cualquier posible aplicación operativa.

Una clasificación equivocada podría dificultar la identificación de determinados eventos.

Por ello, la herramienta debe utilizarse únicamente como apoyo experimental y no como mecanismo autónomo de diagnóstico o toma de decisiones operativas.

# 13. VIABILIDAD TÉCNICA Y OPERATIVA

## 13.1. Viabilidad técnica

El proyecto demuestra viabilidad técnica como prototipo académico porque integra las principales etapas de un sistema de Machine Learning:

- Obtención y preparación de datos.
- Análisis exploratorio.
- Entrenamiento de algoritmos.
- Optimización de hiperparámetros.
- Evaluación con datos independientes.
- Almacenamiento y carga de modelos.
- Desarrollo de una interfaz web.
- Pruebas automatizadas.

La arquitectura modular facilita modificar y ampliar las funcionalidades del producto.

## 13.2. Viabilidad operativa

La aplicación puede utilizarse desde un navegador web y no requiere que el usuario ejecute directamente los scripts de entrenamiento.

Su funcionamiento es adecuado para demostraciones, experimentación académica y pruebas controladas.

Sin embargo, todavía no está preparada para integrarse directamente en operaciones petroleras reales.

Para ello sería necesario incorporar datos de sensores, mecanismos de actualización, monitoreo continuo y validación con especialistas.

## 13.3. Desafíos técnicos y soluciones

| Desafío | Solución implementada |
|---|---|
| Valores faltantes | Imputación por mediana dentro del pipeline |
| Mediciones no válidas | Conversión de valores no positivos e infinitos en faltantes cuando corresponde |
| Registros relacionados | Separación agrupada por archivo de origen |
| Diferencias de rendimiento entre clases | Evaluación mediante F1 Macro y matriz de confusión |
| Comparación de algoritmos | Entrenamiento de tres modelos |
| Ajuste de modelos | RandomizedSearchCV |
| Integración con la interfaz | Módulo independiente de predicción |
| Verificación funcional | Pruebas automatizadas |

## 13.4. Riesgos de implementación

Los principales riesgos identificados son:

- Clasificación incorrecta de eventos.
- Dificultad para reconocer determinadas categorías.
- Diferencias entre los datos de investigación y los registros reales de otros pozos.
- Dependencia de la disponibilidad de las variables.
- Posibles incompatibilidades de versiones o dependencias durante el despliegue.
- Ausencia de supervisión automática y monitoreo continuo.

Estos riesgos deben considerarse antes de plantear una implementación en un entorno industrial.

# 14. LIMITACIONES DEL PROYECTO

A pesar de los resultados obtenidos, PetroPredict AI presenta limitaciones que deben reconocerse.

**Uso de dos variables:** el modelo utiliza solamente P-PDG y P-TPT. La incorporación de otras variables podría aportar información adicional para distinguir eventos similares.

**Selección de clases:** el proyecto trabaja con cinco categorías del dataset original, por lo que no representa todos los eventos disponibles.

**Ausencia de información temporal explícita:** la versión actual clasifica observaciones utilizando valores de presión individuales. No incorpora modelos secuenciales, ventanas temporales ni pronósticos de eventos futuros.

**Rendimiento desigual:** el modelo presenta diferencias importantes en el reconocimiento de las categorías, especialmente en la clase 6.

**Puntuaciones no calibradas:** las salidas de `predict_proba` se utilizan como puntuaciones del clasificador y no deben interpretarse como probabilidades reales calibradas.

**Ausencia de monitoreo en tiempo real:** la aplicación no está conectada a sensores ni sistemas de adquisición de datos.

**Generalización:** los resultados obtenidos con el dataset 3W no garantizan el mismo comportamiento en pozos diferentes o condiciones operativas no representadas en el entrenamiento.

**Alcance de la optimización:** la búsqueda de hiperparámetros utilizó un número limitado de configuraciones. Una búsqueda más amplia podría explorar alternativas adicionales.

Estas limitaciones muestran que el rendimiento actual es una primera aproximación experimental y que todavía existe espacio para mejorar el producto.

# 15. MEJORAS FUTURAS

A partir de los resultados y las limitaciones identificadas se proponen las siguientes líneas de trabajo.

## 15.1. Ampliación de variables

Incorporar otras mediciones del dataset 3W, como temperaturas, caudales y presiones adicionales, para estudiar si permiten mejorar la separación entre eventos.

## 15.2. Mejora de la clasificación

Investigar estrategias para mejorar la identificación de las clases con menor recall, especialmente la restricción rápida en PCK.

Se podrían evaluar técnicas de balanceo, ajuste de ponderaciones y nuevos algoritmos.

## 15.3. Incorporación de información temporal

Explorar la construcción de características basadas en ventanas temporales, variaciones de presión y tendencias de las mediciones.

Esto permitiría estudiar un enfoque más cercano a la detección temprana de eventos.

## 15.4. Validación independiente

Realizar evaluaciones adicionales utilizando registros de diferentes pozos y condiciones operativas para analizar la capacidad de generalización.

## 15.5. Mejora de la aplicación

Incorporar nuevas variables, mejorar los gráficos, registrar predicciones y explorar una futura integración con sistemas de monitoreo.

## 15.6. Calibración y confiabilidad

Evaluar métodos de calibración de las puntuaciones y mecanismos para comunicar al usuario cuándo una predicción presenta incertidumbre elevada.

# 16. ORGANIZACIÓN DEL TRABAJO GRUPAL

El proyecto se desarrolló mediante una distribución de responsabilidades entre cinco integrantes, manteniendo la colaboración durante las diferentes etapas.

| Rol | Responsabilidades principales |
|---|---|
| Coordinación | Organización, seguimiento e integración del proyecto |
| Responsable de datos | Obtención, análisis y preparación del dataset |
| Especialista en Machine Learning | Entrenamiento, optimización y comparación de modelos |
| Desarrollador de aplicación | Implementación de la interfaz e integración del modelo |
| Documentación y validación | Pruebas, análisis de resultados y elaboración del Writeup |

Esta distribución permitió abordar las diferentes etapas del proyecto de manera organizada, manteniendo una separación de responsabilidades y una integración final de los componentes.

# 17. CONCLUSIONES

PetroPredict AI permitió desarrollar un prototipo funcional de clasificación de eventos operativos en pozos petroleros mediante técnicas de Machine Learning supervisado.

Durante el desarrollo se trabajó con 490,000 registros del dataset 3W, seleccionando cinco categorías y dos variables predictoras principales: P-PDG y P-TPT.

Se implementaron tres algoritmos de clasificación y se realizaron experimentos de comparación y optimización de hiperparámetros.

El modelo definitivo, basado en Decision Tree con profundidad máxima de 12, obtuvo un Accuracy de 75.76 % y un F1 Macro de 72.67 % en el conjunto de prueba.

El análisis individual permitió identificar que la principal dificultad se encuentra en la clase 6, correspondiente a restricción rápida en PCK, cuyo recall fue de 24 %.

Este resultado demuestra la importancia de analizar el rendimiento por categoría y no limitar la evaluación a una única métrica general.

También se consiguió integrar el modelo en una aplicación web mediante Streamlit, implementar pruebas automatizadas y documentar la arquitectura y las limitaciones del sistema.

En conclusión, PetroPredict AI demuestra que es posible aplicar técnicas de aprendizaje supervisado para clasificar condiciones operativas a partir de variables de presión.

Aunque todavía requiere mejoras y validaciones adicionales, constituye una base académica y tecnológica para futuras investigaciones sobre Machine Learning aplicado a la industria petrolera.

# 18. ENLACES Y MATERIAL COMPLEMENTARIO

**Repositorio del proyecto:**

https://github.com/BeyondNate/PetroPredict-AI

**Fuente oficial del dataset 3W:**

https://github.com/petrobras/3W

**Directorio oficial del dataset:**

https://github.com/petrobras/3W/tree/main/dataset

**Aplicación web pública:**

https://petropredict-ai-2g9twht5ydajboigwpvslx.streamlit.app/

**Video de demostración:**

https://drive.google.com/file/d/1vZ7lil4PMtBoSpzQ34Tjcu53GAz7uGxT/view?usp=sharing

**Documentación técnica complementaria:**

- `docs/arquitectura.md`
- `docs/impacto_potencial.md`
- `docs/limitaciones_viabilidad.md`

**Reportes experimentales:**

- `reports/comparacion_modelos.csv`
- `reports/modelos_optimizados.csv`
- `reports/evaluacion_final.csv`
- `reports/matriz_confusion_final.csv`
- `reports/metricas_modelo_final.csv`

**Código fuente y pruebas:**

- `src/`
- `app/`
- `notebooks/`
- `tests/`

---

**PETROPREDICT AI**\
Proyecto Final Grupal – Machine Learning\
Universidad Peruana Cayetano Heredia\
Periodo académico 2026-2