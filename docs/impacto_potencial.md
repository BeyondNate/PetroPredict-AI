# Impacto potencial de PetroPredict AI

## 1. Contexto

PetroPredict AI es un sistema experimental de Machine Learning diseñado para clasificar eventos operativos en pozos petroleros utilizando variables de presión del dataset 3W de Petrobras.

El sistema utiliza dos variables predictoras: P-PDG y P-TPT, para identificar cinco categorías:

- Clase 0: Operación normal.
- Clase 1: Incremento abrupto de BSW.
- Clase 3: Slugging severo.
- Clase 5: Pérdida rápida de productividad.
- Clase 6: Restricción rápida en PCK.

El proyecto utiliza aprendizaje supervisado mediante algoritmos de clasificación multiclase. Los modelos aprenden a partir de registros previamente etiquetados para reconocer patrones asociados a diferentes condiciones operativas.

El modelo final, basado en Decision Tree, obtuvo un Accuracy de 75.76 % y un F1 Macro de 72.67 % durante la evaluación con datos de prueba.

Estos resultados demuestran que es posible utilizar Machine Learning para realizar una clasificación inicial de eventos operativos a partir de variables de presión.

## 2. Impacto potencial en la industria petrolera

La aplicación podría contribuir a facilitar el análisis de las condiciones operativas de los pozos petroleros.

En escenarios donde se procesan grandes cantidades de registros, una herramienta de clasificación automática podría ayudar a reducir el trabajo manual y proporcionar una referencia inicial para identificar posibles eventos.

Entre sus posibles beneficios se encuentran:

- Facilitar la clasificación inicial de eventos operativos.
- Reducir el trabajo manual de clasificación de registros.
- Apoyar la supervisión de las condiciones operativas.
- Agilizar el análisis exploratorio de información de presión.
- Proporcionar una herramienta de apoyo para el análisis de datos petroleros.

El sistema no reemplaza la evaluación de ingenieros ni las herramientas especializadas de monitoreo. Su finalidad es complementar el análisis mediante una clasificación experimental.

## 3. Beneficiarios potenciales

Los principales beneficiarios potenciales serían:

- **Ingenieros de producción:** podrían utilizar el sistema como apoyo para analizar condiciones operativas e identificar posibles eventos.
- **Personal de supervisión:** podría obtener una clasificación inicial de los registros para orientar análisis posteriores.
- **Estudiantes e investigadores:** podrían utilizar la aplicación para experimentar con Machine Learning aplicado a la industria petrolera.
- **Equipos de análisis de datos:** podrían utilizar el prototipo como referencia para desarrollar soluciones de clasificación de información operativa.

## 4. Estimación y medición del impacto

El impacto potencial puede evaluarse mediante una comparación entre el tiempo necesario para clasificar registros manualmente y el tiempo requerido utilizando PetroPredict AI.

### 4.1. Metodología propuesta

Se propone realizar una prueba experimental con un conjunto de registros seleccionados del dataset.

El procedimiento sería:

1. Seleccionar una cantidad determinada de registros operativos.
2. Medir cuánto tiempo necesita un especialista para clasificarlos manualmente.
3. Realizar la misma clasificación utilizando PetroPredict AI.
4. Registrar los tiempos empleados en ambos procedimientos.
5. Comparar los resultados y calcular la diferencia.

Para estimar el ahorro de tiempo se utilizaría la siguiente fórmula:

**Ahorro de tiempo (%) =**

((Tiempo manual - Tiempo con sistema) / Tiempo manual) × 100

Por ejemplo, si en una prueba experimental el tiempo manual fuera de 100 minutos y el tiempo utilizando el sistema fuera de 70 minutos, el ahorro estimado sería del 30 %.

Este ejemplo es únicamente ilustrativo y no representa un resultado obtenido durante el desarrollo del proyecto.

La estimación todavía no se ha realizado, por lo que no se presentan porcentajes de ahorro como resultados comprobados.

### 4.2. Indicadores de impacto

Para evaluar el funcionamiento y la utilidad potencial del sistema se proponen los siguientes indicadores:

| Indicador | Qué permite evaluar |
|---|---|
| Tiempo promedio de clasificación | Tiempo necesario para analizar cada registro |
| Cantidad de registros procesados | Capacidad de procesamiento de la herramienta |
| Accuracy | Proporción de predicciones correctas |
| F1 Macro | Rendimiento general considerando todas las clases |
| Recall por evento | Capacidad para identificar cada categoría |
| Errores de clasificación | Cantidad de eventos identificados incorrectamente |
| Ahorro de tiempo | Diferencia entre el procedimiento manual y el asistido |

Estos indicadores permitirían evaluar tanto el rendimiento técnico como el posible beneficio operativo de la herramienta.

## 5. Resultados y alcance del impacto

PetroPredict AI es un prototipo académico. Su finalidad es demostrar cómo los algoritmos de clasificación supervisada pueden utilizarse para analizar datos relacionados con la operación de pozos petroleros.

Durante la evaluación con datos de prueba, el modelo final obtuvo:

| Métrica | Resultado |
|---|---:|
| Accuracy | 75.76 % |
| F1 Macro | 72.67 % |

Aunque los resultados muestran capacidad de clasificación, el rendimiento varía según el evento.

Una limitación importante se observa en la clase 6, correspondiente a restricción rápida en PCK, que obtuvo un recall de 24 %.

Esto significa que el modelo todavía presenta dificultades para identificar una proporción considerable de los registros pertenecientes a esta categoría.

Por ello, el sistema no debe utilizarse como mecanismo autónomo de diagnóstico ni como sustituto de los procedimientos de seguridad y supervisión.

Su impacto actual se limita a demostrar la viabilidad experimental de utilizar Machine Learning para apoyar el análisis inicial de registros operativos.

## 6. Viabilidad del impacto

Desde el punto de vista técnico, el prototipo demuestra que es posible integrar procesamiento de datos, clasificación mediante Machine Learning y una interfaz web.

La aplicación desarrollada con Streamlit permite introducir variables de presión y obtener una clasificación mediante el modelo previamente entrenado.

Para evaluar su utilidad en un entorno real sería necesario:

- Incorporar más variables operativas.
- Mejorar la detección de las clases con menor recall.
- Realizar pruebas con especialistas.
- Evaluar su funcionamiento con datos reales independientes.
- Medir el tiempo de clasificación en condiciones controladas.
- Evaluar la consistencia de las predicciones en diferentes condiciones operativas.

Estas actividades permitirían determinar si la herramienta proporciona beneficios prácticos y si puede adaptarse a las necesidades de análisis de una operación petrolera.

## 7. Conclusión

PetroPredict AI demuestra el potencial de aplicar técnicas de Machine Learning supervisado para clasificar eventos operativos en pozos petroleros.

El sistema ofrece una alternativa experimental para facilitar el análisis de registros de presión y apoyar la identificación inicial de diferentes condiciones operativas.

Los resultados obtenidos muestran que es posible desarrollar un clasificador funcional e integrarlo en una aplicación web accesible.

Sin embargo, las limitaciones de rendimiento, especialmente en la identificación de la clase 6, indican que todavía se necesitan mejoras y validaciones adicionales.

El proyecto constituye una base para desarrollar futuras herramientas de apoyo a la supervisión y análisis de operaciones petroleras, manteniendo siempre la evaluación de especialistas como parte fundamental del proceso.