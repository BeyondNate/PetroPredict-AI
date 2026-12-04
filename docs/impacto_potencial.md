
# Impacto potencial de PetroPredict AI

## 1. Contexto

PetroPredict AI es un sistema experimental de Machine Learning diseñado para clasificar eventos operativos en pozos petroleros utilizando variables de presión del dataset 3W.

El sistema utiliza P-PDG y P-TPT para identificar cinco categorías: operación normal, incremento abrupto de BSW, slugging severo, pérdida rápida de productividad y restricción rápida en PCK.

El modelo final, basado en Decision Tree, obtuvo un Accuracy de 75.76 % y un F1 Macro de 72.67 % durante la evaluación con datos de prueba.

## 2. Impacto potencial en la industria petrolera

La aplicación podría contribuir a facilitar el análisis de las condiciones operativas de los pozos petroleros.

Entre sus posibles beneficios se encuentran:

- Facilitar la clasificación inicial de eventos operativos.
- Reducir el trabajo manual de clasificación de registros.
- Apoyar la supervisión de condiciones operativas.
- Proporcionar una herramienta de apoyo para el análisis de datos petroleros.

El sistema no reemplaza la evaluación de ingenieros ni las herramientas especializadas de monitoreo.

## 3. Beneficiarios potenciales

- **Ingenieros de producción:** podrían utilizar el sistema como apoyo para analizar condiciones operativas.
- **Personal de supervisión:** podría obtener una clasificación inicial de los registros.
- **Estudiantes e investigadores:** podrían utilizar la aplicación para experimentar con Machine Learning aplicado a la industria petrolera.

## 4. Estimación y medición del impacto

El impacto potencial puede evaluarse mediante el tiempo necesario para clasificar registros manualmente frente al tiempo requerido utilizando PetroPredict AI.

Se propone utilizar la siguiente fórmula:

Ahorro de tiempo (%) = ((Tiempo manual - Tiempo con sistema) / Tiempo manual) × 100

Por ejemplo, en una prueba experimental se podría seleccionar una cantidad determinada de registros y medir cuánto tiempo necesita un especialista para clasificarlos manualmente y cuánto tarda utilizando la aplicación.

La comparación permitiría estimar el ahorro de tiempo y evaluar si la herramienta facilita el trabajo.

Esta estimación todavía no se ha realizado, por lo que no se presentan porcentajes de ahorro como resultados comprobados.

También se proponen los siguientes indicadores:

- Tiempo promedio de clasificación por registro.
- Cantidad de registros procesados.
- Accuracy y F1 Macro del modelo.
- Recall individual de cada evento.
- Cantidad de eventos clasificados incorrectamente.

## 5. Alcance del impacto

PetroPredict AI es un prototipo académico. Su finalidad es demostrar cómo los algoritmos de clasificación pueden utilizarse para analizar datos relacionados con la operación de pozos petroleros.

Su aplicación podría facilitar el análisis inicial de registros, especialmente en escenarios donde se procesan grandes cantidades de información.

Sin embargo, el modelo presenta limitaciones de rendimiento. Por ejemplo, la clase correspondiente a restricción rápida en PCK obtuvo un recall de 24 %, lo que indica que todavía existen dificultades para identificar este evento.

Por ello, el sistema no debe utilizarse como mecanismo autónomo de diagnóstico ni como sustituto de los procedimientos de seguridad y supervisión.

## 6. Viabilidad del impacto

Desde el punto de vista técnico, el prototipo demuestra que es posible integrar procesamiento de datos, clasificación mediante Machine Learning y una interfaz web.

Para evaluar su utilidad en un entorno real sería necesario:

- Incorporar más variables operativas.
- Mejorar la detección de las clases con menor recall.
- Realizar pruebas con especialistas.
- Evaluar su funcionamiento con datos reales independientes.
- Medir el tiempo de clasificación en condiciones controladas.

## 7. Conclusión

PetroPredict AI demuestra el potencial de aplicar técnicas de Machine Learning para clasificar eventos operativos en pozos petroleros.

El sistema ofrece una alternativa experimental para facilitar el análisis de registros de presión y apoyar la identificación inicial de condiciones operativas.

Aunque los resultados obtenidos muestran oportunidades de mejora, el proyecto constituye una base para desarrollar herramientas de apoyo a la supervisión y análisis de operaciones petroleras.
