
from pathlib import Path

import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# CONFIGURACION
# ==========================================

DATA = Path("data/processed")
MODELS = Path("models")
REPORTS = Path("reports")

VARIABLES = ["P-PDG", "P-TPT"]
OBJETIVO = "clase_objetivo"

CLASES = [0, 1, 3, 5, 6]

NOMBRES_CLASES = [
    "Operacion normal",
    "Incremento abrupto de BSW",
    "Slugging severo",
    "Perdida rapida de productividad",
    "Restriccion rapida en PCK"
]


# ==========================================
# EVALUACION DEL MODELO FINAL
# ==========================================

def evaluar_modelo_final():

    print("\n========== PETROPREDICT AI ==========")
    print("Evaluacion del modelo final")

    # 1. Cargar datos
    print("\nCargando conjuntos de datos...")

    train = pd.read_parquet(DATA / "train.parquet")
    val = pd.read_parquet(DATA / "validation.parquet")
    test = pd.read_parquet(DATA / "test.parquet")

    # 2. Combinar entrenamiento y validacion
    desarrollo = pd.concat(
        [train, val],
        ignore_index=True
    )

    # 3. Verificar separacion por archivos
    grupos_desarrollo = set(
        desarrollo["grupo_origen"]
    )

    grupos_test = set(
        test["grupo_origen"]
    )

    assert grupos_desarrollo.isdisjoint(grupos_test), (
        "ERROR: existen archivos compartidos "
        "entre desarrollo y prueba."
    )

    X_train = desarrollo[VARIABLES]
    y_train = desarrollo[OBJETIVO]

    X_test = test[VARIABLES]
    y_test = test[OBJETIVO]

    print("\nDatos cargados correctamente.")
    print("Entrenamiento:", X_train.shape)
    print("Prueba:", X_test.shape)

    # 4. Crear Decision Tree
    print("\nSeleccionando Decision Tree...")

    modelo = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "classifier",
            DecisionTreeClassifier(
                max_depth=12,
                random_state=42
            )
        )
    ])

    # 5. Entrenar modelo
    print("\nEntrenando modelo final...")

    modelo.fit(X_train, y_train)

    print("Entrenamiento completado.")

    # 6. Realizar predicciones
    print("\nEvaluando con datos de prueba...")

    predicciones = modelo.predict(X_test)

    # 7. Calcular metricas
    accuracy = accuracy_score(
        y_test,
        predicciones
    )

    f1_macro = f1_score(
        y_test,
        predicciones,
        labels=CLASES,
        average="macro",
        zero_division=0
    )

    f1_weighted = f1_score(
        y_test,
        predicciones,
        labels=CLASES,
        average="weighted",
        zero_division=0
    )

    print("\n========== RESULTADOS FINALES ==========")

    print("Modelo: Decision Tree")
    print("Max depth: 12")
    print("Accuracy:", round(accuracy, 4))
    print("F1 Macro:", round(f1_macro, 4))
    print("F1 Weighted:", round(f1_weighted, 4))

    # 8. Reporte de clasificacion
    reporte = classification_report(
        y_test,
        predicciones,
        labels=CLASES,
        target_names=NOMBRES_CLASES,
        output_dict=True,
        zero_division=0
    )

    print("\nReporte de clasificacion:")

    print(
        classification_report(
            y_test,
            predicciones,
            labels=CLASES,
            target_names=NOMBRES_CLASES,
            zero_division=0
        )
    )

    # 9. Matriz de confusion
    matriz = confusion_matrix(
        y_test,
        predicciones,
        labels=CLASES
    )

    print("\nMatriz de confusion:")
    print(matriz)

    # 10. Guardar modelo final
    MODELS.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        modelo,
        MODELS / "final_model.pkl"
    )

    # 11. Guardar resultados
    REPORTS.mkdir(
        parents=True,
        exist_ok=True
    )

    pd.DataFrame(
        matriz,
        index=CLASES,
        columns=CLASES
    ).to_csv(
        REPORTS / "matriz_confusion_final.csv"
    )

    pd.DataFrame(
        reporte
    ).transpose().to_csv(
        REPORTS / "evaluacion_final.csv"
    )

    # 12. Guardar resumen de metricas
    resumen = pd.DataFrame([{
        "Modelo": "Decision Tree",
        "Max Depth": 12,
        "Accuracy": accuracy,
        "F1 Macro": f1_macro,
        "F1 Weighted": f1_weighted
    }])

    resumen.to_csv(
        REPORTS / "metricas_modelo_final.csv",
        index=False
    )

    print("\n========== ARCHIVOS GENERADOS ==========")

    print("Modelo: models/final_model.pkl")
    print("Evaluacion: reports/evaluacion_final.csv")
    print("Matriz: reports/matriz_confusion_final.csv")
    print("Metricas: reports/metricas_modelo_final.csv")

    print("\n========== PROCESO COMPLETADO ==========")


# ==========================================
# EJECUCION
# ==========================================

if __name__ == "__main__":
    evaluar_modelo_final()
