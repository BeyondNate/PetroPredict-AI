
from pathlib import Path
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedGroupKFold
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

DATA = Path("data/processed")
MODELS = Path("models")

VARIABLES = ["P-PDG", "P-TPT"]
OBJETIVO = "clase_objetivo"


def optimizar_modelos():

    print("Cargando datos de entrenamiento y validacion...")

    train = pd.read_parquet(DATA / "train.parquet")
    val = pd.read_parquet(DATA / "validation.parquet")

    X_train = train[VARIABLES]
    y_train = train[OBJETIVO]
    grupos = train["grupo_origen"]

    X_val = val[VARIABLES]
    y_val = val[OBJETIVO]

    cv = StratifiedGroupKFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    )

    modelos = {
        "Decision Tree": {
            "modelo": DecisionTreeClassifier(random_state=42),
            "parametros": {
                "classifier__max_depth": [8, 10, 12, 15, 20, None],
                "classifier__min_samples_split": [2, 10, 20],
                "classifier__min_samples_leaf": [1, 5, 10, 20],
                "classifier__class_weight": [None, "balanced"]
            }
        },

        "Random Forest": {
            "modelo": RandomForestClassifier(
                random_state=42,
                n_jobs=1
            ),
            "parametros": {
                "classifier__n_estimators": [100, 150],
                "classifier__max_depth": [10, 15, 20, None],
                "classifier__min_samples_split": [2, 10],
                "classifier__min_samples_leaf": [1, 5],
                "classifier__max_features": ["sqrt", 0.8],
                "classifier__class_weight": [
                    None, "balanced_subsample"
                ]
            }
        }
    }

    resultados = []

    MODELS.mkdir(parents=True, exist_ok=True)

    for nombre, configuracion in modelos.items():

        print(f"\n========== {nombre} ==========")

        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", configuracion["modelo"])
        ])

        busqueda = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=configuracion["parametros"],
            n_iter=5,
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
            random_state=42,
            verbose=1,
            refit=True
        )

        busqueda.fit(
            X_train,
            y_train,
            groups=grupos
        )

        mejor_modelo = busqueda.best_estimator_

        predicciones = mejor_modelo.predict(X_val)

        accuracy = accuracy_score(y_val, predicciones)
        f1_macro = f1_score(
            y_val,
            predicciones,
            average="macro"
        )

        print("\nMejores parametros:")
        print(busqueda.best_params_)

        print("\nF1 Macro en validacion cruzada:")
        print(round(busqueda.best_score_, 4))

        print("\nResultados en validacion:")
        print("Accuracy:", round(accuracy, 4))
        print("F1 Macro:", round(f1_macro, 4))

        print("\nReporte de clasificacion:")
        print(classification_report(
            y_val,
            predicciones,
            zero_division=0
        ))

        nombre_archivo = nombre.lower().replace(" ", "_")

        joblib.dump(
            mejor_modelo,
            MODELS / f"{nombre_archivo}_tuned.pkl"
        )

        resultados.append({
            "Modelo": nombre,
            "CV F1 Macro": busqueda.best_score_,
            "Validation Accuracy": accuracy,
            "Validation F1 Macro": f1_macro,
            "Mejores parametros": str(busqueda.best_params_)
        })

    tabla = pd.DataFrame(resultados)

    tabla.to_csv(
        "reports/modelos_optimizados.csv",
        index=False
    )

    print("\n========== COMPARACION OPTIMIZADA ==========")
    print(tabla.to_string(index=False))

    print("\nResultados guardados en reports/modelos_optimizados.csv")


if __name__ == "__main__":
    optimizar_modelos()
