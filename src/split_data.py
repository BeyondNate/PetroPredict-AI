
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# Rutas
ENTRADA = Path("data/processed/dataset_limpio.parquet")
SALIDA = Path("data/processed")

CLASES = {0, 1, 3, 5, 6}


def separar_datos():

    print("Cargando dataset limpio...")
    df = pd.read_parquet(ENTRADA)

    # Identificador unico por clase y archivo
    df["grupo_origen"] = (
        df["clase_objetivo"].astype(str)
        + "_"
        + df["archivo_origen"]
    )

    y = df["clase_objetivo"]
    grupos = df["grupo_origen"]

    # Separacion: 80% desarrollo y 20% prueba
    print("\nSeparando entrenamiento y prueba...")

    division_externa = None

    for semilla in range(42, 142):

        cv = StratifiedGroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=semilla
        )

        for train_idx, test_idx in cv.split(df, y, grupos):

            train_temp = df.iloc[train_idx]
            test = df.iloc[test_idx]

            if (
                set(train_temp["clase_objetivo"].unique()) == CLASES
                and set(test["clase_objetivo"].unique()) == CLASES
            ):
                division_externa = (train_idx, test_idx)
                break

        if division_externa is not None:
            break

    if division_externa is None:
        raise ValueError("No se encontro una division valida.")

    train_idx, test_idx = division_externa

    train_temp = df.iloc[train_idx].copy()
    test = df.iloc[test_idx].copy()

    # Separar entrenamiento y validacion
    print("Separando entrenamiento y validacion...")

    division_interna = None

    for semilla in range(42, 142):

        cv = StratifiedGroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=semilla
        )

        for train_idx, val_idx in cv.split(
            train_temp,
            train_temp["clase_objetivo"],
            train_temp["grupo_origen"]
        ):

            train = train_temp.iloc[train_idx]
            val = train_temp.iloc[val_idx]

            if (
                set(train["clase_objetivo"].unique()) == CLASES
                and set(val["clase_objetivo"].unique()) == CLASES
            ):
                division_interna = (train_idx, val_idx)
                break

        if division_interna is not None:
            break

    if division_interna is None:
        raise ValueError("No se encontro una division interna valida.")

    train_idx, val_idx = division_interna

    train = train_temp.iloc[train_idx].copy()
    val = train_temp.iloc[val_idx].copy()

    # Comprobar que no existan archivos compartidos
    grupos_train = set(train["grupo_origen"])
    grupos_val = set(val["grupo_origen"])
    grupos_test = set(test["grupo_origen"])

    assert grupos_train.isdisjoint(grupos_val)
    assert grupos_train.isdisjoint(grupos_test)
    assert grupos_val.isdisjoint(grupos_test)

    # Guardar conjuntos
    SALIDA.mkdir(parents=True, exist_ok=True)

    train.to_parquet(SALIDA / "train.parquet", index=False)
    val.to_parquet(SALIDA / "validation.parquet", index=False)
    test.to_parquet(SALIDA / "test.parquet", index=False)

    print("\n========== RESULTADOS ==========")

    for nombre, conjunto in [
        ("ENTRENAMIENTO", train),
        ("VALIDACION", val),
        ("PRUEBA", test)
    ]:

        print(f"\n{nombre}")
        print("Registros:", len(conjunto))
        print("Archivos:", conjunto["grupo_origen"].nunique())
        print(
            "Clases:",
            conjunto["clase_objetivo"].value_counts().sort_index().to_dict()
        )

    print("\n========== VERIFICACION ==========")
    print("Sin archivos compartidos entre conjuntos: OK")
    print("Todas las clases presentes: OK")

    print("\nArchivos guardados en:", SALIDA)


if __name__ == "__main__":
    separar_datos()
