
from pathlib import Path
import pandas as pd

# Rutas
ENTRADA = Path("data/processed/subconjunto_3w.parquet")
SALIDA = Path("data/processed/dataset_limpio.parquet")

def limpiar_datos():

    print("Cargando subconjunto...")
    df = pd.read_parquet(ENTRADA)

    registros_originales = len(df)

    # Verificar variables principales
    variables = ["P-PDG", "P-TPT"]

    print("\nValores antes de la limpieza:")
    print(df[variables].isna().sum())

    # Los valores no positivos de P-PDG
    # se consideran mediciones no disponibles.
    df.loc[df["P-PDG"] <= 0, "P-PDG"] = float("nan")

    # Verificar valores infinitos
    df[variables] = df[variables].replace(
        [float("inf"), float("-inf")],
        float("nan")
    )

    # No eliminar registros.
    # La imputacion se realizara despues de separar
    # entrenamiento, validacion y prueba.

    print("\nValores despues de la limpieza:")
    print(df[variables].isna().sum())

    print("\nDistribucion de clases:")
    print(df["clase_objetivo"].value_counts().sort_index())

    # Guardar datos limpios
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(SALIDA, index=False)

    print("\n========== RESULTADO ==========")
    print("Registros originales:", registros_originales)
    print("Registros finales:", len(df))
    print("Archivo generado:", SALIDA)
    print("Limpieza completada.")


if __name__ == "__main__":
    limpiar_datos()
