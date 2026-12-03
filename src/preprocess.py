
from pathlib import Path
import random
import pandas as pd

# Configuracion
BASE = Path("data/raw/3W-oficial/dataset")
SALIDA = Path("data/processed")

CLASES = [0, 1, 3, 5, 6]
VARIABLES = ["P-PDG", "P-TPT", "class"]

ARCHIVOS_POR_CLASE = 20
MAX_REGISTROS_POR_ARCHIVO = 5000
SEMILLA = 42


def crear_subconjunto():

    random.seed(SEMILLA)
    SALIDA.mkdir(parents=True, exist_ok=True)

    partes = []

    print("Iniciando seleccion del dataset...")

    for clase in CLASES:

        carpeta = BASE / str(clase)
        archivos = list(carpeta.glob("*.parquet"))

        seleccionados = random.sample(
            archivos,
            min(ARCHIVOS_POR_CLASE, len(archivos))
        )

        registros_clase = 0

        for archivo in seleccionados:

            df = pd.read_parquet(archivo)

            # Normalizar etiquetas transitorias
            etiqueta = pd.to_numeric(
                df["class"], errors="coerce"
            )
            etiqueta = etiqueta.where(
                etiqueta < 100, etiqueta - 100
            )

            # Filtrar clase y variables disponibles
            datos = df.loc[
                (etiqueta == clase)
                & df["P-PDG"].notna()
                & df["P-TPT"].notna(),
                VARIABLES
            ].copy()

            if datos.empty:
                continue

            # Limitar registros por archivo
            if len(datos) > MAX_REGISTROS_POR_ARCHIVO:
                datos = datos.sample(
                    n=MAX_REGISTROS_POR_ARCHIVO,
                    random_state=SEMILLA
                )

            # Conservar informacion de origen
            datos["clase_objetivo"] = clase
            datos["archivo_origen"] = archivo.name

            # Recuperar timestamp del indice
            datos = datos.reset_index()

            partes.append(datos)
            registros_clase += len(datos)

        print(
            f"Clase {clase}: "
            f"{registros_clase:,} registros seleccionados"
        )

    # Unir todas las clases
    resultado = pd.concat(partes, ignore_index=True)

    # Guardar subconjunto
    destino = SALIDA / "subconjunto_3w.parquet"
    resultado.to_parquet(destino, index=False)

    # Guardar resumen
    resumen = (
        resultado["clase_objetivo"]
        .value_counts()
        .sort_index()
    )

    resumen.to_csv(SALIDA / "resumen_clases.csv")

    print("\n========== RESULTADO FINAL ==========")
    print(resumen)
    print("\nTotal de registros:", len(resultado))
    print("Archivo guardado:", destino)


if __name__ == "__main__":
    crear_subconjunto()
