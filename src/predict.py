
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
RUTA_MODELO = BASE_DIR / "models" / "final_model.pkl"

EVENTOS = {
    0: "Operacion normal",
    1: "Incremento abrupto de BSW",
    3: "Slugging severo",
    5: "Perdida rapida de productividad",
    6: "Restriccion rapida en PCK"
}


def cargar_modelo():

    if not RUTA_MODELO.exists():
        raise FileNotFoundError(
            f"No se encontro el modelo: {RUTA_MODELO}"
        )

    return joblib.load(RUTA_MODELO)


def predecir_evento(p_pdg, p_tpt, modelo=None):

    try:
        p_tpt = float(p_tpt)
    except (TypeError, ValueError):
        raise ValueError("P-TPT debe ser un numero valido.")

    if not np.isfinite(p_tpt) or p_tpt <= 0:
        raise ValueError("P-TPT debe ser positivo y finito.")

    if p_pdg is None or pd.isna(p_pdg):
        p_pdg = np.nan
    else:
        try:
            p_pdg = float(p_pdg)
        except (TypeError, ValueError):
            raise ValueError("P-PDG debe ser un numero valido.")

        if not np.isfinite(p_pdg):
            raise ValueError("P-PDG debe ser finito.")

        if p_pdg <= 0:
            p_pdg = np.nan

    datos = pd.DataFrame([{
        "P-PDG": p_pdg,
        "P-TPT": p_tpt
    }])

    if modelo is None:
        modelo = cargar_modelo()

    clase = int(modelo.predict(datos)[0])
    probabilidades = modelo.predict_proba(datos)[0]

    puntuaciones = {
        int(c): round(float(p) * 100, 2)
        for c, p in zip(modelo.classes_, probabilidades)
    }

    indice = list(modelo.classes_).index(clase)
    confianza = float(probabilidades[indice]) * 100

    return {
        "clase": clase,
        "evento": EVENTOS.get(clase, "Evento desconocido"),
        "confianza_modelo": round(confianza, 2),
        "probabilidades": puntuaciones,
        "P-PDG": p_pdg,
        "P-TPT": p_tpt
    }
