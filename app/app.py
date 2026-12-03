
import sys
from pathlib import Path

import streamlit as st
import pandas as pd

# Permitir importar modulos desde src
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.predict import (
    cargar_modelo,
    predecir_evento,
    EVENTOS
)


# Configuracion de la pagina
st.set_page_config(
    page_title="PetroPredict AI",
    page_icon="P",
    layout="wide"
)


# Estilos visuales
st.markdown("""
<style>
    .main-title {
        font-size: 38px;
        font-weight: 700;
        color: #1976D2;
    }

    .subtitle {
        color: #777777;
        font-size: 16px;
    }

    .result-card {
        padding: 22px;
        border-radius: 12px;
        background-color: #E8F5E9;
        color: #1B5E20;
        margin-top: 15px;
    }
</style>
""", unsafe_allow_html=True)


# Cargar modelo una sola vez
@st.cache_resource
def obtener_modelo():
    return cargar_modelo()


# Encabezado
st.markdown(
    '<div class="main-title">PetroPredict AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Sistema de clasificacion de eventos en pozos petroleros'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# Descripcion
st.markdown("### Panel de prediccion")

st.write(
    "Introduce las presiones del pozo para obtener "
    "una clasificacion mediante el modelo de Machine Learning."
)


# Entradas
col1, col2 = st.columns(2)

with col1:

    pdg_disponible = st.checkbox(
        "P-PDG esta disponible",
        value=True
    )

    if pdg_disponible:

        p_pdg = st.number_input(
            "Presion P-PDG (Pa)",
            min_value=0.0,
            value=18000000.0,
            step=100000.0
        )

    else:
        p_pdg = None
        st.info("P-PDG se tratara como valor no disponible.")

with col2:

    p_tpt = st.number_input(
        "Presion P-TPT (Pa)",
        min_value=1.0,
        value=14000000.0,
        step=100000.0
    )


st.divider()


# Boton de prediccion
if st.button(
    "Analizar pozo",
    type="primary",
    use_container_width=True
):

    try:

        modelo = obtener_modelo()

        resultado = predecir_evento(
            p_pdg,
            p_tpt,
            modelo
        )

        st.session_state["resultado"] = resultado

    except Exception as error:

        st.error(f"No se pudo realizar la prediccion: {error}")


# Mostrar resultados
if "resultado" in st.session_state:

    resultado = st.session_state["resultado"]

    st.markdown("## Resultado del analisis")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Evento identificado",
            resultado["evento"]
        )

        st.metric(
            "Clase 3W",
            resultado["clase"]
        )

    with col2:

        st.metric(
            "Puntuacion del modelo",
            f'{resultado["confianza_modelo"]:.2f}%'
        )

        st.metric(
            "P-TPT ingresada",
            f'{resultado["P-TPT"]:,.0f} Pa'
        )

    if pd.isna(resultado["P-PDG"]):

        st.info("La medicion P-PDG no estaba disponible.")

    else:

        st.metric(
            "P-PDG ingresada",
            f'{resultado["P-PDG"]:,.0f} Pa'
        )

    st.markdown("### Puntuaciones por evento")

    probabilidades = resultado["probabilidades"]

    tabla = pd.DataFrame({
        "Evento": [
            EVENTOS[c] for c in probabilidades
        ],
        "Puntuacion (%)": list(probabilidades.values())
    })

    tabla = tabla.sort_values(
        "Puntuacion (%)",
        ascending=False
    )

    st.bar_chart(
        tabla.set_index("Evento"),
        y="Puntuacion (%)"
    )

    st.dataframe(
        tabla,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Las puntuaciones representan las salidas del modelo "
        "predictivo. No son probabilidades calibradas ni "
        "confirman por si solas un evento real."
    )


# Pie de pagina
st.divider()

st.markdown(
    "**PetroPredict AI** | Proyecto academico de Machine Learning"
)

st.caption(
    "Sistema experimental de clasificacion basado en el dataset 3W. "
    "No sustituye la supervision de ingenieros petroleros."
)
