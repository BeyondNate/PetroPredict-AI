from pathlib import Path
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

# ---------------------------------------------------------------------
# RUTAS E IMPORTACIONES DEL PROYECTO
# ---------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import cargar_modelo, predecir_evento, EVENTOS


st.set_page_config(
    page_title="PETROPREDICT AI",
    page_icon="◈",
    layout="wide"
)

# ---------------------------------------------------------------------
# ESTILOS
# ---------------------------------------------------------------------
st.html("""
<style>
.hero{position:relative;overflow:hidden;padding:1.8rem 2rem;border:1px solid #2b425b;border-radius:24px;background:linear-gradient(120deg,#172438 0%,#132b3d 58%,#103d43 100%);margin:0 0 1.35rem;box-shadow:0 18px 42px rgba(2,8,23,.22)}
.hero:after{content:"";position:absolute;right:-7rem;top:-12rem;width:25rem;height:25rem;border:1px solid rgba(20,184,166,.18);border-radius:50%;box-shadow:0 0 0 30px rgba(20,184,166,.035),0 0 0 60px rgba(20,184,166,.025)}
.hero .eyebrow{position:relative;z-index:1;color:#5eead4;letter-spacing:.16em;font-size:.72rem;font-weight:700;text-transform:uppercase}
.hero h1{position:relative;z-index:1;margin:.35rem 0 .4rem;color:#f1f5f9;font-size:clamp(1.7rem,3vw,2.35rem);letter-spacing:-.035em}
.hero .muted{position:relative;z-index:1;color:#a8bacb;max-width:55rem;line-height:1.55}
.brand-mark{font-size:1.18rem;font-weight:750;letter-spacing:.025em;color:#f1f5f9}
.brand-sub{color:#94a3b8;font-size:.82rem;line-height:1.45;margin:.35rem 0 .8rem}
.section-note{color:#94a3b8;font-size:.9rem;line-height:1.55;margin-top:-.45rem;margin-bottom:1rem}
.eyebrow-line{color:#5eead4;font-size:.72rem;font-weight:700;letter-spacing:.12em;text-transform:uppercase}
.prediction-lead{color:#94a3b8;font-size:.92rem;line-height:1.6;margin:.2rem 0 1rem}
.prediction-group-title{color:#5eead4;font-size:.72rem;font-weight:750;letter-spacing:.12em;text-transform:uppercase;margin-bottom:.35rem}
.prediction-result-title{color:#5eead4;font-size:.72rem;font-weight:750;letter-spacing:.14em;text-transform:uppercase}
.prediction-event{font-size:1.45rem;font-weight:750;color:#f1f5f9;line-height:1.25;margin:.35rem 0}
.st-key-predict_submit button{background:#14B8A6!important;color:#062321!important;border:1px solid #5eead4!important;border-radius:12px!important;font-weight:750!important;box-shadow:0 8px 22px rgba(20,184,166,.18)!important;min-height:3rem}
.st-key-predict_submit button:hover{background:#2dd4bf!important;transform:translateY(-1px)}
@media(max-width:768px){.hero{padding:1.25rem 1.2rem;border-radius:18px}.hero:after{right:-14rem}.section-note{font-size:.86rem}}
</style>
""")


# ---------------------------------------------------------------------
# CARGA DE ARCHIVOS REALES DEL REPOSITORIO
# ---------------------------------------------------------------------
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"
MODEL_PATH = ROOT / "models" / "final_model.pkl"

DATA_CANDIDATES = [
    DATA_DIR / "dataset_limpio.parquet",
    DATA_DIR / "subconjunto_3w.parquet",
]

REPORT_CANDIDATES = {
    "comparison": [
        REPORT_DIR / "comparacion_modelos.csv",
        REPORT_DIR / "comparacion_modelos_final.csv",
    ],
    "final_metrics": [
        REPORT_DIR / "metricas_modelo_final.csv",
    ],
    "class_report": [
        REPORT_DIR / "evaluacion_final.csv",
    ],
    "confusion": [
        REPORT_DIR / "matriz_confusion_final.csv",
    ],
    "tuning": [
        REPORT_DIR / "modelos_optimizados.csv",
    ],
}


def first_existing(paths):
    return next((path for path in paths if path.exists()), None)


@st.cache_data(show_spinner=False)
def load_processed_data():
    """Carga el dataset procesado siguiendo las rutas creadas por src/preprocess.py y src/clean.py."""
    data_path = first_existing(DATA_CANDIDATES)

    if data_path is not None:
        df = pd.read_parquet(data_path)
        return df, data_path

    # Alternativa: si solo existen los tres conjuntos separados,
    # se combinan para las vistas exploratorias (no para reentrenar).
    split_paths = [
        DATA_DIR / "train.parquet",
        DATA_DIR / "validation.parquet",
        DATA_DIR / "test.parquet",
    ]
    existing_splits = [path for path in split_paths if path.exists()]

    if existing_splits:
        frames = [pd.read_parquet(path) for path in existing_splits]
        return pd.concat(frames, ignore_index=True), DATA_DIR / "train-validation-test"

    return None, None


@st.cache_data(show_spinner=False)
def load_csv(path_string):
    try:
        return pd.read_csv(path_string)
    except Exception:
        return None


def load_first_csv(candidate_paths):
    path = first_existing(candidate_paths)
    if path is None:
        return None, None
    return load_csv(str(path)), path


@st.cache_resource(show_spinner="Cargando modelo entrenado...")
def get_model():
    return cargar_modelo()


def normalize_metrics_table(df):
    """Normaliza los nombres de columnas de los CSV de comparación."""
    if df is None or df.empty:
        return None

    rename = {}
    for col in df.columns:
        key = str(col).strip().lower().replace("_", " ").replace("-", " ")
        if key in {"modelo", "model"}:
            rename[col] = "Modelo"
        elif key == "accuracy":
            rename[col] = "Accuracy"
        elif key in {"f1 macro", "macro f1", "f1 macro score"}:
            rename[col] = "F1 Macro"
        elif key in {"f1 weighted", "weighted f1", "f1 weighted score"}:
            rename[col] = "F1 Weighted"
    df = df.rename(columns=rename)

    required = {"Modelo", "Accuracy", "F1 Macro"}
    if not required.issubset(df.columns):
        return df

    for col in ["Accuracy", "F1 Macro", "F1 Weighted"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def metric_value(final_metrics, column, fallback=None):
    if final_metrics is None or final_metrics.empty or column not in final_metrics.columns:
        return fallback
    value = pd.to_numeric(final_metrics.iloc[0][column], errors="coerce")
    return fallback if pd.isna(value) else float(value)


@st.cache_resource(show_spinner=False)
def load_model_safely():
    return cargar_modelo()


def hero(title, subtitle):
    st.markdown(
        f'<div class="hero"><div class="eyebrow">PETROPREDICT AI / 3W · ANALÍTICA OPERACIONAL</div>'
        f'<h1>{title}</h1><div class="muted">{subtitle}</div></div>',
        unsafe_allow_html=True
    )


def style_chart(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Arial, sans-serif", "color": "#CBD5E1", "size": 12},
        colorway=["#14B8A6", "#38BDF8", "#A78BFA", "#F59E0B", "#F87171", "#34D399"],
        margin={"l": 16, "r": 16, "t": 52, "b": 18},
        hoverlabel={"bgcolor": "#172438", "bordercolor": "#334155", "font_color": "#E2E8F0"},
        legend={"bgcolor": "rgba(0,0,0,0)", "orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,.12)", linecolor="rgba(148,163,184,.18)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,.12)", linecolor="rgba(148,163,184,.18)")
    return fig


def class_column(df):
    for col in ["clase_objetivo", "class", "Clase", "clase"]:
        if col in df.columns:
            return col
    return None


def event_name(value):
    try:
        return EVENTOS.get(int(value), f"Clase {value}")
    except (TypeError, ValueError):
        return str(value)


def show_missing_data_message():
    st.warning(
        "No se encontró el dataset procesado. La aplicación buscó "
        "`data/processed/dataset_limpio.parquet` y "
        "`data/processed/subconjunto_3w.parquet`."
    )
    st.markdown(
        "Para generarlos, ejecuta desde la raíz del proyecto:\n\n"
        "```powershell\n"
        "python -m src.preprocess\n"
        "python -m src.clean\n"
        "```"
    )


# Cargar datos y reportes una sola vez por sesión/cambio de archivo.
df_data, data_source = load_processed_data()
comparison_raw, comparison_path = load_first_csv(REPORT_CANDIDATES["comparison"])
comparison = normalize_metrics_table(comparison_raw)
final_metrics, final_metrics_path = load_first_csv(REPORT_CANDIDATES["final_metrics"])
class_report, class_report_path = load_first_csv(REPORT_CANDIDATES["class_report"])
confusion_raw, confusion_path = load_first_csv(REPORT_CANDIDATES["confusion"])
tuning, tuning_path = load_first_csv(REPORT_CANDIDATES["tuning"])

# La columna objetivo se normaliza para las vistas de análisis.
if df_data is not None:
    TARGET_COL = class_column(df_data)
else:
    TARGET_COL = None


# ---------------------------------------------------------------------
# NAVEGACIÓN
# ---------------------------------------------------------------------
st.sidebar.markdown(
    '<div class="brand-mark">◈ PETROPREDICT <span style="color:#5eead4">AI</span></div>'
    '<div class="brand-sub">Inteligencia operacional · 3W Petrobras</div>',
    unsafe_allow_html=True
)
st.sidebar.badge("Dataset 3W · cinco clases", icon=":material/database:", color="green")
st.sidebar.markdown("##### ÁREA DE TRABAJO")

nav_icons = {
    "Dashboard": "◫",
    "Exploración": "⌕",
    "Eventos": "◈",
    "Machine Learning": "▥",
    "Predicción": "◉",
    "Información": "ⓘ",
}
page = st.sidebar.radio(
    "NAVEGACIÓN",
    ["Dashboard", "Exploración", "Eventos", "Machine Learning", "Predicción", "Información"],
    format_func=lambda item: f"{nav_icons[item]}   {item}"
)
st.sidebar.caption("SISTEMA LOCAL · MODELO ENTRENADO")
st.sidebar.caption("Prototipo académico · La salida requiere revisión técnica")


# ---------------------------------------------------------------------
# DICCIONARIO DE VARIABLES DEL PROYECTO
# ---------------------------------------------------------------------
variable_dictionary = {
    "P-PDG": ("Presión", "Presión de fondo medida por el sensor permanente (PDG)", "Pa"),
    "P-TPT": ("Presión", "Presión submarina en el transductor TPT", "Pa"),
    "class": ("Etiqueta operacional", "Etiqueta original del registro 3W", "—"),
    "clase_objetivo": ("Etiqueta operacional", "Clase seleccionada para el entrenamiento", "—"),
    "archivo_origen": ("Procedencia", "Archivo original del que procede el registro", "—"),
    "grupo_origen": ("Agrupación", "Identificador usado para separar grupos sin fuga de datos", "—"),
    "timestamp": ("Tiempo", "Instante asociado al registro", "—"),
}


# ---------------------------------------------------------------------
# DASHBOARD
# ---------------------------------------------------------------------
if page == "Dashboard":
    hero(
        "Lectura operacional, con evidencia.",
        "Clasificador supervisado de condiciones registradas en pozos petroleros. No estima fallas futuras."
    )

    rows = len(df_data) if df_data is not None else None
    classes_count = (
        int(df_data[TARGET_COL].nunique())
        if df_data is not None and TARGET_COL is not None else None
    )

    selected_model = "Decision Tree"
    final_accuracy = metric_value(final_metrics, "Accuracy")
    final_f1 = metric_value(final_metrics, "F1 Macro")
    final_weighted = metric_value(final_metrics, "F1 Weighted")

    with st.container(border=True):
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Registros disponibles", f"{rows:,}" if rows is not None else "No cargados")
        k2.metric("Clases observadas", classes_count if classes_count is not None else "—")
        k3.metric("Macro F1 · prueba", f"{final_f1:.2%}" if final_f1 is not None else "No disponible")
        k4.metric("Modelo final", selected_model if MODEL_PATH.exists() else "No encontrado")

    st.subheader("Resumen del sistema")
    left, right = st.columns([1.05, 1.25])

    with left, st.container(border=True):
        st.markdown('<div class="eyebrow-line">OBJETIVO DEL MODELO</div>', unsafe_allow_html=True)
        st.write(
            "Clasificar observaciones del dataset 3W utilizando las presiones P-PDG y P-TPT. "
            "La salida constituye una referencia experimental y no un diagnóstico autónomo."
        )
        st.caption("Modelo documentado: Decision Tree · profundidad máxima 12.")
        if data_source is not None:
            st.caption(f"Datos cargados desde: `{data_source.relative_to(ROOT) if data_source.is_relative_to(ROOT) else data_source}`")

    with right, st.container(border=True):
        st.markdown('<div class="eyebrow-line">COMPARATIVA · MACRO F1</div>', unsafe_allow_html=True)
        if comparison is not None and {"Modelo", "F1 Macro"}.issubset(comparison.columns):
            plot_df = comparison.dropna(subset=["F1 Macro"]).sort_values("F1 Macro", ascending=True)
            colors = {
                row["Modelo"]: "#14B8A6" if row["Modelo"] == selected_model else "#527086"
                for _, row in plot_df.iterrows()
            }
            fig = px.bar(
                plot_df,
                x="F1 Macro",
                y="Modelo",
                orientation="h",
                color="Modelo",
                color_discrete_map=colors,
                text="F1 Macro",
                labels={"F1 Macro": "F1 Macro", "Modelo": "Modelo"}
            )
            fig.update_traces(texttemplate="%{text:.3f}", textposition="outside", cliponaxis=False)
            fig.update_xaxes(range=[0, 1], title=None)
            fig.update_yaxes(title=None)
            st.plotly_chart(style_chart(fig), width="stretch", config={"displayModeBar": False})
        else:
            st.info("No se encontró `reports/comparacion_modelos.csv`. La aplicación no inventa resultados.")

    if final_metrics is not None:
        st.subheader("Resultado de la evaluación final")
        st.caption("Métricas leídas desde reports/metricas_modelo_final.csv.")
        st.dataframe(final_metrics, hide_index=True, width="stretch")
    elif comparison is not None:
        st.subheader("Comparación inicial de modelos")
        st.dataframe(comparison, hide_index=True, width="stretch")
        st.caption("Esta tabla corresponde a la comparación de modelos, no sustituye las métricas finales del conjunto de prueba.")


# ---------------------------------------------------------------------
# EXPLORACIÓN
# ---------------------------------------------------------------------
elif page == "Exploración":
    hero("Exploración de datos", "Auditoría, balance, procedencia y comportamiento de las variables.")

    if df_data is None:
        show_missing_data_message()
    else:
        df = df_data
        target = TARGET_COL

        if target is None:
            st.error("El dataset se cargó, pero no contiene una columna de clase reconocida.")
            st.write("Columnas encontradas:", list(df.columns))
        else:
            counts = df[target].value_counts(dropna=False).sort_index()
            c1, c2, c3 = st.columns(3)
            c1.metric("Registros", f"{len(df):,}")
            c2.metric("Clases", int(df[target].nunique()))
            c3.metric("Archivos de origen", int(df["archivo_origen"].nunique()) if "archivo_origen" in df else "No disponible")

            left, right = st.columns(2)
            class_counts = counts.rename_axis("Clase").reset_index(name="Registros")
            class_counts["Evento"] = class_counts["Clase"].map(event_name)
            left.plotly_chart(
                style_chart(px.bar(
                    class_counts, x="Evento", y="Registros",
                    title="Distribución de clases",
                    labels={"Evento": "Evento", "Registros": "Observaciones"}
                )),
                width="stretch",
                config={"displayModeBar": False}
            )

            if "archivo_origen" in df.columns:
                source_counts = df["archivo_origen"].value_counts().head(12).rename_axis("Archivo").reset_index(name="Registros")
                right.plotly_chart(
                    style_chart(px.bar(
                        source_counts, x="Archivo", y="Registros",
                        title="Principales archivos de origen",
                        labels={"Archivo": "Archivo", "Registros": "Observaciones"}
                    )),
                    width="stretch",
                    config={"displayModeBar": False}
                )
            else:
                right.info("El archivo cargado no incluye la columna `archivo_origen`.")

            st.subheader("Disponibilidad de las presiones")
            pressure_features = [col for col in ["P-PDG", "P-TPT"] if col in df.columns]
            if pressure_features:
                missing_df = pd.DataFrame({
                    "Variable": pressure_features,
                    "Valores ausentes (%)": [df[col].isna().mean() * 100 for col in pressure_features]
                })
                st.plotly_chart(
                    style_chart(px.bar(
                        missing_df, x="Variable", y="Valores ausentes (%)",
                        title="Porcentaje de valores ausentes"
                    )),
                    width="stretch",
                    config={"displayModeBar": False}
                )

                if len(pressure_features) == 2:
                    corr = df[pressure_features].corr()
                    st.plotly_chart(
                        style_chart(px.imshow(
                            corr, text_auto=".2f", aspect="auto",
                            title="Correlación entre P-PDG y P-TPT",
                            color_continuous_scale=[[0, "#172438"], [.5, "#126D70"], [1, "#5EEAD4"]]
                        )),
                        width="stretch",
                        config={"displayModeBar": False}
                    )

            st.subheader("Vista de registros")
            st.markdown(
                '<div class="section-note">Se muestran hasta 30 observaciones del dataset procesado. '
                'Los valores ausentes se conservan como ausentes.</div>',
                unsafe_allow_html=True
            )

            available_classes = sorted(df[target].dropna().unique().tolist())
            selected_classes = st.multiselect(
                "Filtrar por clase",
                available_classes,
                default=available_classes,
                format_func=lambda value: f"{int(value)} · {event_name(value)}"
            )

            filtered = df[df[target].isin(selected_classes)].copy()
            if "archivo_origen" in filtered.columns:
                source_options = sorted(filtered["archivo_origen"].dropna().astype(str).unique().tolist())
                selected_sources = st.multiselect("Filtrar por archivo de origen", source_options)
                if selected_sources:
                    filtered = filtered[filtered["archivo_origen"].astype(str).isin(selected_sources)]

            display_columns = [
                col for col in [
                    "timestamp", "class", "clase_objetivo", "P-PDG", "P-TPT",
                    "archivo_origen", "grupo_origen"
                ] if col in filtered.columns
            ]
            if not display_columns:
                display_columns = list(filtered.columns[:10])

            st.dataframe(filtered[display_columns].head(30), hide_index=True, width="stretch")
            st.caption(f"{len(filtered):,} registros cumplen los filtros.")
            st.download_button(
                "Descargar registros filtrados (CSV)",
                data=filtered.to_csv(index=False),
                file_name="petropredict_datos_filtrados.csv",
                mime="text/csv"
            )

            with st.expander("Diccionario de variables"):
                dictionary_rows = []
                for variable in df.columns:
                    category, description, unit = variable_dictionary.get(
                        variable,
                        ("Variable del dataset", "Descripción no incluida en el diccionario local", "—")
                    )
                    dictionary_rows.append({
                        "Variable": variable,
                        "Tipo": category,
                        "Descripción": description,
                        "Unidad": unit
                    })
                st.dataframe(pd.DataFrame(dictionary_rows), hide_index=True, width="stretch")


# ---------------------------------------------------------------------
# EVENTOS
# ---------------------------------------------------------------------
elif page == "Eventos":
    hero("Análisis de eventos", "Frecuencia y comportamiento de las presiones según la etiqueta operacional.")

    if df_data is None:
        show_missing_data_message()
    elif TARGET_COL is None:
        st.error("No se encontró la columna `clase_objetivo` ni `class` en el dataset.")
    else:
        df = df_data
        target = TARGET_COL

        counts = df[target].value_counts().sort_index().rename_axis("Clase").reset_index(name="Registros")
        counts["Evento"] = counts["Clase"].map(event_name)

        c1, c2 = st.columns(2)
        c1.plotly_chart(
            style_chart(px.bar(
                counts, x="Evento", y="Registros", color="Evento",
                title="Cantidad de registros por evento",
                labels={"Evento": "Evento", "Registros": "Observaciones"}
            )),
            width="stretch",
            config={"displayModeBar": False}
        )

        features = [col for col in ["P-PDG", "P-TPT"] if col in df.columns]
        if features:
            chosen = st.selectbox("Variable de presión", features)
            # Limitar los puntos del gráfico para mantener una respuesta ágil.
            plot_df = df[[target, chosen]].dropna()
            if len(plot_df) > 20000:
                plot_df = plot_df.sample(20000, random_state=42)
            plot_df = plot_df.copy()
            plot_df["Evento"] = plot_df[target].map(event_name)
            c2.plotly_chart(
                style_chart(px.box(
                    plot_df, x="Evento", y=chosen, color="Evento",
                    title=f"Distribución de {chosen} por evento",
                    points=False
                )),
                width="stretch",
                config={"displayModeBar": False}
            )

        st.dataframe(counts[["Clase", "Evento", "Registros"]], hide_index=True, width="stretch")
        st.caption("Los gráficos se calculan a partir de `data/processed/dataset_limpio.parquet` o del subconjunto 3W disponible.")


# ---------------------------------------------------------------------
# MACHINE LEARNING
# ---------------------------------------------------------------------
elif page == "Machine Learning":
    hero("Evaluación del modelo", "Comparación de algoritmos y resultados obtenidos durante la evaluación.")

    if comparison is not None:
        st.subheader("Comparación de modelos")
        st.dataframe(comparison.sort_values("F1 Macro", ascending=False) if "F1 Macro" in comparison else comparison,
                     hide_index=True, width="stretch")
        if {"Modelo", "F1 Macro"}.issubset(comparison.columns):
            chart_df = comparison.dropna(subset=["F1 Macro"]).sort_values("F1 Macro")
            fig = px.bar(
                chart_df, x="F1 Macro", y="Modelo", orientation="h",
                color="Modelo", text="F1 Macro",
                title="F1 Macro por modelo",
                labels={"F1 Macro": "F1 Macro"}
            )
            fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            fig.update_xaxes(range=[0, 1], title=None)
            st.plotly_chart(style_chart(fig), width="stretch", config={"displayModeBar": False})
    else:
        st.info("No se encontró `reports/comparacion_modelos.csv`.")

    if final_metrics is not None:
        st.subheader("Evaluación final · Decision Tree")
        accuracy = metric_value(final_metrics, "Accuracy")
        f1_macro = metric_value(final_metrics, "F1 Macro")
        f1_weighted = metric_value(final_metrics, "F1 Weighted")
        a, b, c = st.columns(3)
        a.metric("Accuracy", f"{accuracy:.2%}" if accuracy is not None else "—")
        b.metric("F1 Macro", f"{f1_macro:.2%}" if f1_macro is not None else "—")
        c.metric("F1 Weighted", f"{f1_weighted:.2%}" if f1_weighted is not None else "—")
        st.dataframe(final_metrics, hide_index=True, width="stretch")

    if class_report is not None:
        report_df = class_report.copy()
        if "Unnamed: 0" in report_df.columns:
            report_df = report_df.rename(columns={"Unnamed: 0": "Clase"})
        elif report_df.columns[0] not in {"precision", "recall", "f1-score", "support"}:
            report_df = report_df.rename(columns={report_df.columns[0]: "Clase"})

        if "Clase" in report_df.columns:
            report_df = report_df[~report_df["Clase"].astype(str).isin(["accuracy", "macro avg", "weighted avg"])]
            st.subheader("Desempeño por clase")
            st.dataframe(report_df, hide_index=True, width="stretch")
            if {"Clase", "f1-score"}.issubset(report_df.columns):
                class_plot = report_df.copy()
                class_plot["f1-score"] = pd.to_numeric(class_plot["f1-score"], errors="coerce")
                st.plotly_chart(
                    style_chart(px.bar(
                        class_plot.dropna(subset=["f1-score"]),
                        x="f1-score", y="Clase", orientation="h",
                        title="F1-score por clase",
                        labels={"f1-score": "F1-score"}
                    )),
                    width="stretch",
                    config={"displayModeBar": False}
                )

    if confusion_raw is not None and not confusion_raw.empty:
        st.subheader("Matriz de confusión")
        matrix_df = confusion_raw.copy()
        first_col = matrix_df.columns[0]
        matrix_df = matrix_df.set_index(first_col)
        matrix_df = matrix_df.apply(pd.to_numeric, errors="coerce")
        matrix_df = matrix_df.dropna(axis=0, how="all").dropna(axis=1, how="all")
        if not matrix_df.empty:
            matrix_fig = px.imshow(
                matrix_df,
                text_auto=True,
                aspect="auto",
                labels={"x": "Clase predicha", "y": "Clase real", "color": "Registros"},
                title="Matriz de confusión · conjunto de prueba",
                color_continuous_scale=[[0, "#172438"], [.45, "#126D70"], [1, "#5EEAD4"]]
            )
            matrix_fig.update_layout(height=560)
            st.plotly_chart(style_chart(matrix_fig), width="stretch", config={"displayModeBar": False})

    if tuning is not None:
        with st.expander("Resultados de optimización de hiperparámetros"):
            st.dataframe(tuning, hide_index=True, width="stretch")

    if comparison is None and final_metrics is None and class_report is None:
        st.warning("No se encontraron reportes de evaluación. Ejecuta los scripts de entrenamiento y evaluación para generarlos.")


# ---------------------------------------------------------------------
# PREDICCIÓN
# ---------------------------------------------------------------------
elif page == "Predicción":
    hero(
        "Predicción de eventos",
        "Ingresa las presiones P-PDG y P-TPT para clasificar una observación mediante el Decision Tree entrenado."
    )

    if not MODEL_PATH.exists():
        st.error("No se encontró el modelo final en `models/final_model.pkl`.")
        st.caption("Ejecuta la evaluación final con `python -m src.evaluate` para entrenar y guardar el modelo.")
    else:
        st.markdown('<div class="prediction-group-title">PANEL DE PREDICCIÓN</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="prediction-lead">Introduce las mediciones en pascales (Pa). '
            'Si P-PDG no está disponible, puedes indicarlo y el pipeline aplicará la imputación entrenada.</div>',
            unsafe_allow_html=True
        )

        with st.form("predict_form", clear_on_submit=False):
            col1, col2 = st.columns(2)

            with col1:
                pdg_available = st.checkbox("P-PDG está disponible", value=True)
                if pdg_available:
                    p_pdg = st.number_input(
                        "Presión P-PDG (Pa)",
                        min_value=0.0,
                        value=18000000.0,
                        step=100000.0,
                        format="%.2f"
                    )
                else:
                    p_pdg = None
                    st.info("P-PDG se enviará como valor no disponible.")

            with col2:
                p_tpt = st.number_input(
                    "Presión P-TPT (Pa)",
                    min_value=1.0,
                    value=14000000.0,
                    step=100000.0,
                    format="%.2f"
                )

            submit = st.form_submit_button(
                "Analizar pozo",
                type="primary",
                width="stretch",
                key="predict_submit"
            )

        if submit:
            try:
                model = get_model()
                result = predecir_evento(p_pdg, p_tpt, model)
                st.session_state["prediction_result"] = result
                st.session_state.pop("prediction_error", None)
            except Exception as error:
                st.session_state["prediction_error"] = str(error)
                st.session_state.pop("prediction_result", None)

        if st.session_state.get("prediction_error"):
            st.error(f"No se pudo realizar la predicción: {st.session_state['prediction_error']}")

        if "prediction_result" in st.session_state:
            result = st.session_state["prediction_result"]
            st.divider()
            st.markdown('<div class="prediction-group-title">RESULTADO DEL ANÁLISIS</div>', unsafe_allow_html=True)

            with st.container(border=True):
                st.markdown('<div class="prediction-result-title">EVENTO IDENTIFICADO</div>', unsafe_allow_html=True)
                st.markdown(
                    f'<div class="prediction-event">{result["evento"]}</div>',
                    unsafe_allow_html=True
                )
                m1, m2, m3 = st.columns(3)
                m1.metric("Clase 3W", result["clase"])
                m2.metric("Puntuación del modelo", f'{result["confianza_modelo"]:.2f}%')
                m3.metric("P-TPT ingresada", f'{result["P-TPT"]:,.0f} Pa')

            if pd.isna(result["P-PDG"]):
                st.info("La medición P-PDG no estaba disponible. Se aplicó el tratamiento de valores faltantes del pipeline.")

            probabilities = result["probabilidades"]
            probability_table = pd.DataFrame([
                {
                    "Clase": class_id,
                    "Evento": EVENTOS.get(int(class_id), f"Clase {class_id}"),
                    "Puntuación (%)": float(score)
                }
                for class_id, score in probabilities.items()
            ]).sort_values("Puntuación (%)", ascending=False)

            st.subheader("Puntuaciones por evento")
            score_chart = px.bar(
                probability_table.sort_values("Puntuación (%)"),
                x="Puntuación (%)",
                y="Evento",
                orientation="h",
                color="Puntuación (%)",
                color_continuous_scale=[[0, "#274255"], [1, "#14B8A6"]],
                labels={"Puntuación (%)": "Puntuación del modelo (%)"}
            )
            score_chart.update_layout(height=360)
            score_chart.update_xaxes(range=[0, 100], title=None)
            score_chart.update_yaxes(title=None)
            score_chart.update_coloraxes(showscale=False)
            st.plotly_chart(style_chart(score_chart), width="stretch", config={"displayModeBar": False})
            st.dataframe(probability_table, hide_index=True, width="stretch")

            st.caption(
                "Las puntuaciones son salidas del clasificador y no probabilidades calibradas. "
                "El resultado corresponde a una observación ingresada y requiere interpretación de especialistas."
            )


# ---------------------------------------------------------------------
# INFORMACIÓN
# ---------------------------------------------------------------------
elif page == "Información":
    hero("Método y alcance", "Un prototipo reproducible para clasificar eventos operativos registrados.")

    info1, info2 = st.columns(2)
    with info1, st.container(border=True):
        st.markdown('<div class="eyebrow-line">FUENTE DE DATOS</div>', unsafe_allow_html=True)
        st.write(
            "El dataset 3W de Petrobras contiene registros multivariados de pozos petroleros. "
            "Para este proyecto se seleccionaron cinco clases y dos variables predictoras: P-PDG y P-TPT."
        )
        st.markdown("[Repositorio oficial Petrobras/3W](https://github.com/petrobras/3W).")

    with info2, st.container(border=True):
        st.markdown('<div class="eyebrow-line">USO PREVISTO</div>', unsafe_allow_html=True)
        st.write(
            "La aplicación apoya la exploración de señales y la clasificación inicial de observaciones "
            "para fines académicos y de demostración."
        )
        st.caption("No es una herramienta validada para operación de campo.")

    st.subheader("Arquitectura de solución")
    st.code(
        "Dataset 3W → Subconjunto → Limpieza → Split agrupado → "
        "Entrenamiento y evaluación → models/final_model.pkl → "
        "src/predict.py → Streamlit",
        language="text"
    )

    st.subheader("Archivos que utiliza la aplicación")
    paths_status = [
        ("Dataset limpio", DATA_DIR / "dataset_limpio.parquet"),
        ("Subconjunto 3W", DATA_DIR / "subconjunto_3w.parquet"),
        ("Modelo final", MODEL_PATH),
        ("Comparación de modelos", REPORT_DIR / "comparacion_modelos.csv"),
        ("Métricas finales", REPORT_DIR / "metricas_modelo_final.csv"),
        ("Reporte por clase", REPORT_DIR / "evaluacion_final.csv"),
        ("Matriz de confusión", REPORT_DIR / "matriz_confusion_final.csv"),
    ]
    status_df = pd.DataFrame([
        {"Componente": name, "Ruta": str(path.relative_to(ROOT)), "Estado": "Disponible" if path.exists() else "No encontrado"}
        for name, path in paths_status
    ])
    st.dataframe(status_df, hide_index=True, width="stretch")

    st.subheader("Metodología y límites")
    st.write(
        "El modelo utiliza aprendizaje supervisado multiclase mediante Decision Tree, entrenado con "
        "P-PDG y P-TPT. La aplicación clasifica observaciones ingresadas; no estima fallas futuras, "
        "no se conecta a sensores en tiempo real y no reemplaza los procedimientos ni el juicio técnico."
    )
