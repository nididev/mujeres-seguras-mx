"""
PASO 3 — Dashboard en Streamlit + Groq API
Predicción de riesgo de violencia letal contra las mujeres por entidad federativa.
Datos: datos.gob.mx (categoría Mujeres, Secretaría de las Mujeres).

Diseño: página oscura de una sola columna por secciones (sin barra lateral ni pestañas)
  Inicio → Diagnóstico → Simulador → Recomendaciones IA → Panorama nacional → Modelo → Fuentes

Local:  streamlit run app.py
"""
import html
import os
import re
from datetime import datetime

import altair as alt
import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from config import ETIQUETAS, NOMBRE_CLASES, RUTA_DATOS_LIMPIOS, RUTA_MODELO

st.set_page_config(page_title="Mujeres Seguras MX", page_icon="🌸", layout="wide",
                   initial_sidebar_state="collapsed")

# ---------------------------------------------------------------------------
# Paleta lila / rosa
# ---------------------------------------------------------------------------
ROSA = "#f472b6"
ROSA_SUAVE = "#fbcfe8"
LILA = "#c084fc"
LILA_SUAVE = "#3b2a4d"
CIRUELA = "#ffffff"
MORADO = "#a855f7"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], p, li, label, button, input, textarea, h1, h2, h3 {
    font-family: 'Poppins', sans-serif !important;
}
.stApp {
    background:
        radial-gradient(900px 500px at 85% -10%, rgba(236, 72, 153, 0.16), transparent 60%),
        radial-gradient(800px 500px at -10% 30%, rgba(168, 85, 247, 0.14), transparent 60%),
        #0b0810 !important;
    color: #f5e8ff;
}
header[data-testid="stHeader"] { background: transparent; }
section[data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none; }
.block-container { padding-top: 1rem; padding-left: 3rem; padding-right: 3rem; max-width: 1500px; }
p, li, label { color: #d8c4e6; }

/* ---------- Barra de navegación ---------- */
.navbar {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;
    background: rgba(26, 17, 34, 0.85); border: 1px solid #3b2246; border-radius: 999px;
    padding: 10px 14px 10px 22px; margin-bottom: 26px; box-shadow: 0 6px 20px rgba(0,0,0,.35);
}
.navbar .marca { font-weight: 800; color: #ffffff; font-size: 1.05rem; }
.navbar .marca span { color: #f472b6; }
.navbar .links a {
    text-decoration: none; color: #c9b3d6; font-weight: 600; font-size: .85rem;
    padding: 8px 14px; border-radius: 999px;
}
.navbar .links a:hover { background: rgba(236, 72, 153, 0.18); color: #f9a8d4; }

/* ---------- Inicio ---------- */
.inicio-titulo { font-size: 2.6rem; font-weight: 800; color: #ffffff; line-height: 1.08; margin: 0 0 12px; }
.inicio-titulo span {
    background: linear-gradient(90deg, #f472b6, #c084fc); -webkit-background-clip: text;
    background-clip: text; color: transparent;
}
.inicio-texto { color: #c9b3d6; font-size: 1.02rem; margin-bottom: 14px; }
.pildora {
    display: inline-block; background: rgba(236, 72, 153, 0.15); color: #f9a8d4;
    border: 1px solid rgba(236, 72, 153, 0.4); border-radius: 999px;
    padding: 5px 14px; font-size: .78rem; font-weight: 600; margin: 0 6px 6px 0;
}
.pildora.lila { background: rgba(168, 85, 247, 0.15); color: #d8b4fe; border-color: rgba(168, 85, 247, 0.4); }

/* ---------- Encabezados de sección ---------- */
.seccion { margin: 44px 0 14px; }
.seccion .kicker { color: #f472b6; font-weight: 700; font-size: .8rem; }
.seccion h2 { color: #ffffff; font-weight: 800; font-size: 1.7rem; margin: 2px 0 4px; }
.seccion p { color: #b39cc4; margin: 0; }

/* ---------- Tarjetas (st.container(border=True)) ---------- */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #160f1d; border-radius: 24px !important; border: 1px solid #34203f !important;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35);
}

/* ---------- Resultado ---------- */
.resultado { border-radius: 26px; padding: 26px 28px; color: #ffffff; }
.resultado.alto { background: linear-gradient(135deg, #db2777 0%, #a21caf 55%, #7e22ce 100%);
                  box-shadow: 0 12px 34px rgba(219, 39, 119, 0.35); }
.resultado.bajo { background: linear-gradient(135deg, #8b5cf6 0%, #c084fc 50%, #f472b6 100%);
                  box-shadow: 0 12px 34px rgba(168, 85, 247, 0.30); }
.resultado small { opacity: .9; font-weight: 600; }
.resultado .grande { font-size: 3.2rem; font-weight: 800; line-height: 1; margin: 8px 0 4px; }
.resultado .clase { font-size: 1.35rem; font-weight: 700; margin-bottom: 10px; }
.resultado p { color: #ffffff; opacity: .95; margin: 0; }

/* ---------- st.metric ---------- */
[data-testid="stMetric"] {
    background: #160f1d; border: 1px solid #34203f; border-top: 4px solid #f472b6;
    border-radius: 20px; padding: 16px 18px;
}
[data-testid="stMetricLabel"] p { color: #f9a8d4 !important; font-weight: 600; font-size: .82rem; }
[data-testid="stMetricValue"] { color: #ffffff !important; font-weight: 700; }

/* ---------- Controles ---------- */
.stSelectbox div[data-baseweb="select"] > div {
    background: #1f1529; border-radius: 14px; border-color: #3b2246; color: #ffffff;
}
.stSlider [role="slider"] { background: #f472b6 !important; border-color: #f472b6 !important; }
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(135deg, #ec4899 0%, #a855f7 100%); color: #ffffff !important; border: none;
    border-radius: 999px; padding: 12px 30px; font-weight: 600;
    box-shadow: 0 8px 22px rgba(236, 72, 153, 0.35);
}
.stButton > button:hover, .stDownloadButton > button:hover { filter: brightness(1.1); }
[data-testid="stExpander"] { background: #160f1d; border-radius: 18px; border-color: #34203f; }
[data-testid="stExpander"] summary { color: #d8b4fe; font-weight: 600; }

/* ---------- Pie ---------- */
.pie {
    margin-top: 50px; background: linear-gradient(135deg, rgba(236,72,153,.18) 0%, rgba(168,85,247,.18) 100%);
    border: 1px solid #3b2246; border-radius: 26px; padding: 26px 30px; color: #d8c4e6; font-size: .9rem;
}
.pie b { color: #ffffff; }

/* ---------- Tarjetas explicativas ---------- */
.info-card {
    background: #160f1d; border: 1px solid #34203f; border-radius: 22px; padding: 20px 22px;
    height: 100%; min-height: 190px;
}
.info-card .ico { font-size: 1.7rem; }
.info-card h4 { color: #ffffff; margin: 8px 0 6px; font-weight: 700; font-size: 1.02rem; }
.info-card p { color: #c9b3d6; font-size: .9rem; margin: 0; }
.dato-card {
    background: #160f1d; border: 1px solid #34203f; border-radius: 22px; padding: 20px 22px;
    height: 100%; border-left: 5px solid #f472b6; margin-bottom: 14px;
}
.dato-card.lila { border-left-color: #c084fc; }
.dato-card .rol { font-size: .72rem; font-weight: 700; color: #f472b6; }
.dato-card.lila .rol { color: #c084fc; }
.dato-card h4 { color: #ffffff; margin: 4px 0 6px; font-weight: 700; font-size: 1rem; }
.dato-card p { color: #c9b3d6; font-size: .86rem; margin: 0 0 8px; }
.dato-card .valor { font-size: 1.7rem; font-weight: 800; color: #ffffff; line-height: 1.1; }
.dato-card .comp { font-size: .8rem; color: #b39cc4; }
.dato-card .fuente { font-size: .72rem; color: #8f7a9e; margin-top: 8px; }
.nota {
    background: rgba(168, 85, 247, 0.10); border-left: 4px solid #f472b6; border-radius: 0 16px 16px 0;
    padding: 14px 18px; color: #e9d5ff; font-size: .92rem; margin: 12px 0 4px;
}
.nota b { color: #ffffff; }

/* ---------- Portada "Acerca de" ---------- */
.hoja {
    background: #fffdfd; border-radius: 18px; position: relative; overflow: hidden;
    padding: 0 0 26px 0; box-shadow: 0 18px 40px rgba(0,0,0,.35);
}
.hoja, .hoja * { font-family: 'Poppins', Arial, sans-serif !important; }
.hoja .encabezado {
    background: linear-gradient(120deg, #5c0b30 0%, #7a1238 55%, #a0234f 100%);
    padding: 30px 40px 26px 40px; display: flex; align-items: center; gap: 24px; position: relative;
}
.hoja .encabezado::after {
    content: ""; position: absolute; left: 0; right: 0; bottom: -6px; height: 6px;
    background: linear-gradient(90deg, #f472b6, #c084fc);
}
.hoja .escudo, .hoja .escudo-img {
    width: 92px; height: 92px; border-radius: 50%; flex-shrink: 0;
    background: #ffffff; border: 3px solid rgba(255,255,255,.65);
    display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center;
    color: #7a1238; line-height: 1.05; object-fit: contain;
}
.hoja .escudo b { font-family: Georgia, serif !important; font-size: 21px; }
.hoja .escudo small { font-size: 6.5px; font-weight: 600; margin-top: 3px; }
.hoja .uni { color: #ffffff; font-size: 23px; font-weight: 800; line-height: 1.2; letter-spacing: .3px; }
.hoja .carrera { color: #fbcfe8; font-size: 14px; font-weight: 600; letter-spacing: 2.5px; margin-top: 6px; }
.hoja .cuerpo { padding: 30px 40px 0 40px; }
.hoja .materia-tit { color: #a0234f; font-size: 12px; font-weight: 700; letter-spacing: 2px; }
.hoja .materia { color: #2b1030; font-size: 30px; font-weight: 800; line-height: 1.15; margin: 2px 0 22px; }
.hoja .rejilla { display: grid; grid-template-columns: 130px 1fr; row-gap: 14px; column-gap: 18px; }
.hoja .etq {
    color: #a0234f; font-size: 12px; font-weight: 700; letter-spacing: 1.5px; padding-top: 3px;
    border-right: 2px solid #f5d0e6;
}
.hoja .dato { color: #2b1030; font-size: 15px; font-weight: 600; line-height: 1.45; }
.hoja .dato span { display: block; }
.hoja .dato .mat { color: #a0234f; font-weight: 700; margin-right: 8px; display: inline; }
.hoja .proyecto {
    margin-top: 24px; border-radius: 14px; padding: 18px 22px;
    background: linear-gradient(135deg, #fdf2f8 0%, #f3e8ff 100%); border: 1px solid #f5d0e6;
}
.hoja .proyecto .etq { border: none; padding: 0; }
.hoja .proyecto .titulo { color: #4a1d5e; font-size: 20px; font-weight: 800; margin: 4px 0 2px; }
.hoja .proyecto .desc { color: #6b4a7b; font-size: 13.5px; margin: 0; }
.hoja .pie-hoja {
    margin: 22px 40px 0 40px; padding-top: 14px; border-top: 1px solid #f0e4f5;
    display: flex; justify-content: space-between; color: #8f7a9e; font-size: 12.5px;
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# Le dice a Chrome que la página ya está en español para que NO la traduzca
# (el traductor deja textos viejos pegados cuando Streamlit actualiza la página)
components.html("""
<script>
  const raiz = window.parent.document.documentElement;
  raiz.setAttribute("lang", "es");
  raiz.setAttribute("translate", "no");
  raiz.classList.add("notranslate");
  if (!window.parent.document.querySelector('meta[name="google"]')) {
    const m = window.parent.document.createElement("meta");
    m.name = "google"; m.content = "notranslate";
    window.parent.document.head.appendChild(m);
  }
</script>
""", height=0)

VARIABLES_ESCENARIO = ["prevalencia_violencia", "pct_acudieron_institucion",
                       "pct_cargos_municipales", "tasa_homicidio_anio_anterior"]


def encabezado(ancla, kicker, titulo, texto):
    st.markdown(f'<div class="seccion" id="{ancla}"><div class="kicker">{kicker}</div>'
                f'<h2>{titulo}</h2><p>{texto}</p></div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Carga de datos y modelo
# ---------------------------------------------------------------------------
@st.cache_resource
def cargar_modelo():
    return joblib.load(RUTA_MODELO)


@st.cache_data
def cargar_datos():
    return pd.read_csv(RUTA_DATOS_LIMPIOS)


if not (os.path.exists(RUTA_MODELO) and os.path.exists(RUTA_DATOS_LIMPIOS)):
    st.error("La página todavía no tiene el modelo ni los datos preparados. "
             "Vuelve a intentarlo más tarde.")
    st.stop()

paquete = cargar_modelo()
modelo, FEATURES = paquete["modelo"], paquete["features"]
df = cargar_datos()


# ---------------------------------------------------------------------------
# Groq: detección dinámica del modelo activo
# ---------------------------------------------------------------------------
def obtener_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY")


@st.cache_data(ttl=3600, show_spinner=False)
def detectar_modelos_groq(api_key: str):
    """Consulta los modelos activos en Groq y los ordena por preferencia."""
    from groq import Groq
    client = Groq(api_key=api_key)
    ids = [m.id for m in client.models.list().data if getattr(m, "active", True)]
    excluir = ("whisper", "guard", "tts", "embed", "playai", "orpheus", "compound", "distil")
    utiles = [m for m in ids if not any(e in m.lower() for e in excluir)]
    preferencia = ["llama-3.3-70b", "gpt-oss-120b", "llama-4-maverick", "llama-4-scout",
                   "qwen", "kimi", "gpt-oss-20b", "llama-3.1-8b"]
    ordenados = []
    for p in preferencia:
        ordenados += [m for m in utiles if p in m and m not in ordenados]
    ordenados += [m for m in utiles if m not in ordenados]
    return ordenados


def generar_recomendaciones(api_key, contexto):
    from groq import Groq
    client = Groq(api_key=api_key)
    modelos = detectar_modelos_groq(api_key)
    if not modelos:
        raise RuntimeError("Groq no devolvió modelos de texto activos.")
    sistema = ("Eres una especialista en políticas públicas con perspectiva de género en México. "
               "Respondes en español, con lenguaje claro y propuestas accionables. "
               "Usa solo los datos que se te dan; no inventes cifras.")
    ultimo_error = None
    for nombre_modelo in modelos[:3]:          # si un modelo falla, prueba el siguiente
        try:
            r = client.chat.completions.create(
                model=nombre_modelo,
                messages=[{"role": "system", "content": sistema},
                          {"role": "user", "content": contexto}],
                temperature=0.6, max_tokens=1000)
            return r.choices[0].message.content, nombre_modelo
        except Exception as e:
            ultimo_error = e
    raise ultimo_error


# ===========================================================================
# 0. PORTADA "ACERCA DE" (botón arriba a la derecha)
# ===========================================================================
PORTADA = {
    "materia": "Cómputo en la Nube",
    "alumnos": [
        ("23020116", "Valdez Molina Nidian Marleth"),
        ("23020023", "Bojórquez Buelna Betzy"),
        # Para agregar a alguien más: ("matrícula", "Apellidos Nombre"),
    ],
    "docente": "Dra. Aiblis Susej Herrera Palafox",
    "actividad": "Proyecto Final Integral",
    "proyecto": "Mujeres Seguras MX",
    "descripcion": "Predicción del riesgo de violencia contra las mujeres con datos abiertos "
                   "(datos.gob.mx), Machine Learning e inteligencia artificial.",
    "grupo": "02ISOF",
    "lugar": "Los Mochis, Sinaloa",
    "fecha": "Diciembre 2026",
}
RUTA_LOGO = "assets/logo_uadeo.png"   # opcional: si ponen aquí el logo oficial, se muestra en la portada


@st.dialog("Acerca del proyecto", width="large")
def mostrar_portada():
    if os.path.exists(RUTA_LOGO):
        import base64
        with open(RUTA_LOGO, "rb") as f:
            logo_b64 = base64.b64encode(f.read()).decode()
        escudo = f'<img class="escudo-img" src="data:image/png;base64,{logo_b64}" alt="UAdeO">'
    else:
        escudo = '<div class="escudo"><b>UAdeO</b><small>UNIVERSIDAD<br>AUTÓNOMA DE<br>OCCIDENTE</small></div>'
    alumnos = "".join(f'<span><span class="mat">{html.escape(m)}</span>{html.escape(n)}</span>'
                      for m, n in PORTADA["alumnos"])
    st.markdown(
        '<div class="hoja">'
        f'<div class="encabezado">{escudo}<div>'
        '<div class="uni">UNIVERSIDAD AUTÓNOMA<br>DE OCCIDENTE</div>'
        '<div class="carrera">INGENIERÍA EN SOFTWARE</div></div></div>'
        '<div class="cuerpo">'
        '<div class="materia-tit">MATERIA</div>'
        f'<div class="materia">{html.escape(PORTADA["materia"])}</div>'
        '<div class="rejilla">'
        f'<div class="etq">ALUMNAS</div><div class="dato">{alumnos}</div>'
        f'<div class="etq">DOCENTE</div><div class="dato">{html.escape(PORTADA["docente"])}</div>'
        f'<div class="etq">GRUPO</div><div class="dato">{html.escape(PORTADA["grupo"])}</div>'
        f'<div class="etq">ACTIVIDAD</div><div class="dato">{html.escape(PORTADA["actividad"])}</div>'
        '</div>'
        '<div class="proyecto"><div class="etq">PROYECTO</div>'
        f'<div class="titulo">🌸 {html.escape(PORTADA["proyecto"])}</div>'
        f'<p class="desc">{html.escape(PORTADA["descripcion"])}</p></div>'
        '</div>'
        f'<div class="pie-hoja"><span>{html.escape(PORTADA["lugar"])}</span>'
        f'<span>{html.escape(PORTADA["fecha"])}</span></div>'
        '</div>',
        unsafe_allow_html=True,
    )


# ===========================================================================
# 0.1 BARRA DE NAVEGACIÓN
# ===========================================================================
col_nav, col_acerca = st.columns([9, 1], vertical_alignment="center")
with col_acerca:
    if st.button("ℹ️ Acerca de", use_container_width=True):
        mostrar_portada()
col_nav.markdown(
    '<div class="navbar">'
    '<div class="marca">🌸 Mujeres Seguras <span>MX</span></div>'
    '<div class="links">'
    '<a href="#proposito">¿Para qué?</a><a href="#datos">Datos</a><a href="#diagnostico">Diagnóstico</a><a href="#simulador">Simulador</a>'
    '<a href="#ia">Recomendaciones IA</a><a href="#panorama">Panorama</a><a href="#modelo">Modelo</a>'
    '</div></div>',
    unsafe_allow_html=True,
)

# ===========================================================================
# 1. INICIO: texto a la izquierda, tarjeta de selección a la derecha
# ===========================================================================
col_txt, col_sel = st.columns([3, 2], gap="large")
with col_txt:
    st.markdown(
        '<div class="inicio-titulo">¿Qué tan alto es el riesgo para las mujeres en <span>tu estado</span>?</div>'
        '<div class="inicio-texto">Un modelo de Machine Learning entrenado con datos oficiales de '
        'datos.gob.mx estima el riesgo de violencia letal contra las mujeres en cada entidad, '
        'y una IA propone acciones de prevención.</div>'
        '<span class="pildora">📂 datos.gob.mx • Mujeres</span>'
        f'<span class="pildora lila">🤖 {paquete["nombre_modelo"]} • {paquete["accuracy_test"]:.0%} de precisión</span>'
        '<span class="pildora">⚡ Inteligencia artificial</span>',
        unsafe_allow_html=True,
    )
with col_sel:
    with st.container(border=True):
        st.markdown("**🎀 Elige qué quieres analizar**")
        entidades = sorted(df["entidad_nombre"].dropna().unique())
        entidad = st.selectbox("Entidad federativa", entidades,
                               index=entidades.index("Sinaloa") if "Sinaloa" in entidades else 0)
        anios = sorted(df.loc[df["entidad_nombre"] == entidad, "anio"].unique())
        anio = st.selectbox("Año de referencia", anios, index=len(anios) - 1)

fila = df[(df["entidad_nombre"] == entidad) & (df["anio"] == anio)].iloc[0]
datos_anio = df[df["anio"] == anio]
mediana_anio = float(fila["mediana_nacional_anio"])
posicion = int((datos_anio["tasa_homicidio"] > fila["tasa_homicidio"]).sum() + 1)


def comparar(valor, mediana, unidad="%"):
    """Texto corto: cuánto está arriba o abajo de la mediana nacional."""
    if not mediana:
        return ""
    dif = (valor - mediana) / mediana * 100
    sentido = "arriba" if dif > 0 else "abajo"
    return f"Mediana nacional: {mediana:.1f}{unidad} • {abs(dif):.0f}% {sentido}"


# ===========================================================================
# 1.1 ¿PARA QUÉ SIRVE?
# ===========================================================================
encabezado("proposito", "El problema", "¿Para qué sirve esta herramienta?",
           "Una explicación rápida antes de ver los números.")
p1, p2, p3 = st.columns(3, gap="medium")
p1.markdown(
    '<div class="info-card"><div class="ico">⚠️</div><h4>El problema</h4>'
    '<p>Cada año asesinan a miles de mujeres en México, pero la violencia no es igual en todos los '
    'estados. Algunos tienen tasas varias veces más altas que otros.</p></div>', unsafe_allow_html=True)
p2.markdown(
    '<div class="info-card"><div class="ico">🔮</div><h4>Qué hace</h4>'
    '<p>Un modelo de Machine Learning revisa indicadores oficiales de cada estado y calcula la '
    '<b>probabilidad</b> de que esté en <b>riesgo alto</b>: dentro de la mitad de los estados con '
    'más homicidios de mujeres.</p></div>', unsafe_allow_html=True)
p3.markdown(
    '<div class="info-card"><div class="ico">🤝</div><h4>A quién ayuda</h4>'
    '<p>A gobiernos estatales y municipales, institutos de las mujeres y organizaciones civiles, '
    'para decidir <b>dónde poner primero</b> recursos de prevención y atención.</p></div>',
    unsafe_allow_html=True)

# ===========================================================================
# 1.2 ¿QUÉ DATOS USAMOS?
# ===========================================================================
encabezado("datos", "Datos oficiales de datos.gob.mx", "Los 4 datos que usamos",
           "Todos vienen de la categoría Mujeres de la Plataforma Nacional de Datos Abiertos "
           "(Secretaría de las Mujeres). Cada tarjeta muestra el valor del estado y año que elegiste arriba, comparado con la mediana del país.")
d1, d2 = st.columns(2, gap="medium")
d3, d4 = st.columns(2, gap="medium")
d1.markdown(
    '<div class="dato-card"><div class="rol">LO QUE QUEREMOS PREDECIR</div>'
    '<h4>Tasa de homicidios de mujeres</h4>'
    '<p>Cuántas mujeres fueron asesinadas por cada 100 mil mujeres que viven en el estado. '
    'Se usa "por cada 100 mil" para comparar estados grandes y pequeños de forma justa.</p>'
    f'<div class="valor">{fila["tasa_homicidio"]:.2f}</div>'
    f'<div class="comp">por cada 100 mil mujeres • lugar {posicion} de 32 (1 = el más alto)</div>'
    f'<div class="comp">{comparar(fila["tasa_homicidio"], mediana_anio, "")}</div>'
    '<div class="fuente">Fuente: INEGI, estadísticas de defunciones</div></div>', unsafe_allow_html=True)
d2.markdown(
    '<div class="dato-card lila"><div class="rol">DATO DE ENTRADA</div>'
    '<h4>Prevalencia de violencia contra las mujeres</h4>'
    '<p>Porcentaje de mujeres de 15 años o más que han sufrido algún tipo de violencia (física, '
    'sexual, emocional, económica o patrimonial) a lo largo de su vida.</p>'
    f'<div class="valor">{fila["prevalencia_violencia"]:.1f}%</div>'
    f'<div class="comp">{comparar(fila["prevalencia_violencia"], datos_anio["prevalencia_violencia"].median())}</div>'
    '<div class="fuente">Fuente: INEGI, encuesta ENDIREH (se levanta cada 5 años)</div></div>',
    unsafe_allow_html=True)
d3.markdown(
    '<div class="dato-card lila"><div class="rol">DATO DE ENTRADA</div>'
    '<h4>Mujeres que pidieron ayuda a una institución</h4>'
    '<p>De las mujeres que sufrieron violencia de su pareja, qué porcentaje acudió al menos a una '
    'institución o autoridad (DIF, ministerio público, policía, etc.). Si es bajo, muchas no denuncian.</p>'
    f'<div class="valor">{fila["pct_acudieron_institucion"]:.1f}%</div>'
    f'<div class="comp">{comparar(fila["pct_acudieron_institucion"], datos_anio["pct_acudieron_institucion"].median())}</div>'
    '<div class="fuente">Fuente: INEGI, encuesta ENDIREH</div></div>', unsafe_allow_html=True)
d4.markdown(
    '<div class="dato-card lila"><div class="rol">DATO DE ENTRADA</div>'
    '<h4>Mujeres en cargos municipales</h4>'
    '<p>Porcentaje de cargos en ayuntamientos y alcaldías (presidencias, sindicaturas, regidurías) '
    'ocupados por mujeres. Mide su participación en las decisiones locales.</p>'
    f'<div class="valor">{fila["pct_cargos_municipales"]:.1f}%</div>'
    f'<div class="comp">{comparar(fila["pct_cargos_municipales"], datos_anio["pct_cargos_municipales"].median())}</div>'
    '<div class="fuente">Fuente: Secretaría de las Mujeres, liderazgo político</div></div>',
    unsafe_allow_html=True)
st.markdown(
    '<div class="nota">➕ Además, el modelo usa la <b>tasa de homicidios del año anterior</b> y el '
    '<b>año</b>. En total son <b>5 variables de entrada</b> para predecir si el estado está en riesgo alto.</div>',
    unsafe_allow_html=True)

# ===========================================================================
# 2. DIAGNÓSTICO (se llena después de leer los sliders del simulador)
# ===========================================================================
encabezado("diagnostico", "Resultado del modelo", "Diagnóstico del estado seleccionado",
           "La predicción se actualiza en vivo cuando mueves el simulador de abajo.")
zona_diagnostico = st.container()

# ===========================================================================
# 3. SIMULADOR: sliders en cuadrícula 2 × 2 + gráfica de comparación
# ===========================================================================
encabezado("simulador", "¿Y si cambiamos algo?", "Simulador de escenarios",
           "Los valores inician con el dato oficial. Muévelos para ver cómo cambiaría el riesgo.")
valores = {}
col_sliders, col_comp = st.columns([1, 1], gap="large")
with col_sliders:
    with st.container(border=True):
        fila_1 = st.columns(2)
        fila_2 = st.columns(2)
        celdas = [fila_1[0], fila_1[1], fila_2[0], fila_2[1]]
        for celda, var in zip(celdas, VARIABLES_ESCENARIO):
            minimo, maximo = float(df[var].min()), float(df[var].max())
            margen = (maximo - minimo) * 0.25
            with celda:
                valores[var] = st.slider(ETIQUETAS[var], round(max(0.0, minimo - margen), 1),
                                         round(maximo + margen, 1), round(float(fila[var]), 1), 0.1,
                                         key=f"{var}-{entidad}-{anio}")
valores["anio"] = int(anio)

with col_comp:
    with st.container(border=True):
        st.markdown("**Frente a la mediana nacional**")
        filas_comp = []
        for v in VARIABLES_ESCENARIO:
            med = datos_anio[v].median()
            filas_comp.append({"Indicador": ETIQUETAS[v],
                               "Diferencia (%)": (valores[v] - med) / med * 100 if med else 0})
        comparacion = pd.DataFrame(filas_comp)
        st.altair_chart(alt.Chart(comparacion).mark_bar(cornerRadiusEnd=8, size=22).encode(
            x=alt.X("Diferencia (%):Q", title="% arriba (+) o abajo (−) de la mediana"),
            y=alt.Y("Indicador:N", sort=None, title=None, axis=alt.Axis(labelLimit=180)),
            color=alt.condition("datum['Diferencia (%)'] > 0", alt.value(ROSA), alt.value(LILA)),
            tooltip=[alt.Tooltip("Indicador:N", title="Indicador"),
                     alt.Tooltip("Diferencia (%):Q", title="Diferencia vs mediana (%)", format="+.1f")],
        ).properties(height=230), use_container_width=True)
        mayor = comparacion.loc[comparacion["Diferencia (%)"].abs().idxmax()]
        st.caption(f"🩷 Barras rosas = por encima de la mediana del país; lilas = por debajo. "
                   f"La mayor diferencia está en **{mayor['Indicador']}** "
                   f"({mayor['Diferencia (%)']:+.0f}%).")

# --- Predicción con los valores del simulador
entrada = pd.DataFrame([valores])[FEATURES]
probabilidad = float(modelo.predict_proba(entrada)[0][1])
clase = int(modelo.predict(entrada)[0])

with zona_diagnostico:
    col_res, col_dona = st.columns([3, 2], gap="large")
    with col_res:
        tipo = "alto" if clase else "bajo"
        mensaje = ("Sus indicadores se parecen a los de los estados con más violencia letal contra las "
                   "mujeres. Conviene priorizar acciones de prevención.") if clase else \
                  ("Sus indicadores se parecen a los de los estados por debajo de la mediana nacional. "
                   "Hay que sostener las acciones actuales.")
        st.markdown(
            f'<div class="resultado {tipo}"><small>{entidad} • {anio}</small>'
            f'<div class="grande">{probabilidad:.0%}</div>'
            f'<div class="clase">{NOMBRE_CLASES[clase]}</div><p>{mensaje}</p></div>',
            unsafe_allow_html=True,
        )
    with col_dona:
        with st.container(border=True):
            dona = pd.DataFrame({"Parte": ["Riesgo alto", "Resto"], "Valor": [probabilidad, 1 - probabilidad]})
            anillo = alt.Chart(dona).mark_arc(innerRadius=58, outerRadius=84, cornerRadius=6).encode(
                theta=alt.Theta("Valor:Q", stack=True),
                color=alt.Color("Parte:N", scale=alt.Scale(domain=["Riesgo alto", "Resto"],
                                                           range=[ROSA, LILA_SUAVE]), legend=None),
                tooltip=[alt.Tooltip("Parte:N", title="Parte"), alt.Tooltip("Valor:Q", title="Probabilidad", format=".0%")],
            )
            centro = alt.Chart(pd.DataFrame({"t": [f"{probabilidad:.0%}"]})).mark_text(
                fontSize=26, fontWeight="bold", color=CIRUELA).encode(text="t:N")
            st.altair_chart((anillo + centro).properties(height=190), use_container_width=True)
            st.caption("Probabilidad de que el estado esté en riesgo alto")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Probabilidad de riesgo alto", f"{probabilidad:.0%}")
    m2.metric("Clasificación", NOMBRE_CLASES[clase],
              delta="Requiere atención" if clase else "Bajo la mediana",
              delta_color="inverse" if clase else "normal")
    m3.metric(f"Tasa real {anio} (x 100 mil)", f"{fila['tasa_homicidio']:.2f}",
              delta=f"{fila['tasa_homicidio'] - mediana_anio:+.2f} vs mediana", delta_color="inverse")
    m4.metric("Precisión del modelo", f"{paquete['accuracy_test']:.1%}",
              delta=f"Promedio en 5 pruebas: {paquete['cv_media']:.1%}", delta_color="off")

    real = "sí estuvo" if fila["riesgo_alto"] == 1 else "no estuvo"
    st.markdown(
        '<div class="nota">📖 <b>Cómo leer este resultado:</b> '
        f'el modelo calcula que hay un <b>{probabilidad:.0%}</b> de probabilidad de que el estado esté en '
        '<b>riesgo alto</b>, es decir, dentro de la mitad de los estados con más homicidios de mujeres. '
        f'En la realidad, ese año el estado <b>{real}</b> por encima de la mediana nacional '
        f'({fila["tasa_homicidio"]:.2f} contra {mediana_anio:.2f} por cada 100 mil mujeres). '
        'Si mueves el simulador, verás cómo cambiaría la probabilidad con otros valores.</div>',
        unsafe_allow_html=True)

# ===========================================================================
# 4. RECOMENDACIONES CON IA (GROQ)
# ===========================================================================
encabezado("ia", "Inteligencia artificial", "Recomendaciones de política pública",
           "Groq analiza el escenario actual y propone acciones concretas de prevención.")
api_key = obtener_api_key()
with st.container(border=True):
    col_info, col_boton = st.columns([3, 1])
    with col_info:
        if api_key:
            try:
                modelos_groq = detectar_modelos_groq(api_key)
                st.markdown("🟢 **Inteligencia artificial lista** para generar recomendaciones.")
            except Exception as e:
                st.markdown("🔴 La inteligencia artificial no está disponible en este momento. Intenta más tarde.")
        else:
            st.markdown("🟡 La inteligencia artificial todavía no está configurada en esta página.")
    with col_boton:
        generar = st.button("✨ Generar", disabled=not api_key, use_container_width=True)

    if generar:
        contexto = (
            f"Entidad: {entidad} | Año: {anio}\n"
            f"Resultado del modelo de Machine Learning: {NOMBRE_CLASES[clase]} "
            f"(probabilidad de riesgo alto: {probabilidad:.0%}).\n"
            "'Riesgo alto' = tasa de homicidios de mujeres por encima de la mediana nacional del año.\n\n"
            "Indicadores del escenario (mediana nacional entre paréntesis):\n"
            f"- Tasa de homicidios de mujeres del año anterior: {valores['tasa_homicidio_anio_anterior']:.2f} "
            f"por 100 mil ({datos_anio['tasa_homicidio_anio_anterior'].median():.2f})\n"
            f"- Prevalencia de violencia contra mujeres de 15+ a lo largo de su vida: "
            f"{valores['prevalencia_violencia']:.1f}% ({datos_anio['prevalencia_violencia'].median():.1f}%)\n"
            f"- Mujeres víctimas de violencia de pareja que acudieron a una institución: "
            f"{valores['pct_acudieron_institucion']:.1f}% ({datos_anio['pct_acudieron_institucion'].median():.1f}%)\n"
            f"- Mujeres en cargos municipales: {valores['pct_cargos_municipales']:.1f}% "
            f"({datos_anio['pct_cargos_municipales'].median():.1f}%)\n\n"
            "Escribe en Markdown (máx. 350 palabras):\n"
            "1. **Diagnóstico** (2-3 líneas) interpretando los indicadores.\n"
            "2. **4 recomendaciones estratégicas** concretas para el gobierno estatal y municipal "
            "(qué hacer, quién lo hace, a quién beneficia).\n"
            "3. **Impacto social esperado**.\n"
            "4. **2 indicadores para dar seguimiento**."
        )
        with st.spinner("Groq está analizando el escenario..."):
            try:
                texto_ia, usado = generar_recomendaciones(api_key, contexto)
                st.session_state["recomendacion"] = (texto_ia, usado, entidad, anio)
            except Exception as e:
                st.error("No se pudieron generar las recomendaciones en este momento. Intenta de nuevo en unos segundos.")

    zona_descarga = None
    if "recomendacion" in st.session_state:
        texto_ia, usado, ent_r, anio_r = st.session_state["recomendacion"]
        st.divider()
        st.caption(f"🌷 Recomendaciones generadas con inteligencia artificial para {ent_r} ({anio_r})")
        st.markdown(texto_ia)
        if ent_r == entidad and anio_r == anio:
            st.divider()
            zona_descarga = st.container()   # aquí aparecen los botones de descarga
        else:
            st.caption("Cambiaste de estado o año: presiona ✨ Generar de nuevo para descargar su reporte.")
    else:
        st.caption("Presiona **✨ Generar** para obtener el diagnóstico y las recomendaciones. "
                   "Después podrás descargar el reporte completo.")

# ===========================================================================
# 4.1 REPORTE DESCARGABLE DEL DIAGNÓSTICO
# ===========================================================================
def markdown_a_html(texto):
    """Conversión sencilla del Markdown de Groq a HTML (negritas, títulos y listas)."""
    salida, en_lista = [], None
    for linea in html.escape(texto).splitlines():
        linea = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", linea.strip())
        vineta = re.match(r"^[-*•]\s+(.*)", linea)
        numero = re.match(r"^\d+[.)]\s+(.*)", linea)
        tipo = "ul" if vineta else "ol" if numero else None
        if en_lista and tipo != en_lista:
            salida.append(f"</{en_lista}>")
            en_lista = None
        if tipo:
            if not en_lista:
                salida.append(f"<{tipo}>")
                en_lista = tipo
            salida.append(f"<li>{(vineta or numero).group(1)}</li>")
        elif linea.startswith("#"):
            salida.append(f"<h3>{linea.lstrip('#').strip()}</h3>")
        elif linea:
            salida.append(f"<p>{linea}</p>")
    if en_lista:
        salida.append(f"</{en_lista}>")
    return "\n".join(salida)


def armar_reporte():
    filas_tabla = ""
    for v in VARIABLES_ESCENARIO:
        unidad = "" if "tasa" in v else "%"
        oficial, escenario, med = float(fila[v]), float(valores[v]), float(datos_anio[v].median())
        estado_txt = "Arriba de la mediana" if escenario > med else "Abajo de la mediana"
        filas_tabla += (f"<tr><td>{html.escape(ETIQUETAS[v])}</td><td>{oficial:.2f}{unidad}</td>"
                        f"<td>{escenario:.2f}{unidad}</td><td>{med:.2f}{unidad}</td><td>{estado_txt}</td></tr>")
    simulado = any(abs(float(valores[v]) - float(fila[v])) > 0.05 for v in VARIABLES_ESCENARIO)
    aviso = ("<p class='aviso'>⚠️ Este diagnóstico usa un <b>escenario simulado</b>: algunos valores se "
             "cambiaron con el simulador y no son los datos oficiales.</p>") if simulado else ""

    rec = st.session_state.get("recomendacion")
    if rec and rec[2] == entidad and rec[3] == anio:
        bloque_ia = (f"<h2>Recomendaciones de política pública (IA)</h2>"
                     "<p class='nota'>Generadas con inteligencia artificial (Groq).</p>"
                     f"{markdown_a_html(rec[0])}")
    else:
        bloque_ia = ("<h2>Recomendaciones de política pública (IA)</h2>"
                     "<p class='nota'>No se generaron recomendaciones para este estado y año. "
                     "Presiona ✨ Generar en la página antes de descargar para incluirlas.</p>")

    color = "#db2777" if clase else "#8b5cf6"
    return f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<title>Diagnóstico {html.escape(entidad)} {anio} • Mujeres Seguras MX</title>
<style>
  body {{ font-family: Arial, sans-serif; color: #2b1838; max-width: 860px; margin: 40px auto; padding: 0 24px; line-height: 1.5; }}
  h1 {{ color: #4a1d5e; margin-bottom: 4px; }} h1 span {{ color: #db2777; }}
  h2 {{ color: #6b21a8; border-bottom: 2px solid #f5d0e6; padding-bottom: 6px; margin-top: 32px; }}
  h3 {{ color: #6b21a8; }}
  .sub {{ color: #7c5a8c; margin-top: 0; }}
  .resultado {{ background: {color}; color: #fff; border-radius: 16px; padding: 20px 24px; margin: 20px 0; }}
  .resultado .grande {{ font-size: 44px; font-weight: bold; margin: 0; }}
  .resultado p {{ margin: 4px 0; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 14px; }}
  th {{ background: #f3e8ff; color: #4a1d5e; text-align: left; padding: 8px; }}
  td {{ border-bottom: 1px solid #f0e4f5; padding: 8px; }}
  .nota {{ color: #7c5a8c; font-size: 14px; }}
  .aviso {{ background: #fff7ed; border-left: 4px solid #f59e0b; padding: 10px 14px; }}
  .pie {{ margin-top: 40px; font-size: 12px; color: #8f7a9e; border-top: 1px solid #f0e4f5; padding-top: 12px; }}
</style></head><body>
<h1>Mujeres Seguras <span>MX</span></h1>
<p class="sub">Reporte de diagnóstico de riesgo • generado el {datetime.now().strftime("%d/%m/%Y %H:%M")}</p>

<div class="resultado">
  <p>{html.escape(entidad)} • {anio}</p>
  <p class="grande">{probabilidad:.0%}</p>
  <p><b>{NOMBRE_CLASES[clase]}</b>: probabilidad de que el estado esté dentro de la mitad de los estados
  con más homicidios de mujeres.</p>
</div>
{aviso}

<h2>Resultado real del año</h2>
<p>Tasa de homicidios de mujeres en {html.escape(entidad)} ({anio}): <b>{fila["tasa_homicidio"]:.2f}</b> por cada 100 mil mujeres.
Mediana nacional: <b>{mediana_anio:.2f}</b>. Lugar <b>{posicion}</b> de {len(datos_anio)} (1 = la tasa más alta).</p>

<h2>Indicadores usados por el modelo</h2>
<table>
<tr><th>Indicador</th><th>Dato oficial</th><th>Escenario usado</th><th>Mediana nacional</th><th>Comparación</th></tr>
{filas_tabla}
</table>

<h2>Sobre el modelo</h2>
<p>Algoritmo: <b>{html.escape(paquete["nombre_modelo"])}</b> • accuracy en datos de prueba: <b>{paquete["accuracy_test"]:.1%}</b> •
validación cruzada: <b>{paquete["cv_media"]:.1%}</b> • registros: {paquete["n_filas"]}.</p>
<p class="nota">"Riesgo alto" significa que la tasa de homicidios de mujeres del estado supera la mediana nacional de ese año.</p>

{bloque_ia}

<div class="pie">Fuente: datos.gob.mx, categoría Mujeres (Secretaría de las Mujeres; INEGI defunciones y ENDIREH).
Herramienta de apoyo académico: el modelo identifica patrones, no causas.</div>
</body></html>"""


if zona_descarga is not None:
  with zona_descarga:
    st.markdown("**📥 Descarga el diagnóstico completo**")
    nombre_archivo = f"diagnostico_{entidad.lower().replace(' ', '_')}_{anio}"
    reporte = armar_reporte()
    tabla_csv = pd.DataFrame([{
        "Estado": entidad, "Año": anio,
        "Probabilidad de riesgo alto (%)": round(probabilidad * 100, 1),
        "Clasificación": NOMBRE_CLASES[clase],
        "Tasa real de homicidios (x 100 mil)": round(float(fila["tasa_homicidio"]), 2),
        "Mediana nacional": round(mediana_anio, 2),
        **{f"{ETIQUETAS[v]} - dato oficial": round(float(fila[v]), 2) for v in VARIABLES_ESCENARIO},
        **{f"{ETIQUETAS[v]} - escenario": round(float(valores[v]), 2) for v in VARIABLES_ESCENARIO},
    }])
    b1, b2, b3 = st.columns([2, 2, 3])
    with b1:
        st.download_button("📄 Descargar reporte del diagnóstico", reporte.encode("utf-8"),
                           f"{nombre_archivo}.html", "text/html", use_container_width=True)
    with b2:
        st.download_button("📊 Descargar datos (CSV)", tabla_csv.to_csv(index=False).encode("utf-8-sig"),
                           f"{nombre_archivo}.csv", "text/csv", use_container_width=True)
    with b3:
        st.caption("El reporte incluye el resultado del modelo, los indicadores y estas recomendaciones. "
                   "Se abre en el navegador y se puede guardar como PDF con Ctrl + P → Guardar como PDF.")

# ===========================================================================
# 5. PANORAMA NACIONAL
# ===========================================================================
encabezado("panorama", "Contexto", "Panorama nacional",
           "Cómo ha cambiado el estado seleccionado en el tiempo y dónde se ubica frente a los demás.")
with st.container(border=True):
    st.markdown("**Evolución de la tasa de homicidios de mujeres del estado seleccionado**")
    serie = df[df["entidad_nombre"] == entidad][["anio", "tasa_homicidio"]].rename(
        columns={"tasa_homicidio": entidad})
    nacional = df.groupby("anio")["tasa_homicidio"].median().rename("Mediana nacional").reset_index()
    linea = serie.merge(nacional, on="anio").melt("anio", var_name="Serie", value_name="Tasa")
    area = alt.Chart(linea[linea["Serie"] == entidad]).mark_area(opacity=0.18, color=ROSA).encode(
        x="anio:O", y="Tasa:Q")
    lineas = alt.Chart(linea).mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=4).encode(
        x=alt.X("anio:O", title="Año"),
        y=alt.Y("Tasa:Q", title="Homicidios x 100 mil mujeres"),
        color=alt.Color("Serie:N", scale=alt.Scale(domain=[entidad, "Mediana nacional"], range=[ROSA, LILA]),
                        title=None, legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("anio:O", title="Año"), alt.Tooltip("Serie:N", title="Serie"),
                 alt.Tooltip("Tasa:Q", title="Tasa x 100 mil mujeres", format=".2f")],
    )
    st.altair_chart((area + lineas).properties(height=300), use_container_width=True)
    serie_ent = serie.set_index("anio")[entidad]
    if len(serie_ent) > 1:
        cambio = serie_ent.iloc[-1] - serie_ent.iloc[0]
        tendencia = "subió" if cambio > 0 else "bajó"
        st.caption(f"📈 Entre {serie_ent.index[0]} y {serie_ent.index[-1]}, la tasa del estado "
                   f"**{tendencia} {abs(cambio):.2f}** puntos. La línea lila es la mediana del país: "
                   "si la rosa va por arriba, el estado está peor que la mitad de los estados.")

with st.container(border=True):
    st.markdown("**Comparación de los 32 estados en el año elegido** (el estado seleccionado aparece resaltado)")
    ranking = datos_anio[["entidad_nombre", "tasa_homicidio", "riesgo_alto"]].copy()
    ranking["Clase"] = ranking["riesgo_alto"].map(NOMBRE_CLASES)
    ranking["Seleccionado"] = ranking["entidad_nombre"] == entidad
    st.altair_chart(alt.Chart(ranking).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=alt.X("entidad_nombre:N", sort="-y", title=None, axis=alt.Axis(labelAngle=-55)),
        y=alt.Y("tasa_homicidio:Q", title="Homicidios x 100 mil mujeres"),
        color=alt.Color("Clase:N", scale=alt.Scale(domain=list(NOMBRE_CLASES.values()), range=[LILA, ROSA]),
                        legend=alt.Legend(orient="top", title=None)),
        opacity=alt.condition("datum.Seleccionado", alt.value(1), alt.value(0.55)),
        stroke=alt.condition("datum.Seleccionado", alt.value(CIRUELA), alt.value("transparent")),
        strokeWidth=alt.condition("datum.Seleccionado", alt.value(2.5), alt.value(0)),
        tooltip=[alt.Tooltip("entidad_nombre:N", title="Estado"),
                 alt.Tooltip("tasa_homicidio:Q", title="Tasa x 100 mil mujeres", format=".2f"),
                 alt.Tooltip("Clase:N", title="Clasificación")],
    ).properties(height=340), use_container_width=True)
    n_alto = int(datos_anio["riesgo_alto"].sum())
    st.caption(f"📊 El estado seleccionado ocupa el **lugar {posicion} de {len(datos_anio)}** "
               f"(1 = la tasa más alta). {n_alto} estados quedaron en riesgo alto (rosa) y "
               f"{len(datos_anio) - n_alto} en riesgo bajo (lila).")

# ===========================================================================
# 6. MODELO
# ===========================================================================
encabezado("modelo", "Machine Learning", "Cómo funciona el modelo",
           f"{paquete['nombre_modelo']} entrenado con {paquete['n_filas']} registros (entidad × año).")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Algoritmo", paquete["nombre_modelo"])
k2.metric("Precisión en datos de prueba", f"{paquete['accuracy_test']:.1%}")
k3.metric("Validación cruzada", f"{paquete['cv_media']:.1%}", delta=f"± {paquete['cv_std']:.1%}",
          delta_color="off")
k4.metric("Registros", paquete["n_filas"])

col_imp, col_mc = st.columns([3, 2], gap="large")
with col_imp:
    with st.container(border=True):
        st.markdown("**¿Qué variable pesa más?**")
        imp = pd.DataFrame({"Variable": [ETIQUETAS[k] for k in paquete["importancia"]],
                            "Importancia": list(paquete["importancia"].values())})
        st.altair_chart(alt.Chart(imp).mark_bar(cornerRadiusEnd=8).encode(
            x=alt.X("Importancia:Q", axis=alt.Axis(format="%")),
            y=alt.Y("Variable:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
            color=alt.Color("Importancia:Q", scale=alt.Scale(range=[ROSA_SUAVE, MORADO]), legend=None),
            tooltip=[alt.Tooltip("Variable:N", title="Variable"), alt.Tooltip("Importancia:Q", title="Importancia", format=".1%")],
        ).properties(height=230), use_container_width=True)
with col_mc:
    with st.container(border=True):
        st.markdown("**Matriz de confusión**")
        etiquetas = list(NOMBRE_CLASES.values())
        st.dataframe(pd.DataFrame(paquete["matriz_confusion"],
                                  index=[f"Real: {e}" for e in etiquetas],
                                  columns=[f"Predicho: {e}" for e in etiquetas]), use_container_width=True)
        st.markdown("**Modelos comparados**")
        st.dataframe(pd.DataFrame({"Modelo": list(paquete["comparacion"]),
                                   "Precisión promedio": [f"{v:.1%}" for v in paquete["comparacion"].values()]}),
                     hide_index=True, use_container_width=True)

top_var = ETIQUETAS[next(iter(paquete["importancia"]))]
st.markdown(
    '<div class="nota">🧠 <b>En palabras sencillas:</b> el modelo aprendió de los datos y, cuando lo '
    f'probamos con casos que nunca había visto, acertó en el <b>{paquete["accuracy_test"]:.0%}</b> '
    f'de ellos. La variable que más le ayuda a decidir es <b>{top_var}</b>. La matriz de confusión '
    'muestra cuántas veces acertó y cuántas se equivocó en cada clase.</div>', unsafe_allow_html=True)

with st.expander("📚 Glosario: ¿qué significa cada término?"):
    st.markdown(
        "- **Tasa por cada 100 mil mujeres:** número de casos dividido entre la población de mujeres y "
        "multiplicado por 100,000. Permite comparar estados de distinto tamaño.\n"
        "- **Mediana nacional:** el valor del estado que queda justo a la mitad cuando se ordenan los 32. "
        "La mitad de los estados está arriba y la otra mitad abajo.\n"
        "- **Riesgo alto:** el estado tiene una tasa de homicidios de mujeres mayor que la mediana nacional de ese año.\n"
        "- **Prevalencia:** porcentaje de mujeres que han vivido algo (aquí, violencia) en un periodo.\n"
        "- **ENDIREH:** Encuesta Nacional sobre la Dinámica de las Relaciones en los Hogares (INEGI).\n"
        "- **Probabilidad de riesgo:** qué tan seguro está el modelo de que el estado está en riesgo alto.\n"
        "- **Precisión (accuracy):** porcentaje de predicciones correctas en datos de prueba.\n"
        "- **Validación cruzada:** se entrena y prueba el modelo 5 veces con partes distintas de los datos "
        "para comprobar que el resultado no fue suerte."
    )

with st.expander("📋 Ver y descargar los datos usados"):
    columnas = {"entidad_nombre": "Estado", "anio": "Año",
                "tasa_homicidio": "Tasa de homicidios de mujeres (x 100 mil)",
                "mediana_nacional_anio": "Mediana nacional del año",
                "tasa_homicidio_anio_anterior": ETIQUETAS["tasa_homicidio_anio_anterior"],
                "prevalencia_violencia": ETIQUETAS["prevalencia_violencia"],
                "pct_acudieron_institucion": ETIQUETAS["pct_acudieron_institucion"],
                "pct_cargos_municipales": ETIQUETAS["pct_cargos_municipales"],
                "riesgo_alto": "Clasificación"}
    tabla = df[list(columnas)].copy()
    tabla["riesgo_alto"] = tabla["riesgo_alto"].map(NOMBRE_CLASES)
    tabla = tabla.rename(columns=columnas).round(2)
    st.dataframe(tabla, use_container_width=True, hide_index=True)
    st.download_button("⬇️ Descargar tabla (CSV)", tabla.to_csv(index=False).encode("utf-8-sig"),
                       "datos_mujeres_seguras_mx.csv", "text/csv")

# ===========================================================================
# 7. PIE: fuentes y método
# ===========================================================================
variables_x = ", ".join(ETIQUETAS[f] for f in FEATURES)
st.markdown(
    '<div class="pie">'
    '<b>📂 Fuentes:</b> datos.gob.mx → Categoría Mujeres → Secretaría de las Mujeres: '
    'tasa de homicidios de mujeres (INEGI), prevalencia de violencia y mujeres que acudieron a una '
    'institución (INEGI, ENDIREH), y mujeres en cargos municipales.<br><br>'
    f'<b>⚙️ Método:</b> los datos se limpiaron y unieron por estado y año. Datos de entrada: {variables_x}. '
    'Lo que se predice: si el estado está en riesgo alto, es decir, si su tasa de homicidios supera la mediana nacional del año. '
    'Como la ENDIREH no es anual, se usa el último dato publicado de cada encuesta.<br><br>'
    '⚠️ Herramienta de apoyo académico: el modelo identifica patrones, no causas.'
    '</div>',
    unsafe_allow_html=True,
)