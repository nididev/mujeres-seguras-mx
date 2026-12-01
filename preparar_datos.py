import os
import re
import sys
import unicodedata

import numpy as np
import pandas as pd

ANIO_MINIMO = 2015   # si el accuracy sale < 80%, prueben con 2006

from config import (ENTIDADES, FEATURES, INDICADOR_OBJETIVO, INDICADORES,
                    RUTA_DATOS_LIMPIOS, RUTA_RAW)


# ---------------------------------------------------------------------------
# Utilidades de texto
# ---------------------------------------------------------------------------
def sin_acentos(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", str(texto))
    return "".join(c for c in texto if not unicodedata.combining(c))


def normalizar_columna(nombre: str) -> str:
    nombre = sin_acentos(nombre).lower().strip()
    nombre = re.sub(r"[^a-z0-9]+", "_", nombre)
    return nombre.strip("_")


ALIAS_ENTIDADES = {
    "DISTRITO FEDERAL": "CIUDAD DE MEXICO",
    "CDMX": "CIUDAD DE MEXICO",
    "CD DE MEXICO": "CIUDAD DE MEXICO",
    "ESTADO DE MEXICO": "MEXICO",
    "EDO DE MEXICO": "MEXICO",
    "COAHUILA DE ZARAGOZA": "COAHUILA",
    "MICHOACAN DE OCAMPO": "MICHOACAN",
    "VERACRUZ DE IGNACIO DE LA LLAVE": "VERACRUZ",
    "VERACRUZ LLAVE": "VERACRUZ",
    "QUERETARO DE ARTEAGA": "QUERETARO",
}
NO_ENTIDADES = {"NACIONAL", "ESTADOS UNIDOS MEXICANOS", "TOTAL", "TOTAL NACIONAL",
                "REPUBLICA MEXICANA", "MEXICO NACIONAL", "NO ESPECIFICADO"}


def normalizar_entidad(valor):
    if pd.isna(valor):
        return None
    txt = sin_acentos(valor).upper().strip()
    txt = re.sub(r"^\d+\s*[-.]?\s*", "", txt)      # quita claves tipo "25 Sinaloa"
    txt = re.sub(r"[^A-Z ]", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    if txt in NO_ENTIDADES:
        return None
    txt = ALIAS_ENTIDADES.get(txt, txt)
    return txt if txt in ENTIDADES else None


def a_numero(serie: pd.Series) -> pd.Series:
    if serie.dtype.kind in "if":
        return serie.astype(float)
    limpia = (serie.astype(str)
              .str.replace("%", "", regex=False)
              .str.replace(",", "", regex=False)
              .str.strip()
              .replace({"": np.nan, "nan": np.nan, "NA": np.nan, "N/D": np.nan, "-": np.nan}))
    return pd.to_numeric(limpia, errors="coerce")


# ---------------------------------------------------------------------------
# Lectura flexible de un indicador
# ---------------------------------------------------------------------------
def leer_csv(ruta: str) -> pd.DataFrame:
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(ruta, sep=None, engine="python", encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"No se pudo leer {ruta}")


def buscar_columna(columnas, claves, excluir=()):
    for c in columnas:
        if any(k in c for k in claves) and not any(e in c for e in excluir):
            return c
    return None


def leer_indicador(nombre: str, cfg: dict) -> pd.DataFrame:
    """Devuelve un DataFrame con columnas: entidad, anio, <nombre>."""
    ruta = os.path.join(RUTA_RAW, cfg["archivo"])
    if not os.path.exists(ruta):
        sys.exit(f"❌ Falta el archivo {ruta}\n   Descarga de datos.gob.mx: «{cfg['titulo_datos_gob']}»")

    df = leer_csv(ruta)
    df.columns = [normalizar_columna(c) for c in df.columns]

    # Filtros manuales opcionales (ej. sexo = Mujeres)
    for col, val in cfg.get("filtros", {}).items():
        col_n = normalizar_columna(col)
        df = df[df[col_n].astype(str).str.strip().str.lower() == str(val).lower()]
    # Filtro automático por sexo si existe la columna
    col_sexo = buscar_columna(df.columns, ["sexo", "genero"])
    if col_sexo and "filtros" not in cfg:
        mask = df[col_sexo].astype(str).str.lower().str.startswith(("mujer", "f"))
        if mask.any():
            df = df[mask]

    col_ent = cfg.get("col_entidad") or buscar_columna(
        df.columns, ["entidad", "estado", "nom_ent", "nombre_ent"], excluir=["cve", "clave", "id_"])
    if col_ent is None:
        sys.exit(f"❌ {cfg['archivo']}: no encontré la columna de entidad. Columnas: {list(df.columns)}\n"
                 f"   Agrega 'col_entidad' en config.py")
    col_ent = normalizar_columna(col_ent)

    col_anio = cfg.get("col_anio") or buscar_columna(df.columns, ["anio", "ano", "year", "periodo", "fecha"])
    columnas_anio = [c for c in df.columns if re.fullmatch(r"_?(19|20)\d{2}", c)]

    if col_anio:   # ---------- Formato largo: entidad | año | valor
        col_anio = normalizar_columna(col_anio)
        col_val = cfg.get("col_valor")
        if col_val:
            col_val = normalizar_columna(col_val)
        else:
            preferida = cfg.get("col_valor_contiene")
            candidatas = [c for c in df.columns if c not in (col_ent, col_anio)]
            if preferida:
                col_val = buscar_columna(candidatas, [preferida])
            if not col_val:
                col_val = buscar_columna(candidatas, ["valor", "tasa", "porcentaje", "prevalencia",
                                                      "proporcion", "indicador", "dato"])
            if not col_val:   # última columna numérica
                numericas = [c for c in candidatas if a_numero(df[c]).notna().mean() > 0.8]
                col_val = numericas[-1] if numericas else None
        if col_val is None:
            sys.exit(f"❌ {cfg['archivo']}: no encontré la columna de valor. Agrega 'col_valor' en config.py")
        largo = pd.DataFrame({
            "entidad": df[col_ent],
            "anio": a_numero(df[col_anio].astype(str).str.extract(r"((?:19|20)\d{2})")[0]),
            nombre: a_numero(df[col_val]),
        })
    elif columnas_anio:   # ---------- Formato ancho: entidad | 2016 | 2021 | ...
        largo = df.melt(id_vars=[col_ent], value_vars=columnas_anio, var_name="anio", value_name=nombre)
        largo = largo.rename(columns={col_ent: "entidad"})
        largo["anio"] = a_numero(largo["anio"].str.strip("_"))
        largo[nombre] = a_numero(largo[nombre])
    else:
        sys.exit(f"❌ {cfg['archivo']}: no encontré años (ni columna de año ni columnas 2016, 2021...).\n"
                 f"   Columnas: {list(df.columns)}")

    largo["entidad"] = largo["entidad"].map(normalizar_entidad)
    largo = largo.dropna(subset=["entidad", "anio", nombre])
    largo["anio"] = largo["anio"].astype(int)

    # Si hay varias filas por entidad-año (desagregaciones extra) se promedian
    duplicadas = largo.duplicated(["entidad", "anio"]).sum()
    if duplicadas:
        print(f"   ⚠️  {cfg['archivo']}: {duplicadas} filas repetidas por entidad-año → se promedian. "
              f"Si el archivo trae desagregaciones (tipo, ámbito...), usa 'filtros' en config.py")
    largo = largo.groupby(["entidad", "anio"], as_index=False)[nombre].mean()

    print(f"   ✓ {cfg['archivo']:<28} {largo['entidad'].nunique():>2} entidades | "
          f"años {', '.join(str(a) for a in sorted(largo['anio'].unique()))}")
    return largo


# ---------------------------------------------------------------------------
# Unión: panel entidad × año con el último dato disponible
# ---------------------------------------------------------------------------
def ultimo_valor_disponible(panel: pd.DataFrame, indicador: pd.DataFrame, nombre: str) -> pd.Series:
    """
    Las encuestas (ENDIREH) no son anuales (2006, 2011, 2016, 2021...), así que a cada
    entidad-año se le asigna el dato MÁS RECIENTE publicado hasta ese año.
    Si no hay dato previo, se usa el más cercano posterior.
    """
    izquierda = panel[["entidad", "anio"]].reset_index().sort_values("anio")
    derecha = indicador.sort_values("anio")
    atras = pd.merge_asof(izquierda, derecha, on="anio", by="entidad", direction="backward")
    adelante = pd.merge_asof(izquierda, derecha, on="anio", by="entidad", direction="nearest")
    valores = atras.set_index("index")[nombre].fillna(adelante.set_index("index")[nombre])
    return valores.reindex(panel.index)


def main():
    print("\n📥 Leyendo indicadores de data/raw/ ...")
    tablas = {n: leer_indicador(n, cfg) for n, cfg in INDICADORES.items()}

    # La tabla base es la del objetivo (anual)
    panel = tablas[INDICADOR_OBJETIVO].copy().sort_values(["entidad", "anio"]).reset_index(drop=True)

    # Variable derivada: tasa del año anterior (rezago)
    panel["tasa_homicidio_anio_anterior"] = panel.groupby("entidad")[INDICADOR_OBJETIVO].shift(1)

    for nombre, tabla in tablas.items():
        if nombre != INDICADOR_OBJETIVO:
            panel[nombre] = ultimo_valor_disponible(panel, tabla, nombre)

    # Objetivo: riesgo alto si supera la mediana nacional de ese año
    mediana_anual = panel.groupby("anio")[INDICADOR_OBJETIVO].transform("median")
    panel["mediana_nacional_anio"] = mediana_anual
    panel["riesgo_alto"] = (panel[INDICADOR_OBJETIVO] > mediana_anual).astype(int)

    antes = len(panel)
    # Solo años donde ya existen TODOS los indicadores (cargos municipales inicia en 2015)
    panel = panel[panel["anio"] >= ANIO_MINIMO]
    panel = panel.dropna(subset=FEATURES).reset_index(drop=True)
    panel["entidad_nombre"] = panel["entidad"].map(ENTIDADES)

    os.makedirs(os.path.dirname(RUTA_DATOS_LIMPIOS), exist_ok=True)
    panel.to_csv(RUTA_DATOS_LIMPIOS, index=False, encoding="utf-8")

    print(f"\n🧹 Filas eliminadas (años antes de {ANIO_MINIMO} o datos faltantes): {antes - len(panel)}")
    print(f"✅ Dataset final: {len(panel)} filas × {len(FEATURES)} variables X → {RUTA_DATOS_LIMPIOS}")
    print(f"   Balance de clases: {panel['riesgo_alto'].value_counts().to_dict()}  (1 = riesgo alto)")
    if len(panel) < 100:
        print("   ⚠️  Menos de 100 filas: revisen que los años de los archivos se traslapen.")
    print(panel[["entidad_nombre", "anio"] + FEATURES[:-1] + ["riesgo_alto"]].head(8).to_string(index=False))


if __name__ == "__main__":
    main()