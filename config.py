"""
Configuración central del proyecto.
Categoría datos.gob.mx: MUJERES  •  Institución: Secretaría de las Mujeres

Cada indicador es un CSV descargado de datos.gob.mx (categoría Mujeres) y
guardado en la carpeta data/raw/ con el nombre de archivo indicado abajo.

El script preparar_datos.py detecta solo las columnas de entidad, año y valor.
Si algún archivo trae un formato raro, llenen las claves opcionales:
    "col_entidad": nombre exacto de la columna de estado
    "col_anio":    nombre exacto de la columna de año
    "col_valor":   nombre exacto de la columna con el número
    "filtros":     {"nombre_columna": "valor a conservar"}  (ej. {"sexo": "Mujeres"})
"""

# ---------------------------------------------------------------------------
# Indicadores (archivos en data/raw/)
# ---------------------------------------------------------------------------
INDICADORES = {
    # Variable de la que sale el objetivo (y)
    "tasa_homicidio": {
        "archivo": "homicidios_mujeres.csv",
        "titulo_datos_gob": "Tasa bruta anual de defunciones por homicidio de mujeres (por cada 100 mil mujeres)",
        "etiqueta": "Tasa de homicidios de mujeres (x 100 mil)",
    },
    # Variables de entrada (X)
    "prevalencia_violencia": {
        "archivo": "prevalencia_violencia.csv",
        "titulo_datos_gob": "Prevalencia de violencia contra las mujeres de 15 años y más (a lo largo de su vida)",
        "etiqueta": "Prevalencia de violencia (%)",
    },
    "pct_acudieron_institucion": {
        "archivo": "acudieron_institucion.csv",
        "titulo_datos_gob": "Mujeres que han acudido al menos a una institución o autoridad tras sufrir violencia de pareja",
        "etiqueta": "Mujeres que pidieron ayuda a una institución (%)",
    },
    "pct_cargos_municipales": {
        "archivo": "cargos_municipales.csv",
        "titulo_datos_gob": "Mujeres que ocupan un cargo municipal y/o en alcaldías, por entidad y año",
        "etiqueta": "Mujeres en cargos municipales (%)",
        # Este archivo trae número y porcentaje: nos quedamos con el porcentaje
        "col_valor_contiene": "porcentaje",
    },
}

INDICADOR_OBJETIVO = "tasa_homicidio"

# Variables X finales del modelo (las 3 de arriba + 2 que se construyen en limpieza)
FEATURES = [
    "prevalencia_violencia",
    "pct_acudieron_institucion",
    "pct_cargos_municipales",
    "tasa_homicidio_anio_anterior",
    "anio",
]

ETIQUETAS = {k: v["etiqueta"] for k, v in INDICADORES.items()}
ETIQUETAS["tasa_homicidio_anio_anterior"] = "Tasa de homicidios del año anterior (x 100 mil)"
ETIQUETAS["anio"] = "Año"

# Objetivo: 1 = "Riesgo alto" si la tasa de homicidios del estado ese año
# está por encima de la mediana nacional de ese mismo año.
NOMBRE_CLASES = {0: "Riesgo bajo", 1: "Riesgo alto"}

# Rutas
RUTA_RAW = "data/raw"
RUTA_DATOS_LIMPIOS = "data/datos_modelo.csv"
RUTA_MODELO = "modelo.pkl"

# Catálogo de las 32 entidades (nombre normalizado -> nombre bonito)
ENTIDADES = {
    "AGUASCALIENTES": "Aguascalientes",
    "BAJA CALIFORNIA": "Baja California",
    "BAJA CALIFORNIA SUR": "Baja California Sur",
    "CAMPECHE": "Campeche",
    "COAHUILA": "Coahuila",
    "COLIMA": "Colima",
    "CHIAPAS": "Chiapas",
    "CHIHUAHUA": "Chihuahua",
    "CIUDAD DE MEXICO": "Ciudad de México",
    "DURANGO": "Durango",
    "GUANAJUATO": "Guanajuato",
    "GUERRERO": "Guerrero",
    "HIDALGO": "Hidalgo",
    "JALISCO": "Jalisco",
    "MEXICO": "Estado de México",
    "MICHOACAN": "Michoacán",
    "MORELOS": "Morelos",
    "NAYARIT": "Nayarit",
    "NUEVO LEON": "Nuevo León",
    "OAXACA": "Oaxaca",
    "PUEBLA": "Puebla",
    "QUERETARO": "Querétaro",
    "QUINTANA ROO": "Quintana Roo",
    "SAN LUIS POTOSI": "San Luis Potosí",
    "SINALOA": "Sinaloa",
    "SONORA": "Sonora",
    "TABASCO": "Tabasco",
    "TAMAULIPAS": "Tamaulipas",
    "TLAXCALA": "Tlaxcala",
    "VERACRUZ": "Veracruz",
    "YUCATAN": "Yucatán",
    "ZACATECAS": "Zacatecas",
}