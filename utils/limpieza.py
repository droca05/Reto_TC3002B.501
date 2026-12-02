"""Limpieza del reporte de órdenes de trabajo de Maximo.

Reproduce la limpieza de la etapa 1 (documento CMC-ML, sección "Selección de datos"):
  a) Une las pestañas de órdenes (Ene–Mar, Abr–Jun, Jul–Sep) y conserva solo las columnas seleccionadas.
  c) Estandariza longdescription: quita etiquetas HTML, plantillas "RICH TEXT", acentos y caracteres extraños.
  d) Convierte reportdate (texto en español, p. ej. "9 mar. 2026 4:27 p. m.") a fecha y hora.
  e) Deriva planta, área (de location) y tipo de máquina (prefijo de assetnum).

Acepta dos formatos de entrada:
  * El reporte original de Maximo (varias pestañas, una fila por orden, con longdescription en HTML).
  * El archivo ya limpio (datos_completo_longdescription_limpio.xlsx, con o sin fila de título).
"""
from __future__ import annotations

import datetime
import re
import unicodedata

import pandas as pd

# Columnas que se conservan (mismo orden que el archivo limpio de referencia)
COLUMNAS = ["wonum", "description", "location", "supervisor", "maintainer", "assetnum",
            "worktype", "reportdate", "reportedby", "subworktype", "tiepo de paro"]
COLUMNAS_MINIMAS = {"assetnum", "worktype", "reportdate", "location"}

MESES = {"ene": "01", "feb": "02", "mar": "03", "abr": "04", "may": "05", "jun": "06",
         "jul": "07", "ago": "08", "sep": "09", "sept": "09", "set": "09", "oct": "10",
         "nov": "11", "dic": "12"}


# ----------------------------------------------------------------------------- texto
def limpiar_texto(t):
    """Normaliza longdescription: sin HTML, minúsculas, sin acentos (conserva la ñ) ni símbolos."""
    if pd.isna(t):
        return t
    t = str(t)
    t = re.sub(r"<!--.*?-->", " ", t, flags=re.S)          # plantillas <!-- RICH TEXT -->
    t = re.sub(r"<[^>]+>", " ", t)                          # etiquetas HTML
    t = t.lower().replace("ñ", "\0")
    t = "".join(ch for ch in unicodedata.normalize("NFD", t) if unicodedata.category(ch) != "Mn")
    t = t.replace("\0", "ñ")
    t = re.sub(r"[^a-z0-9ñ/\s-]", " ", t)                   # caracteres extraños
    return re.sub(r"\s+", " ", t).strip()


# ----------------------------------------------------------------------------- fechas
def parse_fecha(s):
    """Convierte las fechas en español de Maximo a Timestamp."""
    if pd.isna(s):
        return pd.NaT
    if isinstance(s, (pd.Timestamp, datetime.datetime, datetime.date)):
        return pd.Timestamp(s)
    s = str(s).strip().lower()
    s = re.sub(r"[  \s]+", " ", s)
    s = re.sub(r"a\.?\s?m\.?", "AM", s)
    s = re.sub(r"p\.?\s?m\.?", "PM", s)
    s = re.sub(r"\b([a-z]{3,4})\.?(?=\s)", lambda m: MESES.get(m.group(1), m.group(1)), s)
    for fmt in ("%d %m %Y %I:%M %p", "%d %m %Y %H:%M", "%d %m %Y %I:%M:%S %p", "%d %m %Y"):
        try:
            return pd.to_datetime(s, format=fmt)
        except ValueError:
            pass
    return pd.to_datetime(s, dayfirst=True, errors="coerce")


# ----------------------------------------------------------------------------- lectura
def _normaliza_columnas(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df.rename(columns={"tiempo de paro": "tiepo de paro"})


def _leer_hoja(xls: pd.ExcelFile, hoja: str) -> pd.DataFrame | None:
    """Lee una hoja buscando la fila de encabezados (puede haber una fila de título arriba)."""
    for header in (0, 1, 2):
        df = _normaliza_columnas(pd.read_excel(xls, sheet_name=hoja, header=header))
        if COLUMNAS_MINIMAS.issubset(df.columns):
            return df
    return None


def leer_excel(archivo) -> tuple[pd.DataFrame, dict]:
    """Lee el Excel (original o limpio) y une las pestañas que sean de órdenes de trabajo.

    Se toman solo las hojas con longdescription (las de órdenes); las hojas resumen como
    "general" o "tiempo de paro" del reporte original repiten las mismas órdenes y se ignoran.
    """
    xls = pd.ExcelFile(archivo)
    hojas, ignoradas = [], []
    for hoja in xls.sheet_names:
        df = _leer_hoja(xls, hoja)
        tiene_texto = df is not None and ({"longdescription", "longdescription_clean"} & set(df.columns))
        if tiene_texto:
            df["hoja_origen"] = hoja
            hojas.append(df)
        else:
            ignoradas.append(hoja)
    if not hojas:
        raise ValueError("No se encontró ninguna hoja con las columnas de órdenes de trabajo "
                         f"({', '.join(sorted(COLUMNAS_MINIMAS))} y longdescription).")
    info = {"hojas_usadas": [h["hoja_origen"].iat[0] for h in hojas], "hojas_ignoradas": ignoradas,
            "filas_por_hoja": {h["hoja_origen"].iat[0]: len(h) for h in hojas}}
    return pd.concat(hojas, ignore_index=True), info


# ----------------------------------------------------------------------------- pipeline
def limpiar(df_crudo: pd.DataFrame) -> pd.DataFrame:
    """Devuelve el formato limpio de la etapa 1 (12 columnas), equivalente a
    datos_completo_longdescription_limpio.xlsx."""
    df = _normaliza_columnas(df_crudo)
    for c in COLUMNAS:
        if c not in df.columns:
            df[c] = pd.NA
    if "longdescription_clean" in df.columns and "longdescription" not in df.columns:
        texto = df["longdescription_clean"]          # ya venía limpio
    else:
        texto = df["longdescription"].map(limpiar_texto)
    out = df[COLUMNAS].copy()
    out["longdescription_clean"] = texto
    for c in ["description", "location", "supervisor", "maintainer", "assetnum", "worktype",
              "reportedby", "subworktype"]:
        out[c] = out[c].where(out[c].isna(), out[c].astype(str).str.strip())
    out["tiepo de paro"] = pd.to_numeric(
        out["tiepo de paro"].astype(str).str.replace(",", ".", regex=False), errors="coerce").fillna(0)
    out = out.drop_duplicates(subset="wonum", keep="first").reset_index(drop=True)
    return out


def preparar(df_limpio: pd.DataFrame) -> pd.DataFrame:
    """Agrega las columnas derivadas que usan los modelos (fecha, paro, planta, área, tipo)."""
    df = _normaliza_columnas(df_limpio)
    df["fecha"] = df["reportdate"].map(parse_fecha)
    df["paro"] = pd.to_numeric(df["tiepo de paro"], errors="coerce").fillna(0)
    partes = df["location"].astype("string").str.split(".", expand=True)
    df["planta"] = partes[1] if partes.shape[1] > 1 else pd.NA
    df["area"] = partes[2] if partes.shape[1] > 2 else pd.NA
    df["tipo_maquina"] = df["assetnum"].astype("string").str[:3]
    return df


def leer_activos(archivo) -> pd.DataFrame | None:
    """Descripción del activo (description1) por orden, de la pestaña "tiempo de paro" del reporte original.

    La usa el Modelo 3 para obtener el tipo de máquina. Regresa None si el archivo no la trae
    (por ejemplo, si se sube el archivo ya limpio).
    """
    if hasattr(archivo, "seek"):
        archivo.seek(0)
    xls = pd.ExcelFile(archivo)
    partes = []
    for hoja in xls.sheet_names:
        for header in (0, 1, 2):
            df = _normaliza_columnas(pd.read_excel(xls, sheet_name=hoja, header=header))
            if {"wonum", "description1"}.issubset(df.columns):
                partes.append(df[["wonum", "description1"]])
                break
    if not partes:
        return None
    act = pd.concat(partes, ignore_index=True).dropna(subset=["description1"])
    act["wonum"] = act["wonum"].astype(str).str.strip()
    return act.drop_duplicates("wonum")


def procesar_archivo(archivo) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Lee, limpia y prepara un Excel. Regresa (limpio, preparado, info)."""
    crudo, info = leer_excel(archivo)
    limpio = limpiar(crudo)
    preparado = preparar(limpio)
    activos = leer_activos(archivo)
    preparado["description1"] = pd.NA
    if activos is not None:
        desc = activos.set_index("wonum")["description1"]
        preparado["description1"] = preparado["wonum"].astype(str).str.strip().map(desc)
    info["con_descripcion_activo"] = int(preparado["description1"].notna().sum())
    info.update({
        "filas_crudas": len(crudo),
        "ordenes": len(limpio),
        "duplicados_quitados": len(crudo) - len(limpio),
        "con_maquina": int(limpio["assetnum"].notna().sum()),
        "fechas_sin_convertir": int(preparado["fecha"].isna().sum()),
        "ya_estaba_limpio": "longdescription_clean" in crudo.columns and "longdescription" not in crudo.columns,
    })
    return limpio, preparado, info
