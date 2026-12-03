"""Datos compartidos entre páginas del dashboard.

La página principal guarda aquí el archivo que sube el usuario (ya limpio y preparado), y cada
página de modelo lo lee con `obtener_datos()`. Así todos los modelos usan exactamente los mismos datos.

Columnas de `obtener_datos()` (una fila por orden de trabajo):
    wonum, description, location, supervisor, maintainer, assetnum, worktype, reportdate,
    reportedby, subworktype, tiepo de paro, longdescription_clean,
    fecha (datetime), paro (float, horas), planta, area, tipo_maquina,
    description1 (descripción del activo; vacía si el archivo no trae la pestaña "tiempo de paro")
"""
from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from utils.limpieza import procesar_archivo
from utils.paros_largos import entrenar as entrenar_modelo3
from utils.riesgo_semanal import entrenar as entrenar_modelo1
from utils.segmentacion import entrenar as entrenar_modelo2

CLAVE_LIMPIO = "datos_limpios"
CLAVE_PREPARADO = "datos_preparados"
CLAVE_INFO = "info_limpieza"
CLAVE_NOMBRE = "nombre_archivo"


@st.cache_data(show_spinner=False)
def _procesar_bytes(contenido: bytes):
    return procesar_archivo(io.BytesIO(contenido))


def cargar_archivo(archivo_subido) -> dict:
    """Limpia el Excel subido y lo deja disponible para todas las páginas."""
    limpio, preparado, info = _procesar_bytes(archivo_subido.getvalue())
    st.session_state[CLAVE_LIMPIO] = limpio
    st.session_state[CLAVE_PREPARADO] = preparado
    st.session_state[CLAVE_INFO] = info
    st.session_state[CLAVE_NOMBRE] = archivo_subido.name
    return info


def hay_datos() -> bool:
    return CLAVE_PREPARADO in st.session_state


def obtener_datos() -> pd.DataFrame | None:
    return st.session_state.get(CLAVE_PREPARADO)


def obtener_limpio() -> pd.DataFrame | None:
    return st.session_state.get(CLAVE_LIMPIO)


def obtener_info() -> dict:
    return st.session_state.get(CLAVE_INFO, {})


def requerir_datos() -> pd.DataFrame:
    """Para usar al inicio de una página de modelo: detiene la página si no hay archivo cargado."""
    df = obtener_datos()
    if df is None:
        st.info("Primero sube el reporte de órdenes de trabajo de Maximo en la página principal.")
        try:
            st.page_link("app.py", label="Ir a la página principal", icon="🏠")
        except Exception:  # noqa: BLE001 (page_link depende de la versión / estructura)
            pass
        st.stop()
    return df


@st.cache_data(show_spinner="Entrenando el Modelo 1 (riesgo semanal con regresión logística)…")
def resultados_modelo1(datos: pd.DataFrame) -> dict:
    """Resultados del Modelo 1 (cacheados: se entrena una sola vez por archivo)."""
    return entrenar_modelo1(datos)


@st.cache_data(show_spinner="Entrenando el Modelo 2 (K-means, DBSCAN y validaciones)…")
def resultados_modelo2(datos: pd.DataFrame) -> dict:
    """Resultados del Modelo 2 (cacheados: se entrena una sola vez por archivo)."""
    return entrenar_modelo2(datos)


@st.cache_data(show_spinner="Entrenando el Modelo 3 (regresión y clasificación de paros largos)…")
def resultados_modelo3(datos: pd.DataFrame) -> dict:
    """Resultados del Modelo 3 (cacheados: se entrena una sola vez por archivo)."""
    return entrenar_modelo3(datos)
