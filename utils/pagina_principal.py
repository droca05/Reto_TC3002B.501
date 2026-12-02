"""Secciones de la página principal: carga y limpieza del Excel, y resúmenes de los modelos."""
from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from utils.estado import (cargar_archivo, hay_datos, obtener_datos, obtener_info, obtener_limpio,
                          resultados_modelo2, resultados_modelo3)


def seccion_carga() -> None:
    """Subir el reporte de Maximo (original o ya limpio), limpiarlo y dejarlo listo para los modelos."""
    st.subheader("1. Sube el reporte de órdenes de trabajo")
    st.markdown(
        "Sube el Excel exportado de **Maximo** con el mismo formato del reporte original (pestañas de "
        "Ene–Mar, Abr–Jun, Jul–Sep, etc.). También acepta un archivo que ya esté limpio. "
        "La limpieza que se aplica es la de la etapa 1:")
    with st.expander("¿Qué hace la limpieza?"):
        st.markdown(
            "1. **Une las pestañas de órdenes** (las que tienen `longdescription`) y conserva las 12 columnas "
            "seleccionadas. Las hojas resumen (`general`, `tiempo de paro`) se ignoran porque repiten las "
            "mismas órdenes.\n"
            "2. **Limpia `longdescription`:** quita etiquetas HTML y plantillas `<!-- RICH TEXT -->`, pasa a "
            "minúsculas, quita acentos (conserva la ñ), caracteres extraños y espacios sobrantes.\n"
            "3. **Convierte `reportdate`** de texto en español (\"9 mar. 2026 4:27 p. m.\") a fecha y hora.\n"
            "4. **Normaliza el tiempo de paro** (acepta coma decimal) y quita órdenes duplicadas.\n"
            "5. **Deriva** planta y área (de `location`, formato CA.PLANTA.ÁREA.OPERACIÓN) y el tipo de "
            "máquina (prefijo de `assetnum`).")

    archivo = st.file_uploader("Archivo de Excel (.xlsx)", type=["xlsx", "xls"])
    if archivo is not None and st.session_state.get("nombre_archivo_procesado") != (archivo.name, archivo.size):
        with st.spinner("Limpiando datos…"):
            try:
                cargar_archivo(archivo)
                st.session_state["nombre_archivo_procesado"] = (archivo.name, archivo.size)
            except Exception as e:  # noqa: BLE001
                st.error(f"No se pudo procesar el archivo: {e}")
                return

    if not hay_datos():
        st.info("Todavía no hay datos cargados. Los modelos se activan al subir un archivo.")
        return

    info, limpio, prep = obtener_info(), obtener_limpio(), obtener_datos()
    st.success(f"Datos listos: **{st.session_state.get('nombre_archivo', '')}**"
               + (" (ya venía limpio)" if info.get("ya_estaba_limpio") else ""))
    c = st.columns(5)
    c[0].metric("Órdenes", f"{info['ordenes']:,}")
    c[1].metric("Con número de máquina", f"{info['con_maquina']:,}")
    c[2].metric("Máquinas", f"{prep['assetnum'].nunique():,}")
    c[3].metric("Emergencias (EM)", f"{(prep['worktype'] == 'EM').sum():,}")
    c[4].metric("Fechas sin convertir", f"{info['fechas_sin_convertir']}")
    fechas = prep["fecha"].dropna()
    if not fechas.empty:
        st.caption(f"Periodo: {fechas.min():%d/%m/%Y} – {fechas.max():%d/%m/%Y} · "
                   f"Hojas usadas: {', '.join(info['hojas_usadas'])}"
                   + (f" · Ignoradas: {', '.join(info['hojas_ignoradas'])}" if info["hojas_ignoradas"] else "")
                   + (f" · Duplicados quitados: {info['duplicados_quitados']}" if info["duplicados_quitados"] else ""))

    with st.expander("Ver datos limpios"):
        st.dataframe(limpio.head(500), use_container_width=True, hide_index=True)
        st.caption("Se muestran las primeras 500 filas.")
    buf = io.BytesIO()
    limpio.to_excel(buf, index=False, sheet_name="datos_limpios")
    st.download_button("Descargar datos limpios (.xlsx)", buf.getvalue(),
                       file_name="datos_completo_longdescription_limpio.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


def resumen_modelo2() -> None:
    """Tarjeta de resumen del Modelo 2 para la página principal."""
    st.markdown("#### Modelo 2 · Segmentación de máquinas")
    st.caption("K-means (k = 6) + DBSCAN · Jesús Cedillo")
    st.markdown("Agrupa las máquinas por su historial de fallas (frecuencia, gravedad y re-fallas) para "
                "proponer una estrategia de mantenimiento por grupo e identificar las máquinas críticas.")
    if not hay_datos():
        st.caption("Sube un archivo para ver los resultados.")
        return
    try:
        r = resultados_modelo2(obtener_datos())
    except ValueError as e:
        st.warning(f"El modelo no se pudo entrenar con este archivo: {e}")
        return
    maq = r["maq"]
    crit = maq[maq["nombre_grupo"] == "Críticas crónicas"]
    c = st.columns(3)
    c[0].metric("Máquinas críticas", f"{len(crit)}", f"de {len(maq)}", delta_color="off")
    c[1].metric("% de las EM", f"{crit['emergencias'].sum() / max(maq['emergencias'].sum(), 1):.0%}")
    c[2].metric("Silueta", f"{r['evaluacion']['silueta']:.2f}")
    st.page_link("pages/2_Modelo_B.py", label="Ver Modelo 2", icon="🧩")


def resumen_modelo3() -> None:
    """Tarjeta de resumen del Modelo 3 para la página principal."""
    st.markdown("#### Modelo 3 · Predicción de paros largos")
    st.caption("Random Forest (regresión y clasificación) con el texto del técnico · Diego")
    st.markdown("Estima cuántas horas durará el paro de una emergencia y si será un paro largo (más de 2 h) a "
                "partir del historial de la máquina y de los componentes que menciona el técnico.")
    if not hay_datos():
        st.caption("Sube un archivo para ver los resultados.")
        return
    try:
        r = resultados_modelo3(obtener_datos())
    except ValueError as e:
        st.warning(f"El modelo no se pudo entrenar con este archivo: {e}")
        return
    con = r["clasificacion"].loc["Random Forest con texto"]
    c = st.columns(3)
    c[0].metric("Emergencias con paro", f"{r['n']['total']:,}")
    c[1].metric("ROC AUC (prueba)", f"{con['ROC AUC']:.2f}")
    c[2].metric("Horas de paro en el top 50", f"{con['top50 pct_horas']:.0%}")
    st.page_link("pages/3_Modelo_C.py", label="Ver Modelo 3", icon="⏱️")
