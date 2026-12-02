# Punto de entrada del dashboard: página principal de Streamlit
#
# Por ahora solo contiene la parte de Jesús (carga/limpieza del Excel de Maximo
# y el resumen del Modelo 2). Tadeo puede reorganizar esta página libremente.
import streamlit as st

from utils.pagina_principal import resumen_modelo2, resumen_modelo3, seccion_carga

st.set_page_config(page_title="Dashboard GM", layout="wide")

st.title("Dashboard GM")

seccion_carga()

st.divider()

resumen_modelo2()

st.divider()

resumen_modelo3()
