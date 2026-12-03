# Punto de entrada del dashboard: página principal de Streamlit (Tadeo)
#
# 1. Carga y limpieza del Excel de Maximo (utils/pagina_principal.py, Jesús)
# 2. Hallazgos de los datos
# 3. Resumen de los tres modelos, con liga a la página de cada uno
# 4. Recomendaciones para la planta
import streamlit as st

from utils.pagina_principal import resumen_modelo2, resumen_modelo3, seccion_carga
from utils.resumen_general import resumen_modelo1, seccion_hallazgos, seccion_recomendaciones

st.set_page_config(page_title="Dashboard GM · Sistema Máximo", page_icon="🏭", layout="wide")

st.title("Dashboard GM · Sistema Máximo")
st.markdown(
    "Mantenimiento de la planta de fundición a partir de las **órdenes de trabajo de Maximo**. "
    "Una sola máquina detenida puede parar toda la línea; el objetivo es usar el historial de mantenimiento para "
    "**anticipar qué máquinas van a fallar, cuáles necesitan otro plan y qué fallas serán largas**.")
with st.expander("Pregunta de investigación e hipótesis"):
    st.markdown(
        "**Pregunta:** ¿en qué medida el historial de mantenimiento y las características de las máquinas permiten "
        "predecir las fallas en las líneas de producción?\n\n"
        "**Hipótesis:** si se usan la descripción de la falla, la ubicación de la máquina, las fechas y el tipo de "
        "mantenimiento para programar mantenimientos con base en alertas de un modelo, se podrá reducir el tiempo "
        "de paro no planeado, porque las intervenciones ocurrirán antes de la falla y no después.")

seccion_carga()

st.divider()
seccion_hallazgos()

st.divider()
st.subheader("3. Los tres modelos")
st.caption("Cada modelo responde una pregunta distinta: **cuándo** actuar, **dónde** cambiar la estrategia y "
           "**qué tan grave** será una falla. Todos se evalúan con meses que no usaron para entrenar.")
col1, col2, col3 = st.columns(3)
with col1:
    resumen_modelo1()
with col2:
    resumen_modelo2()
with col3:
    resumen_modelo3()

st.divider()
seccion_recomendaciones()
