"""Modelo 3: Predicción de paros largos a partir del diagnóstico del técnico (Diego)."""
import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.estado import obtener_info, requerir_datos, resultados_modelo3
from utils.paros_largos import AZUL, COMPONENTES, GRIS, NARANJA, NOMBRES, TOP_K, UMBRAL_LARGO, predecir

st.set_page_config(page_title="Modelo 3 · Paros largos", page_icon="⏱️", layout="wide")

df = requerir_datos()

try:
    r = resultados_modelo3(df)
except ValueError as e:
    st.error(f"No se pudo entrenar el modelo con este archivo: {e}")
    st.stop()

em, n, cl, reg = r["em"], r["n"], r["clasificacion"], r["regresion"]
prueba = em[em["conjunto"] == "Prueba"].copy()
LAYOUT = dict(margin=dict(l=10, r=10, t=50, b=10), hovermode="closest")
COLOR_MODELO = {"Random Forest con texto": AZUL, "Random Forest sin texto": NARANJA,
                "Regla de palabras clave": GRIS}
fmt_f = lambda t: f"{t:%d/%m/%Y}" if pd.notna(t) else "—"  # noqa: E731

st.title("Modelo 3 · Predicción de paros largos a partir del diagnóstico del técnico")
st.caption(f"Random Forest sobre {n['total']:,} emergencias con paro · Archivo: "
           f"{st.session_state.get('nombre_archivo', '—')}")
st.markdown(
    f"Estima **cuántas horas va a durar el paro** de una emergencia (EM) y si será un **paro largo (más de "
    f"{UMBRAL_LARGO:.0f} h)**, usando el historial de la máquina, cuándo se reportó, el tipo y área de la máquina y "
    "**los componentes que menciona el técnico** en su descripción. El texto del mecánico se escribe al cerrar la "
    "orden, así que el modelo se plantea para el momento en que el técnico ya diagnosticó la falla.")

tabs = st.tabs(["Resumen", "Predecir una emergencia", "Órdenes de prueba", "Componentes",
                "Regresión (horas)", "Clasificación (> 2 h)", "Importancia de variables", "Datos y validación"])

# ============================================================================ Resumen
with tabs[0]:
    con, sin, regla = (cl.loc["Random Forest con texto"], cl.loc["Random Forest sin texto"],
                       cl.loc["Regla de palabras clave"])
    c = st.columns(4)
    c[0].metric("Emergencias con paro", f"{n['total']:,}",
                f"{n['largos_total'] / n['total']:.0%} duraron más de {UMBRAL_LARGO:.0f} h", delta_color="off")
    c[1].metric("ROC AUC (prueba)", f"{con['ROC AUC']:.2f}", f"{con['ROC AUC'] - sin['ROC AUC']:+.2f} vs. sin texto")
    c[2].metric("PR AUC (prueba)", f"{con['PR AUC']:.2f}",
                f"{con['PR AUC'] / r['tasa_sin_habilidad']:.1f}× el azar ({r['tasa_sin_habilidad']:.2f})",
                delta_color="off")
    c[3].metric(f"Horas de paro en el top {TOP_K}", f"{con[f'top{TOP_K} pct_horas']:.0%}",
                f"{TOP_K / n['prueba']:.0%} de las órdenes de prueba", delta_color="off")

    st.success(
        f"**Resultado clave:** en el periodo de prueba ({fmt_f(r['cortes']['prueba'][0])} – "
        f"{fmt_f(r['cortes']['prueba'][1])}, datos que el modelo nunca vio), las **{TOP_K} emergencias** que el "
        f"modelo marcó como más riesgosas concentran el **{con[f'top{TOP_K} pct_horas']:.0%} de las horas de paro** "
        f"e incluyen **{int(con[f'top{TOP_K} detectados'])} de los {n['largos_prueba']} paros largos**. Con el texto "
        f"del técnico el ROC AUC sube de {sin['ROC AUC']:.2f} a {con['ROC AUC']:.2f}.")

    st.subheader("Hallazgos")
    comp = r["componentes"].dropna(subset=["pct_largos"])
    arriba = comp[comp["pct_largos"] > n["largos_total"] / n["total"] * 100]["componente"].head(3).tolist()
    mejor_reg = reg["MAE"].idxmin()
    st.markdown(
        f"1. **El diagnóstico del técnico sí ayuda a anticipar paros largos:** el Random Forest con texto supera "
        f"al mismo modelo sin texto (PR AUC {con['PR AUC']:.2f} vs. {sin['PR AUC']:.2f}) y a una regla simple de "
        f"palabras clave ({regla['PR AUC']:.2f}).\n"
        f"2. **Algunos componentes se asocian con paros más largos:** {', '.join(arriba) or '—'} tienen más paros "
        "largos que el promedio (ver pestaña *Componentes*).\n"
        f"3. **Predecir las horas exactas es difícil:** el mejor modelo de regresión ({mejor_reg}) tiene un error "
        f"medio de {reg.loc[mejor_reg, 'MAE']:.2f} h, parecido a predecir siempre la mediana "
        f"({reg.loc['Regla: siempre la mediana', 'MAE']:.2f} h). El modelo es más útil para **priorizar** "
        "(¿será largo o no?) que para estimar la duración exacta.")

    fig = px.bar(comp.sort_values("pct_largos"), x="pct_largos", y="componente", orientation="h",
                 text_auto=".0f", hover_data={"emergencias": True, "mediana_paro": ":.2f"},
                 labels={"pct_largos": f"% de EM con paro > {UMBRAL_LARGO:.0f} h", "componente": "",
                         "emergencias": "Emergencias", "mediana_paro": "Mediana de paro (h)"},
                 title="Paros largos según el componente que menciona el técnico")
    prom = n["largos_total"] / n["total"] * 100
    fig.update_traces(marker_color=[NARANJA if v > prom else AZUL for v in comp.sort_values("pct_largos")["pct_largos"]])
    fig.add_vline(x=prom, line_dash="dash", line_color="#52514e", annotation_text=f"Promedio: {prom:.0f}%")
    fig.update_layout(**LAYOUT, height=420)
    fig.update_xaxes(ticksuffix="%")
    st.plotly_chart(fig, use_container_width=True)

# ============================================================================ Predecir
with tabs[1]:
    st.subheader("¿Este paro va a ser largo?")
    st.markdown("Escribe el diagnóstico del técnico de una emergencia nueva. El modelo usa el historial de la "
                "máquina **antes** de la fecha indicada.")
    maquinas = em["assetnum"].dropna().value_counts().index.tolist()
    c1, c2, c3 = st.columns([2, 1, 1])
    maquina = c1.selectbox("Máquina (assetnum)", maquinas, help="Ordenadas por número de emergencias.")
    ult = em["fecha"].max()
    dia = c2.date_input("Fecha del reporte", value=ult.date() if pd.notna(ult) else datetime.date.today())
    hora = c3.time_input("Hora", value=datetime.time(8, 0))
    texto = st.text_area("Diagnóstico del técnico", "se cambia rodamiento del motor por desgaste")
    if texto.strip():
        p = predecir(r, maquina, pd.Timestamp.combine(dia, hora), texto)
        c = st.columns(4)
        c[0].metric("Probabilidad de paro largo", f"{p['prob_largo']:.0%}")
        c[1].metric("Horas de paro estimadas", f"{p['horas']:.1f} h")
        c[2].metric("EM de la máquina en 30 días previos", f"{p['em_30']}")
        c[3].metric("Días desde su orden anterior", f"{p['dias_ult']:.0f}" + ("+" if p["dias_ult"] >= 90 else ""))
        nivel = ("alta", st.error) if p["prob_largo"] >= 0.5 else (("media", st.warning) if p["prob_largo"] >= 0.3
                                                                  else ("baja", st.success))
        nivel[1](f"Probabilidad **{nivel[0]}** de que el paro dure más de {UMBRAL_LARGO:.0f} h. "
                 f"Tipo de máquina: **{p['tipo']}**. Componentes detectados en el texto: "
                 f"**{', '.join(p['componentes']) or 'ninguno'}**.")
        st.caption("El modelo se entrenó con 1 de cada 6 paros siendo largos y con pesos balanceados, por lo que "
                   "la probabilidad sirve para ordenar emergencias, no como probabilidad exacta.")

# ============================================================================ Órdenes de prueba
with tabs[2]:
    st.subheader("Emergencias del periodo de prueba ordenadas por riesgo")
    umbral = st.slider("Umbral de probabilidad para marcar 'paro largo'", 0.05, 0.95, 0.5, 0.05)
    prueba["pred_largo"] = (prueba["prob_largo"] >= umbral).astype(int)
    vp = int(((prueba["pred_largo"] == 1) & (prueba["largo"] == 1)).sum())
    fp = int(((prueba["pred_largo"] == 1) & (prueba["largo"] == 0)).sum())
    fn = int(((prueba["pred_largo"] == 0) & (prueba["largo"] == 1)).sum())
    vn = int(((prueba["pred_largo"] == 0) & (prueba["largo"] == 0)).sum())
    c = st.columns(4)
    c[0].metric("Marcadas como largas", f"{vp + fp}", f"de {len(prueba)}", delta_color="off")
    c[1].metric("Paros largos detectados (recall)", f"{vp / max(vp + fn, 1):.0%}", f"{vp} de {vp + fn}",
                delta_color="off")
    c[2].metric("Precisión", f"{vp / max(vp + fp, 1):.0%}", f"{fp} falsas alarmas", delta_color="off")
    c[3].metric("Horas de paro cubiertas", f"{prueba.loc[prueba['pred_largo'] == 1, 'paro'].sum() / prueba['paro'].sum():.0%}")
    c1, c2 = st.columns([1, 2])
    mat = pd.DataFrame([[vn, fp], [fn, vp]], index=["Real: corto", "Real: largo"],
                       columns=["Predicho: corto", "Predicho: largo"])
    fig = px.imshow(mat, text_auto=True, color_continuous_scale="Blues", aspect="auto",
                    title=f"Matriz de confusión (umbral {umbral:.2f})")
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), height=320, coloraxis_showscale=False)
    c1.plotly_chart(fig, use_container_width=True)
    fig = px.histogram(prueba.assign(Real=np.where(prueba["largo"] == 1, "Largo", "Corto")), x="prob_largo",
                       color="Real", nbins=25, barmode="overlay", opacity=0.75,
                       color_discrete_map={"Largo": NARANJA, "Corto": AZUL},
                       labels={"prob_largo": "Probabilidad de paro largo", "count": "Emergencias"},
                       title="Probabilidad asignada a los paros cortos y largos")
    fig.add_vline(x=umbral, line_dash="dash", line_color="#52514e")
    fig.update_layout(**LAYOUT, height=320, yaxis_title="Emergencias")
    c2.plotly_chart(fig, use_container_width=True)

    tabla = prueba.sort_values("prob_largo", ascending=False)[
        ["wonum", "fecha", "assetnum", "tipo", "area", "prob_largo", "pred_horas", "paro", "largo",
         "longdescription_clean"]]
    tabla["largo"] = np.where(tabla["largo"] == 1, "Sí", "No")
    st.dataframe(tabla, hide_index=True, use_container_width=True, height=460, column_config={
        "wonum": "Orden", "fecha": st.column_config.DatetimeColumn("Fecha", format="DD/MM/YYYY HH:mm"),
        "assetnum": "Máquina", "tipo": "Tipo", "area": "Área",
        "prob_largo": st.column_config.ProgressColumn("Prob. paro largo", format="%.2f", min_value=0, max_value=1),
        "pred_horas": st.column_config.NumberColumn("Horas estimadas", format="%.2f"),
        "paro": st.column_config.NumberColumn("Horas reales", format="%.2f"),
        "largo": f"¿Real > {UMBRAL_LARGO:.0f} h?", "longdescription_clean": "Texto del mecánico"})
    st.download_button("Descargar predicciones (CSV)", tabla.to_csv(index=False).encode("utf-8-sig"),
                       file_name="modelo3_predicciones_prueba.csv", mime="text/csv")

# ============================================================================ Componentes
with tabs[3]:
    st.subheader("¿Qué menciona el técnico y cuánto dura el paro?")
    st.markdown("Se buscan palabras clave en la descripción del mecánico (sin acentos ni mayúsculas). Una "
                "emergencia puede mencionar varios componentes.")
    comp = r["componentes"]
    st.dataframe(comp.drop(columns="clave"), hide_index=True, use_container_width=True, column_config={
        "componente": "Componente", "emergencias": "Emergencias que lo mencionan",
        "pct_largos": st.column_config.ProgressColumn(f"% con paro > {UMBRAL_LARGO:.0f} h", format="%.0f%%",
                                                      min_value=0, max_value=100),
        "mediana_paro": st.column_config.NumberColumn("Mediana de paro (h)", format="%.2f")})
    with st.expander("Palabras clave de cada componente"):
        st.dataframe(pd.DataFrame({"Componente": [NOMBRES[k] for k in COMPONENTES],
                                   "Expresión buscada": list(COMPONENTES.values())}), hide_index=True)
    sin_comp = em[["kw_" + k for k in COMPONENTES]].sum(axis=1) == 0
    filas = [pd.DataFrame({"Componente": NOMBRES[k], "paro": em.loc[em["kw_" + k] == 1, "paro"]})
             for k in COMPONENTES]
    filas.append(pd.DataFrame({"Componente": "Sin componente", "paro": em.loc[sin_comp, "paro"]}))
    dist = pd.concat(filas)
    orden_comp = dist.groupby("Componente")["paro"].median().sort_values(ascending=False).index.tolist()
    fig = px.box(dist, x="Componente", y="paro", category_orders={"Componente": orden_comp}, log_y=True,
                 labels={"paro": "Horas de paro (escala log)", "Componente": ""},
                 title="Distribución de las horas de paro según el componente mencionado")
    fig.update_traces(marker_color=AZUL)
    fig.add_hline(y=UMBRAL_LARGO, line_dash="dash", line_color=NARANJA, annotation_text=f"{UMBRAL_LARGO:.0f} h")
    fig.update_layout(**LAYOUT, height=440)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Paros largos por área y tipo de máquina")
    c1, c2 = st.columns(2)
    for col, campo, titulo in [(c1, "area", "Por área"), (c2, "tipo", "Por tipo de máquina")]:
        g = em.groupby(campo).agg(emergencias=("largo", "size"), pct=("largo", "mean")).reset_index()
        g["pct"] *= 100
        fig = px.bar(g.sort_values("pct"), x="pct", y=campo, orientation="h", text_auto=".0f",
                     hover_data={"emergencias": True},
                     labels={"pct": f"% de EM con paro > {UMBRAL_LARGO:.0f} h", campo: ""}, title=titulo)
        fig.update_traces(marker_color=AZUL)
        fig.update_xaxes(ticksuffix="%")
        fig.update_layout(**LAYOUT, height=420)
        col.plotly_chart(fig, use_container_width=True)

# ============================================================================ Regresión
with tabs[4]:
    st.subheader("Regresión: ¿cuántas horas va a durar el paro?")
    st.markdown("Se compara la regla de la mediana, regresión lineal, árbol de regresión y Random Forest, con y "
                "sin texto. Los modelos se entrenan sobre el **logaritmo del paro** (la duración sigue una "
                "distribución lognormal) y las métricas se calculan en horas, en el periodo de prueba.")
    tabla = reg.reset_index().rename(columns={"index": "Modelo"})
    st.dataframe(tabla, hide_index=True, use_container_width=True, column_config={
        "MAE": st.column_config.NumberColumn("MAE (h, ↓ mejor)", format="%.3f"),
        "RMSE": st.column_config.NumberColumn("RMSE (h, ↓ mejor)", format="%.3f"),
        "R2_log": st.column_config.NumberColumn("R² en log (↑ mejor)", format="%.3f")})
    c1, c2 = st.columns(2)
    for col, m, titulo in [(c1, "MAE", "Error absoluto medio (MAE, h)"), (c2, "RMSE", "Raíz del error cuadrático (RMSE, h)")]:
        t = tabla.sort_values(m, ascending=False)
        fig = px.bar(t, x=m, y="Modelo", orientation="h", text_auto=".2f", title=titulo, labels={"Modelo": ""})
        fig.update_traces(marker_color=[GRIS if "Regla" in x else AZUL for x in t["Modelo"]])
        fig.update_layout(**LAYOUT, height=360)
        col.plotly_chart(fig, use_container_width=True)

    st.subheader("Predicción vs. real (Random Forest con texto)")
    fig = px.scatter(prueba, x="paro", y="pred_horas", color=np.where(prueba["largo"] == 1, "Largo", "Corto"),
                     color_discrete_map={"Largo": NARANJA, "Corto": AZUL}, log_x=True, log_y=True,
                     hover_name="assetnum", hover_data={"wonum": True, "area": True},
                     labels={"paro": "Horas reales (log)", "pred_horas": "Horas estimadas (log)", "color": "Real"})
    lim = [max(prueba["paro"].min(), 0.01), prueba["paro"].max()]
    fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(dash="dash", color="#52514e"),
                             name="Predicción perfecta"))
    fig.update_traces(marker=dict(size=8, line=dict(width=1, color="white"), opacity=0.8), selector=dict(mode="markers"))
    fig.update_layout(**LAYOUT, height=460, legend_title_text="Paro real")
    st.plotly_chart(fig, use_container_width=True)
    st.info("Las predicciones se concentran cerca de la mediana: el modelo distingue mejor **si** un paro será "
            "largo que **cuánto** durará exactamente.")

# ============================================================================ Clasificación
with tabs[5]:
    st.subheader(f"Clasificación: ¿el paro será largo (> {UMBRAL_LARGO:.0f} h)?")
    st.markdown(f"Random Forest con pesos balanceados (500 árboles, hoja mínima 10), con y sin texto, comparado con "
                f"una **regla de palabras clave** (cuenta cuántas de rodamiento, motor, cambio o daño menciona). "
                f"En prueba hay **{n['largos_prueba']} paros largos de {n['prueba']}** "
                f"({r['tasa_sin_habilidad']:.0%}, que es el PR AUC de un modelo sin habilidad).")
    t = cl.reset_index().rename(columns={"index": "Modelo"})
    st.dataframe(t, hide_index=True, use_container_width=True, column_config={
        "ROC AUC": st.column_config.NumberColumn(format="%.3f"),
        "PR AUC": st.column_config.NumberColumn(format="%.3f"),
        f"top{TOP_K} precision": st.column_config.NumberColumn(f"Precisión en top {TOP_K}", format="percent"),
        f"top{TOP_K} detectados": st.column_config.NumberColumn(f"Paros largos en top {TOP_K}"),
        f"top{TOP_K} pct_horas": st.column_config.NumberColumn(f"% horas en top {TOP_K}", format="percent")})
    c1, c2 = st.columns(2)
    roc, prc = go.Figure(), go.Figure()
    for nombre, cv in r["curvas"].items():
        ancho = 3 if "con texto" in nombre else 1.8
        roc.add_trace(go.Scatter(x=cv["fpr"], y=cv["tpr"], mode="lines", line=dict(color=COLOR_MODELO[nombre], width=ancho),
                                 name=f"{nombre} (AUC {cl.loc[nombre, 'ROC AUC']:.2f})"))
        prc.add_trace(go.Scatter(x=cv["recall"], y=cv["precision"], mode="lines",
                                 line=dict(color=COLOR_MODELO[nombre], width=ancho),
                                 name=f"{nombre} (AP {cl.loc[nombre, 'PR AUC']:.2f})"))
    roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#bbbbbb"), showlegend=False))
    prc.add_hline(y=r["tasa_sin_habilidad"], line_dash="dash", line_color="#bbbbbb", annotation_text="Azar")
    roc.update_layout(**LAYOUT, title="Curva ROC", height=420, xaxis_title="Tasa de falsas alarmas",
                      yaxis_title="Paros largos detectados (recall)", legend=dict(x=0.35, y=0.05))
    prc.update_layout(**LAYOUT, title="Curva de precisión-recall", height=420,
                      xaxis_title="Paros largos detectados (recall)", yaxis_title="Precisión",
                      legend=dict(x=0.35, y=0.95))
    c1.plotly_chart(roc, use_container_width=True)
    c2.plotly_chart(prc, use_container_width=True)
    st.markdown(
        "- **ROC AUC:** probabilidad de que un paro largo reciba un puntaje mayor que uno corto (0.5 = azar).\n"
        "- **PR AUC:** precisión promedio al ir detectando paros largos; se compara contra la proporción de "
        "paros largos.\n"
        f"- **Top {TOP_K}:** si mantenimiento solo pudiera atender con prioridad {TOP_K} emergencias, ¿cuántos "
        "paros largos y qué parte de las horas de paro estarían ahí?")

# ============================================================================ Importancia
with tabs[6]:
    st.subheader("¿Qué variables usa más el modelo?")
    st.markdown("Importancia por **permutación** sobre el periodo de prueba: cuánto cae el PR AUC del Random "
                "Forest con texto al revolver cada variable (40 repeticiones). Azul = texto del mecánico.")
    top_n = st.slider("Variables a mostrar", 5, min(30, len(r["importancia"])), 10)
    imp = r["importancia"].head(top_n).iloc[::-1]
    fig = px.bar(imp, x="importancia", y="etiqueta", orientation="h", error_x="desv",
                 labels={"importancia": "Caída del PR AUC al revolver la variable", "etiqueta": ""})
    fig.update_traces(marker_color=[AZUL if t else NARANJA for t in imp["es_texto"]])
    fig.update_layout(**LAYOUT, height=max(320, 32 * top_n))
    st.plotly_chart(fig, use_container_width=True)
    texto_total = r["importancia"].loc[r["importancia"]["es_texto"], "importancia"].clip(lower=0).sum()
    total = r["importancia"]["importancia"].clip(lower=0).sum()
    st.caption(f"Las variables del texto del mecánico suman el {texto_total / max(total, 1e-9):.0%} de la "
               "importancia positiva total.")

# ============================================================================ Datos y validación
with tabs[7]:
    st.subheader("Muestra y separación por tiempo")
    st.markdown(
        f"Se usan las **emergencias (EM) con paro mayor a 0 h** ({n['total']:,}). Para evitar ver el futuro, los "
        "datos se separan por fecha y el historial de cada máquina se calcula **solo con órdenes anteriores**.")
    if r["modo_corte"] == "cuantiles":
        st.warning("El archivo no cubre las fechas del notebook (ene–abr / may–jun / jul–sep 2026), así que se "
                   "separó por los cuantiles 55 % y 75 % de las fechas.")
    sep = pd.DataFrame([
        {"Conjunto": "Ajuste", "Uso": "Entrenar al elegir hiperparámetros", "Emergencias": n["ajuste"],
         "Desde": fmt_f(r["cortes"]["ajuste"][0]), "Hasta": fmt_f(r["cortes"]["ajuste"][1])},
        {"Conjunto": "Validación", "Uso": "Elegir hiperparámetros (MAE)", "Emergencias": n["validacion"],
         "Desde": fmt_f(r["cortes"]["validacion"][0]), "Hasta": fmt_f(r["cortes"]["validacion"][1])},
        {"Conjunto": "Prueba", "Uso": "Evaluar una sola vez (modelo reentrenado con ajuste + validación)",
         "Emergencias": n["prueba"], "Desde": fmt_f(r["cortes"]["prueba"][0]),
         "Hasta": fmt_f(r["cortes"]["prueba"][1])}])
    st.dataframe(sep, hide_index=True, use_container_width=True)
    mes = (em.assign(mes=em["fecha"].dt.to_period("M").dt.to_timestamp())
           .groupby(["mes", "conjunto"]).agg(emergencias=("largo", "size"), largos=("largo", "sum")).reset_index())
    fig = px.bar(mes, x="mes", y="emergencias", color="conjunto",
                 color_discrete_map={"Ajuste": AZUL, "Validación": "#d9a300", "Prueba": NARANJA},
                 hover_data={"largos": True}, labels={"mes": "", "emergencias": "Emergencias con paro",
                                                      "conjunto": "Conjunto", "largos": "Paros largos"},
                 title="Emergencias con paro por mes y conjunto")
    fig.update_layout(**LAYOUT, height=360)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Variables del modelo")
    st.markdown(
        "- **Historial de la máquina:** emergencias en los 30 días previos y días desde su orden anterior "
        "(tope 90).\n"
        "- **Momento del reporte:** hora y día de la semana.\n"
        f"- **Máquina:** tipo, planta y área (one-hot). Tipo obtenido de la {r['fuente_tipo']}; los tipos con "
        "menos de 20 emergencias se agrupan en *OTRO*.\n"
        "- **Texto del mecánico** (solo en la versión *con texto*): 11 grupos de palabras clave de componentes y "
        "número de palabras.")

    st.subheader("Búsqueda de hiperparámetros (validación)")
    h = r["hiperparametros"]
    st.markdown("\n".join(
        f"- **{k}:** árbol con profundidad {v['arbol'][1]} y hoja mínima {v['arbol'][2]} "
        f"(MAE val. {v['arbol'][0]:.3f}); Random Forest con hoja mínima {v['rf'][1]} y max_features "
        f"{v['rf'][2]} (MAE val. {v['rf'][0]:.3f})." for k, v in h.items()))
    with st.expander("Ver todas las combinaciones probadas"):
        st.dataframe(r["busqueda"].sort_values("MAE validación"), hide_index=True, use_container_width=True,
                     column_config={"MAE validación": st.column_config.NumberColumn(format="%.3f")})

    st.subheader("Limitaciones")
    st.markdown(
        "- El texto del mecánico se escribe al **cerrar** la orden; el modelo solo sirve una vez que el técnico "
        "ya diagnosticó la falla, no al momento de reportarla.\n"
        "- Las palabras clave son una aproximación: no detectan sinónimos, negaciones ni errores de escritura.\n"
        "- La duración exacta del paro es difícil de predecir (R² bajo); el modelo es más útil para priorizar.\n"
        "- Con pocos meses de datos, algunos tipos de máquina tienen pocas emergencias y se agrupan en *OTRO*.")

info = obtener_info()
if info:
    st.sidebar.caption(f"Datos: {info.get('ordenes', 0):,} órdenes · {info.get('con_maquina', 0):,} con máquina")
