"""Modelo 2: Segmentación de máquinas por historial de fallas (Jesús Cedillo)."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.estado import obtener_info, requerir_datos, resultados_modelo2
from utils.segmentacion import (ESTRATEGIA, ETIQUETAS, K, MIN_SAMPLES, VARIABLES, color_de)

st.set_page_config(page_title="Modelo 2 · Segmentación", page_icon="🧩", layout="wide")

df = requerir_datos()


try:
    r = resultados_modelo2(df)
except ValueError as e:
    st.error(f"No se pudo entrenar el modelo con este archivo: {e}")
    st.stop()

maq, orden, perfil = r["maq"], r["orden"], r["perfil"]
COLORES = {n: color_de(n) for n in orden}
LAYOUT = dict(margin=dict(l=10, r=10, t=50, b=10), legend_title_text="Grupo", hovermode="closest")
FMT_VARS = {"emergencias": "{:.0f}", "correctivos": "{:.0f}", "pct_emergencias": "{:.0%}",
            "horas_paro_total": "{:.1f}", "mediana_paro_por_em": "{:.2f}", "pct_refalla_7d": "{:.0%}"}

st.title("Modelo 2 · Segmentación de máquinas por historial de fallas")
st.caption(f"K-means (k = {K}) sobre {len(maq)} máquinas y {len(r['ordenes']):,} órdenes con número de activo · "
           f"Archivo: {st.session_state.get('nombre_archivo', '—')}")
st.markdown(
    "Agrupa las máquinas según **cuántas veces fallan** y **qué tan graves son sus fallas** para proponer una "
    "estrategia de mantenimiento distinta para cada grupo. Es un modelo no supervisado: los grupos salen de los "
    "datos, no de una etiqueta previa. El área, planta y tipo de máquina **no** entran al modelo; solo se usan "
    "para describir los grupos.")

tabs = st.tabs(["Resumen", "22 máquinas críticas", "Grupos", "Visualizaciones", "Buscar máquina",
                "Elección de k y métricas", "DBSCAN y atípicas", "Validación"])

# ============================================================================ Resumen
with tabs[0]:
    criticas = maq[maq["nombre_grupo"] == "Críticas crónicas"]
    tot_em, tot_paro = maq["emergencias"].sum(), maq["horas_paro_total"].sum()
    c = st.columns(4)
    c[0].metric("Máquinas analizadas", f"{len(maq)}",
                f"{(maq['emergencias'] > 0).sum()} con al menos una EM", delta_color="off")
    c[1].metric("Máquinas críticas crónicas", f"{len(criticas)}",
                f"{len(criticas) / len(maq):.0%} de las máquinas", delta_color="off")
    c[2].metric("% de las EM en críticas", f"{criticas['emergencias'].sum() / max(tot_em, 1):.1%}")
    c[3].metric("% del paro en críticas", f"{criticas['horas_paro_total'].sum() / max(tot_paro, 1e-9):.1%}")

    t = r["temporal"]
    if t is not None and "Críticas crónicas" in t["tabla"].index:
        fila = t["tabla"].loc["Críticas crónicas"]
        st.success(
            f"**Resultado clave (validación en el tiempo):** con solo el historial antes del "
            f"{t['corte']:%d/%m/%Y}, el modelo identificó **{int(fila['maquinas'])} máquinas críticas** que después "
            f"generaron el **{fila['pct_em_despues']:.0f}%** de las emergencias del periodo siguiente, y el "
            f"**{fila['pct_maquinas_con_em_despues']:.0f}%** de ellas volvió a fallar.")

    st.subheader("Grupos y estrategia propuesta")
    resumen = pd.DataFrame({
        "Grupo": perfil.index,
        "Máquinas": perfil["maquinas"].values,
        "% de EM": perfil["pct_em"].values,
        "% del paro": perfil["pct_paro"].values,
        "Perfil": [ESTRATEGIA.get(n, ("", ""))[1] for n in perfil.index],
        "Estrategia": perfil["estrategia"].values,
    })
    st.dataframe(resumen, hide_index=True, use_container_width=True, column_config={
        "% de EM": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100),
        "% del paro": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100),
        "Perfil": st.column_config.TextColumn(width="large"),
        "Estrategia": st.column_config.TextColumn(width="large"),
    })

    largo = perfil[["pct_em", "pct_paro"]].rename(columns={"pct_em": "% de las emergencias",
                                                          "pct_paro": "% de las horas de paro"})
    largo = largo.reset_index().melt(id_vars="nombre_grupo", var_name="Medida", value_name="%")
    fig = px.bar(largo, x="%", y="nombre_grupo", color="nombre_grupo", facet_col="Medida", orientation="h",
                 color_discrete_map=COLORES, category_orders={"nombre_grupo": orden}, text_auto=".1f",
                 title="¿Qué parte del problema concentra cada grupo?")
    fig.update_layout(**LAYOUT, showlegend=False, yaxis_title=None, height=380)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    fig.update_xaxes(title=None, ticksuffix="%")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Hallazgos")
    sin_cm = int(((maq["emergencias"] > 0) & (maq["correctivos"] == 0)).sum())
    sin_em = int(((maq["emergencias"] == 0) & (maq["correctivos"] > 0)).sum())
    st.markdown(
        f"1. **El problema está muy concentrado:** el {len(criticas) / len(maq):.0%} de las máquinas genera "
        f"{criticas['emergencias'].sum() / max(tot_em, 1):.0%} de las emergencias y "
        f"{criticas['horas_paro_total'].sum() / max(tot_paro, 1e-9):.0%} del paro.\n"
        "2. **La gravedad necesita su propia estrategia:** *Pocas pero largas* tiene pocas emergencias pero una "
        "parte mucho mayor del paro; ahí conviene reducir la duración de cada falla más que su frecuencia.\n"
        f"3. **Los correctivos no están dirigidos al riesgo:** las críticas crónicas ya reciben ~"
        f"{criticas['correctivos'].median():.0f} correctivos cada una y siguen siendo las que más fallan; "
        f"**{sin_cm}** máquinas con emergencias no reciben ningún correctivo y **{sin_em}** reciben correctivos "
        "sin haber tenido nunca una emergencia.")

# ============================================================================ 22 críticas
with tabs[1]:
    criticas = maq[maq["nombre_grupo"] == "Críticas crónicas"].sort_values("horas_paro_total", ascending=False)
    st.subheader(f"Las {len(criticas)} máquinas críticas crónicas")
    st.markdown("Prioridad máxima: **análisis de causa raíz y verificación después de cada reparación**. "
                "Ordenadas por horas de paro totales.")
    tabla = criticas.reset_index()[["assetnum", "area", "planta", "tipo_maquina"] + VARIABLES + ["grupo_dbscan"]]
    tabla["grupo_dbscan"] = np.where(tabla["grupo_dbscan"] == -1, "Atípica", "Normal")
    st.dataframe(tabla, hide_index=True, use_container_width=True, height=min(40 + 35 * len(tabla), 820),
                 column_config={
                     "assetnum": "Máquina", "area": "Área", "planta": "Planta", "tipo_maquina": "Tipo",
                     "emergencias": st.column_config.NumberColumn("EM"),
                     "correctivos": st.column_config.NumberColumn("CM"),
                     "pct_emergencias": st.column_config.NumberColumn("% EM", format="percent"),
                     "horas_paro_total": st.column_config.ProgressColumn(
                         "Horas de paro", format="%.1f", min_value=0, max_value=float(tabla["horas_paro_total"].max())),
                     "mediana_paro_por_em": st.column_config.NumberColumn("Mediana paro/EM (h)", format="%.2f"),
                     "pct_refalla_7d": st.column_config.NumberColumn("% re-falla 7 d", format="percent"),
                     "grupo_dbscan": "DBSCAN",
                 })
    c1, c2 = st.columns(2)
    fig = px.bar(criticas.reset_index().sort_values("horas_paro_total"), x="horas_paro_total", y="assetnum",
                 orientation="h", color_discrete_sequence=[COLORES.get("Críticas crónicas")],
                 hover_data={"area": True, "emergencias": True, "correctivos": True},
                 labels={"horas_paro_total": "Horas de paro", "assetnum": ""},
                 title="Horas de paro por máquina crítica")
    fig.update_layout(**LAYOUT, height=640)
    c1.plotly_chart(fig, use_container_width=True)
    fig = px.scatter(criticas.reset_index(), x="emergencias", y="pct_refalla_7d", size="horas_paro_total",
                     color="area", hover_name="assetnum",
                     labels={"emergencias": "Emergencias", "pct_refalla_7d": "% de re-falla en 7 días",
                             "area": "Área", "horas_paro_total": "Horas de paro"},
                     title="Frecuencia vs. re-falla (tamaño = horas de paro)")
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(**{**LAYOUT, "legend_title_text": "Área"}, height=640)
    c2.plotly_chart(fig, use_container_width=True)
    comp = criticas.groupby(["area", "tipo_maquina"]).size().reset_index(name="máquinas")
    fig = px.treemap(comp, path=["area", "tipo_maquina"], values="máquinas",
                     title="¿Dónde están y qué tipo de máquinas son? (área → tipo)")
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), height=380)
    st.plotly_chart(fig, use_container_width=True)

# ============================================================================ Grupos
with tabs[2]:
    st.subheader("Perfil de cada grupo (medianas en unidades reales)")
    pf = perfil.drop(columns=["estrategia"]).reset_index()
    st.dataframe(pf, hide_index=True, use_container_width=True, column_config={
        "nombre_grupo": "Grupo", "maquinas": "Máquinas", "emergencias_mediana": "EM (mediana)",
        "correctivos_mediana": "CM (mediana)",
        "pct_em_mediana": st.column_config.NumberColumn("% EM (mediana)", format="percent"),
        "horas_paro_mediana": st.column_config.NumberColumn("Horas paro (mediana)", format="%.2f"),
        "paro_por_em_mediana": st.column_config.NumberColumn("Paro por EM (mediana)", format="%.2f"),
        "refalla_7d_mediana": st.column_config.NumberColumn("% re-falla 7 d (mediana)", format="percent"),
        "areas": "Áreas principales", "tipos": "Tipos principales",
        "pct_em": st.column_config.NumberColumn("% de todas las EM", format="%.1f%%"),
        "pct_paro": st.column_config.NumberColumn("% de todo el paro", format="%.1f%%"),
    })

    grupo = st.selectbox("Ver las máquinas de un grupo", orden)
    estr, desc = ESTRATEGIA.get(grupo, ("", ""))
    st.markdown(f"**Perfil:** {desc}  \n**Estrategia:** {estr}")
    sub = maq[maq["nombre_grupo"] == grupo].sort_values("horas_paro_total", ascending=False).reset_index()
    st.dataframe(sub[["assetnum", "area", "planta", "tipo_maquina"] + VARIABLES], hide_index=True,
                 use_container_width=True, column_config={
                     "assetnum": "Máquina", "pct_emergencias": st.column_config.NumberColumn(format="percent"),
                     "pct_refalla_7d": st.column_config.NumberColumn(format="percent"),
                     "horas_paro_total": st.column_config.NumberColumn(format="%.2f"),
                     "mediana_paro_por_em": st.column_config.NumberColumn(format="%.2f")})

    c1, c2 = st.columns(2)
    for col, campo, titulo in [(c1, "area", "Máquinas por área en cada grupo"),
                               (c2, "tipo_maquina", "Máquinas por tipo en cada grupo (8 tipos más comunes)")]:
        datos = maq.reset_index()
        if campo == "tipo_maquina":
            top = datos["tipo_maquina"].value_counts().head(8).index
            datos["tipo_maquina"] = datos["tipo_maquina"].where(datos["tipo_maquina"].isin(top), "Otros")
        cnt = datos.groupby(["nombre_grupo", campo]).size().reset_index(name="máquinas")
        fig = px.bar(cnt, x="máquinas", y="nombre_grupo", color=campo, orientation="h",
                     category_orders={"nombre_grupo": orden}, title=titulo,
                     labels={"nombre_grupo": "", campo: "Área" if campo == "area" else "Tipo"})
        fig.update_layout(**{**LAYOUT, "legend_title_text": "Área" if campo == "area" else "Tipo"}, height=420)
        col.plotly_chart(fig, use_container_width=True)

    st.download_button("Descargar máquinas con su grupo (CSV)",
                       maq.reset_index()[["assetnum", "area", "planta", "tipo_maquina", "nombre_grupo",
                                          "grupo_dbscan"] + VARIABLES].to_csv(index=False).encode("utf-8-sig"),
                       file_name="modelo2_maquinas_por_grupo.csv", mime="text/csv")

# ============================================================================ Visualizaciones
with tabs[3]:
    st.subheader("Frecuencia vs. gravedad")
    st.caption("Cada punto es una máquina. Las críticas crónicas se concentran a la derecha (fallan mucho) y "
               "*Pocas pero largas* arriba (fallan poco pero con paros largos): frecuencia y gravedad son "
               "problemas distintos (ρ = 0.05).")
    rng = np.random.default_rng(0)
    vis = maq.reset_index().copy()
    vis["em_jitter"] = vis["emergencias"] + rng.uniform(-0.15, 0.15, len(vis))
    vis["x"] = np.log1p(vis["em_jitter"].clip(lower=0))
    vis["y"] = np.log1p(vis["mediana_paro_por_em"])
    fig = px.scatter(vis, x="x", y="y", color="nombre_grupo", color_discrete_map=COLORES,
                     category_orders={"nombre_grupo": orden}, hover_name="assetnum",
                     hover_data={"x": False, "y": False, "emergencias": True, "mediana_paro_por_em": ":.2f",
                                 "horas_paro_total": ":.1f", "area": True},
                     labels={"nombre_grupo": "Grupo"})
    xt, yt = [0, 1, 2, 5, 10, 20, 50, 100], [0, 0.5, 1, 2, 5, 10, 20]
    fig.update_xaxes(title="Emergencias de la máquina (escala log)", tickvals=np.log1p(xt), ticktext=xt)
    fig.update_yaxes(title="Mediana de horas de paro por EM (escala log)", tickvals=np.log1p(yt), ticktext=yt)
    fig.update_traces(marker=dict(size=10, line=dict(width=1, color="white"), opacity=0.85))
    fig.update_layout(**LAYOUT, height=520)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Grupos en 2 dimensiones (PCA)")
    var = r["pca_var"]
    st.caption(f"PCA resume las 6 variables en dos componentes; solo se usa para visualizar (el modelo se "
               f"entrenó con las 6 variables). Componente 1 ({var[0]:.0%}) ≈ qué tan problemática es la máquina; "
               f"componente 2 ({var[1]:.0%}) ≈ solo emergencias y paros largos vs. más correctivos. "
               f"X = centro del grupo.")
    fig = px.scatter(maq.reset_index(), x="pc1", y="pc2", color="nombre_grupo", color_discrete_map=COLORES,
                     category_orders={"nombre_grupo": orden}, hover_name="assetnum",
                     hover_data={"pc1": False, "pc2": False, "emergencias": True, "horas_paro_total": ":.1f"},
                     labels={"pc1": f"Componente 1 ({var[0]:.0%} de la variación)",
                             "pc2": f"Componente 2 ({var[1]:.0%} de la variación)", "nombre_grupo": "Grupo"})
    fig.update_traces(marker=dict(size=9, line=dict(width=1, color="white"), opacity=0.85))
    for _, cen in r["centros"].iterrows():
        fig.add_trace(go.Scatter(x=[cen["pc1"]], y=[cen["pc2"]], mode="markers", showlegend=False,
                                 marker=dict(symbol="x", size=18, color=color_de(cen["nombre_grupo"]),
                                             line=dict(width=2, color="#0b0b0b")),
                                 hovertext=f"Centro: {cen['nombre_grupo']}", hoverinfo="text"))
    fig.update_layout(**LAYOUT, height=520)
    st.plotly_chart(fig, use_container_width=True)
    c1, c2 = st.columns([2, 3])
    c1.markdown("**Peso de cada variable en los componentes**")
    c1.dataframe(r["cargas"].rename(index=ETIQUETAS).round(2), use_container_width=True)

    centro_vars = maq.groupby("nombre_grupo")[VARIABLES].median().reindex(orden)
    norm = (centro_vars - centro_vars.min()) / (centro_vars.max() - centro_vars.min()).replace(0, 1)
    fig = px.imshow(norm.rename(columns=ETIQUETAS), color_continuous_scale="Blues", aspect="auto",
                    labels={"x": "", "y": ""},
                    title="Perfil relativo de cada grupo (mediana, 0 = mínimo entre grupos, 1 = máximo)")
    fig.update_traces(text=centro_vars.round(2).values, texttemplate="%{text}",
                      hovertemplate="%{y}<br>%{x}: %{text}<extra></extra>")
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), height=360, coloraxis_showscale=False)
    c2.plotly_chart(fig, use_container_width=True)

    st.subheader("Distribución de cada variable por grupo")
    v = st.selectbox("Variable", VARIABLES, format_func=lambda x: ETIQUETAS[x])
    fig = px.box(maq.reset_index(), x="nombre_grupo", y=v, color="nombre_grupo", color_discrete_map=COLORES,
                 category_orders={"nombre_grupo": orden}, points="all", hover_name="assetnum",
                 labels={"nombre_grupo": "", v: ETIQUETAS[v]})
    fig.update_layout(**LAYOUT, showlegend=False, height=440)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Emergencias por mes de cada grupo")
    ords = r["ordenes"].merge(maq[["nombre_grupo"]], left_on="assetnum", right_index=True)
    em_mes = (ords[ords["worktype"] == "EM"].assign(mes=lambda x: x["fecha"].dt.to_period("M").dt.to_timestamp())
              .groupby(["mes", "nombre_grupo"]).size().reset_index(name="emergencias"))
    fig = px.line(em_mes, x="mes", y="emergencias", color="nombre_grupo", color_discrete_map=COLORES,
                  category_orders={"nombre_grupo": orden}, markers=True,
                  labels={"mes": "", "emergencias": "Emergencias", "nombre_grupo": "Grupo"})
    fig.update_traces(line=dict(width=2), marker=dict(size=8))
    fig.update_layout(**{**LAYOUT, "hovermode": "x unified"}, height=420)
    st.plotly_chart(fig, use_container_width=True)

# ============================================================================ Buscar máquina
with tabs[4]:
    st.subheader("¿En qué grupo está una máquina?")
    sel = st.selectbox("Máquina (assetnum)", maq.sort_values("horas_paro_total", ascending=False).index)
    m = maq.loc[sel]
    estr, desc = ESTRATEGIA.get(m["nombre_grupo"], ("", ""))
    st.markdown(f"### {sel} → **{m['nombre_grupo']}**")
    st.markdown(f"Área **{m['area']}** · Planta **{m['planta']}** · Tipo **{m['tipo_maquina']}**"
                + (" · ⚠️ **Atípica según DBSCAN** (revisar de forma individual)" if m["grupo_dbscan"] == -1 else ""))
    st.info(f"**Estrategia del grupo:** {estr}")
    cols = st.columns(6)
    med = maq[maq["nombre_grupo"] == m["nombre_grupo"]][VARIABLES].median()
    for col, v in zip(cols, VARIABLES):
        col.metric(ETIQUETAS[v], FMT_VARS[v].format(m[v]),
                   f"mediana del grupo: {FMT_VARS[v].format(med[v])}", delta_color="off")
    hist = r["ordenes"][r["ordenes"]["assetnum"] == sel].sort_values("fecha", ascending=False)
    st.markdown(f"**Historial de órdenes ({len(hist)})**")
    st.dataframe(hist[["wonum", "fecha", "worktype", "paro", "description", "longdescription_clean"]],
                 hide_index=True, use_container_width=True, column_config={
                     "fecha": st.column_config.DatetimeColumn("Fecha", format="DD/MM/YYYY HH:mm"),
                     "worktype": "Tipo", "paro": st.column_config.NumberColumn("Paro (h)", format="%.2f"),
                     "description": "Descripción", "longdescription_clean": "Texto del mecánico"})

# ============================================================================ k y métricas
with tabs[5]:
    st.subheader("Elegir el número de grupos (k)")
    el = r["eleccion"]
    c1, c2 = st.columns(2)
    fig = px.line(el, x="k", y="inercia", markers=True, title="Método del codo (inercia)")
    fig.update_traces(line=dict(width=2, color="#2a78d6"), marker=dict(size=9))
    fig.add_vline(x=K, line_dash="dash", line_color="#52514e", annotation_text=f"k = {K}")
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), height=360)
    c1.plotly_chart(fig, use_container_width=True)
    fig = px.line(el, x="k", y="silueta", markers=True, title="Coeficiente de silueta (más alto = mejor)")
    fig.update_traces(line=dict(width=2, color="#e0552a"), marker=dict(size=9))
    fig.add_vline(x=K, line_dash="dash", line_color="#52514e", annotation_text=f"k = {K}")
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), height=360)
    c2.plotly_chart(fig, use_container_width=True)
    st.markdown(
        f"Elegimos **k = {K}**: tiene prácticamente la mejor silueta y da grupos suficientemente detallados para "
        "proponer estrategias distintas. Con k = 3 solo se separarían sanas, críticas y \"todo lo demás\", "
        "mezclando máquinas que fallan con frecuencia moderada con las que fallan poco pero con paros largos.")
    st.dataframe(el.round(3), hide_index=True)

    st.subheader(f"Evaluación de K-means con k = {K}")
    ev = r["evaluacion"]
    c = st.columns(4)
    c[0].metric("Silueta (−1 a 1, ↑ mejor)", f"{ev['silueta']:.3f}")
    c[1].metric("Davies-Bouldin (↓ mejor)", f"{ev['davies_bouldin']:.3f}")
    c[2].metric("Calinski-Harabasz (↑ mejor)", f"{ev['calinski_harabasz']:.1f}")
    c[3].metric("Estabilidad (Rand ajustado)", f"{ev['estabilidad']:.3f}")
    st.markdown(
        "- **Silueta:** qué tan separado está cada punto de los otros grupos; arriba de 0.25 hay estructura "
        "razonable.\n- **Davies-Bouldin:** menor que 1 → los grupos se distinguen entre sí.\n"
        "- **Calinski-Harabasz:** separación entre grupos contra dispersión dentro de ellos.\n"
        "- **Estabilidad:** se entrena varias veces con distinta semilla; 1 = siempre salen los mismos grupos.")
    st.subheader("Preparación de los datos")
    st.markdown(
        "Variables por máquina: emergencias, correctivos, % de emergencias, horas de paro totales, mediana de "
        "paro por EM y % de re-falla en 7 días. A las máquinas sin emergencias se les asigna 0 en paro y "
        "re-falla; se aplica **log(1 + x)** a conteos y horas (distribuciones con colas largas) y luego se "
        "**estandariza** (media 0, desviación 1).")

# ============================================================================ DBSCAN
with tabs[6]:
    st.subheader("Comparación con DBSCAN")
    st.markdown(
        f"DBSCAN agrupa por densidad, no necesita saber cuántos grupos formar y marca como **atípicas** (−1) a "
        f"las máquinas que no se parecen a ningún grupo. min_samples = {MIN_SAMPLES}; eps = percentil 90 de la "
        f"distancia al {MIN_SAMPLES}.º vecino = **{r['eps']:.2f}**.")
    c1, c2 = st.columns([1, 1])
    dist = r["dist_kvecino"]
    fig = px.line(x=np.arange(len(dist)), y=dist, labels={"x": "Máquinas (ordenadas)",
                                                          "y": f"Distancia al {MIN_SAMPLES}.º vecino"},
                  title="Elegir eps: el codo de la curva")
    fig.update_traces(line=dict(width=2, color="#2a78d6"))
    fig.add_hline(y=r["eps"], line_dash="dash", line_color="#e0552a", annotation_text=f"eps = {r['eps']:.2f}")
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), height=380)
    c1.plotly_chart(fig, use_container_width=True)
    cr = r["cruce_dbscan"]
    fig = px.imshow(cr, text_auto=True, color_continuous_scale="Blues", aspect="auto",
                    title="Cómo se reparten los grupos de K-means en DBSCAN",
                    labels={"x": "DBSCAN", "y": "K-means", "color": "Máquinas"})
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), height=380, coloraxis_showscale=False)
    c2.plotly_chart(fig, use_container_width=True)
    n_grupos = len([c for c in cr.columns if c != "Atípica (−1)"])
    atip = maq[maq["grupo_dbscan"] == -1].sort_values("horas_paro_total", ascending=False)
    st.markdown(f"DBSCAN encontró **{n_grupos} grupos** y **{len(atip)} máquinas atípicas**. Que un grupo de "
                "DBSCAN esté formado solo por críticas crónicas confirma que el grupo crítico es claramente distinto.")
    st.markdown("**Máquinas atípicas (revisar de forma individual)**")
    st.dataframe(atip.reset_index()[["assetnum", "area", "planta", "tipo_maquina", "nombre_grupo"] + VARIABLES],
                 hide_index=True, use_container_width=True, column_config={
                     "assetnum": "Máquina", "nombre_grupo": "Grupo K-means",
                     "pct_emergencias": st.column_config.NumberColumn(format="percent"),
                     "pct_refalla_7d": st.column_config.NumberColumn(format="percent"),
                     "horas_paro_total": st.column_config.NumberColumn(format="%.2f")})

# ============================================================================ Validación
with tabs[7]:
    st.subheader("Validación con máquinas que el modelo no vio")
    st.markdown("Se entrena con el 75% de las máquinas (escalado incluido), se asigna el 25% restante al grupo "
                "más cercano y se repite con varias divisiones al azar.")
    val = r["validacion"]
    resumen_val = val.agg(["mean", "std", "min"]).T.rename(columns={"mean": "Promedio", "std": "Desv. est.",
                                                                    "min": "Mínimo"})
    c1, c2 = st.columns([1, 1])
    c1.dataframe(resumen_val.round(3), use_container_width=True)
    largo = val.reset_index().melt(id_vars="index", var_name="Medida", value_name="Valor")
    fig = px.strip(largo, x="Medida", y="Valor", color="Medida", title="Resultado de cada división",
                   color_discrete_sequence=["#2a78d6", "#e0552a", "#1baf7a"])
    fig.update_traces(marker=dict(size=9))
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), height=340, showlegend=False, xaxis_title=None)
    c2.plotly_chart(fig, use_container_width=True)
    st.markdown("Si la silueta en prueba es parecida a la de entrenamiento y el Rand ajustado es alto, los grupos "
                "no dependen de las máquinas con las que se entrenó.")

    st.subheader("Validación en el tiempo")
    t = r["temporal"]
    if t is None:
        st.warning("El archivo no tiene órdenes antes y después del corte (01/07/2026), así que no se puede hacer "
                   "esta validación.")
    else:
        st.markdown(
            f"Se entrena solo con las **{t['ordenes_antes']:,} órdenes antes del {t['corte']:%d/%m/%Y}** y se "
            f"revisa qué pasó con esas máquinas en las **{t['ordenes_despues']:,} órdenes posteriores** (datos "
            f"que el modelo nunca vio). {t['maquinas_nuevas']} máquinas aparecieron solo después del corte y no "
            "se pueden agrupar.")
        tab = t["tabla"]
        st.dataframe(tab.reset_index(), hide_index=True, use_container_width=True, column_config={
            "nombre_grupo": "Grupo (según historial antes del corte)", "maquinas": "Máquinas",
            "em_antes_mediana": "EM antes (mediana)",
            "paro_antes_mediana": st.column_config.NumberColumn("Paro antes (mediana)", format="%.2f"),
            "em_despues_promedio": st.column_config.NumberColumn("EM después (promedio)", format="%.2f"),
            "pct_maquinas_con_em_despues": st.column_config.NumberColumn("% máquinas con EM después",
                                                                         format="%.1f%%"),
            "paro_despues_promedio": st.column_config.NumberColumn("Paro después (promedio)", format="%.2f"),
            "pct_em_despues": st.column_config.ProgressColumn("% de las EM de después", format="%.1f%%",
                                                              min_value=0, max_value=100)})
        fig = px.bar(tab.reset_index(), x="pct_em_despues", y="nombre_grupo", orientation="h",
                     color="nombre_grupo", color_discrete_map=COLORES, text_auto=".1f",
                     category_orders={"nombre_grupo": list(tab.index)},
                     labels={"pct_em_despues": "% de las emergencias después del corte", "nombre_grupo": ""},
                     title="¿Los grupos anticipan qué máquinas van a seguir fallando?")
        fig.update_layout(**LAYOUT, showlegend=False, height=360)
        fig.update_xaxes(ticksuffix="%")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Limitaciones")
    st.markdown(
        "- Una máquina necesita algo de historial para poder agruparse.\n"
        "- Las máquinas con una o dos órdenes pueden cambiar de grupo con una sola orden nueva.\n"
        "- El modelo identifica **qué** máquinas tienen cada tipo de problema, pero no **por qué**; para eso hay "
        "que revisar las causas (por ejemplo, el texto del mecánico).")

info = obtener_info()
if info:
    st.sidebar.caption(f"Datos: {info.get('ordenes', 0):,} órdenes · {info.get('con_maquina', 0):,} con máquina")
