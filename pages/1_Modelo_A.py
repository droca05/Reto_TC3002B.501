"""Modelo 1: Riesgo semanal de paro largo por máquina (Adrián Güereque)."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.estado import requerir_datos, resultados_modelo1
from utils.riesgo_semanal import (AZUL, GRIS, NARANJA, REGLAS, SEMANAS_HISTORIA, TOP_K, TOP_MAQUINAS,
                                  UMBRAL_HORAS, lista_semana)

st.set_page_config(page_title="Modelo 1 · Riesgo semanal", page_icon="📅", layout="wide")

df = requerir_datos()

try:
    r = resultados_modelo1(df)
except ValueError as e:
    st.error(f"No se pudo entrenar el modelo con este archivo: {e}")
    st.stop()

panel, ev, c = r["panel"], r["evaluacion"], r["cortes"]
prueba = panel[panel["conjunto"] == "Prueba"]
modelo = ev.loc["Regresión logística"]
regla = ev.loc["Regla: órdenes la semana pasada"]
LAYOUT = dict(margin=dict(l=10, r=10, t=50, b=10), hovermode="closest")
fmt_s = lambda t: f"{t:%d/%m/%Y}"  # noqa: E731
nombre = lambda s: str(s).title().replace("Operacion", "Op.") if s else "—"  # noqa: E731

st.title("Modelo 1 · ¿Qué máquina revisar esta semana?")
st.caption(f"Regresión logística sobre {r['n']['maquinas']} máquinas y {r['n']['semanas']} semanas "
           f"({r['n']['filas']:,} filas máquina-semana) · Archivo: {st.session_state.get('nombre_archivo', '—')}")
st.markdown(
    f"Cada semana estima la **probabilidad de que cada máquina tenga un paro de más de {UMBRAL_HORAS:.0f} hora** "
    f"la semana siguiente, usando solo su historial reciente (órdenes, horas de paro, emergencias y cuánto tiempo "
    f"lleva sin fallar), su planta y su área. Con eso se arma una **lista semanal** para decidir qué máquinas "
    f"revisar primero. Solo usa las {TOP_MAQUINAS} máquinas con más horas de paro, que concentran casi todos los "
    f"paros largos.")

tabs = st.tabs(["Resumen", "Lista semanal", "Historial de una máquina", "Evaluación", "Variables",
                "Datos y método"])

# ============================================================================ Resumen
with tabs[0]:
    m = st.columns(4)
    m[0].metric("ROC AUC (prueba)", f"{modelo['ROC AUC']:.2f}", "0.50 = azar", delta_color="off")
    m[1].metric("PR AUC (prueba)", f"{modelo['PR AUC']:.2f}",
                f"{modelo['PR AUC'] / max(r['tasa_prueba'], 1e-9):.1f} veces el azar ({r['tasa_prueba']:.1%})",
                delta_color="off")
    det, tot = int(modelo[f"Detectados en top {TOP_K}"]), int(modelo["Paros largos"])
    m[2].metric(f"Paros largos detectados revisando {TOP_K} por semana", f"{det} de {tot}",
                f"{det / max(tot, 1):.0%}", delta_color="off")
    m[3].metric("Brier (menor es mejor)", f"{modelo['Brier']:.3f}",
                f"tasa promedio: {r['tasa_prueba'] * (1 - r['tasa_prueba']):.3f}", delta_color="off")

    st.success(
        f"**Resultado clave:** revisando cada semana las **{TOP_K} máquinas de mayor riesgo** se habrían detectado "
        f"**{det} de los {tot} paros largos** ({det / max(tot, 1):.0%}) de las {len(c['prueba'])} semanas de prueba "
        f"({fmt_s(c['prueba'][0])} a {fmt_s(c['prueba'][-1] + pd.Timedelta(days=6))}).")
    st.info(
        f"**Una regla simple funciona casi igual:** revisar las máquinas que tuvieron órdenes la semana pasada "
        f"detecta {int(regla[f'Detectados en top {TOP_K}'])} de {tot} (ROC AUC {regla['ROC AUC']:.2f}). "
        "La planta puede empezar con la regla, que no necesita modelo, y usar el modelo cuando necesite una "
        "probabilidad por máquina. Que la regla funcione tan bien confirma que **las fallas vienen en rachas**.")

    st.subheader("Hallazgos")
    coef = r["coeficientes"]
    sube = coef[coef["odds_ratio"] > 1].head(3)
    baja = coef[coef["odds_ratio"] < 1].sort_values("odds_ratio").head(2)
    st.markdown(
        "- **Lo que más sube el riesgo es la historia reciente:** "
        + ", ".join(f"{e.lower()} (×{o:.2f})" for e, o in zip(sube["etiqueta"], sube["odds_ratio"])) + ".\n"
        "- **Lo que lo baja:** " + ", ".join(f"{e.lower()} (×{o:.2f})" for e, o in zip(baja["etiqueta"], baja["odds_ratio"]))
        + ". Entre más tiempo pasa sin órdenes, menor el riesgo.\n"
        "- **El área aporta poco** una vez que se conoce la historia de la máquina.\n"
        f"- **Ninguna probabilidad es muy alta:** la máquina de mayor riesgo rara vez pasa de 30–40%. La lista sirve "
        "para ordenar las revisiones, no como una predicción segura.")

# ============================================================================ Lista semanal
with tabs[1]:
    semanas = sorted((pd.Timestamp(x) for x in panel.loc[panel["conjunto"].isin(["Prueba", "Predicción"]), "semana"].unique()),
                     reverse=True)
    etiqueta_sem = {s: (f"{fmt_s(s)} (próxima semana, sin datos todavía)" if s == r["semana_prediccion"]
                        else f"{fmt_s(s)} (prueba)") for s in semanas}
    col1, col2 = st.columns([2, 1])
    semana = col1.selectbox("Semana (inicia en lunes)", semanas, format_func=lambda s: etiqueta_sem[s])
    k = col2.slider("Máquinas en la lista", 5, 20, 10)

    lista = lista_semana(r, semana, k).copy()
    tabla = pd.DataFrame({
        "#": range(1, len(lista) + 1),
        "Máquina": lista["descripcion"].map(nombre),
        "Número de activo": lista["assetnum"],
        "Planta · área": lista["planta"] + " · " + lista["area"],
        "Probabilidad": lista["probabilidad"] * 100,
        "Órdenes (4 sem.)": lista["n_4"].astype(int),
        "Horas de paro (12 sem.)": lista["h_12"],
        "Semanas desde el último paro largo": lista["sem_desde_paro1h"].astype(int),
        "Acción": np.where(np.arange(len(lista)) < TOP_K, "Revisar", "Vigilar"),
    })
    if semana != r["semana_prediccion"]:
        tabla["¿Tuvo paro largo?"] = np.where(lista["y"] == 1, "Sí", "No")
    st.dataframe(tabla, hide_index=True, use_container_width=True, column_config={
        "Probabilidad": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100),
        "Horas de paro (12 sem.)": st.column_config.NumberColumn(format="%.1f h"),
    })
    if semana == r["semana_prediccion"]:
        st.caption(f"Predicción para la semana del {fmt_s(semana)}, con la historia hasta el domingo anterior. "
                   f"Las primeras {TOP_K} se revisarían; las demás se vigilan.")
    else:
        hits = int(lista.head(TOP_K)["y"].sum())
        total = int(panel.loc[panel["semana"] == semana, "y"].sum())
        st.caption(f"Semana de prueba: el modelo no la vio al entrenar. De los {total} paros largos que hubo esa "
                   f"semana, {hits} estaban entre las {TOP_K} primeras de la lista.")

# ============================================================================ Historial de una máquina
with tabs[2]:
    st.subheader("Riesgo semana a semana de una máquina")
    opciones = (panel.groupby("assetnum")["horas"].sum().sort_values(ascending=False).index.tolist())
    nombres = panel.drop_duplicates("assetnum").set_index("assetnum")["descripcion"].map(nombre)
    activo = st.selectbox("Máquina", opciones, format_func=lambda a: f"{nombres.get(a, a)} ({a})")
    h = panel[panel["assetnum"] == activo].sort_values("semana")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=h["semana"], y=h["probabilidad"], mode="lines+markers", name="Probabilidad",
                             line=dict(color=AZUL), hovertemplate="%{x|%d/%m/%Y}<br>%{y:.1%}<extra></extra>"))
    largos = h[h["y"] == 1]
    fig.add_trace(go.Scatter(x=largos["semana"], y=largos["probabilidad"], mode="markers", name="Hubo paro largo",
                             marker=dict(color=NARANJA, size=12, symbol="diamond"),
                             hovertemplate="%{x|%d/%m/%Y}<br>Paro largo<extra></extra>"))
    for nombre_c, color in [("validacion", "rgba(154,154,154,0.12)"), ("prueba", "rgba(42,120,214,0.10)")]:
        sem = c[nombre_c]
        fig.add_vrect(x0=sem[0], x1=sem[-1] + pd.Timedelta(days=6), fillcolor=color, line_width=0,
                      annotation_text="Validación" if nombre_c == "validacion" else "Prueba",
                      annotation_position="top left")
    fig.update_layout(**LAYOUT, yaxis_tickformat=".0%", yaxis_title="Probabilidad de paro largo",
                      title=f"{nombres.get(activo, activo)}")
    st.plotly_chart(fig, use_container_width=True)
    c3 = st.columns(3)
    c3[0].metric("Semanas con paro largo", f"{int(h['y'].sum())}", f"de {int(h['y'].notna().sum())}",
                 delta_color="off")
    c3[1].metric("Horas de paro", f"{h['horas'].sum():.1f} h")
    c3[2].metric("Órdenes", f"{int(h['ordenes'].sum())}")

# ============================================================================ Evaluación
with tabs[3]:
    st.subheader(f"Modelo contra reglas simples (prueba: {len(c['prueba'])} semanas)")
    tab_ev = ev.copy()
    tab_ev.index.name = "Modelo o regla"
    tab_ev = tab_ev.reset_index()
    tab_ev[f"% detectados en top {TOP_K}"] = tab_ev[f"% detectados en top {TOP_K}"] * 100
    st.dataframe(tab_ev, hide_index=True, use_container_width=True, column_config={
        "ROC AUC": st.column_config.NumberColumn(format="%.3f"),
        "PR AUC": st.column_config.NumberColumn(format="%.3f"),
        f"Detectados en top {TOP_K}": st.column_config.NumberColumn(format="%d"),
        "Paros largos": st.column_config.NumberColumn(format="%d"),
        f"% detectados en top {TOP_K}": st.column_config.NumberColumn(format="%.0f%%"),
        "Brier": st.column_config.NumberColumn(format="%.3f"),
    })
    st.caption(f"ROC AUC: 0.50 es adivinar y 1 es perfecto. PR AUC: el azar da {r['tasa_prueba']:.3f}, la "
               "proporción de semanas con paro largo. Como los paros largos son raros, la exactitud no sirve: "
               "decir siempre “no habrá paro” acertaría más del 90% de las veces.")

    col1, col2 = st.columns(2)
    fig = go.Figure()
    fpr, tpr = r["curvas"]["roc"]
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Modelo ({modelo['ROC AUC']:.2f})",
                             line=dict(color=AZUL, width=3)))
    f, t = r["curvas"]["Regla: órdenes la semana pasada"]["roc"]
    fig.add_trace(go.Scatter(x=f, y=t, mode="lines", name=f"Regla: órdenes la semana pasada ({regla['ROC AUC']:.2f})",
                             line=dict(color=NARANJA, dash="dash")))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Azar (0.50)", line=dict(color=GRIS, dash="dot")))
    fig.update_layout(**LAYOUT, title="Curva ROC", xaxis_title="Falsas alarmas", yaxis_title="Paros largos detectados",
                      legend=dict(orientation="h", y=-0.25))
    col1.plotly_chart(fig, use_container_width=True)

    fig = go.Figure()
    prec, rec = r["curvas"]["pr"]
    fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name=f"Modelo ({modelo['PR AUC']:.2f})",
                             line=dict(color=AZUL, width=3)))
    pp, rr = r["curvas"]["Regla: órdenes la semana pasada"]["pr"]
    fig.add_trace(go.Scatter(x=rr, y=pp, mode="lines", name=f"Regla: órdenes la semana pasada ({regla['PR AUC']:.2f})",
                             line=dict(color=NARANJA, dash="dash")))
    fig.add_hline(y=r["tasa_prueba"], line_dash="dot", line_color=GRIS,
                  annotation_text=f"Azar ({r['tasa_prueba']:.3f})", annotation_position="bottom right")
    fig.update_layout(**LAYOUT, title="Curva precisión-recall", xaxis_title="Paros largos detectados",
                      yaxis_title="Precisión", legend=dict(orientation="h", y=-0.25))
    col2.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    pk = r["por_k"].melt("Máquinas revisadas por semana", var_name="Método", value_name="Detectados")
    fig = px.line(pk, x="Máquinas revisadas por semana", y="Detectados", color="Método", markers=True,
                  color_discrete_map={"Modelo": AZUL, "Regla: órdenes la semana pasada": NARANJA},
                  title="¿Cuántos paros largos se detectan según las máquinas revisadas?")
    fig.add_vline(x=TOP_K, line_dash="dot", line_color=GRIS)
    fig.update_layout(**LAYOUT, yaxis_tickformat=".0%", legend=dict(orientation="h", y=-0.25))
    col1.plotly_chart(fig, use_container_width=True)

    cal = r["calibracion"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cal["predicha"], y=cal["real"], mode="lines+markers", name="Modelo",
                             line=dict(color=AZUL), hovertemplate="Predicha %{x:.1%}<br>Real %{y:.1%}<extra></extra>"))
    lim = float(max(cal["predicha"].max(), cal["real"].max()) * 1.1)
    fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines", name="Perfecta", line=dict(color=GRIS, dash="dot")))
    fig.update_layout(**LAYOUT, title="Calibración: probabilidad predicha vs. real (deciles)",
                      xaxis_title="Probabilidad predicha", yaxis_title="Proporción real con paro largo",
                      xaxis_tickformat=".0%", yaxis_tickformat=".0%", legend=dict(orientation="h", y=-0.25))
    col2.plotly_chart(fig, use_container_width=True)

    st.subheader(f"Matriz de confusión revisando las {TOP_K} máquinas de mayor riesgo cada semana")
    conf = r["confusion"]
    col1, col2 = st.columns([1, 1])
    col1.dataframe(conf, use_container_width=True)
    vp, fp = conf.iloc[0, 0], conf.iloc[0, 1]
    col2.markdown(
        f"- De las {vp + fp} revisiones (máquina-semana), **{vp}** tenían un paro largo ({vp / max(vp + fp, 1):.0%}).\n"
        f"- Se detectaron **{vp} de {conf.iloc[:, 0].sum()}** paros largos.\n"
        f"- Revisar al azar {TOP_K} máquinas detectaría alrededor de "
        f"{TOP_K / TOP_MAQUINAS * conf.iloc[:, 0].sum():.0f}.")

# ============================================================================ Variables
with tabs[4]:
    st.subheader("¿Qué sube o baja el riesgo?")
    coef = r["coeficientes"].sort_values("odds_ratio")
    fig = go.Figure(go.Bar(
        x=coef["odds_ratio"] - 1, base=1, y=coef["etiqueta"], orientation="h",
        marker_color=[NARANJA if v > 1 else AZUL for v in coef["odds_ratio"]],
        text=[f"{v:.2f}" for v in coef["odds_ratio"]], textposition="outside",
        hovertemplate="%{y}<br>Odds ratio: %{text}<extra></extra>"))
    fig.add_vline(x=1, line_color="#444")
    fig.update_layout(**LAYOUT, height=560, xaxis_title="Odds ratio por cada desviación estándar (1 = sin efecto)",
                      title="Naranja sube el riesgo · azul lo baja")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(
        "- Un **odds ratio mayor a 1** sube el riesgo y uno **menor a 1** lo baja, por cada desviación estándar de "
        "la variable.\n"
        "- Las horas de paro de 12 semanas pueden aparecer por debajo de 1 porque se traslapan con las de 4 semanas: "
        "juntas dicen que **el paro reciente pesa más que el antiguo**.\n"
        "- Las variables de conteo y horas entran con log(1 + x) y todas se estandarizan con las semanas de ajuste.")

# ============================================================================ Datos y método
with tabs[5]:
    st.subheader("Muestra y separación por tiempo")
    filas = []
    for nombre_c, etiqueta in [("ajuste", "Ajuste (entrenar)"), ("validacion", "Validación (elegir C)"),
                                ("prueba", "Prueba (evaluar una sola vez)")]:
        sem = c[nombre_c]
        sub = panel[panel["semana"].isin(sem)]
        filas.append({"Conjunto": etiqueta, "Desde": fmt_s(sem[0]), "Hasta": fmt_s(sem[-1] + pd.Timedelta(days=6)),
                      "Semanas": len(sem), "Filas": len(sub), "Paros largos": int(sub["y"].sum()),
                      "% con paro largo": f"{sub['y'].mean():.1%}"})
    st.dataframe(pd.DataFrame(filas), hide_index=True, use_container_width=True)
    st.markdown(
        f"- **Cada fila es una máquina en una semana** (lunes a domingo), con 0 en las semanas sin órdenes.\n"
        f"- **Objetivo:** 1 si la máquina tuvo al menos una orden con más de {UMBRAL_HORAS:.0f} h de paro esa semana.\n"
        f"- **Variables:** solo con semanas anteriores a la que se predice, para que el modelo nunca vea el futuro.\n"
        f"- Se quitan las primeras {SEMANAS_HISTORIA} semanas (sin historia completa) y la última si está incompleta.\n"
        f"- **{TOP_MAQUINAS} máquinas** con más horas de paro en las semanas de ajuste; las demás casi nunca tienen "
        "paros largos y el modelo aprendería sobre todo a separar las que nunca fallan.\n"
        "- Se separa **por tiempo**, no al azar, porque el modelo se usará para predecir semanas futuras.")
    st.subheader("Regularización (C)")
    st.dataframe(r["busqueda"], hide_index=True, use_container_width=True, column_config={
        "PR AUC validación": st.column_config.NumberColumn(format="%.3f"),
        "ROC AUC validación": st.column_config.NumberColumn(format="%.3f")})
    st.caption(f"Se usa C = {r['C']}, la regularización elegida en el documento del equipo; las diferencias entre "
               "valores son mínimas.")
    st.subheader("Limitaciones")
    st.markdown(
        f"- Solo hay {len(c['prueba'])} semanas de prueba y {r['n']['paros_prueba']} paros largos para evaluar, así "
        "que todas las métricas tienen margen de error.\n"
        "- Una orden sin tiempo de paro capturado cuenta como “sin paro”.\n"
        f"- Solo cubre las {TOP_MAQUINAS} máquinas con más paro: una máquina que empiece a fallar mucho no entra "
        "hasta que se recalcule la lista.\n"
        "- Las cifras pueden variar un poco respecto al documento del equipo por diferencias en la limpieza "
        "(por ejemplo, el documento quitó 27 órdenes administrativas).")
