"""Página principal (Tadeo): hallazgos generales, resumen del Modelo 1 y recomendaciones."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.estado import (hay_datos, obtener_datos, resultados_modelo1, resultados_modelo2,
                          resultados_modelo3)
from utils.riesgo_semanal import TOP_K

NARANJA, AZUL, GRIS = "#e0552a", "#2a78d6", "#9a9a9a"
LAYOUT = dict(margin=dict(l=10, r=10, t=50, b=10), hovermode="closest")
VENTANA_REFALLA = 7
PCT_MAQUINAS_TOP = 0.12   # el 12% de las máquinas con más emergencias


def hallazgos(df: pd.DataFrame) -> dict:
    """Números clave de la exploración: dónde está el paro y cómo se repiten las fallas."""
    total_h = df["paro"].sum()
    em = df[df["worktype"] == "EM"]
    d = df.dropna(subset=["assetnum", "fecha"]).sort_values(["assetnum", "fecha"])
    em_m = d[d["worktype"] == "EM"].copy()
    sig = em_m.groupby("assetnum")["fecha"].shift(-1)
    em_m["refalla"] = (sig - em_m["fecha"]).dt.total_seconds() / 86400 <= VENTANA_REFALLA

    por_maq = d.groupby("assetnum").agg(em=("worktype", lambda s: int((s == "EM").sum())),
                                        horas=("paro", "sum")).sort_values("em", ascending=False)
    acum = por_maq["em"].cumsum() / max(por_maq["em"].sum(), 1)
    n_top = max(1, round(len(por_maq) * PCT_MAQUINAS_TOP))
    top = por_maq.head(n_top)
    curva = pd.DataFrame({
        "pct_maquinas": np.arange(1, len(por_maq) + 1) / len(por_maq),
        "pct_em": acum.to_numpy(),
        "pct_paro": (por_maq["horas"].cumsum() / max(por_maq["horas"].sum(), 1e-9)).to_numpy(),
    })
    por_area = (d[d["worktype"] == "EM"].groupby(d["area"].astype(object).fillna("Sin área"))["paro"].sum()
                .sort_values(ascending=True))
    return {
        "ordenes": len(df), "maquinas": int(d["assetnum"].nunique()),
        "pct_paro_em": float(em["paro"].sum() / total_h) if total_h else np.nan,
        "horas_cm": float(df.loc[df["worktype"] == "CM", "paro"].sum()),
        "pct_ordenes_cm": float((df["worktype"] == "CM").mean()),
        "n_top": n_top,
        "pct_em_top": float(top["em"].sum() / max(por_maq["em"].sum(), 1)),
        "pct_paro_top": float(top["horas"].sum() / max(por_maq["horas"].sum(), 1e-9)),
        "pct_refalla": float(em_m["refalla"].mean()) if len(em_m) else np.nan,
        "curva": curva, "por_area": por_area,
    }


def seccion_hallazgos() -> None:
    st.subheader("2. Lo que dicen los datos")
    if not hay_datos():
        st.caption("Sube un archivo para ver los hallazgos.")
        return
    h = hallazgos(obtener_datos())
    c = st.columns(4)
    c[0].metric("Paro que viene de emergencias", f"{h['pct_paro_em']:.0%}",
                f"los correctivos son el {h['pct_ordenes_cm']:.0%} de las órdenes", delta_color="off")
    c[1].metric(f"EM de solo el {PCT_MAQUINAS_TOP:.0%} de las máquinas", f"{h['pct_em_top']:.0%}",
                f"{h['n_top']} máquinas · {h['pct_paro_top']:.0%} del paro", delta_color="off")
    c[2].metric(f"EM con otra EM en {VENTANA_REFALLA} días", f"{h['pct_refalla']:.0%}",
                "en la misma máquina", delta_color="off")
    c[3].metric("Horas de paro de correctivos", f"{h['horas_cm']:.0f} h", delta_color="off")
    st.markdown(
        "Tres ideas guían los modelos: **el problema son las emergencias**, **está concentrado en pocas máquinas** "
        "y **las fallas vienen en rachas**: una máquina que acaba de fallar es la que más probablemente vuelva a "
        "fallar.")

    col1, col2 = st.columns(2)
    cu = h["curva"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cu["pct_maquinas"], y=cu["pct_em"], mode="lines", name="Emergencias",
                             line=dict(color=NARANJA, width=3),
                             hovertemplate="%{x:.0%} de las máquinas<br>%{y:.0%} de las EM<extra></extra>"))
    fig.add_trace(go.Scatter(x=cu["pct_maquinas"], y=cu["pct_paro"], mode="lines", name="Horas de paro",
                             line=dict(color=AZUL, width=2, dash="dash"),
                             hovertemplate="%{x:.0%} de las máquinas<br>%{y:.0%} del paro<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Si todas fallaran igual",
                             line=dict(color=GRIS, dash="dot")))
    fig.add_vline(x=PCT_MAQUINAS_TOP, line_dash="dot", line_color=NARANJA,
                  annotation_text=f"{PCT_MAQUINAS_TOP:.0%} de las máquinas → {h['pct_em_top']:.0%} de las EM",
                  annotation_position="bottom right")
    fig.update_layout(**LAYOUT, title="Pocas máquinas concentran las fallas",
                      xaxis_title="% de máquinas (de más a menos emergencias)", yaxis_title="% acumulado",
                      xaxis_tickformat=".0%", yaxis_tickformat=".0%", legend=dict(orientation="h", y=-0.25))
    col1.plotly_chart(fig, use_container_width=True)

    pa = h["por_area"]
    fig = go.Figure(go.Bar(x=pa.values, y=pa.index, orientation="h", marker_color=NARANJA,
                           text=[f"{v:.0f} h" for v in pa.values], textposition="outside",
                           hovertemplate="%{y}: %{x:.1f} h<extra></extra>"))
    fig.update_layout(**LAYOUT, title="Horas de paro por emergencias según el área",
                      xaxis_title="Horas de paro", yaxis_title="")
    col2.plotly_chart(fig, use_container_width=True)


def resumen_modelo1() -> None:
    """Tarjeta de resumen del Modelo 1 para la página principal."""
    st.markdown("#### Modelo 1 · Riesgo semanal")
    st.caption("Regresión logística · Adrián Güereque")
    st.markdown("Cada semana estima la probabilidad de que cada máquina tenga un paro de más de 1 hora, para "
                "decidir qué máquinas revisar primero.")
    if not hay_datos():
        st.caption("Sube un archivo para ver los resultados.")
        return
    try:
        r = resultados_modelo1(obtener_datos())
    except ValueError as e:
        st.warning(f"El modelo no se pudo entrenar con este archivo: {e}")
        return
    ev = r["evaluacion"].loc["Regresión logística"]
    c = st.columns(3)
    c[0].metric("ROC AUC (prueba)", f"{ev['ROC AUC']:.2f}")
    c[1].metric(f"Detectados con top {TOP_K}", f"{int(ev[f'Detectados en top {TOP_K}'])} de {int(ev['Paros largos'])}")
    c[2].metric("PR AUC vs. azar", f"{ev['PR AUC']:.2f}", f"azar {r['tasa_prueba']:.2f}", delta_color="off")
    st.page_link("pages/1_Modelo_A.py", label="Ver Modelo 1", icon="📅")


def seccion_recomendaciones() -> None:
    st.subheader("4. Recomendaciones para la planta")
    if not hay_datos():
        st.caption("Sube un archivo para ver las recomendaciones con los números de tus datos.")
        return
    df = obtener_datos()
    texto = []
    try:
        r1 = resultados_modelo1(df)
        ev = r1["evaluacion"]
        m, rg = ev.loc["Regresión logística"], ev.loc["Regla: órdenes la semana pasada"]
        texto.append(
            f"1. **Lista semanal de riesgo.** Cada lunes, revisar las {TOP_K} máquinas de mayor riesgo del Modelo 1 "
            f"(en la prueba se habrían detectado {int(m[f'Detectados en top {TOP_K}'])} de "
            f"{int(m['Paros largos'])} paros largos), o como mínimo las que tuvieron órdenes la semana anterior "
            f"({int(rg[f'Detectados en top {TOP_K}'])} de {int(rg['Paros largos'])}).")
    except ValueError:
        pass
    try:
        r2 = resultados_modelo2(df)
        maq = r2["maq"]
        crit = maq[maq["nombre_grupo"] == "Críticas crónicas"]
        areas = crit["area"].astype(object).fillna("sin área").value_counts().head(2)
        em_sin_cm = int(((maq["emergencias"] > 0) & (maq["correctivos"] == 0)).sum())
        cm_sin_em = int(((maq["correctivos"] > 0) & (maq["emergencias"] == 0)).sum())
        texto.append(
            f"2. **Análisis de causa raíz en las {len(crit)} críticas crónicas** del Modelo 2, que concentran el "
            f"{crit['horas_paro_total'].sum() / max(maq['horas_paro_total'].sum(), 1e-9):.0%} del paro "
            f"(sobre todo en {' y '.join(f'{a} ({n})' for a, n in areas.items())}).")
        texto.append(
            f"3. **Mover correctivos a donde está el riesgo:** {em_sin_cm} máquinas tuvieron emergencias pero nunca "
            f"un correctivo, y {cm_sin_em} recibieron correctivos pero nunca tuvieron una emergencia.")
    except ValueError:
        pass
    try:
        r3 = resultados_modelo3(df)
        comp = r3["componentes"].dropna(subset=["pct_largos"])
        alto, bajo = comp.iloc[0], comp.iloc[-1]
        texto.append(
            f"4. **Tener refacciones listas según el diagnóstico:** cuando el técnico menciona "
            f"{alto['componente'].lower()}, el {alto['pct_largos']:.0f}% de las emergencias dura más de 2 h; con "
            f"{bajo['componente'].lower()}, solo el {bajo['pct_largos']:.0f}% (Modelo 3).")
    except ValueError:
        pass
    texto.append(
        f"{len(texto) + 1}. **Registrar mejor las órdenes:** la pieza que falló, la causa y el tiempo exacto de paro "
        "en campos separados, capturados al diagnosticar. Es lo que más mejoraría los modelos.")
    st.markdown("\n".join(texto))

    with st.expander("Limitaciones y siguientes pasos"):
        st.markdown(
            "- Solo hay unos meses de datos y pocos paros largos para evaluar, así que las métricas tienen margen "
            "de error.\n"
            "- Muchas órdenes tienen 0 h de paro y algunas no tienen número de máquina; el texto del técnico no está "
            "estandarizado.\n"
            "- No hay datos de sensores, horas de operación ni refacciones.\n"
            "- **Siguiente paso:** simular con Monte Carlo cuántas horas de paro se evitarían aplicando estas "
            "recomendaciones, usando las distribuciones ajustadas en el análisis estadístico.")
