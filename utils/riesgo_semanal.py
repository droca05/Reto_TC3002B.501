"""Modelo 1: riesgo semanal de paro largo por máquina (regresión logística).

Misma lógica que la sección del Modelo 1 en el documento CMC-ML del equipo (Adrián Güereque):
  * Tabla por máquina y semana (lunes a domingo), con 0 en las semanas sin órdenes.
  * Objetivo: 1 si la máquina tuvo al menos una orden con más de 1 h de paro esa semana.
  * Variables calculadas solo con semanas anteriores: órdenes (1, 4, 12 sem.), horas de paro (4, 12),
    paros largos (12), emergencias (4), semanas desde la última orden y desde el último paro largo
    (máximo 52), planta y área.
  * Se quitan las primeras 12 semanas (sin historia completa) y la última semana si está incompleta.
  * Solo las 50 máquinas con más horas de paro en las semanas de ajuste.
  * log(1 + x) a conteos y horas, luego estandarizado con las semanas de ajuste.
  * Separación por tiempo: ajuste (30 sem.), validación (10 sem., para elegir C) y prueba (14 sem.).
  * Se compara contra tres reglas simples que no necesitan modelo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.preprocessing import StandardScaler

UMBRAL_HORAS = 1.0          # paro largo para este modelo: más de 1 hora
TOP_MAQUINAS = 50           # máquinas con más horas de paro que entran al modelo
SEMANAS_HISTORIA = 12       # semanas iniciales que se quitan por no tener historia completa
TOP_K = 5                   # máquinas que se revisarían cada semana
MAX_SEMANAS = 52
VALORES_C = [0.01, 0.03, 0.1, 0.3, 1.0]
C_ELEGIDO = 0.3           # regularización elegida en el documento (validación; las diferencias son mínimas)
AREAS = ["CORE", "CAST", "PREM", "MELT", "HT", "SRC"]

HISTORIA = ["n_1", "n_4", "n_12", "h_4", "h_12", "p1h_12", "em_4", "sem_desde_orden", "sem_desde_paro1h"]
CON_LOG = ["n_1", "n_4", "n_12", "h_4", "h_12", "p1h_12", "em_4"]
UBICACION = ["planta_semi"] + [f"area_{a}" for a in AREAS]
VARIABLES = HISTORIA + UBICACION

ETIQUETAS = {
    "n_1": "Órdenes la semana pasada",
    "n_4": "Órdenes en las últimas 4 semanas",
    "n_12": "Órdenes en las últimas 12 semanas",
    "h_4": "Horas de paro en las últimas 4 semanas",
    "h_12": "Horas de paro en las últimas 12 semanas",
    "p1h_12": "Paros largos en las últimas 12 semanas",
    "em_4": "Emergencias en las últimas 4 semanas",
    "sem_desde_orden": "Semanas desde la última orden",
    "sem_desde_paro1h": "Semanas desde el último paro largo",
    "planta_semi": "Planta SEMI (vs. PREC)",
    **{f"area_{a}": f"Área {a}" for a in AREAS},
}

REGLAS = {
    "Regla: órdenes la semana pasada": "n_1",
    "Regla: paro largo en las últimas 4 semanas": "p1h_4",
    "Regla: horas de paro en las últimas 12 semanas": "h_12",
}

AZUL, NARANJA, GRIS = "#2a78d6", "#e0552a", "#9a9a9a"


# ----------------------------------------------------------------------------- panel máquina-semana
def _semanas_desde(s: pd.Series) -> np.ndarray:
    """Semanas transcurridas desde la última semana con valor > 0, sin contar la semana actual."""
    salida, c = [], MAX_SEMANAS
    for v in s.to_numpy():
        salida.append(c)
        c = 1 if v > 0 else min(c + 1, MAX_SEMANAS)
    return np.array(salida)


def panel_semanal(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Una fila por máquina y semana, con el objetivo y las variables de historia.

    Incluye la semana siguiente a la última semana completa (sin objetivo), que es la que se predice."""
    d = df.dropna(subset=["assetnum", "fecha"]).copy()
    if d.empty:
        raise ValueError("no hay órdenes con número de máquina y fecha")
    d["semana"] = d["fecha"].dt.to_period("W-SUN").dt.start_time
    ultima = d["fecha"].max()
    # semana de la última orden: completa solo si la última orden cae en domingo
    semana_ultima = ultima.to_period("W-SUN").start_time
    ultima_completa = semana_ultima if ultima.dayofweek == 6 else semana_ultima - pd.Timedelta(weeks=1)
    semana_pred = ultima_completa + pd.Timedelta(weeks=1)
    semanas = pd.date_range(d["semana"].min(), semana_pred, freq="W-MON")
    maquinas = d["assetnum"].astype(str).unique()
    d["assetnum"] = d["assetnum"].astype(str)

    idx = pd.MultiIndex.from_product([maquinas, semanas], names=["assetnum", "semana"])
    g = d.groupby(["assetnum", "semana"])
    p = pd.DataFrame(index=idx)
    p["ordenes"] = g.size().reindex(idx, fill_value=0)
    p["horas"] = g["paro"].sum().reindex(idx, fill_value=0.0)
    p["paros_largos"] = g["paro"].apply(lambda s: int((s > UMBRAL_HORAS).sum())).reindex(idx, fill_value=0)
    p["emergencias"] = g["worktype"].apply(lambda s: int((s == "EM").sum())).reindex(idx, fill_value=0)
    p = p.reset_index().sort_values(["assetnum", "semana"])
    p["y"] = (p["paros_largos"] > 0).astype(int)

    gg = p.groupby("assetnum", sort=False)

    def previas(col: str, k: int) -> pd.Series:
        return gg[col].transform(lambda s: s.shift(1).rolling(k, min_periods=1).sum()).fillna(0)

    p["n_1"], p["n_4"], p["n_12"] = previas("ordenes", 1), previas("ordenes", 4), previas("ordenes", 12)
    p["h_4"], p["h_12"] = previas("horas", 4), previas("horas", 12)
    p["p1h_4"], p["p1h_12"] = previas("paros_largos", 4), previas("paros_largos", 12)
    p["em_4"] = previas("emergencias", 4)
    p["sem_desde_orden"] = gg["ordenes"].transform(_semanas_desde)
    p["sem_desde_paro1h"] = gg["paros_largos"].transform(_semanas_desde)

    info = d.groupby("assetnum").agg(planta=("planta", "first"), area=("area", "first"),
                                     descripcion=("description1", lambda s: s.dropna().astype(str).iloc[0]
                                                  if s.notna().any() else ""))
    p = p.join(info, on="assetnum")
    p["planta"] = p["planta"].astype(object).fillna("")
    p["area"] = p["area"].astype(object).fillna("")
    p["planta_semi"] = (p["planta"] == "SEMI").astype(int)
    for a in AREAS:
        p[f"area_{a}"] = (p["area"] == a).astype(int)

    # quitar semanas sin historia completa
    inicio = semanas[0] + pd.Timedelta(weeks=SEMANAS_HISTORIA)
    p = p[p["semana"] >= inicio].reset_index(drop=True)
    p.loc[p["semana"] == semana_pred, "y"] = np.nan
    return p, semana_pred


def cortes(semanas: pd.DatetimeIndex) -> dict:
    """Ajuste / validación / prueba por tiempo (30 / 10 / 14 semanas con los datos originales)."""
    n = len(semanas)
    if n < 12:
        raise ValueError(f"se necesitan al menos 24 semanas de datos (hay {n + SEMANAS_HISTORIA})")
    n_prueba = max(3, round(n * 14 / 54))
    n_val = max(2, round(n * 10 / 54))
    return {"ajuste": semanas[: n - n_prueba - n_val], "validacion": semanas[n - n_prueba - n_val: n - n_prueba],
            "prueba": semanas[n - n_prueba:]}


def matriz(p: pd.DataFrame, escalador: StandardScaler | None = None) -> tuple[np.ndarray, StandardScaler]:
    X = p[VARIABLES].astype(float).copy()
    for c in CON_LOG:
        X[c] = np.log1p(X[c])
    if escalador is None:
        escalador = StandardScaler().fit(X)
    return escalador.transform(X), escalador


def top_k_por_semana(p: pd.DataFrame, puntaje: pd.Series, k: int = TOP_K) -> pd.Series:
    """Marca las k máquinas con mayor puntaje de cada semana (empates por orden de aparición)."""
    rk = puntaje.groupby(p["semana"]).rank(ascending=False, method="first")
    return rk <= k


def _evaluar(y: pd.Series, puntaje: pd.Series, p: pd.DataFrame) -> dict:
    top = top_k_por_semana(p, puntaje)
    return {"ROC AUC": roc_auc_score(y, puntaje), "PR AUC": average_precision_score(y, puntaje),
            f"Detectados en top {TOP_K}": int(y[top].sum()), "Paros largos": int(y.sum()),
            f"% detectados en top {TOP_K}": float(y[top].sum() / max(y.sum(), 1))}


# ----------------------------------------------------------------------------- entrenamiento
def entrenar(df: pd.DataFrame) -> dict:
    panel, semana_pred = panel_semanal(df)
    etiquetadas = panel[panel["semana"] < semana_pred]
    c = cortes(pd.DatetimeIndex(sorted(etiquetadas["semana"].unique())))

    en_ajuste = etiquetadas["semana"].isin(c["ajuste"])
    top = (etiquetadas[en_ajuste].groupby("assetnum")["horas"].sum().nlargest(TOP_MAQUINAS).index)
    panel = panel[panel["assetnum"].isin(top)].reset_index(drop=True)
    panel["conjunto"] = np.select(
        [panel["semana"].isin(c["ajuste"]), panel["semana"].isin(c["validacion"]), panel["semana"].isin(c["prueba"])],
        ["Ajuste", "Validación", "Prueba"], default="Predicción")

    aj = panel[panel["conjunto"] == "Ajuste"]
    va = panel[panel["conjunto"] == "Validación"]
    pr = panel[panel["conjunto"] == "Prueba"]
    if aj["y"].sum() < 5 or pr["y"].sum() < 3:
        raise ValueError("hay muy pocos paros largos para entrenar y evaluar el modelo")

    X_aj, esc = matriz(aj)
    X_va, _ = matriz(va, esc)

    # búsqueda de la regularización en validación (como referencia; se usa C_ELEGIDO, igual que el documento)
    busqueda = []
    for C in VALORES_C:
        m = LogisticRegression(C=C, max_iter=5000).fit(X_aj, aj["y"].astype(int))
        busqueda.append({"C": C, "PR AUC validación": average_precision_score(va["y"], m.predict_proba(X_va)[:, 1]),
                         "ROC AUC validación": roc_auc_score(va["y"], m.predict_proba(X_va)[:, 1])})
    busqueda = pd.DataFrame(busqueda)
    mejor_C = C_ELEGIDO

    modelo = LogisticRegression(C=mejor_C, max_iter=5000).fit(X_aj, aj["y"].astype(int))
    X_todo, _ = matriz(panel, esc)
    panel["probabilidad"] = modelo.predict_proba(X_todo)[:, 1]
    panel["rango"] = panel.groupby("semana")["probabilidad"].rank(ascending=False, method="first").astype(int)

    # evaluación en prueba: modelo, reglas y azar
    y = pr["y"].astype(int)
    prob_pr = panel.loc[pr.index, "probabilidad"]
    filas = {"Regresión logística": _evaluar(y, prob_pr, pr)}
    for nombre, col in REGLAS.items():
        filas[nombre] = _evaluar(y, pr[col], pr)
    evaluacion = pd.DataFrame(filas).T
    evaluacion["Brier"] = np.nan
    evaluacion.loc["Regresión logística", "Brier"] = brier_score_loss(y, prob_pr)
    tasa = float(aj["y"].mean())

    # curvas
    fpr, tpr, _ = roc_curve(y, prob_pr)
    prec, rec, _ = precision_recall_curve(y, prob_pr)
    curvas = {"roc": (fpr, tpr), "pr": (prec, rec)}
    for nombre, col in REGLAS.items():
        f, t, _ = roc_curve(y, pr[col])
        pp, rr, _ = precision_recall_curve(y, pr[col])
        curvas[nombre] = {"roc": (f, t), "pr": (pp, rr)}

    # matriz de confusión revisando las k de mayor riesgo cada semana
    revisadas = top_k_por_semana(pr, prob_pr)
    confusion = pd.DataFrame(
        [[int((revisadas & (y == 1)).sum()), int((revisadas & (y == 0)).sum())],
         [int((~revisadas & (y == 1)).sum()), int((~revisadas & (y == 0)).sum())]],
        index=[f"Top {TOP_K} por semana", "Resto"], columns=["Hubo paro largo", "No hubo paro largo"])

    # % detectado según cuántas máquinas se revisan por semana
    por_k = []
    for k in range(1, 21):
        t = top_k_por_semana(pr, prob_pr, k)
        r = top_k_por_semana(pr, pr["n_1"], k)
        por_k.append({"Máquinas revisadas por semana": k,
                      "Modelo": float(y[t].sum() / max(y.sum(), 1)),
                      "Regla: órdenes la semana pasada": float(y[r].sum() / max(y.sum(), 1))})
    por_k = pd.DataFrame(por_k)

    # calibración por deciles
    cal = pd.DataFrame({"prob": prob_pr, "y": y})
    cal["bin"] = pd.qcut(cal["prob"].rank(method="first"), 10, labels=False)
    calibracion = cal.groupby("bin").agg(predicha=("prob", "mean"), real=("y", "mean"), filas=("y", "size"))

    coef = pd.DataFrame({"variable": VARIABLES, "coeficiente": modelo.coef_[0]})
    coef["odds_ratio"] = np.exp(coef["coeficiente"])
    coef["etiqueta"] = coef["variable"].map(ETIQUETAS)
    coef = coef.sort_values("odds_ratio", ascending=False).reset_index(drop=True)

    return {
        "panel": panel,
        "semana_prediccion": semana_pred,
        "cortes": c,
        "maquinas": list(top),
        "busqueda": busqueda,
        "C": mejor_C,
        "evaluacion": evaluacion,
        "tasa_base": tasa,
        "tasa_prueba": float(y.mean()),
        "curvas": curvas,
        "confusion": confusion,
        "por_k": por_k,
        "calibracion": calibracion,
        "coeficientes": coef,
        "n": {"filas": int(len(panel[panel["conjunto"] != "Predicción"])), "maquinas": len(top),
              "semanas": int(panel.loc[panel["conjunto"] != "Predicción", "semana"].nunique()),
              "paros_prueba": int(y.sum())},
    }


def lista_semana(r: dict, semana: pd.Timestamp, k: int = 10) -> pd.DataFrame:
    """Las k máquinas con mayor probabilidad de paro largo en una semana."""
    p = r["panel"]
    s = p[p["semana"] == semana].sort_values("probabilidad", ascending=False).head(k)
    return s
