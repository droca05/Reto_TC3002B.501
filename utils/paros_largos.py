"""Modelo 3: predicción de paros largos a partir del diagnóstico del técnico (Diego).

Misma lógica que el notebook Modelo3_paros_largos.ipynb:
  * Muestra: emergencias (EM) con paro mayor a 0 h.
  * Variables: historial de la máquina con solo órdenes anteriores (EM en 30 días previos, días desde la
    orden anterior), hora y día del reporte, tipo / planta / área y, en la versión "con texto",
    los componentes que menciona el técnico (palabras clave) y la cantidad de palabras.
  * Separación por tiempo: ajuste ene–abr, validación may–jun (hiperparámetros), prueba jul–sep.
  * Regresión sobre log(paro) (mediana, lineal, árbol y Random Forest, con y sin texto).
  * Clasificación de paro largo (> 2 h) con Random Forest balanceado vs. regla de palabras clave.
"""
from __future__ import annotations

import unicodedata

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (average_precision_score, mean_absolute_error, mean_squared_error,
                             precision_recall_curve, r2_score, roc_auc_score, roc_curve)
from sklearn.tree import DecisionTreeRegressor

SEED = 0
UMBRAL_LARGO = 2.0                       # horas: un paro "largo" dura más de esto
INICIO_VALIDACION = pd.Timestamp("2026-05-01")
INICIO_PRUEBA = pd.Timestamp("2026-07-01")
MIN_POR_TIPO = 20                        # tipos con menos emergencias se agrupan en "OTRO"
TOP_K = 50

COMPONENTES = {
    "sensor": r"sensor|senal|cable|comunicacion|modulo",
    "rodamiento": r"rodamiento|balero|chumacera",
    "motor": r"\bmotor",
    "valvula": r"valvula",
    "piston": r"piston|cilindro",
    "fuga": r"fuga|manguera",
    "banda": r"\bbanda|cadena",
    "dano": r"\bdan[oa]|danad|desgaste|roto|rota\b|quebr",
    "cambio": r"cambi|reemplaz|sustitu",
    "ajuste": r"ajust|calibr|posicion",
    "limpieza": r"limpi",
}
NOMBRES = {"sensor": "Sensor / cable", "ajuste": "Ajuste / posición", "limpieza": "Limpieza",
           "fuga": "Fuga / manguera", "piston": "Pistón / cilindro", "valvula": "Válvula",
           "banda": "Banda / cadena", "cambio": "Cambio / reemplazo", "dano": "Daño / desgaste",
           "motor": "Motor", "rodamiento": "Rodamiento / balero"}
KW = ["kw_" + k for k in COMPONENTES]
REGLA = ["kw_rodamiento", "kw_motor", "kw_cambio", "kw_dano"]   # regla de palabras clave
NUMERICAS = ["em_30", "dias_ult", "hora", "dia"]

ETIQ = {"palabras": "Palabras en la descripción", "hora": "Hora del reporte", "dia": "Día de la semana",
        "em_30": "Emergencias en 30 días previos", "dias_ult": "Días desde la orden anterior"}
ETIQ.update({"kw_" + k: "Menciona " + v.lower() for k, v in NOMBRES.items()})

AZUL, NARANJA, GRIS = "#2a78d6", "#e0552a", "#9a9a9a"


def etiqueta(c: str) -> str:
    if c in ETIQ:
        return ETIQ[c]
    if c.startswith("area_"):
        return "Área " + c[5:]
    if c.startswith("planta_"):
        return "Planta " + c[7:]
    if c.startswith("tipo_"):
        return "Tipo: " + c[5:].capitalize()
    return c


# ----------------------------------------------------------------------------- variables
def normalizar(s) -> str:
    """Minúsculas y sin acentos (igual que en el notebook)."""
    s = unicodedata.normalize("NFKD", "" if pd.isna(s) else str(s).lower())
    return "".join(c for c in s if not unicodedata.combining(c))


def tipo_desde_descripcion(d) -> str:
    """Tipo de máquina: primera palabra de la descripción del activo (description1)."""
    if not isinstance(d, str) or not d.strip():
        return "SIN DATO"
    w = [x for x in d.upper().split() if x not in ("DE", "DEL")]
    if not w:
        return "SIN DATO"
    if w[0] == "CORE":
        return "CAJA DE CORAZON"
    if w[0] == "MAQUINA" and len(w) > 1:
        return w[1]
    return w[0]


def historial(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega a cada orden el historial de su máquina usando solo órdenes ANTERIORES.

    em_30: emergencias de la misma máquina en los 30 días previos.
    dias_ult: días desde la orden anterior de la máquina (tope 90).
    """
    d = df.dropna(subset=["fecha"]).sort_values("fecha", kind="stable").reset_index(drop=True)
    d["activo"] = d["assetnum"].astype("string").fillna("SIN_" + d["wonum"].astype(str))
    d["dias_ult"] = ((d["fecha"] - d.groupby("activo")["fecha"].shift(1)).dt.total_seconds() / 86400) \
        .clip(upper=90).fillna(90)
    em_30 = np.zeros(len(d), dtype=int)
    ventana = np.timedelta64(30, "D")
    for _, idx in d.groupby("activo").indices.items():
        t = d["fecha"].values[idx]
        acum = np.concatenate([[0], np.cumsum((d["worktype"].values[idx] == "EM").astype(int))])
        ini = np.searchsorted(t, t - ventana, side="left")
        em_30[idx] = acum[np.arange(len(idx))] - acum[ini]
    d["em_30"] = em_30
    return d


def agregar_texto(em: pd.DataFrame) -> pd.DataFrame:
    em["texto"] = em["longdescription_clean"].map(normalizar)
    for k, patron in COMPONENTES.items():
        em["kw_" + k] = em["texto"].str.contains(patron, regex=True).astype(int)
    em["palabras"] = em["texto"].str.split().str.len().fillna(0).astype(int)
    return em


def emergencias(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Muestra del modelo: EM con paro > 0, con todas sus variables. Regresa (em, fuente del tipo)."""
    d = historial(df)
    em = d[(d["worktype"] == "EM") & (d["paro"] > 0)].copy()
    em = agregar_texto(em)
    em["hora"] = em["fecha"].dt.hour
    em["dia"] = em["fecha"].dt.dayofweek

    if "description1" in em.columns and em["description1"].notna().mean() >= 0.5:
        em["tipo"] = em["description1"].map(tipo_desde_descripcion)
        fuente = "descripción del activo (pestaña «tiempo de paro»)"
    else:  # p. ej., se subió el archivo ya limpio: no trae description1
        em["tipo"] = em["tipo_maquina"].astype("string").fillna("SIN DATO")
        fuente = "prefijo del número de activo (el archivo no trae la descripción del activo)"
    frec = em["tipo"].value_counts()
    em["tipo"] = em["tipo"].where(em["tipo"].isin(frec[frec >= MIN_POR_TIPO].index), "OTRO")
    for c in ["planta", "area"]:
        em[c] = em[c].astype("string").replace("", pd.NA).fillna("SIN DATO")

    em["y_log"] = np.log(em["paro"])
    em["largo"] = (em["paro"] > UMBRAL_LARGO).astype(int)
    return em, fuente


def matrices(em: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """X sin texto y X con texto (variables categóricas en one-hot)."""
    cat = pd.get_dummies(em[["tipo", "planta", "area"]].astype(str), dtype=int)
    X_sin = pd.concat([em[NUMERICAS], cat], axis=1)
    X_con = pd.concat([X_sin, em[KW + ["palabras"]]], axis=1)
    return X_sin, X_con


def separar(em: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series, str]:
    """Ajuste / validación / prueba por tiempo. Si el archivo no cubre las fechas del notebook,
    se usan los cuantiles 55 % y 75 % de las fechas (misma proporción aproximada)."""
    f = em["fecha"]
    ajuste, valid, prueba = f < INICIO_VALIDACION, (f >= INICIO_VALIDACION) & (f < INICIO_PRUEBA), f >= INICIO_PRUEBA
    if min(ajuste.sum(), valid.sum(), prueba.sum()) >= 20:
        return ajuste, valid, prueba, "fijo"
    c1, c2 = f.quantile(0.55), f.quantile(0.75)
    return f < c1, (f >= c1) & (f < c2), f >= c2, "cuantiles"


# ----------------------------------------------------------------------------- modelo completo
def entrenar(df: pd.DataFrame) -> dict:
    """Corre todo el Modelo 3 sobre las órdenes preparadas. Regresa un diccionario de resultados."""
    em, fuente_tipo = emergencias(df)
    if len(em) < 100:
        raise ValueError(f"Se necesitan al menos 100 emergencias con paro; el archivo tiene {len(em)}.")
    X_sin, X_con = matrices(em)
    ajuste, valid, prueba, modo_corte = separar(em)
    ajuste_val = ajuste | valid
    y_log, horas, largo = em["y_log"], em["paro"], em["largo"]
    if largo[ajuste_val].nunique() < 2 or largo[prueba].nunique() < 2:
        raise ValueError("No hay paros largos y cortos tanto en entrenamiento como en prueba.")

    def evaluar(pred_log):
        real = horas[prueba].values
        pred_h = np.exp(pred_log)
        return {"MAE": mean_absolute_error(real, pred_h),
                "RMSE": float(np.sqrt(mean_squared_error(real, pred_h))),
                "R2_log": r2_score(y_log[prueba], pred_log)}

    # --- Regresión: elegir hiperparámetros con validación (may–jun)
    mejores, busqueda = {}, []
    for nombre, X in [("sin texto", X_sin), ("con texto", X_con)]:
        arboles, bosques = [], []
        for prof in [2, 3, 4, 5, 6]:
            for hoja in [10, 20, 40]:
                m = DecisionTreeRegressor(max_depth=prof, min_samples_leaf=hoja, random_state=SEED) \
                    .fit(X[ajuste], y_log[ajuste])
                mae = mean_absolute_error(horas[valid], np.exp(m.predict(X[valid])))
                arboles.append((mae, prof, hoja))
                busqueda.append({"variables": nombre, "modelo": "Árbol", "parámetros":
                                 f"profundidad={prof}, hoja={hoja}", "MAE validación": mae})
        for hoja in [5, 10, 20, 40]:
            for mf in [0.3, 0.6, 1.0]:
                m = RandomForestRegressor(400, min_samples_leaf=hoja, max_features=mf, random_state=SEED,
                                          n_jobs=-1).fit(X[ajuste], y_log[ajuste])
                mae = mean_absolute_error(horas[valid], np.exp(m.predict(X[valid])))
                bosques.append((mae, hoja, mf))
                busqueda.append({"variables": nombre, "modelo": "Random Forest", "parámetros":
                                 f"hoja={hoja}, max_features={mf}", "MAE validación": mae})
        mejores[nombre] = {"arbol": min(arboles), "rf": min(bosques)}

    # --- Reentrenar con ajuste + validación y evaluar una sola vez en prueba
    res, pred_prueba = {}, {}
    mediana = float(horas[ajuste_val].median())
    pred_prueba["Regla: siempre la mediana"] = np.full(int(prueba.sum()), np.log(mediana))
    lin = LinearRegression().fit(X_con[ajuste_val], y_log[ajuste_val])
    pred_prueba["Regresión lineal (con texto)"] = lin.predict(X_con[prueba])
    modelos_reg = {}
    for nombre, X in [("sin texto", X_sin), ("con texto", X_con)]:
        _, prof, hoja = mejores[nombre]["arbol"]
        a = DecisionTreeRegressor(max_depth=prof, min_samples_leaf=hoja, random_state=SEED) \
            .fit(X[ajuste_val], y_log[ajuste_val])
        pred_prueba[f"Árbol de regresión ({nombre})"] = a.predict(X[prueba])
        _, hoja, mf = mejores[nombre]["rf"]
        f = RandomForestRegressor(500, min_samples_leaf=hoja, max_features=mf, random_state=SEED,
                                  n_jobs=-1).fit(X[ajuste_val], y_log[ajuste_val])
        pred_prueba[f"Random Forest ({nombre})"] = f.predict(X[prueba])
        modelos_reg[nombre] = f
    for k, p in pred_prueba.items():
        res[k] = evaluar(p)
    regresion = pd.DataFrame(res).T

    # --- Clasificación: ¿paro largo (> 2 h)?
    y_real = largo[prueba].values
    clf = RandomForestClassifier(500, min_samples_leaf=10, class_weight="balanced", random_state=SEED,
                                 n_jobs=-1).fit(X_con[ajuste_val], largo[ajuste_val])
    clf_sin = RandomForestClassifier(500, min_samples_leaf=10, class_weight="balanced", random_state=SEED,
                                     n_jobs=-1).fit(X_sin[ajuste_val], largo[ajuste_val])
    p_con = clf.predict_proba(X_con[prueba])[:, 1]
    p_sin = clf_sin.predict_proba(X_sin[prueba])[:, 1]
    e = em[prueba]
    regla = e[REGLA].sum(axis=1).values.astype(float)

    def top_k(puntaje, k=TOP_K):
        k = min(k, len(puntaje))
        idx = np.argsort(-(puntaje + np.random.default_rng(SEED).uniform(0, 1e-6, len(puntaje))))[:k]
        return {"precision": float(y_real[idx].mean()), "detectados": int(y_real[idx].sum()),
                "pct_horas": float(e["paro"].values[idx].sum() / e["paro"].sum())}

    puntajes = {"Random Forest con texto": p_con, "Random Forest sin texto": p_sin,
                "Regla de palabras clave": regla}
    clasif, curvas = {}, {}
    for nombre, s in puntajes.items():
        clasif[nombre] = {"ROC AUC": roc_auc_score(y_real, s), "PR AUC": average_precision_score(y_real, s),
                          **{f"top{TOP_K} " + k: v for k, v in top_k(s).items()}}
        fpr, tpr, _ = roc_curve(y_real, s)
        pr, rc, _ = precision_recall_curve(y_real, s)
        curvas[nombre] = {"fpr": fpr, "tpr": tpr, "precision": pr, "recall": rc}
    clasificacion = pd.DataFrame(clasif).T

    # --- Importancia de variables (permutación con PR AUC, como en el notebook)
    pi = permutation_importance(clf, X_con[prueba], y_real, n_repeats=40, random_state=SEED,
                                scoring="average_precision", n_jobs=-1)
    importancia = pd.DataFrame({"variable": X_con.columns, "importancia": pi.importances_mean,
                                "desv": pi.importances_std})
    importancia["etiqueta"] = importancia["variable"].map(etiqueta)
    importancia["es_texto"] = importancia["variable"].isin(KW + ["palabras"])
    importancia = importancia.sort_values("importancia", ascending=False).reset_index(drop=True)

    # --- Paros largos por componente mencionado
    componentes = pd.DataFrame([{
        "componente": NOMBRES[k], "clave": k, "emergencias": int(em["kw_" + k].sum()),
        "pct_largos": float((em.loc[em["kw_" + k] == 1, "paro"] > UMBRAL_LARGO).mean() * 100)
        if em["kw_" + k].any() else np.nan,
        "mediana_paro": float(em.loc[em["kw_" + k] == 1, "paro"].median()) if em["kw_" + k].any() else np.nan,
    } for k in COMPONENTES]).sort_values("pct_largos", ascending=False)

    # --- Predicciones del periodo de prueba (para revisar orden por orden)
    em["conjunto"] = np.select([ajuste, valid, prueba], ["Ajuste", "Validación", "Prueba"], "")
    em["prob_largo"] = np.nan
    em["pred_horas"] = np.nan
    em.loc[prueba, "prob_largo"] = p_con
    em.loc[prueba, "pred_horas"] = np.exp(modelos_reg["con texto"].predict(X_con[prueba]))

    hist = historial(df)[["activo", "assetnum", "fecha", "worktype"]]
    return {
        "em": em, "fuente_tipo": fuente_tipo, "modo_corte": modo_corte,
        "cortes": {"ajuste": (em.loc[ajuste, "fecha"].min(), em.loc[ajuste, "fecha"].max()),
                   "validacion": (em.loc[valid, "fecha"].min(), em.loc[valid, "fecha"].max()),
                   "prueba": (em.loc[prueba, "fecha"].min(), em.loc[prueba, "fecha"].max())},
        "n": {"total": len(em), "ajuste": int(ajuste.sum()), "validacion": int(valid.sum()),
              "prueba": int(prueba.sum()), "largos_prueba": int(y_real.sum()),
              "largos_total": int(largo.sum())},
        "mediana": mediana, "tasa_sin_habilidad": float(y_real.mean()),
        "hiperparametros": mejores, "busqueda": pd.DataFrame(busqueda),
        "regresion": regresion, "clasificacion": clasificacion, "curvas": curvas,
        "importancia": importancia, "componentes": componentes,
        # para predecir una emergencia nueva
        "columnas": list(X_con.columns), "clf": clf, "reg": modelos_reg["con texto"], "historial": hist,
    }


# ----------------------------------------------------------------------------- predecir una EM nueva
def predecir(r: dict, assetnum: str, fecha: pd.Timestamp, texto: str) -> dict:
    """Predice horas de paro y probabilidad de paro largo para una emergencia nueva."""
    em, hist = r["em"], r["historial"]
    previas = hist[(hist["activo"] == assetnum) & (hist["fecha"] < fecha)]
    ultima = em[em["assetnum"] == assetnum].sort_values("fecha").tail(1)
    fila = pd.DataFrame([{
        "em_30": int(((previas["worktype"] == "EM") & (previas["fecha"] >= fecha - pd.Timedelta(days=30))).sum()),
        "dias_ult": min((fecha - previas["fecha"].max()).total_seconds() / 86400, 90) if len(previas) else 90,
        "hora": fecha.hour, "dia": fecha.dayofweek,
        "longdescription_clean": texto,
    }])
    fila = agregar_texto(fila)
    for c in ["tipo", "planta", "area"]:
        valor = ultima[c].iat[0] if len(ultima) else "SIN DATO"
        fila[f"{c}_{valor}"] = 1
    X = fila.reindex(columns=r["columnas"], fill_value=0)
    return {
        "horas": float(np.exp(r["reg"].predict(X)[0])),
        "prob_largo": float(r["clf"].predict_proba(X)[0, 1]),
        "em_30": int(fila["em_30"].iat[0]), "dias_ult": float(fila["dias_ult"].iat[0]),
        "componentes": [NOMBRES[k] for k in COMPONENTES if fila["kw_" + k].iat[0] == 1],
        "tipo": ultima["tipo"].iat[0] if len(ultima) else "SIN DATO",
    }
