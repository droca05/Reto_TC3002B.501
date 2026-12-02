"""Modelo 2: segmentación de máquinas por su historial de fallas (K-means + DBSCAN).

Misma lógica que el notebook modelo_segmentacion.ipynb (Jesús Cedillo):
  * Tabla por máquina con 6 variables de comportamiento.
  * log(1 + x) a conteos y horas, luego estandarizado.
  * K-means con k = 6, nombres por reglas sobre las medianas de cada grupo.
  * DBSCAN (min_samples = 5, eps = percentil 90 de la distancia al 5.º vecino) para detectar atípicas.
  * Validación por máquinas (75/25, 20 repeticiones) y en el tiempo (corte 2026-07-01).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

VENTANA_REFALLA_DIAS = 7
K = 6
MIN_SAMPLES = 5
CORTE = pd.Timestamp("2026-07-01")

VARIABLES = ["emergencias", "correctivos", "pct_emergencias",
             "horas_paro_total", "mediana_paro_por_em", "pct_refalla_7d"]
CON_LOG = ["emergencias", "correctivos", "horas_paro_total", "mediana_paro_por_em"]

ETIQUETAS = {
    "emergencias": "Emergencias (EM)",
    "correctivos": "Correctivos (CM)",
    "pct_emergencias": "% de emergencias",
    "horas_paro_total": "Horas de paro totales",
    "mediana_paro_por_em": "Mediana de paro por EM (h)",
    "pct_refalla_7d": "% de re-falla en 7 días",
}

NOMBRES_ORDEN = ["Críticas crónicas", "Frecuentes moderadas", "Pocas pero largas",
                 "Atendidas con correctivo", "Fallas esporádicas sin correctivo", "Sanas"]
COLOR_NOMBRE = dict(zip(NOMBRES_ORDEN, ["#e0552a", "#d9a300", "#e87ba4", "#2a78d6", "#1baf7a", "#008300"]))
GRIS = "#b5b3ad"

ESTRATEGIA = {
    "Críticas crónicas": ("Prioridad máxima: análisis de causa raíz y verificación después de cada reparación.",
                          "Fallan muchísimo (~21 EM y ~21 CM cada una) y la mayoría de sus EM re-falla en una "
                          "semana. Sobre todo corazoneras de CORE y hornos de SRC."),
    "Frecuentes moderadas": ("Vigilarlas con el modelo de riesgo: son las siguientes en volverse críticas.",
                             "~5 EM; 1 de cada 3 re-falla. Principalmente PREM y CAST."),
    "Pocas pero largas": ("Refacciones listas y respuesta rápida; empezar a incluirlas en los correctivos.",
                          "~2 EM con los paros más largos y ningún correctivo."),
    "Atendidas con correctivo": ("Mantener el plan actual.",
                                 "1 EM y ~3 CM; muchos hornos de HT y MELT."),
    "Fallas esporádicas sin correctivo": ("Prioridad baja; solo vigilar.",
                                          "1 EM y ningún correctivo."),
    "Sanas": ("Mantener el plan o reducir correctivos para liberar recursos.",
              "Solo correctivos, nunca han tenido emergencias."),
}


def color_de(nombre: str) -> str:
    return COLOR_NOMBRE.get(nombre, GRIS)


# ----------------------------------------------------------------------------- datos de entrada
def ordenes_con_maquina(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna(subset=["assetnum", "fecha"]).sort_values(["assetnum", "fecha"])


def tabla_maquinas(d: pd.DataFrame) -> pd.DataFrame:
    """Una fila por máquina con las 6 variables del modelo (+ área, planta, tipo para describir)."""
    d = d.sort_values(["assetnum", "fecha"])
    em = d[d["worktype"] == "EM"].copy()
    em["dias_a_sig_em"] = em.groupby("assetnum")["fecha"].shift(-1).sub(em["fecha"]).dt.total_seconds() / 86400
    em["refalla"] = em["dias_a_sig_em"] <= VENTANA_REFALLA_DIAS

    moda = lambda s: s.mode().iat[0] if s.notna().any() else None  # noqa: E731
    maq = d.groupby("assetnum").agg(
        area=("area", moda),
        planta=("planta", moda),
        tipo_maquina=("tipo_maquina", "first"),
        emergencias=("worktype", lambda s: int((s == "EM").sum())),
        correctivos=("worktype", lambda s: int((s == "CM").sum())),
    )
    total = maq["emergencias"] + maq["correctivos"]
    maq["pct_emergencias"] = (maq["emergencias"] / total.replace(0, np.nan)).fillna(0)
    maq = maq.join(em.groupby("assetnum").agg(
        horas_paro_total=("paro", "sum"),
        mediana_paro_por_em=("paro", "median"),
        pct_refalla_7d=("refalla", "mean"),
    ))
    cols = ["horas_paro_total", "mediana_paro_por_em", "pct_refalla_7d"]
    maq[cols] = maq[cols].fillna(0).astype(float)
    return maq


def preparar_X(maq: pd.DataFrame) -> pd.DataFrame:
    X = maq[VARIABLES].astype(float).copy()
    X[CON_LOG] = np.log1p(X[CON_LOG])
    return X


# ----------------------------------------------------------------------------- nombres
def nombrar_grupos(tabla: pd.DataFrame, col: str = "grupo") -> dict:
    """Asigna nombre a cada grupo con reglas sobre sus medianas (solo para k = 6)."""
    med = tabla.groupby(col)[["emergencias", "pct_emergencias", "mediana_paro_por_em"]].median()
    if len(med) != 6:
        return {g: f"Grupo {g}" for g in med.index}
    nombres, quedan = {}, list(med.index)

    def asigna(nombre, g):
        nombres[g] = nombre
        quedan.remove(g)

    asigna("Sanas", med.loc[quedan, "emergencias"].idxmin())
    asigna("Críticas crónicas", med.loc[quedan, "emergencias"].idxmax())
    asigna("Pocas pero largas", med.loc[quedan, "mediana_paro_por_em"].idxmax())
    asigna("Frecuentes moderadas", med.loc[quedan, "emergencias"].idxmax())
    asigna("Atendidas con correctivo", med.loc[quedan, "pct_emergencias"].idxmin())
    asigna("Fallas esporádicas sin correctivo", quedan[0])
    return nombres


def _top(s: pd.Series, n: int = 3) -> str:
    v = s.value_counts(normalize=True).head(n)
    return ", ".join(f"{k} ({p:.0%})" for k, p in v.items())


# ----------------------------------------------------------------------------- modelo completo
def entrenar(df: pd.DataFrame, k: int = K, rapido: bool = False) -> dict:
    """Corre todo el Modelo 2 sobre las órdenes preparadas. Regresa un diccionario de resultados."""
    d = ordenes_con_maquina(df)
    maq = tabla_maquinas(d)
    if len(maq) < max(k + 2, MIN_SAMPLES + 1):
        raise ValueError(f"Se necesitan al menos {max(k + 2, MIN_SAMPLES + 1)} máquinas con historial; "
                         f"el archivo tiene {len(maq)}.")
    X = preparar_X(maq)
    X_esc = StandardScaler().fit_transform(X)

    # --- Elegir k
    ks = list(range(2, min(9, len(maq))))
    eleccion = []
    for kk in ks:
        km = KMeans(n_clusters=kk, n_init=10 if rapido else 20, random_state=42).fit(X_esc)
        eleccion.append({"k": kk, "inercia": km.inertia_, "silueta": silhouette_score(X_esc, km.labels_)})
    eleccion = pd.DataFrame(eleccion)

    # --- K-means final
    kmeans = KMeans(n_clusters=k, n_init=50, random_state=42).fit(X_esc)
    maq["grupo"] = kmeans.labels_
    estabilidad = [adjusted_rand_score(kmeans.labels_,
                                       KMeans(n_clusters=k, n_init=10, random_state=s).fit(X_esc).labels_)
                   for s in range(10 if rapido else 20)]
    evaluacion = {
        "silueta": silhouette_score(X_esc, kmeans.labels_),
        "davies_bouldin": davies_bouldin_score(X_esc, kmeans.labels_),
        "calinski_harabasz": calinski_harabasz_score(X_esc, kmeans.labels_),
        "estabilidad": float(np.mean(estabilidad)),
    }
    nombres = nombrar_grupos(maq)
    maq["nombre_grupo"] = maq["grupo"].map(nombres)
    orden = [n for n in NOMBRES_ORDEN if n in set(maq["nombre_grupo"])] or sorted(maq["nombre_grupo"].unique())

    # --- Perfil de cada grupo
    g = maq.groupby("nombre_grupo")
    perfil = g.agg(
        maquinas=("emergencias", "size"),
        emergencias_mediana=("emergencias", "median"),
        correctivos_mediana=("correctivos", "median"),
        pct_em_mediana=("pct_emergencias", "median"),
        horas_paro_mediana=("horas_paro_total", "median"),
        paro_por_em_mediana=("mediana_paro_por_em", "median"),
        refalla_7d_mediana=("pct_refalla_7d", "median"),
        areas=("area", _top),
        tipos=("tipo_maquina", _top),
    )
    perfil["pct_em"] = g["emergencias"].sum() / max(maq["emergencias"].sum(), 1) * 100
    perfil["pct_paro"] = g["horas_paro_total"].sum() / max(maq["horas_paro_total"].sum(), 1e-9) * 100
    perfil["estrategia"] = [ESTRATEGIA.get(n, ("", ""))[0] for n in perfil.index]
    perfil = perfil.reindex(orden)

    # --- PCA (solo para visualizar)
    pca = PCA(n_components=2).fit(X_esc)
    P = pca.transform(X_esc)
    maq["pc1"], maq["pc2"] = P[:, 0], P[:, 1]
    centros = pd.DataFrame(pca.transform(kmeans.cluster_centers_), columns=["pc1", "pc2"])
    centros["nombre_grupo"] = [nombres[i] for i in range(k)]
    cargas = pd.DataFrame(pca.components_.T, index=VARIABLES, columns=["Componente 1", "Componente 2"])

    # --- DBSCAN
    dist = np.sort(NearestNeighbors(n_neighbors=MIN_SAMPLES).fit(X_esc).kneighbors(X_esc)[0][:, -1])
    eps = float(np.percentile(dist, 90))
    maq["grupo_dbscan"] = DBSCAN(eps=eps, min_samples=MIN_SAMPLES).fit(X_esc).labels_
    cruce = pd.crosstab(maq["nombre_grupo"], maq["grupo_dbscan"]).reindex(orden).fillna(0).astype(int)
    cruce.columns = ["Atípica (−1)" if c == -1 else f"DBSCAN {c}" for c in cruce.columns]

    # --- Validación con máquinas no vistas
    filas = []
    for semilla in range(10 if rapido else 20):
        idx_tr, idx_te = train_test_split(np.arange(len(X)), test_size=0.25, random_state=semilla)
        esc = StandardScaler().fit(X.iloc[idx_tr])
        X_tr, X_te = esc.transform(X.iloc[idx_tr]), esc.transform(X.iloc[idx_te])
        km_tr = KMeans(n_clusters=k, n_init=10 if rapido else 20, random_state=42).fit(X_tr)
        et = km_tr.predict(X_te)
        filas.append({
            "silueta entrenamiento": silhouette_score(X_tr, km_tr.labels_),
            "silueta prueba": silhouette_score(X_te, et) if len(set(et)) > 1 else np.nan,
            "Rand ajustado vs. modelo completo": adjusted_rand_score(kmeans.labels_[idx_te], et),
        })
    validacion = pd.DataFrame(filas)

    return {
        "ordenes": d, "maq": maq, "X_esc": X_esc, "eleccion": eleccion, "evaluacion": evaluacion,
        "nombres": nombres, "orden": orden, "perfil": perfil, "pca_var": pca.explained_variance_ratio_,
        "centros": centros, "cargas": cargas, "dist_kvecino": dist, "eps": eps, "cruce_dbscan": cruce,
        "validacion": validacion, "temporal": validacion_temporal(d, k),
    }


def validacion_temporal(d: pd.DataFrame, k: int = K, corte: pd.Timestamp = CORTE) -> dict | None:
    """Entrena con las órdenes antes del corte y revisa qué pasó después con esas máquinas."""
    antes_d, despues = d[d["fecha"] < corte], d[d["fecha"] >= corte]
    if antes_d.empty or despues.empty:
        return None
    antes = tabla_maquinas(antes_d)
    if len(antes) < k + 2:
        return None
    km = KMeans(n_clusters=k, n_init=50, random_state=42).fit(StandardScaler().fit_transform(preparar_X(antes)))
    antes["grupo"] = km.labels_
    antes["nombre_grupo"] = antes["grupo"].map(nombrar_grupos(antes))
    em_desp = despues[despues["worktype"] == "EM"].groupby("assetnum").agg(
        em_despues=("paro", "size"), paro_despues=("paro", "sum"))
    antes = antes.join(em_desp).fillna({"em_despues": 0, "paro_despues": 0})
    seg = antes.groupby("nombre_grupo").agg(
        maquinas=("emergencias", "size"),
        em_antes_mediana=("emergencias", "median"),
        paro_antes_mediana=("horas_paro_total", "median"),
        em_despues_promedio=("em_despues", "mean"),
        pct_maquinas_con_em_despues=("em_despues", lambda s: (s > 0).mean() * 100),
        paro_despues_promedio=("paro_despues", "mean"),
    )
    seg["pct_em_despues"] = antes.groupby("nombre_grupo")["em_despues"].sum() / max(antes["em_despues"].sum(), 1) * 100
    seg = seg.sort_values(["em_antes_mediana", "paro_antes_mediana"], ascending=False)
    return {
        "tabla": seg, "corte": corte, "ordenes_antes": len(antes_d), "ordenes_despues": len(despues),
        "maquinas_nuevas": int(despues.loc[~despues["assetnum"].isin(antes.index), "assetnum"].nunique()),
    }
