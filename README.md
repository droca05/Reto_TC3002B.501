# Reto

## Responsables

- `app.py` - Tadeo
- `pages/1_Modelo_A.py` — Adrian
- `pages/2_Modelo_B.py` — Jesus
- `pages/3_Modelo_C.py` — Diego

## Cómo correrlo

```bash
pip install -r requirements.txt
streamlit run app.py
```

Después sube el Excel de órdenes de trabajo de Maximo en la página principal. La primera vez tarda alrededor de un minuto mientras se entrenan los modelos; después queda en caché.

## Estructura

- `app.py`: página principal (carga del Excel, hallazgos, resumen de los 3 modelos y recomendaciones).
- `pages/1_Modelo_A.py` + `utils/riesgo_semanal.py`: Modelo 1, riesgo semanal (regresión logística).
- `pages/2_Modelo_B.py` + `utils/segmentacion.py`: Modelo 2, segmentación de máquinas (K-means + DBSCAN).
- `pages/3_Modelo_C.py` + `utils/paros_largos.py`: Modelo 3, paros largos (Random Forest con el texto del técnico).
- `utils/limpieza.py`, `utils/estado.py`, `utils/pagina_principal.py`: limpieza y datos compartidos.
- `utils/resumen_general.py`: hallazgos y recomendaciones de la página principal.
