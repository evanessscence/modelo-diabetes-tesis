# Decisiones cerradas de la versión 2

**Fecha:** 2026-11-07.

**Contexto:** no habrá reunión con la especialista. Las decisiones que quedaban pendientes se cierran como **decisión del equipo fundamentada en ADA 2026 y en los criterios de la especialista** (comunicación personal, 29 de septiembre de 2026; Tabla 1 de la tesis).

## 1. Umbrales de clasificación: se mantienen todos

| Categoría | Criterio |
|---|---|
| AR | Glucemia en ayunas ≥ 100 mg/dL, HbA1c ≥ 5.6 % o PTOG 2 h ≥ 140 mg/dL |
| MR | Sin criterio AR y con insulina > 10 µU/mL, colesterol total > 200 mg/dL, HDL < 50 mg/dL, LDL > 70 mg/dL o triglicéridos > 150 mg/dL |
| BR | Ningún criterio AR ni MR |

**Fundamento:** la especialista adaptó los límites para dar **mayor sensibilidad** al tamizaje.
- Glucemia ≥ 100 coincide con el inicio del rango de prediabetes de la ADA 2026.
- HbA1c ≥ 5.6 queda una décima por debajo del 5.7 % de la ADA.
- LDL > 70 es más estricto que las referencias de la ALAD y el MINSA.

Son criterios de tamizaje del proyecto, no criterios diagnósticos.

## 2. Interpretación B y regla PTOG ≥ 140 → AR: se mantienen

- **Interpretación B:** para descartar AR bastan glucemia y HbA1c normales; si existe PTOG, también debe ser < 140. La ausencia de PTOG no impide asignar MR o BR.
- **Regla de PTOG:** la PTOG no es variable del modelo. Si el laboratorio la reporta y es ≥ 140 mg/dL, `categoria_final` = AR por regla clínica de la especialista. La regla solo eleva la categoría, nunca la baja.

## 3. Presentación en el reporte

- **Dato principal:** `categoria_final`.
- **Cuando se aplica la regla de PTOG** (`regla_aplicada = "ptog_mayor_140"`), se muestra también el motivo, por ejemplo "Riesgo alto por PTOG 2 h ≥ 140 mg/dL".
- **Dato secundario:** `categoria_modelo`, la estimación del modelo con las 9 variables.
- **Siempre visible:** la leyenda «Estimación de riesgo; no constituye un diagnóstico».

## 4. Modelo: Random Forest

- **Elección:** se selecciona Random Forest (`v2-random_forest`) por tener el mayor F1 macro en la validación cruzada de entrenamiento (0.999). El criterio se fijó en `configs/v2/api_model.json` **antes** de evaluar la prueba.
- **Alternativa documentada:** SVM (F1 macro en prueba 0.921). Su score es más graduado; ver `docs/v2/COMPARACION_RF_SVM.md`.
- **Limitación:** el Random Forest reproduce la regla de etiquetado. Su desempeño perfecto mide fidelidad a la clasificación de la especialista, no capacidad predictiva clínica.

## 5. Autenticación: fuera del alcance

- La API v2 no implementa credenciales, así que no devuelve 401 ni 403.
- Los casos API06 y API07 de la Tabla 9 quedan fuera del alcance.
- El servicio debe ejecutarse en una red restringida (loopback o red interna), y la autorización de usuarios sigue a cargo de Laravel.

## 6. Límites técnicos de plausibilidad de la API (decisión técnica del equipo)

Los límites **no son criterios clínicos**. Solo rechazan datos imposibles o mal digitados (HTTP 422) y son distintos de los umbrales de clasificación. Se verificó que contienen todos los valores observados en NHANES 2013–2023 (22,142 registros; prueba automática `test_technical_limits_contain_all_nhanes_values`).

| Variable | Límite técnico | Mín.–máx. en NHANES | Rango de entrenamiento v2 (advertencia) |
|---|---|---|---|
| Edad (años) | 18–120 | 18–80 | 18–80 |
| Glucemia en ayunas (mg/dL) | 20–1000 | 47–454 | 47–454 |
| HbA1c (%) | **2.5**–20 | 2.8–17.1 | 2.8–16.5 |
| Insulina en ayunas (µU/mL) | **0.1**–500 | 0.14–256.88 | 0.14–256.88 |
| Colesterol total (mg/dL) | 50–1000 | 63–545 | 69–463 |
| HDL (mg/dL) | 5–250 | 6–226 | 6–226 |
| LDL (mg/dL) | 10–500 | 14–375 | 14–375 |
| Triglicéridos (mg/dL) | 10–5000 | 10–2684 | 15–399 |
| PTOG 2 h (mg/dL) | 20–1000 | 35–604 | 36–542 |

- **Ajustes a la propuesta inicial:**
  - HbA1c bajó de 3 a 2.5 %, porque NHANES contiene 2.8 %.
  - Insulina bajó de 0.5 a 0.1 µU/mL, porque NHANES contiene 0.14.
- **Advertencia de extrapolación:** un valor dentro del límite técnico pero fuera del rango de entrenamiento se acepta y la respuesta incluye la advertencia. Por ejemplo, triglicéridos > 399: el conjunto completo de NHANES solo trae LDL calculado cuando TG < 400.
