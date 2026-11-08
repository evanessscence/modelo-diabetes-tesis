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

- **Interpretación B (confirmada por el equipo):** para descartar AR bastan glucemia en ayunas < 100 mg/dL y HbA1c < 5.6 %; **si existe PTOG, también debe ser < 140 mg/dL**. La ausencia de PTOG no impide asignar MR o BR.
- **Regla de PTOG:** la PTOG no es variable del modelo. Si el laboratorio la reporta y es ≥ 140 mg/dL, el criterio clínico es AR y el piso de seguridad (sección 7) eleva `categoria_final` a AR. La regla solo eleva la categoría, nunca la baja.

## 3. Presentación en el reporte

- **Dato principal:** `categoria_final`.
- **Cuando el piso de seguridad eleva la categoría** (`regla_aplicada` no es null), se muestra también el motivo, por ejemplo "Riesgo alto por PTOG 2 h ≥ 140 mg/dL" o "Riesgo medio por colesterol total > 200 mg/dL".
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

## 7. Piso de seguridad clínico en la API

**Decisión del equipo,** fundamentada en dos razones:
- los criterios de la especialista, que ella adaptó para dar mayor sensibilidad;
- el principio de que **la herramienta no debe subestimar el riesgo**.

**Motivo.** Las pruebas de punta a punta (`docs/v2/PRUEBAS_E2E_V2.md`) mostraron que el Random Forest no reproduce exactamente algunos umbrales. Por ejemplo, estimó BR con colesterol total 201 mg/dL o insulina 10.01 µU/mL, cuando la regla da MR.

**Cómo funciona** (`api/v2/predictor.py`, `apply_safety_floor`):
1. La API calcula `categoria_criterio_clinico` con la regla de la especialista (Tabla 1, Interpretación B, nueve variables y PTOG si existe; `src/data_loader.py`, `clinical_rule_v2`).
2. `categoria_final` = la categoría de mayor riesgo entre `categoria_modelo` y `categoria_criterio_clinico` (AR > MR > BR).
3. **Si la regla eleva la categoría:**
   - `regla_aplicada` lista, separados por coma, los criterios que la elevaron. Los nombres posibles son `glucemia_mayor_igual_100`, `hba1c_mayor_igual_5_6`, `ptog_mayor_140` (criterio ≥ 140), `insulina_mayor_10`, `colesterol_total_mayor_200`, `hdl_menor_50`, `ldl_mayor_70` y `trigliceridos_mayor_150`.
   - `advertencias` incluye: "Valor cercano a un umbral clínico; la estimación del modelo y el criterio clínico difieren…". Para PTOG el mensaje indica que es un criterio que el modelo no recibe.
4. **Si el modelo da más riesgo que la regla:** se conserva la categoría del modelo, `regla_aplicada` = null y se agrega una advertencia. **Nunca se baja la categoría del modelo.**
5. **Cambio respecto de la versión anterior:** `regla_aplicada` ya no se informa cuando el modelo ya había estimado la misma categoría (por ejemplo, modelo AR con PTOG ≥ 140). Solo indica criterios que efectivamente elevaron la categoría.

**Activación medida:**

| Conjunto | Registros | Piso activado (eleva) | Criterios | Modelo por encima de la regla | Concordantes |
|---|---|---|---|---|---|
| Prueba NHANES v2 | 1,976 | 24 (1.2 %): 23 MR→AR y 1 BR→AR | todos `ptog_mayor_140` | 0 | 1,952 |
| Validación externa Sonoimagen | 33 estimados | 3 (9 %): 3 MR→AR | todos `ptog_mayor_140` | 0 | 30 |

En NHANES el piso solo se activa por PTOG, porque el modelo coincide con la regla en las nueve variables para esos datos. Las activaciones por umbral aparecen en valores de borde (casos de límite de las pruebas de punta a punta).

**Consecuencia sobre el modelo:** el piso garantiza que `categoria_final` nunca quede por debajo del criterio clínico. Donde el modelo es más conservador que la regla, la estimación queda por encima de ella; en los casos de límite ocurre con glucemia 99.9, HbA1c 5.59 y triglicéridos 150.

## 8. Insulina en ayunas: se mantiene obligatoria

**Decisión del equipo:** las 9 variables siguen siendo obligatorias, incluida la insulina en ayunas. El modelo se entrenó con ellas y no se imputan valores (ver el hallazgo de v1 en `RESULTADOS_V2.md`, sección 1).

**Comportamiento en la integración con Laravel:**
- Si falta cualquiera de las 9 obligatorias, el sistema **no llama a la API**. Muestra «Estimación no disponible» junto con la **lista de exámenes faltantes**, por ejemplo "Falta: insulina en ayunas, colesterol HDL".
- No se genera ninguna categoría por defecto; en particular, nunca se muestra riesgo bajo por falta de datos.
- Corresponde a RF-02, RN-01 y RN-06 de la tesis.
- La API, por su parte, responde 422 e identifica el campo si recibe una solicitud incompleta.

**Limitación y recomendación:**
- En la validación externa, la insulina faltó en 99 de 144 pacientes de Clínica Sonoimagen, y por eso solo se pudieron estimar 33.
- Si el laboratorio de la UAM no solicita insulina en ayunas de rutina, la mayoría de los pacientes quedará sin estimación.
- **Recomendación:** incluir la **insulina en ayunas en el panel de tamizaje** junto con glucemia, HbA1c y perfil lipídico.

**Trabajo futuro:**
- Entrenar y validar un **modelo sin insulina**, con 8 variables y su propia etiqueta. Los criterios MR sin insulina deben definirse metodológicamente.
- Evaluarlo con la misma metodología (partición, CV, prueba única, piso de seguridad) antes de ofrecerlo como alternativa cuando falte la insulina.
- No se implementa en esta versión.
