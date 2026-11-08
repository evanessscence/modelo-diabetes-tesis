# Validación externa de la API v2: Clínica Sonoimagen

**Ejecución:**
- **Script:** `scripts/validacion_externa_v2.py`.
- **Servidor y cliente:** uvicorn real y cliente HTTP.
- **Resultados agregados:** `results/v2/validacion_externa/resumen_validacion_externa.json`.
- **Fecha:** 2026-11-07.

**Datos:**
- **Fuente:** 144 pacientes de Clínica Sonoimagen (Nueva Segovia), con la clasificación de la especialista: 126 AR, 12 MR y 6 BR.
- **Archivo de origen:** `~/Desktop/claude code practice/DATASET PACIENTES CLASIFICADOS.xlsx`. Coincide con la descripción de la tesis (144 registros, 126 / 12 / 6, columna `ID`, sin nombres).
- **Copia para el análisis:** se convirtió a `data/private/sonoimagen_144.csv`.
- **Privacidad:** el archivo y los resultados con valores individuales (`results/v2/validacion_externa/privado/`) están en `.gitignore` y **no se versionan**. No se corrigió ningún dato.

## 1. Disponibilidad de variables

| Variable obligatoria | Pacientes con dato | Pacientes sin dato |
|---|---|---|
| Edad, sexo, glucemia en ayunas | 144 | 0 |
| HbA1c | 140 | 4 |
| Insulina en ayunas | 45 | **99** |
| Colesterol total | 137 | 7 |
| HDL | 105 | 39 |
| LDL | 105* | 39 |
| Triglicéridos | 139 | 5 |

\* Un valor de LDL registrado como "-" se trató como ausente.

**Resultado:** 33 de 144 pacientes (23 %) cumplen las 9 obligatorias; **111 no pudieron estimarse.**
- La causa principal es la **insulina en ayunas**: es la única variable faltante en 54 pacientes, y falta en 99 en total.
- Le siguen HDL y LDL (39 cada uno).
- Las combinaciones completas de variables faltantes están en el resumen JSON.
- La PTOG está en 32 pacientes; la glucosa al azar (28) no la usa el modelo.

**Problemas de calidad en el archivo** (reportados, no corregidos):
- Un paciente tiene HbA1c = 81 %, un valor imposible y probablemente 8.1 mal digitado. La API lo rechazaría con 422 por el límite técnico, pero ese paciente no tiene las 9 obligatorias.
- HDL > LDL en 48 de 89 pacientes con ambos valores, algo poco habitual en adultos. Puede indicar columnas intercambiadas en parte de las filas; ver el análisis de sensibilidad (sección 3).

## 2. Resultados con los 33 pacientes estimables

La clasificación de la especialista en este subgrupo es 22 AR, 7 MR y 4 BR. Ninguna solicitud fue rechazada por la API y ninguna generó advertencia de extrapolación. La regla de PTOG ≥ 140 se aplicó en 10 pacientes: en 3 elevó MR a AR y en 7 el modelo ya daba AR.

**`categoria_final` de la API frente a la especialista** (filas = especialista; columnas = API)

| | AR | MR | BR |
|---|---|---|---|
| **AR** | 22 | 0 | 0 |
| **MR** | 0 | 7 | 0 |
| **BR** | 0 | 1 | 3 |

| Clase | Sensibilidad | Aciertos |
|---|---|---|
| AR | 1.00 | 22 de 22 |
| MR | 1.00 | 7 de 7 |
| BR | 0.75 | 3 de 4 |

**Concordancia total:** 32 de 33 (97.0 %).

**Separación entre error del modelo y diferencia de criterio**

| Comparación | Concordancia |
|---|---|
| API (`categoria_final`) frente a la regla v2 | **33 / 33 (100 %)**: el modelo no cometió errores |
| Regla v2 frente a la especialista | 32 / 33 (97.0 %): la misma matriz que la API |

**La única discordancia es una diferencia de criterio, no un error del modelo.**
- El paciente es hombre, con HDL entre 40 y 50 mg/dL y ningún otro criterio de MR.
- La regla v2 (HDL < 50 para ambos sexos, Tabla 1) lo clasifica MR; la especialista, BR.
- Es coherente con que la especialista aplique el punto de corte por sexo del MINSA (Normativa 157: HDL < 40 en hombres, < 50 en mujeres). Con un solo caso no puede confirmarse.

## 3. Análisis de sensibilidad: HDL y LDL intercambiados

Si se intercambian HDL y LDL en todos los pacientes, la concordancia de la regla con la especialista **baja** a 31 / 33 (sensibilidad BR 0.50). La hipótesis de columnas intercambiadas en todo el archivo no se sostiene. Que HDL > LDL en la mayoría de las filas sigue sin explicación y debe verificarse con la fuente.

## 4. Limitaciones

- **Pocos pacientes:** son 33, concentrados en AR, con solo 4 BR. Los resultados son descriptivos; los intervalos de confianza serían muy amplios.
- **Sesgo de selección:** los pacientes estimables son los que tenían insulina y perfil lipídico completo, y pueden no representar a los 144.
- **Validez del 100 %:** la concordancia API–regla confirma que el modelo reproduce la regla en estos pacientes. No es evidencia de validez clínica.
- **Uso esperado en el laboratorio UAM:** si la insulina en ayunas no se solicita de rutina, la mayoría de los pacientes no tendrá estimación, porque la API exige las 9 variables.
