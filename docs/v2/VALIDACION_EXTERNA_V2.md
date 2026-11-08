# Validación externa de la API v2: Clínica Sonoimagen

**Ejecución:**
- **Script:** `scripts/validacion_externa_v2.py`.
- **Servidor y cliente:** uvicorn real y cliente HTTP.
- **API:** con el piso de seguridad clínico (`DECISIONES_V2.md`, sección 7).
- **Resultados agregados:** `results/v2/validacion_externa/resumen_validacion_externa.json`.
- **Fecha:** 2026-11-07.

**Datos:**
- **Fuente:** 144 pacientes de Clínica Sonoimagen (Nueva Segovia), con la clasificación de la especialista: 126 AR, 12 MR y 6 BR.
- **Archivo de origen:** `~/Desktop/claude code practice/DATASET PACIENTES CLASIFICADOS.xlsx`. El equipo lo confirmó como **archivo oficial** de Clínica Sonoimagen.
- **Copia para el análisis:** `data/private/sonoimagen_144.csv`.
- **Privacidad:** el archivo y los resultados con valores individuales (`results/v2/validacion_externa/privado/`) están en `.gitignore` y **no se versionan**.
- **Intervalos:** IC 95 % de **Wilson**, adecuados para muestras pequeñas y proporciones cercanas a 0 o 1.

## 1. Pacientes excluidos por calidad de datos (sin corregir valores)

| Motivo | Pacientes | Clasificación de la especialista |
|---|---|---|
| HbA1c = 81 %, fuera del límite técnico [2.5, 20] %: valor imposible, probablemente mal digitado | 1 | AR |
| LDL registrado como "-" (no numérico) | 1 | AR |

- **Tratamiento:** se excluyen con esta nota y **no se corrige ningún valor**. Sus identificadores están solo en la carpeta privada.
- **Efecto:** ninguno de los dos tenía las 9 obligatorias, así que la exclusión no cambia los resultados de la sección 3.

**Pacientes analizados:** 142, clasificados por la especialista como 124 AR, 12 MR y 6 BR.

## 2. Disponibilidad de variables

| Variable obligatoria | Sin dato (de 142) |
|---|---|
| Edad, sexo, glucemia en ayunas | 0 |
| HbA1c | 4 |
| **Insulina en ayunas** | **98** |
| Colesterol total | 7 |
| HDL | 38 |
| LDL | 38 |
| Triglicéridos | 5 |

**Resultado:** **33 de 142 pacientes** tienen las 9 obligatorias y se estimaron. Los otros **109 no pudieron estimarse** por variables faltantes.
- La insulina es la única variable faltante en 54 pacientes.
- Las combinaciones completas de variables faltantes están en el resumen JSON.

## 3. Resultados con los 33 pacientes estimados

La clasificación de la especialista en este subgrupo es 22 AR, 7 MR y 4 BR. Ninguna solicitud fue rechazada y ninguna tuvo advertencia de extrapolación.

**`categoria_final` (con piso) frente a la especialista** (filas = especialista; columnas = API)

| | AR | MR | BR |
|---|---|---|---|
| **AR** | 22 | 0 | 0 |
| **MR** | 0 | 7 | 0 |
| **BR** | 0 | 1 | 3 |

| Medida | Valor | IC 95 % (Wilson) |
|---|---|---|
| Concordancia | 32/33 = 0.970 | [0.847, 0.995] |
| Sensibilidad AR | 22/22 = 1.00 | [0.851, 1.000] |
| Sensibilidad MR | 7/7 = 1.00 | [0.646, 1.000] |
| Sensibilidad BR | 3/4 = 0.75 | [0.301, 0.954] |

**Piso de seguridad**
- **Activaciones:** 3 de 33 (9 %), todas por `ptog_mayor_140` (MR → AR). Las 3 son pacientes que la especialista clasificó AR.
- **Concordancia con la regla:** en los otros 30, la categoría del modelo coincide con la regla, y en ningún caso el modelo quedó por encima de ella.
- **Sin el piso:** `categoria_modelo` sola coincide con la especialista en 29/33 (0.879; IC [0.727, 0.952]), y la sensibilidad AR baja a 19/22 (0.864; IC [0.667, 0.953]).

**Separación entre error del modelo y diferencia de criterio**

| Comparación | Concordancia |
|---|---|
| `categoria_final` frente a la regla v2 | 33/33 (IC [0.896, 1.000]): ningún error del modelo con piso |
| Regla v2 frente a la especialista | 32/33: la misma matriz que la API |

**La única discordancia es una posible diferencia de criterio (se documenta, la regla no cambia).**
- El paciente es un hombre con HDL entre 40 y 50 mg/dL y ningún otro criterio de MR.
- La regla del proyecto (Tabla 1: HDL < 50 para ambos sexos) lo clasifica MR; la especialista, BR.
- Es coherente con el **corte de HDL por sexo del MINSA** (Normativa 157: < 40 mg/dL en hombres, < 50 en mujeres). Con un solo caso no puede confirmarse.

## 4. Análisis de sensibilidad: HDL y LDL intercambiados

Si se intercambian HDL y LDL en todos los pacientes, la concordancia de la regla con la especialista baja a 31/33 (0.939; IC [0.804, 0.983]; sensibilidad BR 2/4). La hipótesis de columnas intercambiadas en todo el archivo no se sostiene.

## 5. Limitaciones

1. **Falta de insulina en ayunas:** falta en **99 de 144** pacientes del archivo (98 de los 142 analizados). Es la principal causa de que solo se pudieran estimar 33. La insulina se mantiene obligatoria (`DECISIONES_V2.md`, sección 8): sin ella, Laravel mostrará «Estimación no disponible» con la lista de exámenes faltantes. **Se recomienda incluir la insulina en ayunas en el panel de tamizaje.** Un modelo sin insulina queda como trabajo futuro.
2. **HDL > LDL en 48 de 89 pacientes** con ambos valores (archivo completo). Es poco habitual en adultos y no se explica por un intercambio total de columnas (sección 4). Podría haber errores de registro en parte de las filas; debe verificarse con la fuente.
3. **Pocos pacientes y muy desbalanceados:** son 33, con solo 4 BR, y los intervalos son amplios. Por ejemplo, la sensibilidad BR va de 0.30 a 0.95. Los resultados son descriptivos.
4. **Sesgo de selección:** los pacientes estimables son los que tenían insulina y perfil lipídico completo, y pueden no representar a los 144.
5. **Validez de la concordancia 33/33:** confirma que la API reproduce la regla del proyecto en estos pacientes. No es evidencia de validez clínica.

## 6. Entorno de análisis y preparación privada desde el Excel

`environment.yml` es la especificación de API; no incluye lectura de Excel ni
generación de figuras. Para estas tareas se utiliza **otro entorno**, definido
en `environment-analisis.yml`, con las mismas versiones del modelo y, además,
`openpyxl`, `matplotlib` y `seaborn`. No instalar estos paquetes ni ejecutar una
actualización del entorno `tesis-diabetes` para preparar los datos.

Desde la raíz del repositorio, crear el entorno de análisis por separado si
todavía no existe (este paso no modifica `tesis-diabetes`):

```bash
conda env create -f environment-analisis.yml
```

La siguiente conversión lee **Sheet1** del Excel oficial y conserva sus
encabezados, valores y celdas vacías. No convierte valores no numéricos a NaN,
no imputa, no corrige y no excluye filas: esos casos deben seguir siendo
detectables por el análisis de calidad. Solo selecciona las columnas del
esquema de validación, sin exportar posibles columnas personales adicionales.
El destino es un CSV UTF-8 separado por punto y coma dentro de la carpeta
privada ignorada por Git. Si ya existe, el comando falla para no sobrescribirlo.

```bash
conda run --no-capture-output -n labdiabetes-analisis python -B - <<'PY'
from pathlib import Path

import pandas as pd

from scripts.validacion_externa_v2 import COLUMNAS

origen = Path.home() / "Desktop/claude code practice/DATASET PACIENTES CLASIFICADOS.xlsx"
destino = Path("data/private/sonoimagen_144.csv")
if destino.exists():
    raise FileExistsError("El CSV privado ya existe; conservarlo y revisar su procedencia")
datos = pd.read_excel(
    origen, sheet_name="Sheet1", engine="openpyxl",
    dtype=object, keep_default_na=False,
)
columnas = ["ID", *COLUMNAS]
faltantes = [columna for columna in columnas if columna not in datos.columns]
if faltantes:
    raise ValueError(f"Faltan encabezados requeridos: {faltantes}")
destino.parent.mkdir(parents=True, exist_ok=True)
with destino.open("x", encoding="utf-8", newline="") as archivo:
    datos.loc[:, columnas].to_csv(archivo, sep=";", index=False, lineterminator="\n")
print("CSV privado generado; no se muestran registros ni se agregan a Git")
PY
```

Comprobar que la ruta está excluida, sin imprimir el contenido:

```bash
git check-ignore data/private/sonoimagen_144.csv
```

Para una ejecución expresamente autorizada de la validación externa:

```bash
conda run --no-capture-output -n labdiabetes-analisis python -B -m scripts.validacion_externa_v2 data/private/sonoimagen_144.csv
```

Este último comando inicia una API local, procesa el CSV y vuelve a escribir
los reportes agregados y privados. **No ejecutarlo para consultar los resultados
existentes**; conservar primero las evidencias originales si se autoriza una
nueva ejecución. Ni el Excel, ni el CSV, ni los resultados individuales deben
incluirse en commits. Esta documentación no contiene registros de pacientes.
