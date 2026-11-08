# Revisión y alineación del frontend de simulación con API v2

## Alcance vigente

La entrega actual es la API v2 con un frontend de interfaces de simulación de
formularios, no la integración con Laravel. Laravel queda como integración
futura. Se conserva la metodología, el modelo, sus umbrales y la evaluación
documentados en `DECISIONES_V2.md` y `RESULTADOS_V2.md`.

Repositorio de interfaz: <https://github.com/evanessscence/interfaces-modelo-diabetes>.
Copia local de trabajo: `../interfaces-modelo-diabetes`, rama
`feature/formulario-api-v2`. No se han creado commits ni publicado cambios de
esta preparación.

## 1. Revisión del prototipo

El repositorio de interfaz contiene `index.html` y `logo-lab.png`. Utiliza HTML,
CSS y JavaScript nativos: no hay framework, package.json ni compilación. Su
formulario original permitía continuar con un único resultado de laboratorio
y mostraba siempre la categoría fija «Moderado», sin conexión HTTP.

Se conserva su disposición y navegación por pestañas. La vista previa pasa a
«Sin estimación»: no se inventa una predicción mientras la API no esté conectada.

## 2. Alineación de entrada

La fuente de referencia es `api/v2/schemas.py` y `API_CONTRACT_V2.md`. El módulo
del frontend `form-contract-v2.js` prepara exclusivamente los campos siguientes:

| Control HTML | Campo API | Unidad | Obligatorio | Límites técnicos |
|---|---|---|---|---|
| age | edad_anios | años enteros | Sí | 18–120 |
| gender | sexo | F / M | Sí | F / M |
| fastingGlucose | glucemia_ayuno_mg_dl | mg/dL | Sí | 20–1000 |
| hba1c | hba1c_porcentaje | % | Sí | 2.5–20 |
| insulin | insulina_ayuno_uU_ml | µU/mL | Sí | 0.1–500 |
| cholesterol | colesterol_total_mg_dl | mg/dL | Sí | 50–1000 |
| hdl | hdl_mg_dl | mg/dL | Sí | 5–250 |
| ldl | ldl_mg_dl | mg/dL | Sí | 10–500 |
| triglycerides | trigliceridos_mg_dl | mg/dL | Sí | 10–5000 |
| ptog2 | ptog_2h_mg_dl | mg/dL | No | 20–1000 cuando exista |

Las nueve obligatorias no admiten ausencia ni null. PTOG vacía se omite, sin
imputación, y la API admite también null. Los valores informados deben ser
finitos; edad debe ser entera. Estos límites son los técnicos del contrato, no
nuevos límites clínicos. La validación de servidor sigue siendo la autoridad
cuando se implemente la conexión.

Si faltan obligatorias, se muestra «Estimación no disponible» y una lista de
campos faltantes, incluso cuando estén en la otra pestaña. Los atributos HTML
`name`, `required`, `min`, `max` y las opciones F/M reflejan el contrato.

Los nombres personales, personal del informe, fechas y glucosa al azar quedan
como información opcional local. Se excluyen del payload mediante una lista
explícita: no se serializa el formulario completo. No se genera un identificador
a partir de datos personales. Solo deben usarse datos ficticios en la simulación.

## Controles previos que requieren revisión posterior

El frontend tenía bloqueos por embarazo, tratamiento con insulina y tratamiento
con antidiabéticos orales, además de validación de fechas. Se conservan en la
interfaz; no se trasladan a la API ni se añaden como predictores. Su justificación
debe revisarse antes de una integración real, pues el contrato v2 no los define
como exclusiones. Este trabajo no cambia las reglas de riesgo ni el modelo.

## Siguiente etapa

Pendientes: URL de API, CORS para el origen de la simulación, petición HTTP,
estados de carga y error y presentación real de `categoria_final`, advertencias,
regla aplicada, versión y aviso. No se debe llamar a `/estimar` de v1 ni presentar
el score del modelo como probabilidad de la categoría final.

La guía de arranque y pruebas del formulario está en el `README.md` del frontend.
No se modifican artefactos, particiones ni resultados de evaluación en esta fase.
