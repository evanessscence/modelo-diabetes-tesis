# LabDiabetes

Proyecto de tesis para estimar categorías de riesgo de diabetes mellitus tipo 2
con aprendizaje automático. Es una herramienta de apoyo: **no constituye un
diagnóstico médico**.

## API v2: integración con el frontend de simulación

El alcance de esta entrega es la API con las interfaces de simulación de
[interfaces-modelo-diabetes](https://github.com/evanessscence/interfaces-modelo-diabetes).
La integración con Laravel queda como trabajo futuro. La revisión y el mapeo
del formulario se documentan en [FRONTEND_SIMULACION_V2.md](docs/v2/FRONTEND_SIMULACION_V2.md).

Desde la raíz del repositorio y con el entorno de API `tesis-diabetes` preparado:

```bash
conda run --no-capture-output -n tesis-diabetes python -B -m uvicorn api.v2.main:app --host 127.0.0.1 --port 8001 --workers 1 --no-access-log
```

- Estimaciones: `POST /api/v2/estimaciones`.
- Disponibilidad: `GET /api/v2/health`.
- Documentación interactiva local: <http://127.0.0.1:8001/docs>.
- [Contrato de integración](docs/v2/API_CONTRACT_V2.md).
- [Decisiones metodológicas y técnicas](docs/v2/DECISIONES_V2.md).
- [Resultados y limitaciones](docs/v2/RESULTADOS_V2.md).
- [Validación externa y preparación privada del CSV](docs/v2/VALIDACION_EXTERNA_V2.md).

La v2 requiere nueve variables completas; PTOG es opcional y se utiliza como
regla adicional, no como predictor del modelo. Consulte el contrato antes de
conectar el frontend de simulación.

## Versión anterior y entornos

La **v1 se conserva como versión anterior documentada**, con su código y sus
resultados históricos. Sigue exigiendo PTOG y **Laravel no debe utilizarla**.
Su contrato anterior está en [docs/API_CONTRACT.md](docs/API_CONTRACT.md).

`environment.yml` define las dependencias de API (nombre declarativo
`labdiabetes`; el entorno local existente se llama `tesis-diabetes`). El entorno
separado `environment-analisis.yml`, llamado `labdiabetes-analisis`, incorpora
lectura de Excel y generación de figuras. Su creación no modifica el entorno
de la API; los comandos están en la documentación de validación externa.
