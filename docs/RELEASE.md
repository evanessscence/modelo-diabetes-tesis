# Consolidación del release

Fecha: 2 de diciembre de 2026. Base: `origin/main`, commit `36818b1`. La entrega integra SVM v4 por decisión explícita del responsable del proyecto; no modifica los modelos entrenados ni repite la prueba.

## Ramas y antecedentes revisados

| Referencia | Commit | Aporte y decisión |
|---|---|---|
| main local | aef27d9 | Contexto inicial, superado por main remoto |
| origin/main | 36818b1 | Arquitectura API, selección y prueba RF anteriores; base del PR |
| feature/data-loader-audit | 35cedf1 | Lectura y clasificación original; conserva historia, se simplifica para v4 |
| feature/svm-pipeline | 3eab06c | Entrenamiento SVM inicial, incorporado en la evolución v4 |
| feature/random-forest-pipeline | cc7ee8b | Entrenamiento RF, incorporado en v4 |
| feature/knn-training | f9b1cab | Entrenamiento KNN y artefactos originales, sustituidos por v4 |
| feature/reentrenamiento-v4 | 5325cc9 | Base de datos, modelos, entrenamiento y métricas de esta entrega |
| feature/evaluacion-prueba-svm-v4 | 5325cc9 | Misma base; evaluación y pruebas locales no registradas incorporadas al release |
| feature/api-integracion | 0988a7d | Demo de contrato anterior; se retira, se conserva API y contrato actual |
| feature/random-forest-api (referencia retirada del remoto) | d29a2f6 | API anterior, mismo contenido que main |
| modelos-v2 (referencia retirada del remoto) | 4be47fb | Metodología distinta; no se mezclan sus predictores ni reglas con v4 |

Se actualizaron las referencias remotas y se inspeccionaron también los antecedentes v2, conservados en el historial y el tag `v2.0.0`. La entrega se consolida por contenido sobre main; no presupone que todas las ramas representen una metodología compatible.

## Contenido conservado y retirado

Se mantienen los tres pipelines v4, sus metadatos y resultados; el CSV v4 de origen y sus cuatro archivos de partición; scripts independientes de entrenamiento, evaluación común y pruebas; API y documentación vigente. Se conserva íntegra la evaluación SVM del 26 de noviembre, incluidos intervalos y subgrupos.

Se retiran datasets y candidatos de versiones anteriores, metadatos huérfanos, informes obsoletos, API alternativas, scripts manuales redundantes y diagnósticos exploratorios. Los tres borradores locales de correlaciones se respaldaron fuera del repositorio antes de retirarlos. No se incorporan datos de pacientes externos ni archivos privados.

`configs/model_registry.json` selecciona el binario original sin duplicarlo. Los metadatos de entrenamiento siguen describiendo un candidato: el registro de integración es independiente. La selección registrada el 2 de diciembre es posterior a la prueba y no demuestra una selección formal previa. Las limitaciones de etiquetado, validación y uso clínico figuran en PROJECT_CONTEXT.md.

## Integridad y reproducibilidad

Se conservan los hashes originales de modelo, origen y particiones. Los metadatos SVM, metadatos de partición y validación mantienen los saltos de línea que referencia la evaluación local; los demás artefactos se recuperaron de los blobs de v4. `.gitattributes` impide conversiones automáticas en datos, modelos y resultados. La depuración del código cambia los identificadores de futuros entrenamientos, que incluyen el hash de implementación; no se reescriben los identificadores históricos.

La verificación usa `python -m pytest -q` en `labdiabetes`, inferencia con entradas artificiales e integridad de archivos. No vuelve a evaluar el conjunto de prueba ni presenta pruebas artificiales como resultados clínicos.
