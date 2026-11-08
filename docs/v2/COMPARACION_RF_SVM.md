# Random Forest y SVM: opciones para la reunión con la especialista

**Propósito:** presentar las dos opciones con mejor desempeño para que la decisión se tome con la especialista. Este documento **no elige modelo**.

**Origen de las cifras:** todas se calcularon una única vez sobre el grupo de prueba de la versión 2, que el modelo no vio durante el entrenamiento: 1,976 personas de NHANES (1,258 de riesgo alto, 667 de riesgo medio y 51 de riesgo bajo). No se volvió a evaluar nada para este documento.

## Qué mide este desempeño, y qué no

- **Qué aprendió el modelo:** a reproducir la clasificación de la especialista (Tabla 1) a partir de 9 datos del paciente: edad, sexo, glucemia en ayunas, HbA1c, insulina, colesterol total, HDL, LDL y triglicéridos.
- **Qué significa un buen resultado:** que el modelo aplica bien esa clasificación. **No** significa que prediga quién desarrollará diabetes.
- **PTOG:** no forma parte del modelo. Si el laboratorio la tiene y es ≥ 140 mg/dL, el sistema asigna riesgo alto por regla, con cualquiera de los dos modelos.

## Resultados

Entre corchetes va el intervalo de confianza del 95 %, es decir, el rango en el que probablemente estaría el valor con otra muestra similar.

| Indicador | Random Forest | SVM |
|---|---|---|
| F1 macro (equilibrio entre aciertos y errores, promediando las 3 categorías por igual; 1 = perfecto) | 1.000 [1.000, 1.000] | 0.921 [0.888, 0.949] |
| Brier (distancia entre el score y lo que realmente correspondía; 0 = perfecto; adivinar con las proporciones da 0.480) | 0.0001 | 0.055 [0.046, 0.065] |
| Personas clasificadas en una categoría distinta a la de la especialista | 0 de 1,976 | 63 de 1,976 |

**Sensibilidad:** de las personas que realmente pertenecen a cada categoría, cuántas reconoce el modelo.

| Categoría | Random Forest | SVM |
|---|---|---|
| Riesgo alto (1,258) | 1.000 [1.000, 1.000] | 0.982 [0.974, 0.989] |
| Riesgo medio (667) | 1.000 [1.000, 1.000] | 0.960 [0.945, 0.974] |
| Riesgo bajo (51) | 1.000 [1.000, 1.000] | 0.745 [0.622, 0.867] |

**Especificidad:** de las personas que no pertenecen a esa categoría, cuántas el modelo no pone ahí por error.

| Categoría | Random Forest | SVM |
|---|---|---|
| Riesgo alto | 1.000 [1.000, 1.000] | 0.962 [0.949, 0.976] |
| Riesgo medio | 1.000 [1.000, 1.000] | 0.975 [0.966, 0.982] |
| Riesgo bajo | 1.000 [1.000, 1.000] | 0.998 [0.996, 1.000] |

**Errores del SVM:**

| La especialista lo clasificaría como | El SVM lo puso en | Personas |
|---|---|---|
| Alto | Medio | 22 |
| Alto | Bajo | 1 |
| Medio | Alto | 25 |
| Medio | Bajo | 2 |
| Bajo | Medio | 11 |
| Bajo | Alto | 2 |

El error más delicado, poner en "bajo" a alguien de riesgo alto, ocurrió 1 vez con el SVM y 0 con el Random Forest.

## Cómo es el score que vería el doctor

Además de la categoría, cada modelo entrega un **score** por categoría: tres números entre 0 y 1 que suman 1, por ejemplo alto 0.05, medio 0.90 y bajo 0.05. Los dos modelos producen scores muy distintos.

**Random Forest: casi siempre "todo o nada"**
- En el 99.7 % de las personas, una categoría tiene score 1.00 (o casi) y las demás 0.
- Es decir, el modelo responde siempre con total seguridad, porque aplica una regla fija igual que la tabla de la especialista.
- **Lo que vería el doctor:** casi siempre algo como "alto 1.00, medio 0.00, bajo 0.00". El score no agrega información más allá de la categoría. Tampoco avisa cuando un paciente está justo en el límite, por ejemplo con glucemia de 99 o de 101 mg/dL: ambos casos se ven igual de "seguros".

**SVM: un score más graduado**
- Solo el 13.8 % de las personas recibe un score de 0.99 o más.
- La mayoría queda entre 0.90 y 0.99, y el 15.8 % por debajo de 0.90; es decir, el modelo expresa duda en una parte de los casos.
- Esa duda tiene sentido:
  - cuando el SVM acierta, su score más alto es en promedio 0.94;
  - cuando se equivoca, baja a 0.74.

  Un score bajo funciona como señal de "caso dudoso, revisar".
- Sus scores se acercan a las frecuencias reales, aunque no son exactos. Cuando el SVM le da a un grupo de personas un 30 % en una categoría, aproximadamente 3 de cada 10 de ellas pertenecen a esa categoría. La diferencia media entre lo que dice el score y lo que se observa es de 3 puntos porcentuales en riesgo alto y medio.
- **Lo que vería el doctor:** valores como "medio 0.69, bajo 0.31", que indican un paciente cerca del límite entre dos categorías.

**Resumen para la decisión**

| | Random Forest | SVM |
|---|---|---|
| Coincidencia con la clasificación de la especialista | Total en esta prueba | Alta, con 63 diferencias (3.2 %), sobre todo en riesgo bajo |
| Qué comunica el score | Solo la categoría (siempre 1.00) | La categoría y cuán cerca está de otra |
| Casos en el límite | No los distingue | Los muestra con scores intermedios |

## Advertencias que aplican a ambos

1. Los datos son de población estadounidense en ayunas (NHANES), no nicaragüense.
2. Riesgo bajo tiene pocos casos en la prueba (51), así que sus cifras son menos precisas; véanse los intervalos.
3. Ningún score es una probabilidad clínica validada de tener ni de desarrollar diabetes. El reporte lo presenta como "Estimación de riesgo; no constituye un diagnóstico".
4. Los umbrales de la clasificación siguen pendientes de confirmar con la especialista, en particular LDL > 70 mg/dL y HbA1c ≥ 5.6 %. Si cambian, ambos modelos deben volver a entrenarse.

## Preguntas para la especialista

1. Para el doctor que recibe el reporte, ¿es más útil una categoría siempre firme (Random Forest) o una categoría acompañada de un score que señale los casos dudosos (SVM)?
2. ¿Es aceptable que el SVM reconozca 3 de cada 4 personas de riesgo bajo (sensibilidad 0.745), o se requiere una meta mínima?
3. ¿Debe mostrarse el score en el reporte, o solo la categoría?

**Fuentes:**
- `results/v2/metricas_por_clase_prueba.csv`
- `results/v2/resumen_prueba.csv`
- `results/v2/<modelo>/metricas_prueba.json`
- `results/v2/<modelo>/scores_prueba.csv`
- `results/v2/figuras/`
