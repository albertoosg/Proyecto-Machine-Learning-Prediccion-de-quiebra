# Predicción de quiebra empresarial con Machine Learning

Proyecto de la asignatura de Aprendizaje Automático en el que construimos y comparamos varios modelos de clasificación para predecir si una empresa va a quebrar a partir de su información contable. Trabajamos con dos conjuntos de datos públicos muy distintos entre sí, uno de empresas cotizadas de Estados Unidos y otro de empresas polacas, lo que nos permite ver hasta qué punto el resultado depende del algoritmo y hasta qué punto depende de los datos y de cómo se valida el modelo.

**Autores:** Alberto Sainz Gimeno y Beltrán Montiel Díez

---

## Índice

1. [Objetivo](#objetivo)
2. [Datos](#datos)
3. [Metodología](#metodología)
4. [Modelos utilizados](#modelos-utilizados)
5. [Métricas de evaluación](#métricas-de-evaluación)
6. [Resultados](#resultados)
7. [Interpretabilidad](#interpretabilidad)
8. [Conclusiones](#conclusiones)
9. [Limitaciones y trabajo futuro](#limitaciones-y-trabajo-futuro)
10. [Estructura del repositorio](#estructura-del-repositorio)
11. [Estructura del notebook](#estructura-del-notebook)
12. [Librerías](#librerías)
13. [Fuentes de datos](#fuentes-de-datos)

---

## Objetivo

Predecir la quiebra de una empresa es un problema de clasificación binaria con clases muy desbalanceadas: en ambos conjuntos de datos menos del 7 % de las observaciones corresponden a empresas que quiebran. Esto hace que la exactitud (accuracy) sea una métrica engañosa, porque un modelo que diga siempre "sana" acertaría más del 93 % de las veces sin aprender nada.

Además de buscar el mejor modelo, el proyecto pone el foco en tres cuestiones que suelen pasarse por alto:

- **Evitar la fuga de información** en la validación, especialmente cuando hay varias observaciones de una misma empresa.
- **Elegir el umbral de decisión de forma honesta**, en un conjunto de validación separado y no sobre el propio test.
- **Explicar las predicciones**, para saber qué variables financieras llevan al modelo a señalar una empresa como de riesgo.

---

## Datos

| Dataset | Archivo | Observaciones | Variables | % quiebras |
|---|---|---|---|---|
| Empresas cotizadas de EE. UU. (NYSE/NASDAQ, 1999-2018) | `american_bankruptcy.csv` | 78 682 empresa-año (8 971 empresas) | 18 partidas contables (X1-X18) | 6,6 % |
| Empresas de Polonia (UCI, 2000-2013) | `data.csv` | 43 405 empresa-año | 64 ratios financieros (A1-A64) | 4,8 % |

### Empresas de EE. UU.

Cada fila es una empresa en un año concreto. Las variables son importes absolutos en millones de dólares:

| Variable | Significado | Variable | Significado |
|---|---|---|---|
| X1 | Activo corriente | X10 | Activo total |
| X2 | Coste de ventas | X11 | Deuda a largo plazo |
| X3 | Amortizaciones | X12 | EBIT |
| X4 | EBITDA | X13 | Beneficio bruto |
| X5 | Existencias | X14 | Pasivo corriente |
| X6 | Beneficio neto | X15 | Beneficios retenidos |
| X7 | Cuentas a cobrar | X16 | Ingresos totales |
| X8 | Valor de mercado | X17 | Pasivo total |
| X9 | Ventas netas | X18 | Gastos operativos |

La variable objetivo es `status_label` (`alive` / `failed`). Hay dos detalles importantes de este dataset:

- La etiqueta es **constante por empresa**: si una empresa acaba quebrando, todas sus filas desde 1999 aparecen como `failed`. Ninguna de las 8 971 empresas tiene etiquetas mezcladas, y 609 de ellas quiebran.
- `X9` (ventas netas) y `X16` (ingresos totales) son idénticas en todas las filas, así que `X16` se elimina.

### Empresas de Polonia

Procede del repositorio UCI (*Polish companies bankruptcy data*). Las 64 variables ya son ratios financieros (rentabilidad, endeudamiento, liquidez, rotación, etc.) y la columna `year` (1 a 5) indica el **horizonte de predicción**: en el año 1 la quiebra, si se produce, llega dentro de cinco años; en el año 5, al año siguiente. A diferencia del dataset estadounidense, aquí hay bastantes valores perdidos y no existe un identificador de empresa.

---

## Metodología

### 1. Validación sin fuga de información (EE. UU.)

Como todas las filas de una empresa comparten etiqueta, un reparto aleatorio de filas mete años de la misma empresa en entrenamiento y en test. El modelo acaba "reconociendo" a la empresa en lugar de aprender señales de quiebra, y el resultado sale inflado.

Para evitarlo, el dataset de EE. UU. se divide **por empresa** con `GroupShuffleSplit`:

- 70 % de las empresas para entrenamiento
- 15 % para validación (se usa para fijar el umbral)
- 15 % para test

Ninguna empresa aparece en más de un conjunto. En el notebook se cuantifica además cuánto inflaba el resultado el reparto aleatorio (ver [Resultados](#resultados)).

En el dataset polaco, al no haber identificador de empresa, se usa una división estratificada 60 / 20 / 20.

### 2. Ingeniería de variables (EE. UU.)

Las partidas originales dependen del tamaño de la empresa, así que se construyen variables comparables entre empresas, hasta llegar a 40 variables en total:

- **Componentes del Z-score de Altman**: fondo de maniobra / activo, beneficios retenidos / activo, EBIT / activo, valor de mercado / pasivo y ventas / activo, además del propio Z-score.
- **Rentabilidad**: ROA, margen neto, margen bruto, EBITDA / activo.
- **Endeudamiento y liquidez**: pasivo / activo, deuda a largo plazo / activo, ratio corriente.
- **Estructura del activo y eficiencia**: existencias / activo, cuentas a cobrar / activo, gastos operativos / ventas.
- **Tamaño**: logaritmo del activo total y del valor de mercado.
- **Dinámica interanual por empresa**: crecimiento de ventas, activo y valor de mercado, y variación del ROA y del endeudamiento respecto al año anterior.

Las divisiones por cero y los infinitos se convierten en valores perdidos.

### 3. Preparación (Polonia)

- Se añaden **indicadores de valor perdido** para las variables con más de un 5 % de nulos, ya que que falte un dato también es información.
- Se añade el número total de nulos por fila.
- Los modelos basados en boosting (XGBoost, LightGBM, HistGradientBoosting) gestionan los NaN de forma nativa; para Regresión Logística y Random Forest se imputa la mediana.

### 4. Tratamiento del desbalanceo

En lugar de remuestrear los datos, se ajusta el peso de las clases en cada modelo (`class_weight="balanced"`, `class_weight="balanced_subsample"` o `scale_pos_weight` en XGBoost y LightGBM).

### 5. Ajuste de hiperparámetros

LightGBM se ajusta con `RandomizedSearchCV` (20 combinaciones) optimizando PR-AUC. En EE. UU. la validación cruzada es agrupada por empresa (`GroupKFold`, 3 particiones) para mantener la coherencia con el reparto; en Polonia se usa `StratifiedKFold` con 3 particiones. El espacio de búsqueda incluye número de árboles, tasa de aprendizaje, número de hojas, tamaño mínimo de hoja, submuestreo de filas y columnas, regularización L2 y peso de la clase positiva.

### 6. Selección del umbral

El umbral de clasificación que maximiza el F1 se calcula sobre el conjunto de **validación** y se aplica tal cual al test. Así el resultado en test no está optimizado a posteriori.

---

## Modelos utilizados

| Modelo | Papel en el proyecto |
|---|---|
| **Dummy** (`strategy="prior"`) | Línea base: predice la probabilidad media de quiebra. Sirve para saber qué es "azar". |
| **Regresión Logística** | Modelo lineal de referencia. Se combina en un pipeline con imputación por mediana y `QuantileTransformer` (salida normal) para suavizar los valores extremos de los ratios. |
| **Random Forest** | Ensamble de 400 árboles con `min_samples_leaf=2` y `class_weight="balanced_subsample"`, con imputación previa. |
| **Gradient Boosting** | `HistGradientBoostingClassifier` de scikit-learn, 400 iteraciones y tasa de aprendizaje 0,05. |
| **XGBoost** | 500 árboles, profundidad máxima 6, submuestreo de filas y columnas, `scale_pos_weight` igual a la raíz del ratio negativos/positivos. |
| **LightGBM (ajustado)** | Mejores hiperparámetros encontrados en la búsqueda aleatoria con validación cruzada. |

---

## Métricas de evaluación

- **ROC-AUC**: mide la capacidad del modelo de ordenar las empresas por riesgo. Un 0,5 equivale al azar.
- **PR-AUC (average precision)**: la métrica más exigente y honesta con clases desbalanceadas. El valor del azar es la propia tasa de quiebras (0,066 en EE. UU. y 0,048 en Polonia). Es la métrica principal para comparar modelos.
- **F1, Recall y Precisión**: dependen del umbral elegido en validación.

---

## Resultados

### Efecto de la fuga de información (EE. UU.)

Mismo Random Forest con las variables originales X1-X18, evaluado de dos formas:

| Métrica | Reparto aleatorio de filas | Reparto por empresa |
|---|---|---|
| ROC-AUC | 0,882 | 0,693 |
| PR-AUC | 0,502 | 0,140 |

El reparto aleatorio sobreestima mucho el rendimiento. La segunda columna es la estimación realista de cómo funcionaría el modelo con empresas que nunca ha visto.

![Efecto de la fuga de información](figuras/us_fuga.png)

### Empresas de EE. UU. (test con empresas no vistas)

| Modelo | ROC-AUC | PR-AUC | F1 | Recall | Precisión |
|---|---|---|---|---|---|
| Dummy | 0,500 | 0,066 | 0,124 | 1,000 | 0,066 |
| Regresión Logística | 0,703 | 0,161 | 0,232 | 0,423 | 0,159 |
| Random Forest | 0,711 | 0,159 | 0,231 | 0,347 | 0,173 |
| Gradient Boosting | 0,722 | **0,172** | 0,220 | 0,307 | 0,172 |
| XGBoost | 0,723 | 0,167 | 0,220 | 0,465 | 0,144 |
| LightGBM (ajustado) | **0,727** | 0,171 | **0,239** | 0,342 | **0,184** |

Los modelos de árboles quedan muy próximos entre sí. Gradient Boosting obtiene la mejor PR-AUC por una milésima y LightGBM el mejor ROC-AUC, F1 y precisión. En todos los casos la PR-AUC ronda 2,6 veces el valor del azar.

![Curvas ROC y Precisión-Recall, EE. UU.](figuras/us_curvas.png)

### Empresas de Polonia

| Modelo | ROC-AUC | PR-AUC | F1 | Recall | Precisión |
|---|---|---|---|---|---|
| Dummy | 0,500 | 0,048 | 0,092 | 1,000 | 0,048 |
| Regresión Logística | 0,887 | 0,302 | 0,383 | 0,531 | 0,300 |
| Random Forest | 0,944 | 0,686 | 0,626 | 0,567 | 0,699 |
| Gradient Boosting | 0,967 | 0,785 | 0,712 | 0,624 | 0,829 |
| XGBoost | 0,978 | 0,840 | 0,757 | 0,653 | **0,901** |
| LightGBM (ajustado) | **0,980** | **0,861** | **0,781** | **0,730** | 0,840 |

Aquí LightGBM ajustado es claramente el mejor modelo, con una PR-AUC casi 18 veces superior al azar. La búsqueda de hiperparámetros obtuvo una PR-AUC de 0,818 en validación cruzada.

![Curvas ROC y Precisión-Recall, Polonia](figuras/pl_curvas.png)

### Rendimiento según el horizonte de predicción (Polonia, LightGBM)

| Horizonte | Quiebras en test | ROC-AUC | PR-AUC |
|---|---|---|---|
| Año 1 (quiebra a 5 años) | 62 | 0,989 | 0,913 |
| Año 2 | 79 | 0,970 | 0,790 |
| Año 3 | 95 | 0,975 | 0,851 |
| Año 4 | 100 | 0,983 | 0,870 |
| Año 5 (quiebra al año siguiente) | 82 | 0,981 | 0,882 |

El rendimiento se mantiene alto en los cinco horizontes, sin una caída clara al alejarse de la fecha de quiebra.

### Comparativa final

![Comparativa de PR-AUC](figuras/comparativa_prauc.png)

---

## Interpretabilidad

Para entender qué variables pesan más en las predicciones se calculan los valores **SHAP** del modelo LightGBM sobre una muestra de 3 000 observaciones de test. Cada valor indica cuánto empuja una variable la predicción hacia la quiebra o hacia la empresa sana.

**EE. UU.** Las variables más influyentes son los componentes del Z-score de Altman:

1. Valor de mercado / pasivo
2. Ventas / activo
3. Fondo de maniobra / activo
4. Valor de mercado (X8)
5. Margen bruto

![SHAP EE. UU.](figuras/us_shap.png)

**Polonia.** Dominan la estructura de costes y la capacidad de hacer frente a los gastos financieros:

1. A34: Gastos operativos / pasivo
2. A27: Beneficio operativo / gastos financieros
3. A5: Intervalo de defensa (días)
4. A58: Costes totales / ventas
5. A46: Prueba ácida

![SHAP Polonia](figuras/pl_shap.png)

---

## Conclusiones

1. **La forma de validar importa tanto como el modelo.** En EE. UU., el mismo Random Forest pasa de un ROC-AUC de 0,882 con reparto aleatorio de filas a 0,693 con reparto por empresa, y la PR-AUC cae de 0,502 a 0,140. Una validación descuidada habría dado una imagen muy optimista del modelo.
2. **En EE. UU. la señal es moderada.** Con una validación honesta, los mejores modelos rondan un ROC-AUC de 0,72-0,73 y una PR-AUC de 0,17. Las diferencias entre modelos de árboles son pequeñas: el límite lo marcan los datos (etiqueta constante por empresa y sin fecha de quiebra), no el algoritmo.
3. **En Polonia, LightGBM ajustado es el mejor modelo**, con ROC-AUC de 0,980, PR-AUC de 0,861 y F1 de 0,781.
4. **Las variables relevantes tienen sentido financiero**: el Z-score de Altman en EE. UU. y la estructura de costes y cobertura de gastos financieros en Polonia.
5. **El horizonte apenas afecta en Polonia**: el ROC-AUC se mantiene entre 0,97 y 0,99.
6. **El umbral es una decisión de negocio.** En este proyecto se maximiza el F1, pero una entidad financiera que penalice más un impago no detectado bajaría el umbral para ganar recall a costa de precisión.

---

## Limitaciones y trabajo futuro

- En el dataset de EE. UU. la etiqueta no indica cuándo quiebra la empresa. Con el año de quiebra se podría plantear la predicción a uno o dos años vista, que es lo útil en la práctica.
- El dataset polaco no incluye un identificador de empresa. Si una misma empresa aparece en varios horizontes, el reparto aleatorio también podría ser algo optimista.
- Validación temporal (entrenar con años antiguos y evaluar con los más recientes) para medir la robustez ante cambios del ciclo económico.
- Calibración de probabilidades (Platt o isotónica) si las salidas del modelo se quieren interpretar como probabilidad de impago.

---

## Estructura del repositorio

```
.
├── prediccion_quiebra.ipynb   # Notebook con todo el análisis
├── data/
│   ├── american_bankruptcy.csv.zip
│   └── data.csv.zip
├── figuras/                   # Gráficos y tablas generados al ejecutar el notebook
└── README.md
```

Al ejecutar el notebook se generan en `figuras/` los siguientes archivos:

| Archivo | Contenido |
|---|---|
| `us_eda_anios.png` | Tasa de quiebra y número de empresas por año (EE. UU.) |
| `us_ratios_clase.png` | Distribución de ratios clave por clase |
| `us_fuga.png` | Comparación reparto aleatorio frente a reparto por empresa |
| `us_curvas.png`, `pl_curvas.png` | Curvas ROC y Precisión-Recall en test |
| `us_confusion.png`, `pl_confusion.png` | Matriz de confusión del mejor modelo |
| `us_shap.png`, `pl_shap.png` | Importancia de variables con SHAP |
| `pl_nulos.png` | Variables con más valores perdidos (Polonia) |
| `pl_horizonte.png`, `pl_horizonte_rend.png` | Tasa de quiebra y rendimiento por horizonte |
| `comparativa_prauc.png` | PR-AUC de todos los modelos en ambos datasets |
| `resultados.csv`, `fuga_us.csv`, `pl_por_horizonte.csv`, `shap_us.csv`, `shap_pl.csv` | Tablas de resultados |

---

## Estructura del notebook

El notebook `prediccion_quiebra.ipynb` está dividido en tres partes precedidas de una sección común.

**Configuración y funciones comunes**

- Importación de librerías, semilla (`SEED = 42`), paleta de colores y función de lectura de los CSV (directamente o desde el `.zip`).
- Funciones reutilizadas en todo el notebook: `mejor_umbral` (umbral que maximiza F1), `metricas`, `evaluar` (entrena, fija el umbral en validación y mide en test), `graficar_curvas` y `graficar_confusion`.

**Parte 1. Empresas de EE. UU.**

- 1.1 Carga de datos y diccionario de variables.
- 1.2 Análisis exploratorio: evolución de la tasa de quiebra y del número de empresas por año.
- 1.3 Ingeniería de variables: ratios, Z-score de Altman y variaciones interanuales.
- 1.4 División train / validación / test por empresa.
- 1.5 Medición del efecto de la fuga de información.
- 1.6 Ajuste de hiperparámetros de LightGBM con validación cruzada agrupada.
- 1.7 Entrenamiento y comparación de modelos, curvas ROC/PR y matriz de confusión.
- 1.8 Interpretabilidad con SHAP.

**Parte 2. Empresas de Polonia**

- 2.1 Carga y análisis de valores perdidos y de la tasa de quiebra por horizonte.
- 2.2 Preparación: indicadores de nulos y división estratificada.
- 2.3 Ajuste de LightGBM, comparación de modelos, rendimiento por horizonte e interpretabilidad con SHAP.

**Parte 3. Comparación final y conclusiones**

- Tabla resumen de ambos datasets, gráfico comparativo de PR-AUC, exportación de resultados a CSV, conclusiones y limitaciones.

---

## Librerías

| Librería | Uso |
|---|---|
| `pandas`, `numpy` | Carga y manipulación de datos |
| `scikit-learn` | División de datos, pipelines, preprocesado, modelos (Dummy, Regresión Logística, Random Forest, HistGradientBoosting), búsqueda de hiperparámetros y métricas |
| `xgboost` | Modelo XGBoost |
| `lightgbm` | Modelo LightGBM |
| `shap` | Interpretabilidad de los modelos |
| `matplotlib`, `seaborn` | Visualizaciones |

El proyecto se ejecutó con Python 3 y las siguientes versiones: pandas 2.2.3, numpy 2.1.3, scikit-learn 1.6.1, matplotlib 3.10.0, seaborn 0.13.2, xgboost 3.4.1, lightgbm 4.7.0 y shap 0.54.1.

---

## Fuentes de datos

- *American Companies Bankruptcy Prediction Dataset* (empresas cotizadas en NYSE y NASDAQ, 1999-2018), disponible en Kaggle.
- *Polish Companies Bankruptcy Data*, UCI Machine Learning Repository.
