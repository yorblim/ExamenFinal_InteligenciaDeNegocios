# Estacionamiento Inteligente – Clasificación de vehículos con OpenCV + HOG + SVM

**Curso:** Inteligencia de Negocios – Examen final

**Integrantes:**
1. Oscar Ailthoon Espinoza Nieto
2. Jorcaef Vicente Rivera Cusihuaman
3. Iarley Josue Ramirez Lligua
4. Wilder Ronald Ccasani Quispe

---

## 1. Problema y propósito

Los estacionamientos pequeños y medianos controlan la ocupación a mano o con sensores costosos en cada plaza. No saben en tiempo real **qué tipo de vehículo** ocupa cada espacio ni cuántos espacios quedan libres.

El prototipo recibe una fotografía cenital del estacionamiento (4 filas × 8 plazas = 32) e identifica el **tipo de vehículo** de cada plaza ocupada. Con eso se puede:

- contar carros, motos, camionetas y cuatrimotos y **asignar espacios según el tamaño**;
- **cobrar la tarifa** de cada tipo de vehículo;
- calcular el **% de ocupación**, como insumo para decisiones de negocio (tarifas, horas pico, zonas para motos o cuatrimotos, ampliación).

## 2. Las cuatro clases

| Clase | Cómo se diferencia (por la forma, no por el color) |
|---|---|
| `carro` | Carrocería rectangular mediana con parabrisas, techo y luneta |
| `moto` | Figura delgada y alargada, dos ruedas en línea y manubrio |
| `camioneta` | La más larga y ancha, con cabina y **caja de carga con líneas** |
| `cuatrimoto` | Pequeña, con **4 ruedas anchas a la vista**, guardabarros y manubrio |

Los colores son aleatorios y el modelo trabaja en escala de grises, así que no puede guiarse por el color.

> La **plaza vacía no es una clase del modelo**. Se detecta antes con una regla de OpenCV (densidad de bordes Canny) y solo sirve para el inventario de ocupación.

## 3. Obtención de imágenes: generador propio (modalidad B) + fotos con el celular

1. **Generador:** [`parking-generator/index.html`](parking-generator/index.html), hecho en HTML + JavaScript. Dibuja el estacionamiento 4×8 con vehículos en vista cenital. Varía la posición, la orientación (de frente o de reversa, girado), el color y la distribución, y exporta un **JSON con la clase real de cada plaza**. Las imágenes **no muestran el nombre de la clase**, solo el código de la plaza (A1…D8).
2. **Fotografías:** se tomaron **6 fotos con el celular** a la pantalla del generador, cada una con una distribución distinta (equilibrada, casi vacía, llena, predominio de carros, de motos y de camionetas). Las fotos tienen la inclinación, el reflejo y la iluminación reales de una cámara.
3. Cada foto tiene su JSON con el mismo nombre (`captura_001.jpeg` + `captura_001.json`).

`generar_parqueo.py` es una versión en Python del mismo generador. No se usó para este dataset.

## 4. Dataset

Las 6 fotos se separan **por foto completa**: 4 para entrenamiento y 2 para prueba. Ninguna imagen de prueba sale de una foto de entrenamiento.

| Partición | Fotos |
|---|---|
| Entrenamiento (`capturas/entrenamiento`) | `captura_002`, `captura_003`, `captura_005`, `captura_006` |
| Prueba (`capturas/evaluacion`) | `captura_001`, `captura_004` |

Cada foto se endereza y se recorta en 32 plazas. Cada vehículo se guarda como **una imagen individual** en la carpeta de su clase (`dataset/train/<clase>/` y `dataset/test/<clase>/`), y el nombre de la carpeta es la etiqueta.

| Clase | Train | Test | Total |
|---|---:|---:|---:|
| carro | 42 | 15 | 57 |
| moto | 18 | 18 | 36 |
| camioneta | 25 | 8 | 33 |
| cuatrimoto | 16 | 11 | 27 |
| **Total** | **101** | **52** | **153** |

El mínimo de la guía es 6 imágenes por clase (4 de train y 2 de test); se supera en todas. Además hubo 27 plazas vacías en train y 12 en test. **No entran al modelo de 4 clases**: se guardan aparte en `plazas_vacias/train` y `plazas_vacias/test`, y se evalúan con `evaluar_libres.py`.

## 5. Flujo

```text
Foto del celular ─► OpenCV: leer y validar ─► detectar esquinas ─► corregir perspectiva ─► 32 recortes
                                                                                           │
                              ┌── densidad de bordes < umbral ──► "libre" ─────────────────┤
                              │                                                            │
                              └── si no: gris 64x64 + equalizeHist ─► HOG (1764) ─► SVM ─► clase
                                                                                           │
                                                   inventario_por_foto.json ◄──────────────┘ ─► consola
```

| Archivo | Qué hace |
|---|---|
| `comun.py` | Lectura y validación, detección de esquinas, perspectiva, recortes, preprocesamiento, HOG y regla de plaza vacía |
| `preparar_dataset.py` | Recorta las fotos, organiza `dataset/train|test/<clase>/` y calcula el umbral de plaza vacía |
| `entrenar_modelo.py` | Entrena `StandardScaler + SVC(RBF)` con validación cruzada por foto y guarda el modelo |
| `evaluar_modelo.py` | Clasifica `dataset/test`: accuracy, reporte por clase y matriz de confusión |
| `evaluar_libres.py` | Evalúa la regla de **plaza vacía** (libre/ocupada): accuracy, matriz 2×2 y errores |
| `predecir_imagen.py` | Clasifica **imágenes individuales** (un vehículo por imagen) |
| `predecir_estacionamiento.py` | Predice las 32 plazas de una foto completa, genera el inventario y las imágenes anotadas |
| `consulta.py` | Consola: `resumen`, `contar`, `donde`, `libres`, `mapa`, `comparar` |

### Decisiones principales
- **Detección automática de esquinas:** las líneas blancas de las plazas se aíslan con una máscara HSV y una apertura morfológica vertical (se borran textos y vehículos). Sus extremos dan las 4 esquinas. Si falla, `--manual` permite marcarlas con 4 clics.
- **Corrección de perspectiva** (`getPerspectiveTransform` + `warpPerspective`): la foto está inclinada. Al enderezarla, cada plaza queda en una posición fija.
- **Escala de grises, 64×64 y `equalizeHist`:** el modelo se fija en la forma y no en el color, todas las imágenes tienen el mismo tamaño y se reduce el efecto de la iluminación.
- **HOG + SVM (kernel RBF):** HOG describe la silueta con las orientaciones de los bordes, y el SVM funciona bien con pocos datos y muchas características. Es el enfoque recomendado por la guía.
- **Plaza vacía:** los umbrales de Canny se ajustan al brillo de cada foto, y el umbral de densidad de bordes se calcula solo con las fotos de entrenamiento.

## 6. Cómo ejecutar

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python preparar_dataset.py
.venv\Scripts\python entrenar_modelo.py
.venv\Scripts\python evaluar_modelo.py
.venv\Scripts\python predecir_imagen.py dataset\test\moto\captura_004_A1.png
.venv\Scripts\python evaluar_libres.py
.venv\Scripts\python predecir_estacionamiento.py
.venv\Scripts\python consulta.py
```

## 7. Resultados

| Métrica | Valor |
|---|---|
| Validación cruzada en train (`GroupKFold`, 4 grupos = 4 fotos) | **1.000 ± 0.000** |
| Accuracy en prueba (52 vehículos, 4 clases) | **1.000** (0 errores) |
| Regla de plaza vacía en prueba (`evaluar_libres.py`) | **1.000**: 12/12 libres y 52/52 ocupadas |
| Regla de plaza vacía en entrenamiento | 0.992: 1 error (moto A8 de `captura_002`) |
| Plazas completas bien clasificadas en las 2 fotos de prueba | **64 / 64** |

![Matriz de confusión](resultados/matriz_confusion.png)

Foto de prueba anotada (`resultados/anotadas/captura_004_anotada.jpg`):

![Foto anotada](resultados/anotadas/captura_004_anotada.jpg)

**Evidencias** en `resultados/`: `distribucion_dataset.csv`, `entrenamiento.txt`, `metricas.txt`, `matriz_confusion.png`, `predicciones_test.csv`, `matriz_libres_test.png`, `plazas_libres_test.csv`, `inventario_por_foto.json`, `anotadas/` y `salidas_terminal/` (la salida de cada script).

### Interpretación

- **El SVM no tuvo confusiones** entre las 4 clases en las fotos de prueba. Las siluetas son muy distintas en HOG: la moto es delgada, la cuatrimoto muestra 4 ruedas anchas, la camioneta tiene la caja de carga con líneas horizontales y el carro un techo liso entre dos vidrios.
- **Los casos más cercanos** (menor confianza en `predecir_imagen.py`) fueron cuatrimotos y una camioneta, probablemente porque su contorno rectangular se parece al de un carro. Aun así se clasificaron bien.
- **El punto débil es la regla de plaza vacía, no el SVM.** En entrenamiento, la moto **A8 de `captura_002`** queda por debajo del umbral (0.027 frente a 0.030): es delgada y oscura, tiene pocos bordes y se tomaría como plaza libre. Por eso el acierto en train es 0.992. Del otro lado, las plazas vacías con manchas de aceite (D5 y D6 de `captura_004`) quedan cerca del umbral.

### Limitaciones

- Es un dataset **pequeño** (6 fotos, 153 vehículos) de **ilustraciones fotografiadas en una pantalla**. Un accuracy de 1.000 aquí **no significa** que reconozca vehículos reales, con lluvia, sombras fuertes u oclusiones.
- Con solo 2 fotos de prueba, un error cambia mucho el accuracy. Además, las plazas de una misma foto comparten iluminación y ángulo, así que no son observaciones independientes. Por eso la validación cruzada se agrupa por foto.
- La regla de plaza vacía puede confundir una moto oscura con una plaza libre.
- La detección de esquinas necesita que se vean las líneas blancas de A1, A8, D1 y D8. Si no, hay que marcarlas a mano.
- **Mejoras:** más fotos, fotos de vehículos reales, más variedad de ángulo e iluminación, y una CNN.

## 8. Uso de IA

Se usó un asistente de IA como apoyo para escribir y depurar el código, como permite la guía. El equipo ejecutó y verificó cada paso, y puede explicar las decisiones.

## 9. Guía de presentación

Ver [GUIA_PRESENTACION.md](GUIA_PRESENTACION.md): Fase 1, demostración paso a paso, explicación del código y preguntas probables.
