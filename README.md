# Estacionamiento Inteligente – Clasificación de plazas con OpenCV + HOG + SVM

**Curso:** Inteligencia de Negocios – Examen final

**Integrantes:**
1. Oscar Ailthoon Espinoza Nieto
2. Jorcaef Vicente Rivera Cusihuaman
3. Iarley Josue Ramirez Lligua
4. Wilder Ronald Ccasani Quispe

---

## 1. Problema y propósito

Los estacionamientos pequeños y medianos controlan la ocupación a mano o con sensores costosos en cada plaza. No saben en tiempo real **qué plazas están libres** ni **qué tipo de vehículo** ocupa cada una.

El prototipo recibe una fotografía cenital del estacionamiento (4 filas × 8 plazas = 32) y clasifica cada plaza. Con eso se puede:

- saber cuántas plazas están **libres** y cuáles, y calcular el **% de ocupación**;
- contar carros, motos, camionetas y cuatrimotos para **asignar espacios según el tamaño**;
- **cobrar la tarifa** de cada tipo de vehículo, y usar la ocupación para decidir tarifas, horarios pico o una ampliación.

## 2. Las cinco clases

| Clase | Cómo se diferencia (por la forma, no por el color) |
|---|---|
| `carro` | Carrocería rectangular mediana con parabrisas, techo y luneta |
| `moto` | Figura delgada y alargada, dos ruedas en línea y manubrio |
| `camioneta` | La más larga y ancha, con cabina y **caja de carga con líneas** |
| `cuatrimoto` | Pequeña, con **4 ruedas anchas a la vista**, guardabarros y manubrio |
| `libre` | Plaza vacía: solo pavimento con el código de la plaza pintado y, a veces, una mancha |

Los colores son aleatorios y el modelo trabaja en escala de grises, así que no puede guiarse por el color.

> La guía del examen pide 4 clases. El equipo decidió agregar `libre` como quinta clase para que el mismo modelo detecte también la ocupación.

## 3. Obtención de imágenes: generador propio (modalidad B) + fotos con el celular

1. **Generador:** [`parking-generator/index.html`](parking-generator/index.html), hecho en HTML + JavaScript. Dibuja el estacionamiento 4×8 con vehículos en vista cenital. Varía la posición, la orientación (de frente o de reversa, girado), el color y la distribución, y exporta un **JSON con la clase real de cada plaza**. Las imágenes **no muestran el nombre de la clase**, solo el código de la plaza (A1…D8).
2. **Fotografías:** se tomaron **6 fotos con el celular** a la pantalla del generador, cada una con una distribución distinta (equilibrada, casi vacía, llena, predominio de carros, de motos y de camionetas).
3. Cada foto tiene su JSON con el mismo nombre (`captura_001.jpeg` + `captura_001.json`).

`generar_parqueo.py` es una versión en Python del mismo generador. No se usó para este dataset.

## 4. Dataset

Las 6 fotos se separan **por foto completa**: 4 para entrenamiento y 2 para prueba. Ninguna imagen de prueba sale de una foto de entrenamiento.

| Partición | Fotos |
|---|---|
| Entrenamiento (`capturas/entrenamiento`) | `captura_002`, `captura_003`, `captura_005`, `captura_006` |
| Prueba (`capturas/evaluacion`) | `captura_001`, `captura_004` |

Cada foto se endereza y se recorta en 32 plazas. Cada recorte se guarda como **una imagen individual** en la carpeta de su clase (`dataset/train/<clase>/` y `dataset/test/<clase>/`), y el nombre de la carpeta es la etiqueta.

| Clase | Train | Test | Total |
|---|---:|---:|---:|
| carro | 42 | 15 | 57 |
| moto | 18 | 18 | 36 |
| camioneta | 25 | 8 | 33 |
| cuatrimoto | 16 | 11 | 27 |
| libre | 27 | 12 | 39 |
| **Total** | **128** | **64** | **192** |

Todas las clases superan el mínimo de la guía: 6 imágenes por clase, 4 de train y 2 de test.

## 5. Flujo

```text
Foto del celular ─► OpenCV: leer y validar ─► detectar esquinas ─► corregir perspectiva
      ─► 32 recortes ─► gris 64x64 + equalizeHist ─► HOG (1764 valores) ─► SVM (5 clases)
      ─► inventario_por_foto.json ─► consola de consulta
```

| Archivo | Qué hace |
|---|---|
| `comun.py` | Lectura y validación, detección de esquinas, perspectiva, recortes, preprocesamiento y HOG |
| `preparar_dataset.py` | Recorta las fotos y organiza `dataset/train|test/<clase>/` |
| `entrenar_modelo.py` | Entrena `StandardScaler + SVC(RBF)` con validación cruzada por foto y guarda el modelo |
| `evaluar_modelo.py` | Clasifica `dataset/test`: accuracy, reporte por clase y matriz de confusión |
| `predecir_imagen.py` | Clasifica **imágenes individuales** (una plaza por imagen) |
| `predecir_estacionamiento.py` | Clasifica las 32 plazas de una foto completa, genera el inventario y las imágenes anotadas |
| `consulta.py` | Consola: `resumen`, `contar`, `donde`, `libres`, `mapa`, `comparar` |

### Decisiones principales
- **Detección automática de esquinas:** las líneas blancas de las plazas se aíslan con una máscara HSV y una apertura morfológica vertical (se borran textos y vehículos). Sus extremos dan las 4 esquinas. Si falla, `--manual` permite marcarlas con 4 clics.
- **Corrección de perspectiva** (`getPerspectiveTransform` + `warpPerspective`): la foto está inclinada. Al enderezarla, cada plaza queda en una posición fija.
- **Escala de grises, 64×64 y `equalizeHist`:** el modelo se fija en la forma y no en el color, todas las imágenes tienen el mismo tamaño y se reduce el efecto de la iluminación.
- **HOG + SVM (kernel RBF):** HOG describe la silueta con las orientaciones de los bordes, y el SVM funciona bien con pocos datos y muchas características. Es el enfoque recomendado por la guía.

## 6. Cómo ejecutar

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python preparar_dataset.py            # o --ver / --manual (ver abajo)
.venv\Scripts\python entrenar_modelo.py
.venv\Scripts\python evaluar_modelo.py
.venv\Scripts\python predecir_imagen.py dataset\test\libre\captura_004_D1.png
.venv\Scripts\python predecir_estacionamiento.py
.venv\Scripts\python consulta.py
```

**Revisar el corte con los nombres de las clases:**
- `preparar_dataset.py --ver`: muestra cada foto enderezada con el nombre de la clase (del JSON) escrito en cada plaza.
- `preparar_dataset.py --manual`: marcas con clics las 4 esquinas (A1, A8, D8, D1) y luego ves la misma vista.
- En la vista: **Enter** = aceptar, **R** = volver a marcar, **Esc** = cancelar.
- Las fotos etiquetadas se guardan siempre en `resultados/etiquetadas/`.

## 7. Resultados

| Métrica | Valor |
|---|---|
| Validación cruzada en train (`GroupKFold`, 4 grupos = 4 fotos) | 0.836 ± 0.266 (folds: 1.000, 1.000, 0.969, 0.375) |
| **Accuracy en prueba** (64 imágenes, 5 clases) | **0.969** (62/64) |
| Plazas completas bien clasificadas en las 2 fotos de prueba | 62 / 64 |

| Clase | Precisión | Recall | F1 |
|---|---:|---:|---:|
| carro | 1.000 | 1.000 | 1.000 |
| moto | 1.000 | 0.889 | 0.941 |
| camioneta | 1.000 | 1.000 | 1.000 |
| cuatrimoto | 1.000 | 1.000 | 1.000 |
| libre | 0.857 | 1.000 | 0.923 |

![Matriz de confusión](resultados/matriz_confusion.png)

Foto de prueba anotada (`resultados/anotadas/captura_004_anotada.jpg`):

![Foto anotada](resultados/anotadas/captura_004_anotada.jpg)

**Evidencias** en `resultados/`: `distribucion_dataset.csv`, `entrenamiento.txt`, `metricas.txt`, `matriz_confusion.png`, `predicciones_test.csv`, `inventario_por_foto.json`, `anotadas/` y `salidas_terminal/` (la salida de cada script).

### Interpretación

- **Entre los 4 tipos de vehículo no hubo ninguna confusión.** Sus siluetas son muy distintas para HOG: la moto es delgada, la cuatrimoto tiene 4 ruedas anchas, la camioneta tiene la caja de carga con líneas y el carro un techo liso.
- **La única confusión es `moto` → `libre`** (2 casos: `captura_001_A8` y `captura_004_B2`). La moto es delgada y ocupa poco de la plaza, así que el recorte es casi todo pavimento, como una plaza vacía. Por eso la precisión de `libre` es 0.857: de 14 predicciones de `libre`, 2 eran motos.
- **Consecuencia para el negocio:** esas dos plazas se informarían como libres estando ocupadas, así que el sistema sobrestima un poco las plazas libres.
- **La validación cruzada es irregular (un fold con 0.375).** La foto `captura_002` está casi vacía y concentra 22 de las 27 plazas libres de entrenamiento. Cuando esa foto se separa para validar, el modelo entrena con solo 5 ejemplos de `libre` y las confunde con motos. Esto muestra que **las plazas libres deben estar repartidas entre varias fotos**.

### Limitaciones

- Dataset **pequeño** (6 fotos, 192 imágenes) de **ilustraciones fotografiadas en una pantalla**. No demuestra que funcione con vehículos reales, lluvia, sombras u oclusiones.
- Con solo 2 fotos de prueba, un error cambia bastante el accuracy. Además, las plazas de una misma foto comparten luz y ángulo, así que no son independientes.
- Las clases `libre` y `moto` se confunden. Haría falta más ejemplos de motos y plazas libres repartidas en más fotos.
- La detección de esquinas necesita que se vean las líneas blancas de A1, A8, D1 y D8. Si no, hay que marcarlas a mano.
- **Mejoras:** más fotos, vehículos reales, más variedad de ángulo e iluminación, y una CNN.

## 8. Uso de IA

Se usó un asistente de IA como apoyo para escribir y depurar el código, como permite la guía. El equipo ejecutó y verificó cada paso, y puede explicar las decisiones.

## 9. Guía de presentación

Ver [GUIA_PRESENTACION.md](GUIA_PRESENTACION.md): Fase 1, demostración paso a paso, explicación del código y preguntas probables.
