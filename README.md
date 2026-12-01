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

El prototipo recibe una imagen cenital del estacionamiento (4 filas × 8 plazas = 32) e identifica el **tipo de vehículo** de cada plaza ocupada. Con eso se puede:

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

## 3. Obtención de imágenes: generador propio (modalidad B)

- [`parking-generator/index.html`](parking-generator/index.html): generador HTML + JavaScript. Se arma la distribución (clic en cada plaza) y se exporta un PNG con su JSON.
- [`generar_parqueo.py`](generar_parqueo.py): genera capturas automáticamente. Varía la **posición** (±5 px), la **orientación** (de frente o de reversa, ±4°), el **color**, la **perspectiva**, la **iluminación**, el **desenfoque** y el **ruido**.
- Las imágenes **no muestran el nombre de la clase**, solo el código de la plaza (A1…D8) pintado en el piso.

## 4. Dataset

- 15 capturas de entrenamiento (semilla 1) y 5 de prueba (semilla 2) en `capturas/`.
- Cada captura se endereza y se recorta en 32 plazas. Cada vehículo se guarda en la carpeta de su clase: `dataset/train/<clase>/` y `dataset/test/<clase>/`.
- Train y test se separan **por captura completa**: ninguna imagen de prueba sale de una foto de entrenamiento.

| Clase | Train | Test | Total |
|---|---:|---:|---:|
| carro | 61 | 26 | 87 |
| moto | 86 | 27 | 113 |
| camioneta | 66 | 21 | 87 |
| cuatrimoto | 85 | 21 | 106 |
| **Total** | **298** | **95** | **393** |

El mínimo de la guía es 4 de train y 2 de test por clase; se supera en todas. Además hubo 182 plazas vacías en train y 65 en test, que no entran al modelo.

## 5. Flujo

```text
Captura 4x8 ─► OpenCV: leer y validar ─► corregir perspectiva ─► 32 recortes
                                                                     │
                       ┌── densidad de bordes < umbral ──► "libre" ──┤
                       │                                             │
                       └── si no: gris 64x64 + equalizeHist ─► HOG (1764) ─► SVM ─► clase
                                                                     │
                                         inventario_por_foto.json ◄──┘ ─► consola de consulta
```

| Archivo | Qué hace |
|---|---|
| `comun.py` | Lectura y validación, perspectiva, recortes, preprocesamiento, HOG y regla de plaza vacía |
| `preparar_dataset.py` | Recorta las capturas, organiza `dataset/train|test/<clase>/` y calcula el umbral de plaza vacía |
| `entrenar_modelo.py` | Entrena `StandardScaler + SVC(RBF)` con validación cruzada por captura y guarda el modelo |
| `evaluar_modelo.py` | Clasifica `dataset/test`: accuracy, reporte por clase y matriz de confusión |
| `predecir_estacionamiento.py` | Predice las 32 plazas de cada captura, genera el inventario y las imágenes anotadas |
| `consulta.py` | Consola: `resumen`, `contar`, `donde`, `libres`, `mapa`, `comparar` |

## 6. Cómo ejecutar

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python generar_parqueo.py --n 15 --inicio 1 --salida capturas/entrenamiento --semilla 1
.venv\Scripts\python generar_parqueo.py --n 5 --inicio 31 --salida capturas/evaluacion --semilla 2
.venv\Scripts\python preparar_dataset.py
.venv\Scripts\python entrenar_modelo.py
.venv\Scripts\python evaluar_modelo.py
.venv\Scripts\python predecir_estacionamiento.py
.venv\Scripts\python consulta.py
```

## 7. Resultados

| Métrica | Valor |
|---|---|
| Validación cruzada en train (`GroupKFold`, 5 grupos por captura) | **0.997 ± 0.007** |
| Accuracy en prueba (95 vehículos, 4 clases) | **1.000** (0 errores) |
| Acierto de la regla de plaza vacía (train / test) | 0.996 / **0.994** |
| Plazas completas bien clasificadas en las 5 capturas de prueba | **159 / 160** |

![Matriz de confusión](resultados/matriz_confusion.png)

Ejemplo de captura anotada (`resultados/anotadas/captura_031_anotada.jpg`):

![Captura anotada](resultados/anotadas/captura_031_anotada.jpg)

**Evidencias** en `resultados/`: `distribucion_dataset.csv`, `entrenamiento.txt`, `metricas.txt`, `matriz_confusion.png`, `predicciones_test.csv`, `inventario_por_foto.json`, `anotadas/` y `salidas_terminal/` (la salida de cada script).

### Interpretación

- **El clasificador de 4 clases no tuvo confusiones en prueba.** Las cuatro formas son muy distintas en HOG: la moto es delgada, la cuatrimoto muestra 4 ruedas anchas, la camioneta tiene la caja de carga con líneas horizontales y el carro un techo liso entre dos vidrios.
- **El único error está en la etapa de plaza vacía, no en el SVM.** La moto azul de la plaza **B7 de `captura_031`** se marcó como `libre`. La moto es el vehículo más delgado y, al ser oscura sobre pavimento oscuro, genera pocos bordes Canny. Por eso queda por debajo del umbral y nunca llega al SVM.
- **Una decisión que mejoró el resultado:** al principio Canny usaba umbrales fijos (50/150). En fotos oscuras casi no había bordes y en las claras había demasiados, y el acierto de plaza vacía en test fue 0.919. Ahora los umbrales se ajustan a la mediana de brillo de cada foto (0.5× y 1.2×), y el acierto subió a **0.994**.
- La validación cruzada agrupada por captura (0.997) es coherente con el resultado en prueba, lo que indica que el modelo no memorizó fotos concretas.

### Limitaciones

- Dataset pequeño, hecho con **ilustraciones controladas**. Un accuracy de 1.000 aquí **no significa** que reconozca vehículos reales, con lluvia, sombras fuertes u oclusiones.
- Las plazas de una misma foto comparten iluminación y ángulo, así que no son observaciones independientes. Por eso la validación se agrupa por captura.
- La regla de plaza vacía puede confundir una moto oscura con una plaza libre, o una mancha grande con un vehículo.
- Las esquinas del lote salen del JSON del generador o se marcan con clics (`--manual`); no se detectan automáticamente.
- **Mejoras:** fotos reales, más variedad de iluminación, detección automática de esquinas y una CNN.

## 8. Uso de IA

Se usó un asistente de IA como apoyo para escribir y depurar el código, como permite la guía. El equipo ejecutó y verificó cada paso, y puede explicar las decisiones.
