# Estacionamiento Inteligente – Guía paso a paso para el examen final

**Curso:** Inteligencia de Negocios – Examen final
**Clases del modelo (exactamente 4):** `carro`, `moto`, `camioneta`, `cuatrimoto`

**Integrantes:**
1. Oscar Ailthoon Espinoza Nieto
2. Jorcaef Vicente Rivera Cusihuaman
3. Iarley Josue Ramirez Lligua
4. Wilder Ronald Ccasani Quispe

---

## Estado del proyecto: ✅ implementado y probado

Todo lo de esta guía **ya está hecho y funcionando** en la carpeta: capturas nuevas con cuatrimotos en `capturas/`, dataset en `dataset/train|test/`, modelo en `modelo/`, evidencias en `resultados/` y `README.md` con los resultados reales. Las capturas antiguas se movieron a `_capturas_antiguas/`, que no se sube al repositorio.

Lo único pendiente es la **Fase 3**: crear el repositorio en GitHub, subirlo y entregar `enlace_repositorio.txt`. Usen esta guía para **entender y explicar** cada paso, y para repetirlo en el laboratorio si el docente lo pide.

### Tres decisiones clave para cumplir la guía del examen

1. **Exactamente 4 clases.** La guía exige cuatro categorías. El modelo de Machine Learning clasifica solo los 4 vehículos: `carro`, `moto`, `camioneta` y `cuatrimoto`.
   La plaza **vacía no es una clase del modelo**. Se detecta antes con una regla simple de OpenCV (cantidad de bordes en la plaza) y solo sirve para el inventario de ocupación. Las plazas vacías **no se guardan** en el dataset.
2. **`auto` → `carro`.** Los generadores etiquetan el carro como `"auto"`. El código lo renombra automáticamente a `carro` al crear el dataset, así no hace falta tocar los generadores.
3. **Una imagen por objeto, organizada por clase.** Cada captura del estacionamiento (4×8 = 32 plazas) se recorta en imágenes individuales que se guardan en `dataset/train/<clase>/` y `dataset/test/<clase>/`. Además, **hay que subir el dataset al repositorio**: la guía lo exige, aunque la propuesta diga lo contrario.

---

## Índice

- [FASE 1 – Planificación en aula (en papel)](#fase-1--planificación-en-aula-en-papel)
- [FASE 2 – Desarrollo del prototipo en laboratorio](#fase-2--desarrollo-del-prototipo-en-laboratorio)
- [FASE 3 – Entrega: subir al repositorio](#fase-3--entrega-subir-al-repositorio)
- [FASE 4 – Revisión con el docente](#fase-4--revisión-con-el-docente)
- [Checklist final](#checklist-final)

---

# FASE 1 – Planificación en aula (en papel)

No hace falta laptop. Copien esto en papel o en el celular.

**Proyecto:** Estacionamiento Inteligente
**Equipo:** Oscar Ailthoon Espinoza Nieto, Jorcaef Vicente Rivera Cusihuaman, Iarley Josue Ramirez Lligua, Wilder Ronald Ccasani Quispe

### 1. Problema y propósito

Los estacionamientos pequeños y medianos controlan la ocupación de forma manual o con sensores costosos en cada plaza. No saben en tiempo real **qué tipo de vehículo** ocupa cada espacio ni cuántos espacios quedan.

**Propósito:** a partir de una imagen cenital del estacionamiento (4 filas × 8 plazas = 32), identificar el **tipo de vehículo** de cada plaza ocupada para:
- contar carros, motos, camionetas y cuatrimotos y **asignar espacios según el tamaño** del vehículo;
- **cobrar la tarifa** que corresponde a cada tipo;
- calcular la ocupación y detectar las horas pico, como insumo para decisiones de negocio (tarifas, ampliación, zonas para motos o cuatrimotos).

### 2. Cuatro clases

| Clase | Qué es | Cómo se diferencia (por la forma, no por el color) |
|---|---|---|
| `carro` | Vehículo liviano | Carrocería rectangular mediana, con parabrisas, techo y luneta. Las ruedas casi no se ven |
| `moto` | Motocicleta | Figura delgada y alargada, dos ruedas en línea y manubrio |
| `camioneta` | Pickup | La más larga y ancha. Tiene cabina y **caja de carga con líneas** |
| `cuatrimoto` | ATV | Pequeña, con **4 ruedas anchas a la vista**, guardabarros adelante y atrás, asiento central y manubrio |

### 3. Obtención de imágenes

**Modalidad B: generador propio.**
- `parking-generator/index.html` (HTML + JavaScript): se arma la distribución (clic en cada plaza para cambiarla) y se exporta PNG + JSON.
- `generar_parqueo.py`: genera capturas automáticamente. Varía la **posición** (±5 px), la **orientación** (de frente o de reversa, rotación de ±4°), el **color**, la **perspectiva**, la **iluminación**, el **desenfoque** y el **ruido**.
- Las imágenes **no muestran el nombre de la clase**: solo el código de la plaza (A1…D8) pintado en el piso.

### 4. Plan de imágenes

- **Entrenamiento:** 15 capturas × 32 plazas. Solo se guardan las plazas con vehículo (≈ 290 imágenes, ≈ 70 por clase).
- **Prueba:** 5 capturas **nuevas y distintas**, generadas con otra semilla (≈ 95 imágenes, ≈ 24 por clase).
- Cada captura se endereza con OpenCV y se recorta en 32 imágenes. Cada recorte se guarda en la carpeta de su clase.
- La separación es **por captura completa**, así que ninguna imagen de prueba sale de una foto de entrenamiento.
- Esto supera el mínimo de la guía (6 por clase: 4 de entrenamiento y 2 de prueba).

### 5. Resultado esperado

- Un modelo **HOG + SVM** que clasifica cada vehículo en una de las 4 clases.
- Accuracy, precisión, recall y F1 por clase, y matriz de confusión sobre las imágenes de prueba.
- `inventario_por_foto.json`: cuántos carros, motos, camionetas y cuatrimotos hay, dónde están y cuántas plazas quedan libres.
- **Consola en la terminal de VS Code** con los comandos `resumen`, `contar`, `donde`, `libres`, `mapa` y `comparar`.

### Distribución de tareas

| Integrante | Responsabilidad |
|---|---|
| Oscar Ailthoon Espinoza Nieto | Generador y capturas (2.3), repositorio y entrega (Fase 3) |
| Jorcaef Vicente Rivera Cusihuaman | OpenCV: `comun.py` y `preparar_dataset.py` (2.4–2.5) |
| Iarley Josue Ramirez Lligua | Entrenamiento y evaluación: `entrenar_modelo.py` y `evaluar_modelo.py` (2.6–2.7) |
| Wilder Ronald Ccasani Quispe | Predicción, consola, README e interpretación de resultados (2.8–2.11) |

---

# FASE 2 – Desarrollo del prototipo en laboratorio

## 2.1 Preparar el entorno

Abrir en **VS Code** la carpeta `Estacionamiento Inteligente\Estacionamiento Inteligente` (la que tiene `generar_parqueo.py`). Abrir la terminal con `Ctrl + ñ`.

✅ La `.venv` de esta PC ya tiene todo instalado. En **otra PC** (por ejemplo, la del laboratorio), creen el entorno virtual:

```powershell
python -m venv .venv
```

Instalar las librerías:

```powershell
.venv\Scripts\python -m pip install "opencv-python<5" numpy scikit-learn joblib matplotlib
```

> Se usa OpenCV 4.x porque en OpenCV 5 `cv2.HOGDescriptor` ya no viene en el paquete base.

Todos los comandos de esta guía usan `.venv\Scripts\python`, así que no hace falta activar el entorno.

Crear **`requirements.txt`**:

```text
opencv-python>=4.8,<5
numpy
scikit-learn
joblib
matplotlib
```

Crear **`.gitignore`**:

```text
.venv/
__pycache__/
*.pyc
```

## 2.2 Estructura final del proyecto

```text
Estacionamiento Inteligente/
├── parking-generator/index.html     ← generador HTML/JS
├── generar_parqueo.py               ← generador Python
├── capturas/                        ← fotos completas 4×8 + JSON (paso 2.3)
│   ├── entrenamiento/  captura_001 … captura_015
│   └── evaluacion/     captura_031 … captura_035
├── dataset/                         ← lo crea preparar_dataset.py
│   ├── train/  carro/  moto/  camioneta/  cuatrimoto/
│   └── test/   carro/  moto/  camioneta/  cuatrimoto/
├── modelo/
│   ├── modelo_hog_svm.joblib        ← lo crea entrenar_modelo.py
│   └── umbral_libre.json            ← lo crea preparar_dataset.py
├── resultados/                      ← evidencias
├── comun.py
├── preparar_dataset.py
├── entrenar_modelo.py
├── evaluar_modelo.py
├── predecir_estacionamiento.py
├── consulta.py
├── requirements.txt
├── .gitignore
├── README.md
├── enlace_repositorio.txt
└── PROPUESTA_ESTACIONAMIENTO_INTELIGENTE.md
```

## 2.3 Obtener las imágenes (generador)

✅ **Ya hecho.** Las capturas antiguas (sin cuatrimotos) están en `_capturas_antiguas/` y las nuevas en `capturas/`. **No borren `dataset/`**: ahí está el dataset nuevo. Si regeneran las capturas, `preparar_dataset.py` reconstruye `dataset/train` y `dataset/test` solo.

Generar 15 capturas de entrenamiento:

```powershell
.venv\Scripts\python generar_parqueo.py --n 15 --inicio 1 --salida capturas/entrenamiento --semilla 1
```

Generar 5 capturas de prueba (otra semilla, así son distintas):

```powershell
.venv\Scripts\python generar_parqueo.py --n 5 --inicio 31 --salida capturas/evaluacion --semilla 2
```

Comprobar que ya aparecen cuatrimotos (debe mostrar varias líneas):

```powershell
Select-String -Path capturas\entrenamiento\*.json -Pattern cuatrimoto | Select-Object -First 5
```

**Opción con el generador HTML** (por ejemplo, para mostrarlo en la revisión o agregar capturas a mano):
1. Abrir `parking-generator/index.html` en el navegador.
2. Elegir una distribución (Equilibrada, Lleno, Predominio de cuatrimotos…) y pulsar **Nueva apariencia**.
3. Poner el número de captura y pulsar **Datos JSON** y **Descargar PNG**. Los dos archivos deben tener el **mismo nombre base**.
4. Copiarlos a `capturas/entrenamiento` o `capturas/evaluacion`.
   - Un PNG descargado directo se usa entero, sin marcar esquinas.
   - Si en cambio fotografían la pantalla con el celular (**Modo captura**), el script abrirá una ventana para hacer **clic en las 4 esquinas** del estacionamiento.

## 2.4 Código: funciones comunes (`comun.py`)

Aquí está toda la lógica de OpenCV: **leer y validar → corregir la perspectiva → recortar las 32 plazas → escala de grises, 64×64 y ecualización → HOG**, más la regla para detectar plazas vacías.

```python
"""Funciones compartidas: lectura, validación, perspectiva, recortes, HOG y plaza vacía."""
import json
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
CAPTURAS = BASE / "capturas"
DATASET = BASE / "dataset"
RUTA_MODELO = BASE / "modelo" / "modelo_hog_svm.joblib"
RUTA_UMBRAL = BASE / "modelo" / "umbral_libre.json"
RESULTADOS = BASE / "resultados"

CLASES = ["carro", "moto", "camioneta", "cuatrimoto"]    # las 4 clases del modelo
LIBRE = "libre"                                          # plaza vacía: la detecta OpenCV, no es clase
RENOMBRAR = {"auto": "carro"}                            # el generador usa "auto"
EXTENSIONES = (".jpg", ".jpeg", ".png")

FILAS, COLUMNAS = 4, 8
LETRAS = "ABCD"
LAYOUT_POR_DEFECTO = {"lote_ancho": 1020, "lote_alto": 690, "celda": 120,
                      "x0": 30, "ys": [70, 190, 380, 500]}

TAM = (64, 64)
# HOG: ventana 64x64, bloque 16x16, paso 8x8, celda 8x8, 9 orientaciones -> 1764 valores
HOG = cv2.HOGDescriptor(TAM, (16, 16), (8, 8), (8, 8), 9)


# ---------- lectura y validación ----------
def leer_imagen(ruta):
    """Lee una imagen con OpenCV y valida que no esté vacía o dañada."""
    img = cv2.imread(str(ruta))
    if img is None or img.size == 0:
        raise ValueError(f"No se pudo leer la imagen: {ruta}")
    return img


def listar_fotos(carpeta):
    return sorted(p for p in Path(carpeta).glob("*") if p.suffix.lower() in EXTENSIONES)


def leer_json(ruta_img):
    """Devuelve el JSON con el mismo nombre que la imagen, o None si no existe."""
    ruta = Path(ruta_img).with_suffix(".json")
    if not ruta.exists():
        return None
    return json.loads(ruta.read_text(encoding="utf-8"))


def normalizar_clase(k):
    return RENOMBRAR.get(k, k)


def validar_etiquetas(clases, ruta):
    """Comprueba que el JSON tenga 4 filas x 8 columnas con clases conocidas."""
    if len(clases) != FILAS or any(len(f) != COLUMNAS for f in clases):
        raise ValueError(f"{ruta}: se esperaban {FILAS}x{COLUMNAS} plazas")
    validas = set(CLASES) | {LIBRE}
    for fila in clases:
        for k in fila:
            if normalizar_clase(k) not in validas:
                raise ValueError(f"{ruta}: clase desconocida '{k}'")


def codigo_plaza(f, c):
    return f"{LETRAS[f]}{c + 1}"


# ---------- perspectiva y recortes ----------
def seleccionar_esquinas(img):
    """Clic en las 4 esquinas del estacionamiento: sup-izq, sup-der, inf-der, inf-izq."""
    escala = min(1.0, 1200 / img.shape[1])
    vista = cv2.resize(img, None, fx=escala, fy=escala)
    pts = []
    ventana = "Clic: sup-izq, sup-der, inf-der, inf-izq (Esc cancela)"

    def clic(evento, x, y, flags, param):
        if evento == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x / escala, y / escala))
            cv2.circle(vista, (x, y), 6, (0, 0, 255), -1)
            cv2.imshow(ventana, vista)

    cv2.namedWindow(ventana)
    cv2.setMouseCallback(ventana, clic)
    cv2.imshow(ventana, vista)
    while len(pts) < 4:
        if cv2.waitKey(20) == 27:
            break
    cv2.destroyWindow(ventana)
    if len(pts) < 4:
        raise SystemExit("Selección de esquinas cancelada")
    return pts


def obtener_esquinas(ruta_img, img, manual=False):
    """Esquinas del lote en la foto: del JSON (solo geometría), imagen completa o clics."""
    datos = leer_json(ruta_img)
    layout = (datos or {}).get("layout", LAYOUT_POR_DEFECTO)
    if not manual and datos and "esquinas" in datos:
        return datos["esquinas"], layout
    h, w = img.shape[:2]
    if not manual and (w, h) == (layout["lote_ancho"], layout["lote_alto"]):
        return [[0, 0], [w, 0], [w, h], [0, h]], layout      # PNG directo del generador HTML
    return seleccionar_esquinas(img), layout


def enderezar(img, esquinas, layout):
    """Corrige la perspectiva para obtener una vista frontal del lote."""
    w, h = layout["lote_ancho"], layout["lote_alto"]
    src = np.float32(esquinas)
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w, h))


def recortar_plazas(lote, layout):
    """Devuelve [(codigo, fila, columna, recorte)] para las 32 plazas."""
    c, x0 = layout["celda"], layout["x0"]
    plazas = []
    for f, y in enumerate(layout["ys"]):
        for col in range(COLUMNAS):
            x = x0 + col * c
            plazas.append((codigo_plaza(f, col), f, col, lote[y:y + c, x:x + c].copy()))
    return plazas


# ---------- plaza vacía (regla de OpenCV, no es parte del modelo) ----------
def brillo_lote(lote):
    """Brillo típico del pavimento en la foto (mediana de grises del lote enderezado)."""
    return float(np.median(cv2.cvtColor(lote, cv2.COLOR_BGR2GRAY)))


def densidad_bordes(recorte, brillo):
    """Proporción de píxeles de borde (Canny) en el centro de la plaza.

    Los umbrales de Canny se ajustan al brillo de cada foto (0.5x y 1.2x la mediana):
    con umbrales fijos, una foto oscura casi no tiene bordes y una clara tiene demasiados.
    """
    gris = cv2.GaussianBlur(cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    m = 14                                     # quita las líneas blancas que dividen las plazas
    return float((cv2.Canny(gris[m:-m, m:-m], 0.5 * brillo, 1.2 * brillo) > 0).mean())


# ---------- preprocesamiento y características ----------
def preparar(img):
    """Escala de grises, 64x64 y ecualización (reduce el efecto de la iluminación)."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, TAM, interpolation=cv2.INTER_AREA)
    return cv2.equalizeHist(img)


def extraer_hog(img):
    return HOG.compute(preparar(img)).ravel()


def cargar_carpeta(carpeta):
    """Lee dataset/<split>/<clase>/*.png -> X (HOG), y (clase), grupos (captura), rutas."""
    X, y, grupos, rutas = [], [], [], []
    for clase in CLASES:
        for archivo in sorted((Path(carpeta) / clase).glob("*.png")):
            img = leer_imagen(archivo)
            X.append(extraer_hog(img))
            y.append(clase)
            grupos.append(archivo.stem.rsplit("_", 1)[0])   # captura_001_A1 -> captura_001
            rutas.append(str(archivo))
    if not X:
        raise SystemExit(f"No hay imágenes en {carpeta}. Ejecuta antes preparar_dataset.py")
    return np.array(X, np.float32), np.array(y), np.array(grupos), rutas
```

**Decisiones para explicar:**
- **Corrección de perspectiva** (`getPerspectiveTransform` + `warpPerspective`): la foto viene inclinada. Al enderezarla, cada plaza queda en una posición fija y se recorta por coordenadas.
- **Escala de grises:** la clase depende de la **forma** y los colores de los vehículos son aleatorios. Así el modelo no aprende el color.
- **64×64:** HOG necesita un tamaño fijo, y 64×64 conserva la silueta con pocas características.
- **`equalizeHist`:** compensa las diferencias de brillo entre fotos.
- **HOG:** histograma de orientaciones de bordes. Describe la silueta: moto delgada, cuatrimoto con 4 ruedas anchas, camioneta con caja de carga.
- **Plaza vacía con Canny:** una plaza vacía tiene muy pocos bordes y un vehículo tiene muchos. El umbral **no se inventa**: se calcula con los datos de entrenamiento (paso 2.5).
- **Umbrales de Canny según el brillo de la foto (`brillo_lote`):** con umbrales fijos (50/150), en las fotos oscuras casi no había bordes y en las claras sobraban, y el acierto de plaza vacía en test fue 0.919. Al usar 0.5× y 1.2× la mediana de brillo del lote, subió a **0.994**.

## 2.5 Código: preparar el dataset (`preparar_dataset.py`)

```python
"""Recorta cada captura 4x8 en plazas, guarda los vehículos en dataset/<split>/<clase>/
y calcula el umbral de OpenCV para reconocer plazas vacías."""
import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2

from comun import (CAPTURAS, CLASES, DATASET, LIBRE, RESULTADOS, RUTA_UMBRAL, brillo_lote, densidad_bordes,
                   enderezar, leer_imagen, leer_json, listar_fotos, normalizar_clase,
                   obtener_esquinas, recortar_plazas, validar_etiquetas)


def procesar(carpeta_fotos, destino, manual):
    conteo = {c: 0 for c in CLASES}
    libres, muestras = 0, []                     # muestras: (densidad de bordes, es_libre)
    fotos = listar_fotos(carpeta_fotos)
    if not fotos:
        raise SystemExit(f"No hay fotos en {carpeta_fotos}")
    for ruta in fotos:
        try:
            img = leer_imagen(ruta)
        except ValueError as e:
            print("  [omitida]", e)
            continue
        datos = leer_json(ruta)
        if datos is None or "clases" not in datos:
            print(f"  [omitida] {ruta.name}: falta su JSON con las clases")
            continue
        validar_etiquetas(datos["clases"], ruta)
        esquinas, layout = obtener_esquinas(ruta, img, manual)
        lote = enderezar(img, esquinas, layout)
        brillo = brillo_lote(lote)
        for cod, f, c, recorte in recortar_plazas(lote, layout):
            clase = normalizar_clase(datos["clases"][f][c])
            muestras.append((densidad_bordes(recorte, brillo), clase == LIBRE))
            if clase == LIBRE:                   # las plazas vacías no son una de las 4 clases
                libres += 1
                continue
            carpeta = Path(destino) / clase
            carpeta.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(carpeta / f"{ruta.stem}_{cod}.png"), recorte)
            conteo[clase] += 1
        print(f"  {ruta.name}: 32 plazas procesadas")
    return conteo, libres, len(fotos), muestras


def elegir_umbral(muestras):
    """Umbral de densidad de bordes que mejor separa plaza vacía de ocupada."""
    valores = sorted({d for d, _ in muestras})
    if len(valores) < 2:
        return 0.0, 0.0
    mejor_u, mejor_acc = 0.0, -1.0
    for a, b in zip(valores, valores[1:]):
        u = (a + b) / 2
        acc = sum((d < u) == es_libre for d, es_libre in muestras) / len(muestras)
        if acc > mejor_acc:
            mejor_u, mejor_acc = u, acc
    return mejor_u, mejor_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manual", action="store_true", help="marcar esquinas con clics")
    a = ap.parse_args()

    for split in ("train", "test"):              # empezar limpio
        if (DATASET / split).exists():
            shutil.rmtree(DATASET / split)

    print("Entrenamiento:")
    tr, lib_tr, n_tr, m_tr = procesar(CAPTURAS / "entrenamiento", DATASET / "train", a.manual)
    print("Prueba:")
    te, lib_te, n_te, m_te = procesar(CAPTURAS / "evaluacion", DATASET / "test", a.manual)

    # Umbral para plaza vacía: se calcula SOLO con entrenamiento y se comprueba en prueba
    umbral, acc_tr = elegir_umbral(m_tr)
    acc_te = sum((d < umbral) == es_libre for d, es_libre in m_te) / max(1, len(m_te))
    RUTA_UMBRAL.parent.mkdir(exist_ok=True)
    RUTA_UMBRAL.write_text(json.dumps({"umbral": umbral, "acierto_train": acc_tr,
                                       "acierto_test": acc_te}, indent=1), encoding="utf-8")

    RESULTADOS.mkdir(exist_ok=True)
    print(f"\nFotos: {n_tr} de entrenamiento, {n_te} de prueba")
    print(f"{'Clase':<12}{'Train':>7}{'Test':>7}{'Total':>7}")
    with open(RESULTADOS / "distribucion_dataset.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clase", "train", "test", "total"])
        for c in CLASES:
            print(f"{c:<12}{tr[c]:>7}{te[c]:>7}{tr[c] + te[c]:>7}")
            w.writerow([c, tr[c], te[c], tr[c] + te[c]])
            if tr[c] < 4 or te[c] < 2:
                print(f"  ⚠ '{c}' no cumple el mínimo (4 train / 2 test): generen más capturas")
        print(f"{'TOTAL':<12}{sum(tr.values()):>7}{sum(te.values()):>7}"
              f"{sum(tr.values()) + sum(te.values()):>7}")
    print(f"\nPlazas vacías (no entran al modelo): {lib_tr} train, {lib_te} test")
    print(f"Umbral de plaza vacía (densidad de bordes): {umbral:.4f}"
          f" | acierto train {acc_tr:.3f} | acierto test {acc_te:.3f}")


if __name__ == "__main__":
    main()
```

## 2.6 Código: entrenar el modelo (`entrenar_modelo.py`)

```python
"""Entrena HOG + SVM con las 4 clases de dataset/train y guarda el modelo."""
import joblib
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from comun import CLASES, DATASET, RESULTADOS, RUTA_MODELO, TAM, cargar_carpeta

X, y, grupos, _ = cargar_carpeta(DATASET / "train")
print(f"Imágenes de entrenamiento: {len(y)} | características HOG por imagen: {X.shape[1]}")
for c in CLASES:
    print(f"  {c}: {(y == c).sum()}")

modelo = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale"))

# Validación cruzada agrupando por captura: las imágenes de una misma foto
# nunca quedan repartidas entre entrenamiento y validación (evita fuga de información).
n = min(5, len(set(grupos)))
scores = cross_val_score(modelo, X, y, groups=grupos, cv=GroupKFold(n_splits=n))
print(f"Validación cruzada ({n} grupos por captura): {scores.mean():.3f} ± {scores.std():.3f}")

modelo.fit(X, y)
RUTA_MODELO.parent.mkdir(exist_ok=True)
joblib.dump({"modelo": modelo, "clases": CLASES, "tam": TAM}, RUTA_MODELO)
print(f"Modelo guardado en {RUTA_MODELO}")

RESULTADOS.mkdir(exist_ok=True)
(RESULTADOS / "entrenamiento.txt").write_text(
    f"Clases: {CLASES}\n"
    f"Imágenes de entrenamiento: {len(y)}\n"
    f"Características HOG: {X.shape[1]}\n"
    f"Modelo: StandardScaler + SVC(kernel=rbf, C=10, gamma=scale)\n"
    f"Validación cruzada por captura ({n} folds): {scores.mean():.3f} ± {scores.std():.3f}\n"
    f"Scores por fold: {[round(float(s), 3) for s in scores]}\n", encoding="utf-8")
```

**Por qué SVM con kernel RBF:** funciona bien con pocos datos y muchas características (1764 valores HOG), y el kernel RBF separa clases que no son linealmente separables. `StandardScaler` pone las características en la misma escala, algo que el SVM necesita. Es el enfoque que recomienda la guía (proyecto de la tienda inteligente). Se usa el `SVC` de scikit-learn porque se guarda con `joblib` y trae las métricas listas.

## 2.7 Código: evaluar con las imágenes de prueba (`evaluar_modelo.py`)

```python
"""Carga el modelo guardado y clasifica las imágenes reservadas en dataset/test."""
import csv

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix)

from comun import CLASES, DATASET, RESULTADOS, RUTA_MODELO, cargar_carpeta

modelo = joblib.load(RUTA_MODELO)["modelo"]
X, y, grupos, rutas = cargar_carpeta(DATASET / "test")
pred = modelo.predict(X)

acc = accuracy_score(y, pred)
reporte = classification_report(y, pred, labels=CLASES, digits=3, zero_division=0)
cm = confusion_matrix(y, pred, labels=CLASES)

print(f"Imágenes de prueba: {len(y)}")
print(f"Accuracy: {acc:.3f}\n")
print(reporte)
print("Matriz de confusión (filas = real, columnas = predicho):")
print(f"{'':<12}" + "".join(f"{c:>12}" for c in CLASES))
for c, fila in zip(CLASES, cm):
    print(f"{c:<12}" + "".join(f"{v:>12}" for v in fila))

RESULTADOS.mkdir(exist_ok=True)
with open(RESULTADOS / "predicciones_test.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["imagen", "real", "predicha", "correcta"])
    for r, real, p in zip(rutas, y, pred):
        w.writerow([r.split("dataset")[-1], real, p, real == p])

errores = [(r, real, p) for r, real, p in zip(rutas, y, pred) if real != p]
print(f"\nErrores: {len(errores)}")
for r, real, p in errores:
    print(f"  {r.split('dataset')[-1]}  real={real}  predicho={p}")

with open(RESULTADOS / "metricas.txt", "w", encoding="utf-8") as f:
    f.write(f"Imágenes de prueba: {len(y)}\nAccuracy: {acc:.3f}\n\n{reporte}\n")
    f.write("Matriz de confusión (filas = real, columnas = predicho)\n")
    f.write(f"{CLASES}\n{cm}\n")

ConfusionMatrixDisplay(cm, display_labels=CLASES).plot(cmap="Blues", values_format="d")
plt.title(f"HOG + SVM – prueba (accuracy = {acc:.3f})")
plt.savefig(RESULTADOS / "matriz_confusion.png", dpi=150, bbox_inches="tight")
print("\nEvidencias guardadas en resultados/")
```

## 2.8 Código: predecir un estacionamiento completo (`predecir_estacionamiento.py`)

Para cada plaza: si la regla de OpenCV dice que está vacía, la marca `libre`; si no, el **SVM** decide entre las 4 clases. **Las clases reales del JSON se leen solo después de predecir**, para comparar.

```python
"""Predice las 32 plazas de cada captura y genera el inventario del estacionamiento."""
import argparse
import json
from pathlib import Path

import cv2
import joblib

from comun import (CAPTURAS, CLASES, LIBRE, RESULTADOS, RUTA_MODELO, RUTA_UMBRAL,
                   brillo_lote, densidad_bordes, enderezar, extraer_hog, leer_imagen, leer_json,
                   listar_fotos, normalizar_clase, obtener_esquinas, recortar_plazas)

COLOR = {LIBRE: (0, 200, 0), "carro": (255, 140, 0), "moto": (0, 200, 255),
         "camioneta": (0, 0, 230), "cuatrimoto": (200, 0, 200)}

ap = argparse.ArgumentParser()
ap.add_argument("fotos", nargs="*", help="rutas de fotos (por defecto capturas/evaluacion)")
ap.add_argument("--manual", action="store_true", help="marcar esquinas con clics")
a = ap.parse_args()

modelo = joblib.load(RUTA_MODELO)["modelo"]
umbral = json.loads(RUTA_UMBRAL.read_text(encoding="utf-8"))["umbral"]
fotos = [Path(p) for p in a.fotos] or listar_fotos(CAPTURAS / "evaluacion")
(RESULTADOS / "anotadas").mkdir(parents=True, exist_ok=True)
inventario = {}

for ruta in fotos:
    img = leer_imagen(ruta)
    esquinas, layout = obtener_esquinas(ruta, img, a.manual)
    lote = enderezar(img, esquinas, layout)
    brillo = brillo_lote(lote)
    plazas = recortar_plazas(lote, layout)

    pred = []
    for cod, f, c, recorte in plazas:
        if densidad_bordes(recorte, brillo) < umbral:
            pred.append(LIBRE)                                       # regla de OpenCV
        else:
            pred.append(str(modelo.predict([extraer_hog(recorte)])[0]))   # HOG + SVM

    grid = [[None] * 8 for _ in range(4)]
    anotada = lote.copy()
    for (cod, f, c, _), p in zip(plazas, pred):
        grid[f][c] = p
        x, y, s = layout["x0"] + c * layout["celda"], layout["ys"][f], layout["celda"]
        cv2.rectangle(anotada, (x + 3, y + 3), (x + s - 3, y + s - 3), COLOR[p], 3)
        cv2.putText(anotada, p, (x + 6, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR[p], 2)
    cv2.imwrite(str(RESULTADOS / "anotadas" / f"{ruta.stem}_anotada.jpg"), anotada)

    conteo = {k: pred.count(k) for k in [LIBRE] + CLASES}
    ocupadas = len(pred) - conteo[LIBRE]
    inventario[ruta.stem] = {
        "total": len(pred),
        "libres": conteo[LIBRE],
        "ocupadas": ocupadas,
        "ocupacion_pct": round(100 * ocupadas / len(pred), 1),
        "conteo": conteo,
        "plazas": grid,
    }
    linea = f"{ruta.stem}: ocupación {inventario[ruta.stem]['ocupacion_pct']}% {conteo}"

    datos = leer_json(ruta)                     # recién ahora se miran las clases reales
    if datos and "clases" in datos:
        reales = [normalizar_clase(datos["clases"][f][c]) for _, f, c, _ in plazas]
        aciertos = sum(r == p for r, p in zip(reales, pred))
        inventario[ruta.stem]["aciertos_vs_json"] = f"{aciertos}/{len(pred)}"
        linea += f" | aciertos {aciertos}/{len(pred)}"
    print(linea)

with open(RESULTADOS / "inventario_por_foto.json", "w", encoding="utf-8") as f:
    json.dump(inventario, f, indent=1, ensure_ascii=False)
print("Inventario guardado en resultados/inventario_por_foto.json")
print("Imágenes anotadas en resultados/anotadas/")
```

## 2.9 Código: consola de consulta (`consulta.py`)

```python
"""Consola para consultar el inventario del estacionamiento generado por el modelo."""
import json

from comun import CLASES, LETRAS, LIBRE, RESULTADOS

TODAS = [LIBRE] + CLASES
SIMBOLO = {LIBRE: ".", "carro": "C", "moto": "M", "camioneta": "K", "cuatrimoto": "Q"}
AYUDA = """Comandos:
  fotos                    lista las fotos analizadas
  resumen <foto>           total, libres, ocupadas, % de ocupación y conteo por tipo
  contar <foto> <clase>    cantidad de carro, moto, camioneta, cuatrimoto o libre
  donde <foto> <clase>     plazas donde está esa clase
  libres <foto>            plazas libres
  mapa <foto>              cuadrícula 4x8 en texto
  comparar                 tabla con todas las fotos
  ayuda | salir"""

inv = json.loads((RESULTADOS / "inventario_por_foto.json").read_text(encoding="utf-8"))


def foto_valida(nombre):
    if nombre not in inv:
        print("Foto no encontrada. Disponibles:", ", ".join(inv))
        return None
    return inv[nombre]


def ubicaciones(d, clase):
    return [f"{LETRAS[f]}{c + 1}" for f, fila in enumerate(d["plazas"])
            for c, k in enumerate(fila) if k == clase]


print("Estacionamiento Inteligente – consulta\n" + AYUDA)
while True:
    partes = input("\n> ").strip().split()
    if not partes:
        continue
    cmd, args = partes[0].lower(), partes[1:]
    if cmd == "salir":
        break
    elif cmd == "ayuda":
        print(AYUDA)
    elif cmd == "fotos":
        print(", ".join(inv))
    elif cmd == "comparar":
        print(f"{'Foto':<14}{'Ocup.%':>7}  " + "".join(f"{c:>12}" for c in TODAS))
        for nombre, d in inv.items():
            print(f"{nombre:<14}{d['ocupacion_pct']:>7}  "
                  + "".join(f"{d['conteo'][c]:>12}" for c in TODAS))
    elif cmd in ("resumen", "libres", "mapa") and len(args) == 1:
        d = foto_valida(args[0])
        if not d:
            continue
        if cmd == "resumen":
            print(f"Plazas: {d['total']} | Libres: {d['libres']} | Ocupadas: {d['ocupadas']}"
                  f" | Ocupación: {d['ocupacion_pct']}%")
            print(" | ".join(f"{c}: {d['conteo'][c]}" for c in CLASES))
        elif cmd == "libres":
            print("Libres:", ", ".join(ubicaciones(d, LIBRE)) or "ninguna")
        else:
            print("    " + " ".join(str(c) for c in range(1, 9)))
            for f, fila in enumerate(d["plazas"]):
                print(f"  {LETRAS[f]} " + " ".join(SIMBOLO[k] for k in fila))
            print("  . libre  C carro  M moto  K camioneta  Q cuatrimoto")
    elif cmd in ("contar", "donde") and len(args) == 2:
        d = foto_valida(args[0])
        if not d:
            continue
        clase = args[1].lower()
        if clase not in TODAS:
            print("Clase inválida. Usa:", ", ".join(TODAS))
        elif cmd == "contar":
            print(f"{clase}: {d['conteo'][clase]}")
        else:
            print(f"{clase}:", ", ".join(ubicaciones(d, clase)) or "ninguna")
    else:
        print("Comando no reconocido. Escribe 'ayuda'.")
```

## 2.10 Ejecutar todo en orden

**1. Preparar el dataset** (leer, validar, enderezar, recortar y organizar por clase):

```powershell
.venv\Scripts\python preparar_dataset.py
```

**2. Entrenar el modelo:**

```powershell
.venv\Scripts\python entrenar_modelo.py
```

**3. Evaluar con las imágenes de prueba:**

```powershell
.venv\Scripts\python evaluar_modelo.py
```

**4. Predecir los estacionamientos completos:**

```powershell
.venv\Scripts\python predecir_estacionamiento.py
```

**5. Consultar:**

```powershell
.venv\Scripts\python consulta.py
```

Ejemplo dentro de la consola:

```text
> resumen captura_031
> contar captura_031 cuatrimoto
> donde captura_031 camioneta
> mapa captura_031
> comparar
> salir
```

**Evidencias que deben quedar en `resultados/`:**
- `distribucion_dataset.csv`: imágenes por clase en train y test.
- `entrenamiento.txt`: modelo y validación cruzada.
- `metricas.txt`: accuracy, precisión, recall, F1 y matriz de confusión.
- `matriz_confusion.png`: gráfico de la matriz.
- `predicciones_test.csv`: predicción de cada imagen de prueba.
- `inventario_por_foto.json`: estado de cada plaza.
- `anotadas/*.jpg`: fotos enderezadas con la clase predicha en cada plaza.
- **Capturas de pantalla de la terminal** de cada paso, en `resultados/capturas_terminal/`.

> **Si algo falla:**
> - `ModuleNotFoundError: cv2` → falta el paso 2.1.
> - `No hay fotos en capturas/...` → falta el paso 2.3.
> - Aparece `⚠ no cumple el mínimo` → generen más capturas (por ejemplo `--n 25`).
> - Los recortes salen desalineados → revisen el orden de las esquinas: sup-izq, sup-der, inf-der, inf-izq.
> - Pueden usar IA para depurar, pero deben entender y poder explicar cada cambio.

## 2.11 Análisis de resultados

Completen con **sus números reales** (los imprime `preparar_dataset.py` y `evaluar_modelo.py`).

**Distribución del dataset**

| Clase | Train | Test | Total |
|---|---|---|---|
| carro | 61 | 26 | 87 |
| moto | 86 | 27 | 113 |
| camioneta | 66 | 21 | 87 |
| cuatrimoto | 85 | 21 | 106 |
| **Total** | **298** | **95** | **393** |

- Accuracy en prueba: **1.000** (95/95, sin confusiones)
- Validación cruzada: **0.997 ± 0.007**
- Acierto de la regla de plaza vacía en test: **0.994**
- Plazas completas bien clasificadas en las 5 capturas de prueba: **159/160**

**Lo que pasó de verdad:** el SVM no se equivocó en ninguna de las 4 clases. El único error fue la moto azul de la plaza **B7 de `captura_031`**, que la regla de bordes marcó como `libre`. Es delgada y oscura sobre pavimento oscuro, así que tiene pocos bordes y nunca llegó al SVM.

**Interpretación (guía para redactarla):**
- **Confusión más probable: `moto` ↔ `cuatrimoto`.** Las dos son pequeñas, tienen manubrio y un asiento central. Las diferencia que la cuatrimoto tiene 4 ruedas anchas y es más ancha.
- **Segunda confusión probable: `carro` ↔ `camioneta`.** Las dos son rectángulos grandes con parabrisas. La camioneta se distingue por la caja de carga con líneas.
- Revisen en la matriz qué confusión ocurrió de verdad y busquen esas imágenes en `predicciones_test.csv` para explicar por qué.
- Si el vehículo está girado o desplazado, o las esquinas se marcaron mal, parte de la plaza vecina entra en el recorte y eso causa errores.

**Limitaciones:**
- Dataset pequeño, hecho con ilustraciones controladas. **No demuestra** que reconozca vehículos reales, lluvia, sombras fuertes ni oclusiones.
- Las plazas de una misma foto comparten iluminación y ángulo, así que no son observaciones independientes. Por eso la validación se agrupa por captura.
- La plaza vacía se detecta con una regla de bordes. Una mancha grande en el piso podría confundirla.
- Las esquinas salen del JSON o se marcan a mano; no se detectan automáticamente.
- **Mejoras:** más capturas, fotos reales, detección automática de esquinas y una red convolucional (CNN).

## 2.12 Actualizar la propuesta

En `PROPUESTA_ESTACIONAMIENTO_INTELIGENTE.md`, cambien:

1. **Integrantes:** Oscar Ailthoon Espinoza Nieto, Jorcaef Vicente Rivera Cusihuaman, Iarley Josue Ramirez Lligua, Wilder Ronald Ccasani Quispe.
2. **Tabla de clases:** dejen solo las 4 clases `carro`, `moto`, `camioneta` y `cuatrimoto`, y agreguen esta nota: *"La plaza vacía no es una clase del modelo; se detecta con una regla de OpenCV (densidad de bordes) solo para el inventario de ocupación."*
3. **Sección 5:** *"clasificación multiclase de cada vehículo (4 clases)"* y *"SVC de scikit-learn, kernel RBF"*.
4. **Sección 8:** cambien *"no se suben al repositorio público"* por *"se suben al repositorio, organizadas por clase en dataset/train y dataset/test"*.
5. **Sección 10:** la tabla de tareas de la Fase 1, con los nombres.

---

# FASE 3 – Entrega: subir al repositorio

### 3.1 `README.md`

```markdown
# Estacionamiento Inteligente – Clasificación de vehículos con HOG + SVM

**Integrantes:**
- Oscar Ailthoon Espinoza Nieto
- Jorcaef Vicente Rivera Cusihuaman
- Iarley Josue Ramirez Lligua
- Wilder Ronald Ccasani Quispe

## Problema
Los estacionamientos no saben en tiempo real qué tipo de vehículo ocupa cada plaza.
El prototipo clasifica cada vehículo de una imagen cenital (4×8 plazas) para contar,
asignar espacios por tamaño, cobrar la tarifa correcta y medir la ocupación.

## Clases (4)
carro, moto, camioneta, cuatrimoto.
(La plaza vacía se detecta con una regla de OpenCV y no es una clase del modelo).

## Obtención de imágenes
Generador propio: parking-generator/index.html (HTML/JS) y generar_parqueo.py.
15 capturas de entrenamiento y 5 de prueba (semillas distintas), recortadas por plaza.

## Flujo
Captura → OpenCV (lectura, validación, perspectiva, 32 recortes, gris 64×64, HOG) → SVM → inventario → consola

## Cómo ejecutar
pip install -r requirements.txt
python generar_parqueo.py --n 15 --inicio 1 --salida capturas/entrenamiento --semilla 1
python generar_parqueo.py --n 5 --inicio 31 --salida capturas/evaluacion --semilla 2
python preparar_dataset.py
python entrenar_modelo.py
python evaluar_modelo.py
python predecir_estacionamiento.py
python consulta.py

## Resultados
(tabla de distribución, accuracy y validación cruzada)

![Matriz de confusión](resultados/matriz_confusion.png)

(interpretación de la confusión observada)

## Limitaciones
(copiar de la sección 2.11)
```

### 3.2 Crear el repositorio en GitHub

1. Entrar a https://github.com y pulsar **New repository**.
2. Nombre: `estacionamiento-inteligente`. Elegir **Public**, **no** marcar "Add README" y pulsar **Create repository**.
3. Copiar la URL, por ejemplo `https://github.com/SU_USUARIO/estacionamiento-inteligente.git`.

### 3.3 Subir el proyecto

Si es la primera vez que usan git en la PC, configuren su nombre:

```powershell
git config --global user.name "Oscar Espinoza"
```

Y su correo:

```powershell
git config --global user.email "su_correo@ejemplo.com"
```

Dentro de la carpeta del proyecto:

```powershell
git init
```

```powershell
git add .
```

Revisar que **no** aparezca `.venv/` en la lista:

```powershell
git status
```

```powershell
git commit -m "Estacionamiento Inteligente: generador, dataset 4 clases, HOG+SVM, evaluación y consola"
```

```powershell
git branch -M main
```

```powershell
git remote add origin https://github.com/SU_USUARIO/estacionamiento-inteligente.git
```

```powershell
git push -u origin main
```

> Si les pide iniciar sesión, se abrirá el navegador de GitHub.
> **Alternativa:** si tienen GitHub CLI con sesión iniciada (`gh auth login`), pueden reemplazar los tres últimos pasos por:
> `gh repo create estacionamiento-inteligente --public --source . --push`

### 3.4 `enlace_repositorio.txt`

Crear el archivo con una sola línea:

```text
https://github.com/SU_USUARIO/estacionamiento-inteligente
```

Subirlo también al repositorio:

```powershell
git add enlace_repositorio.txt
```

```powershell
git commit -m "Enlace del repositorio"
```

```powershell
git push
```

Después, entregarlo en el aula virtual.

### 3.5 Verificar en GitHub que esté todo

- [ ] Código del generador (`parking-generator/index.html`, `generar_parqueo.py`)
- [ ] Código de OpenCV, entrenamiento y predicción (`comun.py`, `preparar_dataset.py`, `entrenar_modelo.py`, `evaluar_modelo.py`, `predecir_estacionamiento.py`, `consulta.py`)
- [ ] Dataset: `capturas/` y `dataset/train|test/{carro,moto,camioneta,cuatrimoto}/`
- [ ] Modelo: `modelo/modelo_hog_svm.joblib` y `modelo/umbral_libre.json`
- [ ] Evidencias: `resultados/`
- [ ] `README.md`, `requirements.txt`, `enlace_repositorio.txt`, propuesta actualizada

---

# FASE 4 – Revisión con el docente

**Demostración (unos 5 minutos):**

| Paso | Qué mostrar | Quién |
|---|---|---|
| 1 | `index.html`: armar una distribución y mostrar las 4 formas | Oscar |
| 2 | Carpetas `dataset/train|test/<clase>/` con imágenes | Jorcaef |
| 3 | `preparar_dataset.py`: tabla de distribución y umbral | Jorcaef |
| 4 | `entrenar_modelo.py`: validación cruzada | Iarley |
| 5 | `evaluar_modelo.py`: accuracy y matriz de confusión | Iarley |
| 6 | `predecir_estacionamiento.py` y una imagen de `resultados/anotadas/` | Wilder |
| 7 | `consulta.py`: `resumen`, `contar … cuatrimoto`, `mapa`, `comparar` | Wilder |
| 8 | Interpretación de una confusión y limitaciones | Todos |

**Preguntas probables y respuestas cortas:**

| Pregunta | Respuesta |
|---|---|
| ¿Qué problema resuelven? | Saber qué tipo de vehículo ocupa cada plaza para asignar espacios, cobrar la tarifa correcta y medir la ocupación sin sensores por plaza. |
| ¿Por qué esas 4 clases? | Son los tipos de vehículo con distinto tamaño y tarifa: carro, moto, camioneta y cuatrimoto. |
| ¿Y la plaza vacía? | No es una clase del modelo. Se detecta antes con una regla de OpenCV (densidad de bordes Canny) cuyo umbral se calcula con los datos de entrenamiento. |
| ¿Se diferencian solo por color? | No. Los colores son aleatorios y se trabaja en escala de grises; se diferencian por la forma. |
| ¿Para qué la corrección de perspectiva? | Para que cada plaza quede en una posición fija y se pueda recortar con exactitud. |
| ¿Qué es HOG? | Un histograma de orientaciones de bordes por celdas. Describe la silueta del vehículo. |
| ¿Por qué SVM? | Es eficaz con pocos datos y muchas características. El kernel RBF separa clases no lineales. |
| ¿Cómo evitan la fuga de información? | Train y test son capturas distintas, y la validación cruzada agrupa por captura (`GroupKFold`). |
| ¿El modelo ve el JSON? | El JSON da las etiquetas de entrenamiento y la geometría (esquinas). Al predecir, las clases reales se leen después, solo para medir. |
| ¿Qué confusión vieron? | (La de su matriz; lo más probable es moto ↔ cuatrimoto o carro ↔ camioneta, y explicar por qué.) |
| ¿Funciona con vehículos reales? | No está demostrado. Es un prototipo con ilustraciones; haría falta un dataset de fotos reales. |
| ¿Usaron IA? | Sí, como apoyo para el código (lo permite la guía). Lo probamos y podemos explicar cada parte. |

**Importante:** lleguen antes de las **15:50**. Se descuenta 1 punto por cada bloque de 5 minutos de tardanza.

---

# Checklist final

- [ ] Fase 1 escrita: problema, 4 clases, modalidad, plan de imágenes, resultado esperado y tareas
- [ ] `.venv` recreada y librerías instaladas
- [ ] Capturas antiguas borradas y nuevas generadas en `capturas/` (con cuatrimotos)
- [ ] Los 6 scripts creados y funcionando
- [ ] `dataset/train` y `dataset/test` con las 4 clases (≥ 4 train y ≥ 2 test cada una)
- [ ] Modelo y umbral guardados en `modelo/`
- [ ] Accuracy, matriz de confusión e interpretación
- [ ] Inventario y consola funcionando
- [ ] Propuesta actualizada y README completo con resultados reales
- [ ] Repositorio público con todo subido (sin `.venv`)
- [ ] `enlace_repositorio.txt` entregado
- [ ] Los 4 integrantes saben explicar el código y el modelo
