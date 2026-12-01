"""Funciones compartidas: lectura, validación, esquinas, perspectiva, recortes y HOG."""
import json
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
CAPTURAS = BASE / "capturas"
DATASET = BASE / "dataset"
RUTA_MODELO = BASE / "modelo" / "modelo_hog_svm.joblib"
RESULTADOS = BASE / "resultados"

CLASES = ["carro", "moto", "camioneta", "cuatrimoto", "libre"]   # las 5 clases del modelo
LIBRE = "libre"                                                  # 5ª clase: plaza vacía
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
    validas = set(CLASES)
    for fila in clases:
        for k in fila:
            if normalizar_clase(k) not in validas:
                raise ValueError(f"{ruta}: clase desconocida '{k}'")


def codigo_plaza(f, c):
    return f"{LETRAS[f]}{c + 1}"


# ---------- perspectiva y recortes ----------
def seleccionar_esquinas(img):
    """Clic en las 4 esquinas de la cuadrícula de plazas (esquina exterior de A1, A8, D8 y D1)."""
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


COLORES = {"libre": (0, 200, 0), "carro": (255, 140, 0), "moto": (0, 200, 255),
           "camioneta": (0, 0, 230), "cuatrimoto": (200, 0, 200)}


def dibujar_plazas(lote, layout, etiquetas):
    """Dibuja el recuadro de cada plaza y escribe su clase (etiquetas: matriz 4x8)."""
    vista = lote.copy()
    s, x0 = layout["celda"], layout["x0"]
    for f, y in enumerate(layout["ys"]):
        for c in range(COLUMNAS):
            x = x0 + c * s
            k = etiquetas[f][c]
            col = COLORES.get(k, (255, 255, 255))
            cv2.rectangle(vista, (x + 3, y + 3), (x + s - 3, y + s - 3), col, 3)
            cv2.rectangle(vista, (x + 3, y + 3), (x + s - 3, y + 24), col, -1)   # fondo del texto
            cv2.putText(vista, k, (x + 7, y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)
    return vista


def mostrar_vista(vista, titulo):
    """Muestra la vista previa. Devuelve 'ok' (Enter/espacio), 'repetir' (R) o 'cancelar' (Esc)."""
    ventana = f"{titulo}  |  Enter = aceptar   R = volver a marcar   Esc = cancelar"
    cv2.imshow(ventana, vista)
    while True:
        tecla = cv2.waitKey(0) & 0xFF
        if tecla in (13, 10, 32):
            resultado = "ok"
        elif tecla in (ord("r"), ord("R")):
            resultado = "repetir"
        elif tecla == 27:
            resultado = "cancelar"
        else:
            continue
        cv2.destroyWindow(ventana)
        return resultado


def detectar_esquinas(img):
    """Detecta automáticamente las 4 esquinas de la cuadrícula de plazas con OpenCV.

    1. Máscara de píxeles blancos (saturación baja y brillo alto) en HSV.
    2. Apertura morfológica con un kernel vertical: solo sobreviven las líneas
       verticales largas que separan las plazas (se borran textos y vehículos).
    3. Se toman los extremos de las líneas de la mitad superior (filas A-B) y de
       la inferior (filas C-D): la más a la izquierda y la más a la derecha.
    Devuelve [sup-izq, sup-der, inf-der, inf-izq] o None si no las encuentra.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    blanco = ((hsv[:, :, 1] < 60) & (hsv[:, :, 2] > 170)).astype(np.uint8) * 255
    alto = max(40, img.shape[0] // 20)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, alto))
    verticales = cv2.morphologyEx(blanco, cv2.MORPH_OPEN, kernel)
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(verticales)
    arriba, abajo = [], []
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        if h < 1.6 * alto or w > 40:
            continue
        ys, xs = np.where(etiquetas == i)
        sup = (float(xs[ys == ys.min()].mean()), float(ys.min()))
        inf = (float(xs[ys == ys.max()].mean()), float(ys.max()))
        (arriba if sup[1] < img.shape[0] * 0.4 else abajo).append((sup, inf))
    if len(arriba) < 2 or len(abajo) < 2:
        return None
    esquinas = [min(arriba, key=lambda s: s[0][0])[0], max(arriba, key=lambda s: s[0][0])[0],
                max(abajo, key=lambda s: s[1][0])[1], min(abajo, key=lambda s: s[1][0])[1]]
    area = cv2.contourArea(np.float32(esquinas))
    if area < 0.2 * img.shape[0] * img.shape[1]:          # demasiado pequeña: detección dudosa
        return None
    return esquinas


def esquinas_en_layout(layout):
    """Dónde quedan las 4 esquinas de la cuadrícula en la vista frontal (sin perspectiva)."""
    x0, c, ys = layout["x0"], layout["celda"], layout["ys"]
    x1, y1 = x0 + COLUMNAS * c, ys[-1] + c
    return [[x0, ys[0]], [x1, ys[0]], [x1, y1], [x0, y1]]


def obtener_esquinas(ruta_img, img, manual=False):
    """Esquinas de la cuadrícula en la foto: detección automática o, si falla, clics."""
    layout = LAYOUT_POR_DEFECTO
    h, w = img.shape[:2]
    if not manual and (w, h) == (layout["lote_ancho"], layout["lote_alto"]):
        return esquinas_en_layout(layout), layout           # PNG directo del generador HTML
    if not manual:
        esquinas = detectar_esquinas(img)
        if esquinas is not None:
            return esquinas, layout
        print(f"  No se detectaron las esquinas de {Path(ruta_img).name}: márquelas con clics")
    return seleccionar_esquinas(img), layout


def enderezar(img, esquinas, layout):
    """Corrige la perspectiva: lleva la cuadrícula de la foto a una vista frontal fija."""
    w, h = layout["lote_ancho"], layout["lote_alto"]
    M = cv2.getPerspectiveTransform(np.float32(esquinas), np.float32(esquinas_en_layout(layout)))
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
