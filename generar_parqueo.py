"""Generador de capturas sintéticas de un estacionamiento (4 filas x 8 plazas).

Distribución (vista aérea):
    carril superior
    fila A  (plazas A1-A8)   <- espalda con espalda ->  fila B
    carril central
    fila C                   <- espalda con espalda ->  fila D
    carril inferior

Uso:
  python generar_parqueo.py --n 15 --inicio 1  --salida dataset/entrenamiento --semilla 1
  python generar_parqueo.py --n 5  --inicio 31 --salida dataset/evaluacion    --semilla 2

Cada captura_XXX.jpg viene con captura_XXX.json (clases reales, esquinas y layout).
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

FILAS, COLUMNAS, CELDA = 4, 8, 120
CARRIL, MARGEN = 70, 30
X0 = MARGEN
YS = [CARRIL, CARRIL + CELDA, 2 * CARRIL + 2 * CELDA, 2 * CARRIL + 3 * CELDA]  # y de cada fila
LOTE_W = COLUMNAS * CELDA + 2 * MARGEN
LOTE_H = 3 * CARRIL + FILAS * CELDA
CLASES = ["libre", "auto", "moto", "camioneta", "cuatrimoto"]
LETRAS = "ABCD"
COLORES = [(40, 40, 200), (200, 60, 40), (225, 225, 225), (35, 35, 35),
           (60, 160, 60), (30, 175, 220), (150, 150, 150), (140, 60, 140), (30, 90, 200)]


# ---------- vehículos (se dibujan en un parche BGRA de 120x120, frente hacia arriba) ----------
def rrect(img, x0, y0, x1, y1, r, col):
    cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), col, -1)
    cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), col, -1)
    for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
        cv2.circle(img, (cx, cy), r, col, -1)


def claro(c, k=1.25):
    return tuple(min(255, int(v * k + 15)) for v in c)


def oscuro(c, k=0.6):
    return tuple(int(v * k) for v in c)


def parche_auto(col, rng):
    p = np.zeros((120, 120, 4), np.uint8)
    rrect(p, 34, 18, 90, 110, 16, (0, 0, 0, 90))                      # sombra
    for x in (27, 85):                                                # ruedas
        for y in (30, 76):
            rrect(p, x, y, x + 8, y + 20, 3, (25, 25, 25, 255))
    rrect(p, 32, 14, 88, 106, 16, col + (255,))                       # carrocería
    cv2.fillPoly(p, [np.array([(40, 36), (80, 36), (77, 54), (43, 54)])], (95, 75, 50, 255))   # parabrisas
    cv2.fillPoly(p, [np.array([(43, 78), (77, 78), (80, 92), (40, 92)])], (95, 75, 50, 255))   # luneta
    rrect(p, 40, 54, 80, 78, 6, claro(col) + (255,))                  # techo
    for x in (38, 74):                                                # faros y luces
        cv2.rectangle(p, (x, 15), (x + 8, 20), (200, 240, 255, 255), -1)
        cv2.rectangle(p, (x, 100), (x + 8, 105), (40, 40, 220, 255), -1)
    cv2.rectangle(p, (28, 42), (32, 50), oscuro(col) + (255,), -1)    # espejos
    cv2.rectangle(p, (88, 42), (92, 50), oscuro(col) + (255,), -1)
    return p


def parche_camioneta(col, rng):
    p = np.zeros((120, 120, 4), np.uint8)
    rrect(p, 30, 12, 92, 114, 16, (0, 0, 0, 90))
    for x in (25, 89):
        for y in (22, 78):
            rrect(p, x, y, x + 8, y + 20, 3, (25, 25, 25, 255))
    rrect(p, 28, 6, 92, 66, 14, col + (255,))                         # cabina
    cv2.fillPoly(p, [np.array([(36, 26), (84, 26), (81, 42), (39, 42)])], (95, 75, 50, 255))
    cv2.rectangle(p, (40, 50), (80, 56), (95, 75, 50, 255), -1)
    cv2.rectangle(p, (30, 66), (90, 112), (70, 70, 70, 255), -1)      # caja
    cv2.rectangle(p, (35, 71), (85, 107), (95, 95, 95, 255), -1)
    for y in (79, 89, 99):
        cv2.line(p, (35, y), (85, y), (70, 70, 70, 255), 2)
    for x in (34, 74):
        cv2.rectangle(p, (x, 7), (x + 9, 12), (200, 240, 255, 255), -1)
        cv2.rectangle(p, (x, 108), (x + 9, 113), (40, 40, 220, 255), -1)
    return p


def parche_moto(col, rng):
    p = np.zeros((120, 120, 4), np.uint8)
    cv2.ellipse(p, (62, 62), (12, 36), 0, 0, 360, (0, 0, 0, 90), -1)
    rrect(p, 57, 26, 63, 52, 3, (20, 20, 20, 255))                    # rueda delantera
    rrect(p, 57, 70, 63, 98, 3, (20, 20, 20, 255))                    # rueda trasera
    cv2.line(p, (60, 40), (60, 84), (45, 45, 45, 255), 8)             # chasis
    cv2.ellipse(p, (60, 56), (10, 15), 0, 0, 360, col + (255,), -1)   # tanque
    cv2.ellipse(p, (60, 76), (8, 10), 0, 0, 360, (30, 30, 30, 255), -1)  # asiento
    cv2.line(p, (45, 40), (75, 40), (30, 30, 30, 255), 4)             # manubrio
    if rng.random() < 0.6:                                            # conductor
        cv2.ellipse(p, (60, 66), (16, 8), 0, 0, 360, oscuro(col, 0.8) + (255,), -1)
        cv2.circle(p, (60, 64), 8, (30, 30, 30, 255), -1)
    return p


def parche_cuatrimoto(col, rng):
    p = np.zeros((120, 120, 4), np.uint8)
    rrect(p, 38, 24, 86, 102, 12, (0, 0, 0, 90))                      # sombra
    for x in (30, 78):                                                # 4 ruedas anchas
        for y in (26, 72):
            rrect(p, x, y, x + 12, y + 22, 4, (20, 20, 20, 255))
    cv2.rectangle(p, (40, 35), (80, 39), (45, 45, 45, 255), -1)       # eje delantero
    cv2.rectangle(p, (40, 81), (80, 85), (45, 45, 45, 255), -1)       # eje trasero
    rrect(p, 41, 22, 79, 44, 9, col + (255,))                         # guardabarros delantero
    rrect(p, 41, 70, 79, 98, 9, col + (255,))                         # guardabarros trasero
    rrect(p, 48, 40, 72, 74, 6, oscuro(col, 0.8) + (255,))            # cuerpo central
    rrect(p, 53, 54, 67, 80, 6, (30, 30, 30, 255))                    # asiento
    cv2.line(p, (40, 44), (80, 44), (30, 30, 30, 255), 4)             # manubrio
    for x in (48, 65):                                                # faros
        cv2.rectangle(p, (x, 21), (x + 7, 25), (200, 240, 255, 255), -1)
    for x in (48, 66):                                                # luces traseras
        cv2.rectangle(p, (x, 96), (x + 6, 99), (40, 40, 220, 255), -1)
    if rng.random() < 0.5:                                            # parrilla trasera
        for y in (86, 91):
            cv2.line(p, (45, y), (75, y), (45, 45, 45, 255), 2)
    return p


def poner_vehiculo(lote, f, c, clase, rng):
    col = rng.choice(COLORES)
    parche = {"auto": parche_auto, "camioneta": parche_camioneta, "moto": parche_moto,
              "cuatrimoto": parche_cuatrimoto}[clase](col, rng)
    if rng.random() < 0.5:                                            # entra de frente o de reversa
        parche = parche[::-1].copy()
    ang = rng.uniform(-4, 4)
    M = cv2.getRotationMatrix2D((60, 60), ang, 1.0)
    M[:, 2] += (rng.randint(-5, 5), rng.randint(-5, 5))
    parche = cv2.warpAffine(parche, M, (120, 120), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    x, y = X0 + c * CELDA, YS[f]
    a = parche[:, :, 3:4].astype(np.float32) / 255
    reg = lote[y:y + CELDA, x:x + CELDA].astype(np.float32)
    lote[y:y + CELDA, x:x + CELDA] = (parche[:, :, :3] * a + reg * (1 - a)).astype(np.uint8)


# ---------- escena ----------
def pavimento(rng):
    rs = np.random.RandomState(rng.randint(0, 9999))
    base = np.full((LOTE_H, LOTE_W), 96, np.float32)
    manchas = cv2.GaussianBlur(rs.randn(LOTE_H, LOTE_W).astype(np.float32), (0, 0), 25) * 120
    grano = rs.randn(LOTE_H, LOTE_W).astype(np.float32) * 5
    g = np.clip(base + manchas + grano, 40, 150).astype(np.uint8)
    return cv2.merge([g, g, g])


def marcar(lote, rng):
    blanco = (225, 225, 225)
    for f in range(FILAS):
        y = YS[f]
        for c in range(COLUMNAS + 1):                                 # divisores de plaza
            x = X0 + c * CELDA
            cv2.line(lote, (x, y), (x, y + CELDA), blanco, 4)
    cv2.line(lote, (X0, YS[0] + CELDA), (X0 + COLUMNAS * CELDA, YS[0] + CELDA), blanco, 4)   # A|B (espalda)
    cv2.line(lote, (X0, YS[2] + CELDA), (X0 + COLUMNAS * CELDA, YS[2] + CELDA), blanco, 4)   # C|D
    # líneas de carril (amarillo discontinuo) y flechas
    for yc in (CARRIL // 2, YS[1] + CELDA + CARRIL // 2, LOTE_H - CARRIL // 2):
        for x in range(X0, X0 + COLUMNAS * CELDA, 60):
            cv2.line(lote, (x, yc), (x + 30, yc), (40, 200, 230), 3)
        cv2.arrowedLine(lote, (X0 + 40, yc - 14), (X0 + 130, yc - 14), (225, 225, 225), 3, tipLength=0.35)
    # numeración de cada plaza
    for f in range(FILAS):
        for c in range(COLUMNAS):
            etiqueta = f"{LETRAS[f]}{c + 1}"
            x, y = X0 + c * CELDA, YS[f]
            cv2.putText(lote, etiqueta, (x + 36, y + CELDA // 2 + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)


def cenital(clases, rng):
    lote = pavimento(rng)
    marcar(lote, rng)
    for f in range(FILAS):
        for c in range(COLUMNAS):
            k = clases[f][c]
            if k == "libre":
                if rng.random() < 0.3:                                # mancha de aceite o basura
                    cx = X0 + c * CELDA + rng.randint(30, 90)
                    cy = YS[f] + rng.randint(25, 95)
                    cv2.ellipse(lote, (cx, cy), (rng.randint(8, 16), rng.randint(6, 12)),
                                rng.randint(0, 180), 0, 360, (55, 55, 55), -1)
            else:
                poner_vehiculo(lote, f, c, k, rng)
    return lote


def foto(lote, rng):
    """Simula la fotografía con el celular: perspectiva, luz, desenfoque y ruido."""
    W, H, m = 1200, 760, 70
    j = lambda: rng.randint(-35, 35)
    dst = np.float32([[m + j(), m + j()], [W - m + j(), m + j()],
                      [W - m + j(), H - m + j()], [m + j(), H - m + j()]])
    src = np.float32([[0, 0], [LOTE_W, 0], [LOTE_W, LOTE_H], [0, LOTE_H]])
    M = cv2.getPerspectiveTransform(src, dst)
    fondo = np.full((H, W, 3), (60, 90, 70), np.uint8)                # pasto alrededor
    img = cv2.warpPerspective(lote, M, (W, H), dst=fondo, borderMode=cv2.BORDER_TRANSPARENT)
    img = cv2.convertScaleAbs(img, alpha=rng.uniform(0.7, 1.25), beta=rng.randint(-25, 25))
    img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 1.2))
    ruido = np.random.RandomState(rng.randint(0, 9999)).normal(0, 4, img.shape)
    return (img + ruido).clip(0, 255).astype(np.uint8), dst.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--inicio", type=int, default=1)
    ap.add_argument("--salida", default="dataset/entrenamiento")
    ap.add_argument("--semilla", type=int, default=1)
    a = ap.parse_args()
    rng = random.Random(a.semilla)
    out = Path(a.salida)
    out.mkdir(parents=True, exist_ok=True)
    layout = {"lote_ancho": LOTE_W, "lote_alto": LOTE_H, "celda": CELDA, "x0": X0, "ys": YS}
    for i in range(a.inicio, a.inicio + a.n):
        p_libre = rng.choice([0.15, 0.3, 0.5, 0.7])
        n_veh = len(CLASES) - 1                                       # clases de vehículo
        pesos = [p_libre] + [(1 - p_libre) / n_veh] * n_veh
        clases = [[rng.choices(CLASES, pesos)[0] for _ in range(COLUMNAS)] for _ in range(FILAS)]
        img, esquinas = foto(cenital(clases, rng), rng)
        nombre = f"captura_{i:03d}"
        cv2.imwrite(str(out / f"{nombre}.jpg"), img)
        (out / f"{nombre}.json").write_text(json.dumps(
            {"filas": FILAS, "columnas": COLUMNAS, "clases": clases,
             "esquinas": esquinas, "layout": layout}, indent=1), encoding="utf-8")
    print(f"{a.n} capturas generadas en {out}")


if __name__ == "__main__":
    main()
