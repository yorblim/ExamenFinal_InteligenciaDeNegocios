"""Evalúa la regla de OpenCV que detecta PLAZAS VACÍAS (libre / ocupada).

La plaza vacía no es una de las 4 clases del modelo: se decide antes del SVM con la
densidad de bordes Canny. Aquí se mide qué tan bien funciona esa regla en las fotos de
prueba (capturas/evaluacion), con accuracy, matriz de confusión 2x2 y lista de errores.

Uso:
  python evaluar_libres.py              (fotos de prueba)
  python evaluar_libres.py --train      (fotos de entrenamiento, como referencia)
"""
import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix

from comun import (CAPTURAS, LIBRE, RESULTADOS, RUTA_UMBRAL, brillo_lote, densidad_bordes,
                   enderezar, leer_imagen, leer_json, listar_fotos, normalizar_clase,
                   obtener_esquinas, recortar_plazas)

ESTADOS = ["libre", "ocupada"]

ap = argparse.ArgumentParser()
ap.add_argument("--train", action="store_true", help="evaluar las fotos de entrenamiento")
a = ap.parse_args()
particion = "entrenamiento" if a.train else "evaluacion"

umbral = json.loads(RUTA_UMBRAL.read_text(encoding="utf-8"))["umbral"]
filas, reales, predichos = [], [], []

for ruta in listar_fotos(CAPTURAS / particion):
    img = leer_imagen(ruta)
    esquinas, layout = obtener_esquinas(ruta, img)
    lote = enderezar(img, esquinas, layout)
    brillo = brillo_lote(lote)
    datos = leer_json(ruta)
    for cod, f, c, recorte in recortar_plazas(lote, layout):
        densidad = densidad_bordes(recorte, brillo)
        pred = "libre" if densidad < umbral else "ocupada"        # regla de OpenCV
        clase = normalizar_clase(datos["clases"][f][c])            # se mira DESPUÉS de predecir
        real = "libre" if clase == LIBRE else "ocupada"
        reales.append(real)
        predichos.append(pred)
        filas.append([ruta.stem, cod, clase, real, pred, round(densidad, 4), real == pred])

acc = accuracy_score(reales, predichos)
cm = confusion_matrix(reales, predichos, labels=ESTADOS)

print(f"Fotos de {particion}: {len(filas) // 32} | plazas: {len(filas)}")
print(f"Umbral de densidad de bordes: {umbral:.4f}  (menor = libre)")
print(f"Plazas libres reales: {reales.count('libre')} | ocupadas reales: {reales.count('ocupada')}")
print(f"\nAccuracy libre/ocupada: {acc:.3f}\n")
print("Matriz de confusión (filas = real, columnas = predicho):")
print(f"{'':<10}{'libre':>10}{'ocupada':>10}")
for e, fila in zip(ESTADOS, cm):
    print(f"{e:<10}{fila[0]:>10}{fila[1]:>10}")

errores = [r for r in filas if not r[-1]]
print(f"\nErrores: {len(errores)}")
for foto, cod, clase, real, pred, dens, _ in errores:
    print(f"  {foto} {cod}: real={real} ({clase}) predicho={pred} densidad={dens}")

# las plazas más cercanas al umbral (las más fáciles de confundir)
print("\nPlazas más cercanas al umbral:")
for foto, cod, clase, real, pred, dens, ok in sorted(filas, key=lambda r: abs(r[5] - umbral))[:5]:
    print(f"  {foto} {cod}: {clase:<11} densidad={dens:.4f}  {'✓' if ok else '✗'}")

RESULTADOS.mkdir(exist_ok=True)
sufijo = "train" if a.train else "test"
with open(RESULTADOS / f"plazas_libres_{sufijo}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["foto", "plaza", "clase_real", "estado_real", "estado_predicho",
                "densidad_bordes", "correcta"])
    w.writerows(filas)

ConfusionMatrixDisplay(cm, display_labels=ESTADOS).plot(cmap="Greens", values_format="d")
plt.title(f"Plaza vacía (regla OpenCV) – {sufijo} (accuracy = {acc:.3f})")
plt.savefig(RESULTADOS / f"matriz_libres_{sufijo}.png", dpi=150, bbox_inches="tight")
print(f"\nEvidencias: resultados/plazas_libres_{sufijo}.csv y resultados/matriz_libres_{sufijo}.png")
