"""Clasifica imágenes INDIVIDUALES (un vehículo por imagen) con el modelo guardado.

Uso:
  python predecir_imagen.py dataset/test/moto/captura_004_A1.png
  python predecir_imagen.py dataset/test/cuatrimoto          (todas las imágenes de una carpeta)
  python predecir_imagen.py                                  (todo dataset/test)

Si la imagen está dentro de una carpeta con el nombre de una clase, también muestra
si la predicción coincide con esa etiqueta.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np

from comun import CLASES, DATASET, RUTA_MODELO, extraer_hog, leer_imagen, listar_fotos

ap = argparse.ArgumentParser()
ap.add_argument("rutas", nargs="*", help="imágenes o carpetas (por defecto dataset/test)")
a = ap.parse_args()

modelo = joblib.load(RUTA_MODELO)["modelo"]
entradas = [Path(r) for r in a.rutas] or [DATASET / "test"]
imagenes = []
for r in entradas:
    if r.is_dir():
        imagenes += sorted(p for p in r.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    else:
        imagenes.append(r)
if not imagenes:
    raise SystemExit("No se encontraron imágenes")

aciertos = con_etiqueta = 0
print(f"{'Imagen':<44}{'Predicción':<13}{'Confianza':>9}  Real")
for ruta in imagenes:
    try:
        img = leer_imagen(ruta)                       # lectura y validación con OpenCV
    except ValueError as e:
        print("  [omitida]", e)
        continue
    x = extraer_hog(img).reshape(1, -1)               # gris 64x64 + equalizeHist + HOG
    pred = str(modelo.predict(x)[0])
    # confianza: diferencia entre los dos votos más altos del SVM (uno-contra-uno)
    votos = np.sort(modelo.decision_function(x)[0])
    margen = votos[-1] - votos[-2]
    real = ruta.parent.name if ruta.parent.name in CLASES else ""
    marca = ""
    if real:
        con_etiqueta += 1
        aciertos += pred == real
        marca = "✓" if pred == real else "✗"
    print(f"{ruta.name:<44}{pred:<13}{margen:>9.2f}  {real} {marca}")

if con_etiqueta:
    print(f"\nAciertos: {aciertos}/{con_etiqueta} ({100 * aciertos / con_etiqueta:.1f}%)")
