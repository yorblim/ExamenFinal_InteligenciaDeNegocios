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
