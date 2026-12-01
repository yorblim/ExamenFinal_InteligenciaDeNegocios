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
print("Modelo guardado en modelo/modelo_hog_svm.joblib")

RESULTADOS.mkdir(exist_ok=True)
(RESULTADOS / "entrenamiento.txt").write_text(
    f"Clases: {CLASES}\n"
    f"Imágenes de entrenamiento: {len(y)}\n"
    f"Características HOG: {X.shape[1]}\n"
    f"Modelo: StandardScaler + SVC(kernel=rbf, C=10, gamma=scale)\n"
    f"Validación cruzada por captura ({n} folds): {scores.mean():.3f} ± {scores.std():.3f}\n"
    f"Scores por fold: {[round(float(s), 3) for s in scores]}\n", encoding="utf-8")
