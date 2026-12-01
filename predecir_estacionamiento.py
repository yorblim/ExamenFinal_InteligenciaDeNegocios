"""Predice las 32 plazas de cada captura con el SVM (5 clases) y genera el inventario."""
import argparse
import json
from pathlib import Path

import cv2
import joblib

from comun import (CAPTURAS, CLASES, LIBRE, RESULTADOS, RUTA_MODELO,
                   enderezar, extraer_hog, leer_imagen, leer_json,
                   listar_fotos, normalizar_clase, obtener_esquinas, recortar_plazas)

COLOR = {LIBRE: (0, 200, 0), "carro": (255, 140, 0), "moto": (0, 200, 255),
         "camioneta": (0, 0, 230), "cuatrimoto": (200, 0, 200)}

ap = argparse.ArgumentParser()
ap.add_argument("fotos", nargs="*", help="rutas de fotos (por defecto capturas/evaluacion)")
ap.add_argument("--manual", action="store_true", help="marcar esquinas con clics")
a = ap.parse_args()

modelo = joblib.load(RUTA_MODELO)["modelo"]
fotos = [Path(p) for p in a.fotos] or listar_fotos(CAPTURAS / "evaluacion")
(RESULTADOS / "anotadas").mkdir(parents=True, exist_ok=True)
inventario = {}

for ruta in fotos:
    img = leer_imagen(ruta)
    esquinas, layout = obtener_esquinas(ruta, img, a.manual)
    lote = enderezar(img, esquinas, layout)
    plazas = recortar_plazas(lote, layout)

    # el SVM decide entre las 5 clases (incluida "libre") para cada una de las 32 plazas
    pred = [str(p) for p in modelo.predict([extraer_hog(r) for _, _, _, r in plazas])]

    grid = [[None] * 8 for _ in range(4)]
    anotada = lote.copy()
    for (cod, f, c, _), p in zip(plazas, pred):
        grid[f][c] = p
        x, y, s = layout["x0"] + c * layout["celda"], layout["ys"][f], layout["celda"]
        cv2.rectangle(anotada, (x + 3, y + 3), (x + s - 3, y + s - 3), COLOR[p], 3)
        cv2.putText(anotada, p, (x + 6, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR[p], 2)
    cv2.imwrite(str(RESULTADOS / "anotadas" / f"{ruta.stem}_anotada.jpg"), anotada)

    conteo = {k: pred.count(k) for k in CLASES}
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
