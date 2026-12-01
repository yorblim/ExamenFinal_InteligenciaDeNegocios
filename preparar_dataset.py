"""Recorta cada captura 4x8 en sus 32 plazas y guarda cada recorte en dataset/<split>/<clase>/.

Uso:
  python preparar_dataset.py            esquinas automáticas
  python preparar_dataset.py --ver      igual, pero muestra cada foto con el nombre de cada plaza
  python preparar_dataset.py --manual   marcar las 4 esquinas con clics y revisar el corte

En la vista previa: Enter = aceptar, R = volver a marcar, Esc = cancelar.
Las fotos etiquetadas se guardan en resultados/etiquetadas/.

Las 5 clases son carro, moto, camioneta, cuatrimoto y libre (plaza vacía).
"""
import argparse
import csv
import shutil
from pathlib import Path

import cv2

from comun import (CAPTURAS, CLASES, DATASET, RESULTADOS, dibujar_plazas, enderezar,
                   leer_imagen, leer_json, listar_fotos, mostrar_vista, normalizar_clase,
                   obtener_esquinas, recortar_plazas, validar_etiquetas)


ETIQUETADAS = RESULTADOS / "etiquetadas"


def procesar(carpeta_fotos, destino, manual, ver=False):
    conteo = {c: 0 for c in CLASES}
    fotos = listar_fotos(carpeta_fotos)
    if not fotos:
        raise SystemExit(f"No hay fotos en {carpeta_fotos}")
    for ruta in fotos:
        try:
            img = leer_imagen(ruta)                  # lectura y validación con OpenCV
        except ValueError as e:
            print("  [omitida]", e)
            continue
        datos = leer_json(ruta)
        if datos is None or "clases" not in datos:
            print(f"  [omitida] {ruta.name}: falta su JSON con las clases")
            continue
        validar_etiquetas(datos["clases"], ruta)
        etiquetas = [[normalizar_clase(k) for k in fila] for fila in datos["clases"]]
        manual_foto = manual
        while True:
            esquinas, layout = obtener_esquinas(ruta, img, manual_foto)
            lote = enderezar(img, esquinas, layout)
            # foto enderezada con el nombre de la clase en cada plaza (evidencia y revisión)
            vista = dibujar_plazas(lote, layout, etiquetas)
            ETIQUETADAS.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(ETIQUETADAS / f"{ruta.stem}_etiquetada.jpg"), vista)
            if not (manual_foto or ver):
                break
            accion = mostrar_vista(vista, ruta.name)
            if accion == "ok":
                break
            if accion == "cancelar":
                raise SystemExit("Cancelado por el usuario")
            manual_foto = True                   # 'R': volver a marcar las esquinas con clics
        for cod, f, c, recorte in recortar_plazas(lote, layout):
            clase = normalizar_clase(datos["clases"][f][c])
            carpeta = Path(destino) / clase          # el nombre de la carpeta es la etiqueta
            carpeta.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(carpeta / f"{ruta.stem}_{cod}.png"), recorte)
            conteo[clase] += 1
        print(f"  {ruta.name}: 32 plazas procesadas")
    return conteo, len(fotos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manual", action="store_true", help="marcar esquinas con clics")
    ap.add_argument("--ver", action="store_true",
                    help="mostrar cada foto con el nombre de la clase en cada plaza")
    a = ap.parse_args()

    for split in ("train", "test"):              # empezar limpio
        if (DATASET / split).exists():
            shutil.rmtree(DATASET / split)

    print("Entrenamiento:")
    tr, n_tr = procesar(CAPTURAS / "entrenamiento", DATASET / "train", a.manual, a.ver)
    print("Prueba:")
    te, n_te = procesar(CAPTURAS / "evaluacion", DATASET / "test", a.manual, a.ver)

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
                print(f"  ⚠ '{c}' no cumple el mínimo (4 train / 2 test): agreguen más fotos")
        print(f"{'TOTAL':<12}{sum(tr.values()):>7}{sum(te.values()):>7}"
              f"{sum(tr.values()) + sum(te.values()):>7}")


if __name__ == "__main__":
    main()
