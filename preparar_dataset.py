"""Recorta cada captura 4x8 en plazas, guarda los vehículos en dataset/<split>/<clase>/,
guarda las plazas vacías aparte en plazas_vacias/<split>/ y calcula el umbral de OpenCV
para reconocerlas."""
import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2

from comun import (CAPTURAS, CLASES, DATASET, LIBRE, RESULTADOS, RUTA_UMBRAL, VACIAS,
                   brillo_lote, densidad_bordes,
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
            if clase == LIBRE:                   # las plazas vacías no son una de las 4 clases:
                carpeta = VACIAS / Path(destino).name   # se guardan aparte, fuera de dataset/
                carpeta.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(carpeta / f"{ruta.stem}_{cod}.png"), recorte)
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

    for raiz in (DATASET, VACIAS):               # empezar limpio
        for split in ("train", "test"):
            if (raiz / split).exists():
                shutil.rmtree(raiz / split)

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
    print(f"\nPlazas vacías (no entran al modelo, guardadas en plazas_vacias/):"
          f" {lib_tr} train, {lib_te} test")
    print(f"Umbral de plaza vacía (densidad de bordes): {umbral:.4f}"
          f" | acierto train {acc_tr:.3f} | acierto test {acc_te:.3f}")


if __name__ == "__main__":
    main()
