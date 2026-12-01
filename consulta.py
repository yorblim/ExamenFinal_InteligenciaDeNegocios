"""Consola para consultar el inventario del estacionamiento generado por el modelo."""
import json

from comun import CLASES, LETRAS, LIBRE, RESULTADOS

TODAS = CLASES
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
            print(" | ".join(f"{c}: {d['conteo'][c]}" for c in CLASES if c != LIBRE))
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
