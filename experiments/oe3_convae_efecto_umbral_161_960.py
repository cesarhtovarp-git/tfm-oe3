"""OE3 - Efecto del umbral sobre la FAR con la definicion del protocolo (muestras 161 a 960).

Por que
-------
El piloto v2 (oe3_convae_piloto_v2.py) guarda dos FAR por simulacion normal en
C_convae_v2_desarrollo.csv:
  - far          : la de la libreria, sobre todo test_fault00 (muestras 1 a 960);
  - far_161_960  : la del registro del 4 nov y del protocolo (4.3.3 y 4.3.5),
                   muestras 161 a 960.
Su efecto del umbral (C_convae_v2_efecto_umbral.csv) se calculo con 'far', mientras
que la Tabla 14 usa far_161_960. Este guion repite ese mismo calculo con
far_161_960, sin volver a entrenar: lee el CSV del piloto y aplica la misma
funcion (tfmfdd.stats.paired_test) con el mismo alpha del yaml.

Uso (desde la carpeta mi-bloque, en el entorno tfm)
---------------------------------------------------
    python oe3_convae_efecto_umbral_161_960.py

Salida
------
    results/raw/C_convae_v2_efecto_umbral_161_960.csv
    y por consola: FAR media de cada brazo con las dos definiciones y el efecto
    de Hodges-Lehmann con su intervalo, para las dos.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from tfmfdd import config, stats

ENTRADA = Path("results") / "raw" / "C_convae_v2_desarrollo.csv"
SALIDA = Path("results") / "raw" / "C_convae_v2_efecto_umbral_161_960.csv"
REFERENCIA = "Conv-AE"                                   # umbral reservado (protocolo)
BRAZOS = ("Conv-AE|umbral-en-muestra", "Conv-AE|umbral-Lyu-p98.65")
METRICAS = ("far", "far_161_960")                        # la de la libreria y la del protocolo


def main() -> None:
    if not ENTRADA.exists():
        raise SystemExit(f"No encuentro {ENTRADA}. Ejecuta el guion desde la carpeta mi-bloque.")
    cfg = config.load_baseline()
    alpha = config.require(cfg, "contrastes.alpha_contrastes")

    res = pd.read_csv(ENTRADA)
    normales = res[res["faultNumber"] == 0]
    faltan = [m for m in METRICAS if m not in normales.columns]
    if faltan:
        raise SystemExit(f"El CSV no tiene las columnas {faltan}.")

    print("FAR media en test_fault00 (20 simulaciones):")
    medias = normales.groupby("method")[list(METRICAS)].mean()
    print((medias.loc[[REFERENCIA, *BRAZOS]] * 100).round(2).rename(
        columns={"far": "far % (1-960)", "far_161_960": "far % (161-960)"}).to_string())

    filas = []
    for metrica in METRICAS:
        ref = normales[normales["method"] == REFERENCIA].set_index("simulationRun")[metrica]
        for brazo in BRAZOS:
            b = normales[normales["method"] == brazo].set_index("simulationRun")[metrica].loc[ref.index]
            r = stats.paired_test(b.to_numpy(), ref.to_numpy(), alpha=alpha)
            filas.append({"brazo": brazo, "referencia": "Conv-AE (reservado)", "metrica": metrica,
                          "far_media_brazo": float(b.mean()), "far_media_referencia": float(ref.mean()),
                          **{k: r[k] for k in ("n", "hl_estimate", "ci_low", "ci_high", "p_value") if k in r}})
    efectos = pd.DataFrame(filas)
    efectos.to_csv(SALIDA, index=False)

    print("\nEfecto del umbral sobre la FAR (brazo menos protocolo), en puntos porcentuales:")
    vista = efectos.copy()
    for c in ("hl_estimate", "ci_low", "ci_high"):
        vista[c] = (vista[c] * 100).round(1)
    print(vista[["metrica", "brazo", "n", "hl_estimate", "ci_low", "ci_high", "p_value"]].to_string(index=False))
    print("\nLa fila 'far' debe coincidir con C_convae_v2_efecto_umbral.csv (+14,1 [10,3; 17,7] en muestra).")
    print(f"Guardado en {SALIDA}")


if __name__ == "__main__":
    main()
