"""OE3 - Puntuaciones del Conv-AE de la deteccion confirmatoria (H1, v0.5.1) y su FAR por tramo.

Para que
--------
H1 guarda metricas por simulacion, no el estadistico muestra a muestra. Este guion
vuelve a ajustar el Conv-AE de cada replica EXACTAMENTE como H1 (mismo codigo de
P1_piloto_varianza.py, mismas normales, misma semilla del yaml, 4 hilos de torch)
y guarda su estadistico, para dos usos descriptivos:

  1. Por que la FAR del AE con el umbral limpio es 0,0170 y no 0,01 (lo que pide
     Pablo, 6/12): FAR por tramo de muestras de las normales de prueba, FAR por
     simulacion, cuantil 0,99 de las normales de prueba frente al limite, y la
     tasa de superacion en las propias normales de calibracion.
  2. Los pasos 1 y 2 de la matriz de ablacion del OE3 (exactitud por ventana
     "como Lyu"), que necesitan el estadistico de los ficheros con fallo.

Nada de esto es confirmatorio: no toca results/summary ni la carpeta de H1.

Garantia de que es el mismo modelo
----------------------------------
Antes de guardar nada de una replica, compara sus cuatro limites (limpio,
en_muestra, reservada_14, lyu_p98_65), sus epocas y su mejor epoca con
H1_modelos.csv, y la FAR de cada normal de prueba con H1_deteccion_runs.csv.
Si algo no coincide, la replica se marca como "no_reproduce" y el analisis
la deja fuera (se dice en la salida).

Uso (en el entorno tfm; tarda unos 3-5 min por replica)
--------------------------------------------------------
    cd C:\\Users\\FTP\\tfm\\mi-bloque
    python oe3_ae_h1_puntuaciones.py --repo <carpeta de tfm-fdd-core en v0.5.1> ^
        --root C:\\Users\\FTP\\datos_tfm\\tep_rieth --h1 H1

    --replicas 1 2       solo esas replicas (para probar con una primero)
    --sin-fallos         no puntua los 20 ficheros con fallo (mas rapido; solo sirve para la FAR)
    --solo-analisis      no entrena: rehace el analisis con las puntuaciones ya guardadas

Salidas (results/raw, junto a este guion)
-----------------------------------------
    C_ae_h1_puntuaciones_rNN.parquet   replica, conjunto, faultNumber, simulationRun, sample, estadistico
                                       conjunto: tr, es, cal (train_fault00) y prueba (test_faultNN)
    C_ae_h1_comprobacion.csv           por replica: limites y epocas frente a H1, FAR frente a H1
    C_ae_h1_far_tramos.csv             FAR limpia por replica, simulacion y tramo (161-400, 401-700, 701-960)
    C_ae_h1_far_resumen.csv            por replica: FAR de prueba, superacion en calibracion, cuantil 0,99
    C_ae_h1_config.json                argumentos, commit del repo, versiones, tiempos
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
TRAMOS = ((161, 400), (401, 700), (701, 960))     # muestras (base 1) de las normales de prueba
TRAMOS_CAL = ((40, 200), (201, 350), (351, 500))  # muestras de los ficheros de entrenamiento (500)
BRAZOS = ("limpio", "en_muestra", "reservada_14", "lyu_p98_65")
TOL_REL = 1e-9


def cargar_modulo(repo: Path, nombre: str):
    ruta = repo / "experiments" / f"{nombre}.py"
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = mod
    spec.loader.exec_module(mod)
    return mod


def commit_repo(repo: Path) -> dict:
    def git(*a):
        try:
            return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True,
                                  timeout=20).stdout.strip()
        except Exception:                                  # noqa: BLE001
            return None
    return {"commit": git("rev-parse", "HEAD"), "tags": git("tag", "--points-at", "HEAD"),
            "dirty": bool(git("status", "--porcelain"))}


def igual(a: float, b: float) -> bool:
    return bool(np.isclose(a, b, rtol=TOL_REL, atol=0.0)) or a == b


# ------------------------------------------------------------------ ajuste y puntuaciones
def puntuar_replica(r, prov, modelos_h1, runs_h1, cfg, P1, H1, data, metrics, root, con_fallos, salida):
    import torch

    reparto = {k: [int(i) for i in v] for k, v in prov["config"]["normales"][str(r)].items()}
    grupo = sorted(int(i) for i in prov["config"]["grupos"][r - 1])
    hp = dict(prov["config"]["hp_ae"])
    lim = P1.parametros_limites(cfg, provisional=False)
    qm = lim["quantile_method"]

    todas = sorted(set(reparto["tr"] + reparto["es"] + reparto["cal"]))
    normales = data.load_rieth(0, "train", runs=todas, root=root)
    bloque = H1._bloque(normales, reparto["ajuste"] + reparto["cal"])
    t0 = time.time()
    ae = P1.ajustar_autoencoder(cfg, bloque, reparto, hp, qm)
    ids_ae = {**reparto, "reservada_14": H1.ids_reservada(reparto["cal"], 14, False)}
    limites = P1.brazos_factor1_ae(cfg, bloque, ids_ae, ae, qm, list(BRAZOS[1:]))
    t_ajuste = time.time() - t0

    # --- comprobacion frente a H1_modelos.csv
    h1 = modelos_h1[(modelos_h1["replica"] == r) & (modelos_h1["method"] == "ae")].set_index("arm")
    comp = {"replica": r, "segundos_ajuste": round(t_ajuste, 1),
            "epocas": int(ae["epocas"]), "epocas_h1": int(h1.loc["limpio", "ae_epochs"]),
            "mejor_epoca": int(ae["mejor_epoca"]), "mejor_epoca_h1": int(h1.loc["limpio", "ae_best_epoch"])}
    ok = comp["epocas"] == comp["epocas_h1"] and comp["mejor_epoca"] == comp["mejor_epoca_h1"]
    for b in BRAZOS:
        comp[f"limite_{b}"], comp[f"limite_{b}_h1"] = limites[b], float(h1.loc[b, "ae_limit"])
        ok &= igual(limites[b], float(h1.loc[b, "ae_limit"]))

    # --- estadistico: normales de entrenamiento (tr, es, cal) y de prueba
    filas = []
    for conjunto in ("tr", "es", "cal"):
        for sim, g in normales[normales["simulationRun"].isin(reparto[conjunto])].groupby("simulationRun"):
            g = g.sort_values("sample")
            filas.append(pd.DataFrame({"conjunto": conjunto, "faultNumber": 0, "simulationRun": int(sim),
                                       "sample": g["sample"].to_numpy(),
                                       "estadistico": P1.estadistico_ae(ae, data.values(g))}))
    ventana = P1._ventana(H1.config.require(cfg, "deteccion.ventana_far_normal"), "deteccion.ventana_far_normal")
    det = H1._parametros_deteccion(cfg)
    dif_far = []
    for fallo in [0, *(range(1, 21) if con_fallos else [])]:
        d = data.load_rieth(fallo, "test", runs=grupo, root=root)
        for sim, g in d.groupby("simulationRun", sort=True):
            g = g.sort_values("sample")
            s = P1.estadistico_ae(ae, data.values(g))
            filas.append(pd.DataFrame({"conjunto": "prueba", "faultNumber": int(fallo), "simulationRun": int(sim),
                                       "sample": g["sample"].to_numpy(), "estadistico": s}))
            if fallo == 0:
                far = metrics.evaluate_run(s, limites["limpio"], None, far_window=ventana, **det)["far"]
                fila = runs_h1[(runs_h1["replica"] == r) & (runs_h1["method"] == "ae") & (runs_h1["arm"] == "limpio")
                               & (runs_h1["faultNumber"] == 0) & (runs_h1["simulationRun"] == int(sim))]
                dif_far.append(abs(far - float(fila["far"].iloc[0])) if len(fila) else np.inf)
    comp["max_dif_far_normales"] = float(max(dif_far)) if dif_far else np.nan
    ok &= comp["max_dif_far_normales"] < 1e-12
    comp["reproduce"] = bool(ok)

    p = pd.concat(filas, ignore_index=True).assign(replica=r)
    p = p[["replica", "conjunto", "faultNumber", "simulationRun", "sample", "estadistico"]]
    p.to_parquet(salida / f"C_ae_h1_puntuaciones_r{r:02d}.parquet", index=False)
    estado = "reproduce H1" if ok else "NO REPRODUCE H1 (queda fuera del analisis)"
    print(f"replica {r}: {comp['epocas']} epocas (H1 {comp['epocas_h1']}), limite limpio {limites['limpio']:.6f} "
          f"(H1 {comp['limite_limpio_h1']:.6f}), max |dif FAR| {comp['max_dif_far_normales']:.2e}: {estado}; "
          f"{t_ajuste:.0f} s de ajuste", flush=True)
    return comp, torch.__version__


# ------------------------------------------------------------------ analisis descriptivo
def analizar(salida: Path, comp: pd.DataFrame) -> None:
    validas = comp.loc[comp["reproduce"], "replica"].astype(int).tolist()
    if not validas:
        print("Ninguna replica reproduce H1: no hay analisis.")
        return
    tramos, resumen = [], []
    for r in validas:
        p = pd.read_parquet(salida / f"C_ae_h1_puntuaciones_r{r:02d}.parquet")
        u = float(comp.loc[comp["replica"] == r, "limite_limpio"].iloc[0])
        n = p[(p["conjunto"] == "prueba") & (p["faultNumber"] == 0)].dropna(subset=["estadistico"])
        cal = p[p["conjunto"] == "cal"].dropna(subset=["estadistico"])
        for sim, g in n.groupby("simulationRun"):
            fila = {"replica": r, "simulationRun": int(sim), "limite": u}
            for a, b in TRAMOS:
                t = g[(g["sample"] >= a) & (g["sample"] <= b)]["estadistico"]
                fila[f"far_{a}_{b}"] = float((t > u).mean())
            t = g[g["sample"] >= 161]["estadistico"]
            fila["far_161_960"] = float((t > u).mean())
            tramos.append(fila)
        prueba = n[n["sample"] >= 161]["estadistico"]
        fila = {"replica": r, "limite": u,
                "far_prueba_161_960": float((prueba > u).mean()),
                "superacion_calibracion": float((cal["estadistico"] > u).mean()),
                "cuantil99_prueba": float(np.quantile(prueba, 0.99)),
                "cuantil99_calibracion": float(np.quantile(cal["estadistico"], 0.99)),
                "mediana_prueba": float(prueba.median()), "mediana_calibracion": float(cal["estadistico"].median())}
        fila["razon_cuantil99_prueba_limite"] = fila["cuantil99_prueba"] / u
        for a, b in TRAMOS_CAL:
            t = cal[(cal["sample"] >= a) & (cal["sample"] <= b)]["estadistico"]
            fila[f"superacion_cal_{a}_{b}"] = float((t > u).mean())
        for a, b in TRAMOS:
            t = n[(n["sample"] >= a) & (n["sample"] <= b)]["estadistico"]
            fila[f"far_{a}_{b}"] = float((t > u).mean())
            fila[f"mediana_{a}_{b}"] = float(t.median())
        resumen.append(fila)
    tr, rs = pd.DataFrame(tramos), pd.DataFrame(resumen)
    tr.to_csv(salida / "C_ae_h1_far_tramos.csv", index=False)
    rs.to_csv(salida / "C_ae_h1_far_resumen.csv", index=False)

    pd.set_option("display.width", 220)
    print(f"\nAnalisis descriptivo con {len(validas)} replicas que reproducen H1 (umbral limpio):")
    cols = ["replica", "far_prueba_161_960", "superacion_calibracion", "razon_cuantil99_prueba_limite",
            "far_161_400", "far_401_700", "far_701_960"]
    print(rs[cols].round(4).to_string(index=False))
    print("\nMedias sobre replicas:")
    print(rs[cols[1:]].mean().round(4).to_string())
    print("\nSuperacion del limite en la calibracion por tramo de muestras (ficheros de entrenamiento):")
    print(rs[[c for c in rs.columns if c.startswith("superacion_cal_")]].mean().round(4).to_string())
    print("\nMediana del estadistico: calibracion frente a prueba por tramo (media sobre replicas):")
    print(rs[["mediana_calibracion", "mediana_prueba"] + [f"mediana_{a}_{b}" for a, b in TRAMOS]].mean()
          .round(5).to_string())


# ------------------------------------------------------------------ main
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", required=True, help="carpeta de tfm-fdd-core (la etiqueta v0.5.1 o posterior)")
    ap.add_argument("--root", default=None, help="carpeta de los Parquet de Rieth (la misma de H1)")
    ap.add_argument("--h1", default=str(AQUI / "H1"), help="carpeta con H1_modelos.csv, H1_deteccion_runs.csv "
                                                         "y su provenance.json")
    ap.add_argument("--replicas", type=int, nargs="*", default=None)
    ap.add_argument("--sin-fallos", action="store_true")
    ap.add_argument("--solo-analisis", action="store_true")
    ap.add_argument("--salida", default=str(AQUI / "results" / "raw"))
    a = ap.parse_args(argv)

    repo, h1 = Path(a.repo).expanduser().resolve(), Path(a.h1).resolve()
    salida = Path(a.salida).resolve()
    salida.mkdir(parents=True, exist_ok=True)
    prov = json.loads((h1 / "H1_deteccion_runs.provenance.json").read_text(encoding="utf-8"))
    R = int(prov["config"]["R"])
    replicas = a.replicas or list(range(1, R + 1))
    ruta_comp = salida / "C_ae_h1_comprobacion.csv"

    if a.solo_analisis:
        analizar(salida, pd.read_csv(ruta_comp))
        return

    if a.root is None:                               # la misma carpeta de datos que H1
        argv_h1 = prov.get("argv") or []
        if "--root" in argv_h1:
            a.root = str(Path(argv_h1[argv_h1.index("--root") + 1]).expanduser())
    os.chdir(repo)                                   # el yaml versionado, como H1
    sys.path.insert(0, str(repo))
    from tfmfdd import config, data, metrics         # noqa: E402
    import torch                                     # noqa: E402

    hilos = int(prov["config"].get("torch_threads") or 4)
    torch.set_num_threads(hilos)
    if torch.__version__ != prov["config"]["torch_version"]:
        print(f"AVISO: torch {torch.__version__}, H1 uso {prov['config']['torch_version']}: puede no reproducir.")
    P1 = cargar_modulo(repo, "P1_piloto_varianza")
    H1 = cargar_modulo(repo, "H1_deteccion_confirmatoria")
    cfg = config.load_baseline()
    if int(config.require(cfg, "protocolo.semilla")) != int(prov["config"]["semilla"]):
        raise SystemExit("la semilla del yaml no es la de H1")
    git = commit_repo(repo)
    print(f"repo {git['commit']} {git['tags'] or ''}{' (con cambios)' if git['dirty'] else ''}; H1 se ejecuto con "
          f"{prov['config']['commit']}; torch {torch.__version__} con {hilos} hilos")

    modelos_h1 = pd.read_csv(h1 / "H1_modelos.csv", float_precision="round_trip")
    runs_h1 = pd.read_csv(h1 / "H1_deteccion_runs.csv", float_precision="round_trip", low_memory=False)
    runs_h1 = runs_h1[(runs_h1["method"] == "ae") & (runs_h1["faultNumber"] == 0)]

    previas = pd.read_csv(ruta_comp) if ruta_comp.exists() else pd.DataFrame()
    filas, t0 = [], time.time()
    version = None
    for r in replicas:
        comp, version = puntuar_replica(r, prov, modelos_h1, runs_h1, cfg, P1, H1, data, metrics,
                                        a.root, not a.sin_fallos, salida)
        filas.append(comp)
        nuevas = pd.DataFrame(filas)
        if not previas.empty:
            nuevas = pd.concat([previas[~previas["replica"].isin(nuevas["replica"])], nuevas], ignore_index=True)
        nuevas.sort_values("replica").to_csv(ruta_comp, index=False)

    (salida / "C_ae_h1_config.json").write_text(json.dumps({
        "script": Path(__file__).name, "fecha": datetime.now().isoformat(timespec="seconds"),
        "argumentos": vars(a), "repo": git, "commit_h1": prov["config"]["commit"],
        "replicas": replicas, "segundos": time.time() - t0, "torch": version, "hilos_torch": hilos,
        "python": sys.version.split()[0], "maquina": platform.platform(),
        "tramos_prueba": TRAMOS, "tramos_calibracion": TRAMOS_CAL,
    }, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    analizar(salida, pd.read_csv(ruta_comp))


if __name__ == "__main__":
    main()
