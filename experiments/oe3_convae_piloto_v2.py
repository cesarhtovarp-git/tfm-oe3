"""Piloto de desarrollo del autoencoder convolucional (Conv-AE) bajo el protocolo -- bloque C, OE3.
Version 2 (29 nov): anade las metricas fijadas en el registro el 4 de noviembre. El modelo, los datos y
los umbrales son los de la version 1; solo cambia lo que se mide. Las salidas llevan el prefijo C_convae_v2
para no pisar las de la version 1.

Metricas del registro del 4 nov que calcula este script (ademas de las de metrics.evaluate_run):
  - FAR y episodios de falsas alarmas por hora en test_fault00, muestras 161 a 960. Un episodio es una
    racha de k (= 3) o mas alarmas seguidas y cuenta una vez. La libreria las da sobre las 960 muestras;
    aqui se recalculan en 161-960 y se dejan las dos.
  - Mediana CENSURADA del retardo por metodo y fallo: las simulaciones sin deteccion valida cuentan como
    las mas tardias; si la mitad o mas no detectan, la mediana no se alcanza ("no alcanzada"). La
    condicionada (solo las que detectan) va al lado. Se calcula de dos formas: (a) deteccion valida =
    detected; (b) ademas se descartan las marcadas detected_at_chance. Cual vale lo dice Pablo.
  - PR-AUC (secundaria) por fallo y simulacion: muestras 161-960 del fichero con fallo (positivas) frente a
    las mismas muestras de su gemela de test_fault00 (negativas), prevalencia del 50 %. No depende del umbral.
  - Exceso = FDR - FAR(161-960) de la gemela, y su contraste Conv-AE frente a PCA y DPCA por fallo
    (Wilcoxon pareado por simulacion, Holm sobre las 6 comparaciones de 3, 9 y 15).

Que hace:
  1. Lee el protocolo del yaml (tfmfdd.config) y reparte las simulaciones normales de desarrollo
     (ids 1..runs_desarrollo de train_fault00) igual que el C00: entrenar, parada temprana y calibrar.
  2. Entrena el Conv-AE de Lyu et al. (2026) con sus hiperparametros publicados (Tabla 4), sin buscar
     otros, con ventanas CAUSALES de 40 muestras que no cruzan simulaciones.
  3. Calibra tres umbrales sobre el MISMO modelo:
       - protocolo:  cuantil empirico 0,99 en las simulaciones normales reservadas (regla 3)
       - en muestra: cuantil 0,99 en las ventanas de entrenamiento (brazo A1, sesgo)
       - estilo Lyu: percentil 98,65 de los errores de entrenamiento (su configuracion)
  4. Ajusta PCA y DPCA (h = 2) con las mismas simulaciones y el limite del SPE con normales reservados.
  5. Evalua todo en los ids 1..runs_desarrollo de los 21 ficheros de prueba con metrics.evaluate_run,
     y resume: FDR/FAR/retardo por fallo, contrastes por simulacion y el efecto del umbral en muestra.

Es DESARROLLO: simulaciones ya miradas (1 a 20), un solo modelo, contrastes por simulacion (en el TFM la
unidad es la replica). Las cifras orientan el diseno; no son resultados de la memoria.

Uso (entorno tfm activado, desde la raiz de tu repositorio):
  python oe3_convae_piloto_v2.py
  python oe3_convae_piloto_v2.py --epocas-max 50 --hilos 4
Salidas en results/raw/C_convae_v2_*.csv y C_convae_configuracion.json.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import torch
    from torch import nn
except Exception as error:  # instalado pero no carga, o no instalado
    sys.exit(f"PyTorch no carga ({type(error).__name__}: {error}). Este piloto lo necesita.")

from tfmfdd import config, cost, data, limits, metrics, stats
from tfmfdd.pca import PCAMonitor
from tfmfdd.preprocessing import Scaler

SALIDA = Path("results") / "raw"     # regla 11: desarrollo, ignorado por git
PREFIJO = "C_convae_v2"

# Hiperparametros y arquitectura: los del cuaderno 26 de Lyu et al. (2026), commit 3294bc4, que es su
# entrenamiento final. No son del protocolo, son del modelo: por eso se declaran aqui y no en el yaml.
# Lo que dice su codigo (y el articulo no):
#   - cuatro Conv1d con padding "same" y sin paso (52 -> 64 -> 128 -> 64 -> 52): la longitud de la ventana
#     no se reduce y el espacio latente (128 canales) es mas ancho que la entrada, asi que no hay cuello de botella;
#   - con use_transformer=False el dropout (0,119) no se aplica en ninguna capa;
#   - entrenamiento final con paciencia 10 y hasta 100 epocas (la paciencia 5 del articulo es la del ajuste).
HP = {
    "ventana": 40,
    "filtros": 64,
    "nucleo": 3,
    "filtros_latentes": 128,
    "dropout_declarado_no_usado": 0.119,
    "lr": 0.00853,
    "lote": 128,
    "paciencia": 10,
    "epocas_max": 100,
    "mejora_min": 0.0,       # cualquier mejora reinicia la paciencia, como en su codigo
    "paso_ventanas_entrenamiento": 1,
}
PERCENTIL_LYU = 98.65        # Lyu et al. (2026), Tabla 4, Conv-AE
H_DPCA = 2                   # TFM, 4.2.1 (de Yin et al., 2012)


# --------------------------------------------------------------------------------------------------
# Protocolo
# --------------------------------------------------------------------------------------------------
def leer_protocolo():
    cfg, info = config.load_baseline(with_info=True)
    p = {
        "SEMILLA": config.require(cfg, "protocolo.semilla"),
        "NIVEL": config.require(cfg, "protocolo.alpha"),
        "F_CAL": config.require(cfg, "particion.calibracion_limites"),
        "F_ES": config.require(cfg, "particion.fraccion_validacion"),
        "N_DES": config.require(cfg, "datos.runs_desarrollo"),
        "VARIANZA": config.require(cfg, "pca.variance"),
        "CALIBRACION": config.require(cfg, "pca.calibration"),
        "METODOS_PCA": {m: config.require(cfg, f"pca.{m}") for m in ("spe_method", "t2_method", "quantile_method")},
        "ALPHA_CONTRASTES": config.require(cfg, "contrastes.alpha_contrastes"),
        "DIFICILES": tuple(config.require(cfg, "fallos_dificiles")),
    }
    p["DETECCION"] = {"k": config.require(cfg, "protocolo.k_alarmas"),
                      "sample_minutes": config.require(cfg, "protocolo.sample_minutes"),
                      "min_fdr": config.require(cfg, "protocolo.min_fdr"),
                      "delay_convention": config.require(cfg, "protocolo.retardo_convencion")}
    return p, info


def carpeta_rieth() -> Path:
    if os.environ.get("TFM_RIETH_DIR"):
        return Path(os.environ["TFM_RIETH_DIR"])
    sys.exit("Define TFM_RIETH_DIR con la carpeta de los Parquet de Rieth (paso 4 de la guia).")


def cargador(raiz: Path):
    """load_rieth solo de ids ya mirados (regla 3): error antes de leer si alguno no esta registrado."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        vistos = {(s, k): set(int(i) for i in data.seen_runs(s, k).tolist())
                  for s in ("train", "test") for k in range(21)}

    def cargar(fallo, split, ids):
        ids = sorted(int(i) for i in ids)
        nuevas = sorted(set(ids) - vistos[(split, fallo)])
        if nuevas:
            raise ValueError(f"{split}_fault{fallo:02d}: {nuevas[:10]} no estan en el registro de ya miradas. "
                             "En desarrollo solo se usan ids ya mirados.")
        return data.load_rieth(fallo, split, runs=ids, root=raiz)
    return cargar


def por_simulacion(df):
    """Lista de (simulationRun, matriz de 52 variables ordenada por sample)."""
    return [(int(sim), data.values(g.sort_values("sample"))) for sim, g in df.groupby("simulationRun")]


# --------------------------------------------------------------------------------------------------
# Ventanas causales dentro de cada simulacion
# --------------------------------------------------------------------------------------------------
def ventanas(Z, w, paso=1):
    """(n_ventanas, w, 52): la ventana i termina en la muestra w-1+i*paso. Nunca cruza simulaciones,
    porque Z es UNA simulacion."""
    if len(Z) < w:
        return np.empty((0, w, Z.shape[1]), dtype=np.float32)
    v = np.lib.stride_tricks.sliding_window_view(Z, (w, Z.shape[1]))[:, 0]
    return np.ascontiguousarray(v[::paso], dtype=np.float32)


def ventanas_de(lista_Z, w, paso=1):
    return np.concatenate([ventanas(Z, w, paso) for Z in lista_Z], axis=0)


# --------------------------------------------------------------------------------------------------
# Conv-AE
# --------------------------------------------------------------------------------------------------
class ConvAE(nn.Module):
    """Copia de ConvAutoencoder del cuaderno 26 de Lyu con use_transformer=False: dos Conv1d de ida y dos de
    vuelta, ReLU, padding "same", sin paso y sin dropout. Entrada (lote, w, 52); se trabaja en (lote, 52, w)."""

    def __init__(self, n_vars, hp):
        super().__init__()
        f, fl, k = hp["filtros"], hp["filtros_latentes"], hp["nucleo"]
        fl = (fl // 4) * 4                      # como su codigo
        pad = k // 2
        self.encoder = nn.Sequential(
            nn.Conv1d(n_vars, f, k, padding=pad), nn.ReLU(),
            nn.Conv1d(f, fl, k, padding=pad), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Conv1d(fl, f, k, padding=pad), nn.ReLU(),
            nn.Conv1d(f, n_vars, k, padding=pad),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x.permute(0, 2, 1))).permute(0, 2, 1)


def entrenar(V_tr, V_es, hp, semilla):
    """Entrena con V_tr; parada temprana con V_es (normales, nunca la prueba ni la calibracion)."""
    torch.manual_seed(semilla)
    red = ConvAE(V_tr.shape[2], hp)
    opt = torch.optim.Adam(red.parameters(), lr=hp["lr"])
    A, V = torch.from_numpy(V_tr), torch.from_numpy(V_es)
    gen = torch.Generator().manual_seed(semilla)
    historia, mejor, estado, sin_mejora = [], np.inf, None, 0
    for _ in range(hp["epocas_max"]):
        red.train()
        for idx in torch.randperm(len(A), generator=gen).split(hp["lote"]):
            opt.zero_grad()
            perdida = ((red(A[idx]) - A[idx]) ** 2).mean()
            perdida.backward()
            opt.step()
        val = float(error_ventanas(red, V_es).mean())
        historia.append(val)
        if val < mejor * (1 - hp["mejora_min"]):
            mejor, estado, sin_mejora = val, copy.deepcopy(red.state_dict()), 0
        else:
            sin_mejora += 1
            if sin_mejora >= hp["paciencia"]:
                break
    red.load_state_dict(estado)
    return red, historia


def error_ventanas(red, V, lote=4096):
    """Error cuadratico medio de reconstruccion de cada ventana (TFM, Ecuacion 6)."""
    red.eval()
    salida = []
    with torch.no_grad():
        for i in range(0, len(V), lote):
            T = torch.from_numpy(np.ascontiguousarray(V[i:i + lote]))
            salida.append(((red(T) - T) ** 2).mean(dim=(1, 2)).numpy())
    return np.concatenate(salida).astype(float) if salida else np.empty(0)


def estadistico_ae(red, Z, w):
    """Estadistico por muestra: el de la ventana que termina en ella; NaN en las w-1 primeras
    (no evaluadas: no cuentan ni en la FAR ni en la FDR, regla 4)."""
    s = np.full(len(Z), np.nan)
    e = error_ventanas(red, ventanas(Z, w))
    s[w - 1:] = e
    return s


# --------------------------------------------------------------------------------------------------
# DPCA: retardos dentro de cada simulacion
# --------------------------------------------------------------------------------------------------
def retardar(X, h):
    """[x_k, x_{k-1}, ..., x_{k-h}] por fila; las h primeras filas quedan en NaN."""
    n, p = X.shape
    R = np.full((n, p * (h + 1)), np.nan)
    for j in range(h + 1):
        R[h:, j * p:(j + 1) * p] = X[h - j: n - j]
    return R


def spe_valido(modelo, X):
    s = np.full(len(X), np.nan)
    ok = ~np.isnan(X).any(axis=1)
    s[ok] = modelo.score(X[ok])[1]
    return s



# --------------------------------------------------------------------------------------------------
# Metricas del registro del 4 de noviembre
# --------------------------------------------------------------------------------------------------
INICIO = 160          # indice 0-based de la muestra 161


def rachas(alarmas, k):
    """Numero de rachas de k o mas alarmas seguidas."""
    n, cuenta = 0, 0
    for a in alarmas:
        if a:
            cuenta += 1
        else:
            n += cuenta >= k
            cuenta = 0
    return n + (cuenta >= k)


def far_y_episodios(s, u, k, minutos):
    """FAR y episodios por hora en las muestras 161-960 de una simulacion normal."""
    seg = np.asarray(s[INICIO:], dtype=float)
    valida = ~np.isnan(seg)
    alarmas = np.where(valida, seg > u, False)
    horas = valida.sum() * minutos / 60
    far = float(alarmas[valida].mean()) if valida.any() else np.nan
    return far, (rachas(alarmas, k) / horas if horas else np.nan)


def mediana_censurada(retardos):
    """retardos: array con NaN = sin deteccion valida. Devuelve (mediana o None si no se alcanza, n, no_detectan)."""
    r = np.asarray(retardos, dtype=float)
    n, nd = len(r), int(np.isnan(r).sum())
    if n == 0 or nd >= n / 2:
        return None, n, nd
    return float(np.median(np.where(np.isnan(r), np.inf, r))), n, nd


def pr_auc(positivas, negativas):
    """PR-AUC (precision media) de positivas frente a negativas; ignora NaN."""
    pos, neg = np.asarray(positivas, float), np.asarray(negativas, float)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    sc = np.r_[pos, neg]
    try:
        from sklearn.metrics import average_precision_score
        return float(average_precision_score(y, sc))
    except Exception:
        orden = np.argsort(-sc, kind="stable")
        y = y[orden]
        tp = np.cumsum(y)
        return float((tp / np.arange(1, len(y) + 1))[y == 1].sum() / len(pos))


def holm(p):
    p = np.asarray(p, float)
    orden = np.argsort(p)
    ajust = np.empty_like(p)
    acum = 0.0
    for i, j in enumerate(orden):
        acum = max(acum, min(1.0, (len(p) - i) * p[j]))
        ajust[j] = acum
    return ajust

# --------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Piloto de desarrollo del Conv-AE (OE3).")
    ap.add_argument("--epocas-max", type=int, default=HP["epocas_max"])
    ap.add_argument("--hilos", type=int, default=min(4, os.cpu_count() or 1))
    a = ap.parse_args()
    hp = {**HP, "epocas_max": a.epocas_max}
    t0 = time.time()

    P, cfg_info = leer_protocolo()
    np.random.seed(P["SEMILLA"])
    torch.set_num_threads(a.hilos)
    raiz = carpeta_rieth()
    cargar = cargador(raiz)
    w = hp["ventana"]
    print(f"Protocolo: semilla {P['SEMILLA']}, nivel {P['NIVEL']}, desarrollo con ids 1..{P['N_DES']} | "
          f"torch {torch.__version__}, hilos {torch.get_num_threads()}")

    # 1. Reparto de las normales de desarrollo, igual que el C00
    ids_fit, ids_es, ids_cal = (x.tolist() for x in data.split_runs(
        P["N_DES"], fractions=(1 - P["F_ES"] - P["F_CAL"], P["F_ES"], P["F_CAL"]), seed=P["SEMILLA"]))
    ids_prueba = list(range(1, P["N_DES"] + 1))
    normales = cargar(0, "train", ids_fit + ids_es + ids_cal)
    sims = dict(por_simulacion(normales))
    X_fit = np.vstack([sims[i] for i in ids_fit + ids_es])        # ajuste del escalador y del PCA
    X_cal = np.vstack([sims[i] for i in ids_cal])
    esc = Scaler().fit(X_fit)                                      # regla 2: solo normales del ajuste
    Z = {i: esc.transform(sims[i]) for i in sims}
    print(f"Normales: {len(ids_fit)} entrenar {ids_fit} | {len(ids_es)} parar {ids_es} | {len(ids_cal)} calibrar {ids_cal}")

    # 2. Conv-AE
    V_tr = ventanas_de([Z[i] for i in ids_fit], w, hp["paso_ventanas_entrenamiento"])
    V_es = ventanas_de([Z[i] for i in ids_es], w)
    V_cal = ventanas_de([Z[i] for i in ids_cal], w)
    print(f"Ventanas de {w}: {len(V_tr)} entrenar, {len(V_es)} parar, {len(V_cal)} calibrar")
    with cost.measure(process_memory=False) as tiempo:
        red, historia = entrenar(V_tr, V_es, hp, P["SEMILLA"])
    print(f"Conv-AE: {len(historia)} epocas (mejor, la {int(np.argmin(historia)) + 1}), {tiempo['wall_s']:.1f} s")

    e_tr, e_cal = error_ventanas(red, V_tr), error_ventanas(red, V_cal)
    umbrales = {
        "Conv-AE": limits.limit_empirical(e_cal, alpha=P["NIVEL"]),                     # protocolo
        "Conv-AE|umbral-en-muestra": limits.limit_empirical(e_tr, alpha=P["NIVEL"]),    # brazo A1
        "Conv-AE|umbral-Lyu-p98.65": float(np.percentile(e_tr, PERCENTIL_LYU)),          # su configuracion
    }
    print("Umbrales:", {k: round(v, 4) for k, v in umbrales.items()})
    print(f"Error medio: entrenamiento {e_tr.mean():.4f} | parada {error_ventanas(red, V_es).mean():.4f} | "
          f"calibracion {e_cal.mean():.4f}")

    # 3. PCA y DPCA con los mismos datos
    pca = PCAMonitor(variance=P["VARIANZA"], alpha=P["NIVEL"], **P["METODOS_PCA"]).fit(
        X_fit, X_cal=X_cal, calibration=P["CALIBRACION"])
    R = {i: retardar(sims[i], H_DPCA) for i in sims}
    R_fit = np.vstack([R[i][H_DPCA:] for i in ids_fit + ids_es])
    R_cal = np.vstack([R[i][H_DPCA:] for i in ids_cal])
    dpca = PCAMonitor(variance=P["VARIANZA"], alpha=P["NIVEL"], **P["METODOS_PCA"]).fit(
        R_fit, X_cal=R_cal, calibration=P["CALIBRACION"])
    print(f"PCA: {pca.n_components_} componentes | DPCA (h={H_DPCA}): {dpca.n_components_} componentes")

    # 4. Evaluacion en la prueba de desarrollo
    onset = data.fault_onset("test", "rieth")
    filas, t_inf = [], 0.0
    gemelas = {}                     # (metodo_puntuacion, sim) -> puntuacion de test_fault00
    filas_pr = []
    K, MIN = P["DETECCION"]["k"], P["DETECCION"]["sample_minutes"]
    for fallo in range(21):
        d = cargar(fallo, "test", ids_prueba)
        on = None if fallo == 0 else onset
        for sim, X in por_simulacion(d):
            ti = time.perf_counter()
            s_ae = estadistico_ae(red, esc.transform(X), w)
            t_inf += time.perf_counter() - ti
            s_pca = pca.score(X)[1]
            s_dpca = spe_valido(dpca, retardar(X, H_DPCA))
            pares = [(m, s_ae, u) for m, u in umbrales.items()]
            pares += [("PCA-SPE", s_pca, pca.spe_limit_), ("DPCA-SPE", s_dpca, dpca.spe_limit_)]
            for metodo, s, u in pares:
                fila = {"method": metodo, "faultNumber": fallo, "simulationRun": sim, "umbral": u,
                        **metrics.evaluate_run(s, u, on, **P["DETECCION"])}
                if fallo == 0:
                    fila["far_161_960"], fila["episodios_h_161_960"] = far_y_episodios(s, u, K, MIN)
                filas.append(fila)
            puntuaciones = {"Conv-AE": s_ae, "PCA-SPE": s_pca, "DPCA-SPE": s_dpca}
            for metodo, s in puntuaciones.items():
                if fallo == 0:
                    gemelas[(metodo, sim)] = s
                else:
                    filas_pr.append({"method": metodo, "faultNumber": fallo, "simulationRun": sim,
                                     "pr_auc": pr_auc(s[INICIO:], gemelas[(metodo, sim)][INICIO:])})
        print(f"  fallo {fallo:2d} evaluado")
    res = pd.DataFrame(filas)
    SALIDA.mkdir(parents=True, exist_ok=True)
    res.to_csv(SALIDA / f"{PREFIJO}_desarrollo.csv", index=False)

    # 5. Resumenes
    principales = ["Conv-AE", "PCA-SPE", "DPCA-SPE"]
    agg = metrics.aggregate(res, by=["method", "faultNumber"])
    agg.to_csv(SALIDA / f"{PREFIJO}_resumen_por_fallo.csv", index=False)
    print("\nFAR en test_fault00 (media de las simulaciones):")
    print(agg[agg["faultNumber"] == 0].set_index("method")[["n_runs", "far_mean", "far_ci_low", "far_ci_high"]].round(4))
    tabla = agg[(agg["faultNumber"] > 0) & agg["method"].isin(principales)].pivot(
        index="faultNumber", columns="method", values="fdr_mean").round(3)
    print("\nFDR media por fallo (3, 9 y 15 se leen aparte):")
    print(tabla.to_string())
    for m in principales:
        s = metrics.summary(agg[agg["method"] == m], min_fdr=P["DETECCION"]["min_fdr"])
        print(f"{m}: FAR normal {s['far_normal']:.4f} | FDR media sin 3/9/15 {s['fdr_medio_sin_dificiles']:.3f} | "
              f"3/9/15 {s['fdr_medio_dificiles']:.3f} | retardo mediano {s['retardo_mediano_muestras']}")

    # 5b. Metricas del registro del 4 nov
    far161 = res[res["faultNumber"] == 0].set_index(["method", "simulationRun"])["far_161_960"]
    fal = res[res["faultNumber"] > 0].copy()
    fal["far_gemela_161_960"] = [far161.get((m, r), np.nan) for m, r in zip(fal["method"], fal["simulationRun"])]
    fal["exceso"] = fal["fdr"] - fal["far_gemela_161_960"]
    fal["retardo_valido_a"] = fal["delay_samples"].where(fal["detected"].astype(bool))
    fal["retardo_valido_b"] = fal["retardo_valido_a"].where(~fal["detected_at_chance"].astype(bool))
    pr = pd.DataFrame(filas_pr)
    pr.to_csv(SALIDA / f"{PREFIJO}_pr_auc.csv", index=False)

    filas_r = []
    for (m, f), g in fal.groupby(["method", "faultNumber"]):
        fila = {"method": m, "faultNumber": f, "n_sims": len(g),
                "fdr_media": g["fdr"].mean(), "exceso_medio": g["exceso"].mean()}
        for v in ("a", "b"):
            med, n, nd = mediana_censurada(g[f"retardo_valido_{v}"])
            fila[f"mediana_censurada_{v}"] = "no alcanzada" if med is None else med
            fila[f"no_detectan_{v}"] = nd
            fila[f"mediana_condicionada_{v}"] = g[f"retardo_valido_{v}"].median()
        filas_r.append(fila)
    retardos = pd.DataFrame(filas_r)
    retardos = retardos.merge(pr.groupby(["method", "faultNumber"])["pr_auc"].mean().rename("pr_auc_media").reset_index(),
                              on=["method", "faultNumber"], how="left")
    retardos.to_csv(SALIDA / f"{PREFIJO}_metricas_4nov.csv", index=False)

    norm = res[res["faultNumber"] == 0].groupby("method")[
        ["far", "far_161_960", "false_alarm_episodes_per_hour", "episodios_h_161_960"]].mean()
    print("\nFalsas alarmas en test_fault00 (libreria: 960 muestras | registro 4 nov: 161-960):")
    print(norm.round(4).to_string())
    vista = retardos[retardos["method"].isin(principales)]
    print("\nRetardo (muestras): censurada (condicionada) | no detectan, de n; criterio (a) detected:")
    for f, g in vista.groupby("faultNumber"):
        txt = " | ".join(f"{r.method}: {r.mediana_censurada_a} ({r.mediana_condicionada_a}) "
                         f"nd {r.no_detectan_a}/{r.n_sims}, PR-AUC {r.pr_auc_media:.3f}" for r in g.itertuples())
        print(f"  fallo {f:2d}  {txt}")
    cambia = retardos[retardos["mediana_censurada_a"].astype(str) != retardos["mediana_censurada_b"].astype(str)]
    print(f"Filas en que cambia la censurada al descartar detected_at_chance (criterio b): {len(cambia)}")

    # Contraste del exceso: Conv-AE frente a PCA y DPCA, pareado por simulacion
    filas_c = []
    for f in sorted(fal["faultNumber"].unique()):
        g = fal[fal["faultNumber"] == f].pivot(index="simulationRun", columns="method", values="exceso")
        for base in ("PCA-SPE", "DPCA-SPE"):
            par = g[["Conv-AE", base]].dropna()
            r = stats.paired_test(par["Conv-AE"].to_numpy(), par[base].to_numpy(), alpha=P["ALPHA_CONTRASTES"])
            filas_c.append({"faultNumber": f, "method_a": "Conv-AE", "method_b": base, "metrica": "exceso",
                            **{k: r[k] for k in ("n", "hl_estimate", "ci_low", "ci_high", "p_value") if k in r}})
    exc = pd.DataFrame(filas_c)
    dif = exc["faultNumber"].isin(P["DIFICILES"])
    exc["familia"] = np.where(dif, "hipotesis_3_9_15", "resto")
    if "p_value" in exc:
        exc.loc[dif, "p_holm"] = holm(exc.loc[dif, "p_value"])
    exc.to_csv(SALIDA / f"{PREFIJO}_contraste_exceso.csv", index=False)
    print("\nExceso (FDR - FAR de la gemela, 161-960), Conv-AE menos base; Holm sobre las 6 de 3, 9 y 15:")
    print(exc[exc["faultNumber"].isin(list(P["DIFICILES"]) + [5, 10, 16, 20])].round(4).to_string(index=False))

    # Contrastes por simulacion (desarrollo: pseudorreplicacion, solo orientativo)
    contrastes = []
    for base in ("PCA-SPE", "DPCA-SPE"):
        sub = res[(res["faultNumber"] > 0) & res["method"].isin(["Conv-AE", base])]
        c = stats.compare_methods(sub, metric="fdr", baseline=base, alpha=P["ALPHA_CONTRASTES"])
        contrastes.append(c)
    contrastes = pd.concat(contrastes, ignore_index=True)
    contrastes.to_csv(SALIDA / f"{PREFIJO}_contrastes.csv", index=False)
    cols = [c for c in ["faultNumber", "method_a", "method_b", "n", "hl_estimate", "ci_low", "ci_high",
                        "p_adjusted", "significant"] if c in contrastes.columns]
    print("\nConv-AE frente a PCA y DPCA en los fallos 3, 9 y 15 y en los de control (5, 10, 16, 20):")
    print(contrastes[contrastes["faultNumber"].isin(list(P["DIFICILES"]) + [5, 10, 16, 20])][cols].round(4).to_string(index=False))

    # Efecto del umbral (brazo A1 y estilo Lyu) sobre la FAR, pareado por simulacion normal
    normales_p = res[res["faultNumber"] == 0]
    ref = normales_p[normales_p["method"] == "Conv-AE"].set_index("simulationRun")["far"]
    efectos = []
    for brazo in ("Conv-AE|umbral-en-muestra", "Conv-AE|umbral-Lyu-p98.65"):
        b = normales_p[normales_p["method"] == brazo].set_index("simulationRun")["far"].loc[ref.index]
        r = stats.paired_test(b.to_numpy(), ref.to_numpy(), alpha=P["ALPHA_CONTRASTES"])
        efectos.append({"brazo": brazo, "referencia": "Conv-AE (reservado)", "metrica": "far",
                        **{k: r[k] for k in ("n", "hl_estimate", "ci_low", "ci_high", "p_value") if k in r}})
    efectos = pd.DataFrame(efectos)
    efectos.to_csv(SALIDA / f"{PREFIJO}_efecto_umbral.csv", index=False)
    print("\nEfecto del umbral sobre la FAR (brazo menos protocolo):")
    print(efectos.round(4).to_string(index=False))

    # 6. Procedencia (regla 11)
    conf = {
        "script": Path(__file__).name, "fecha": datetime.now().isoformat(timespec="seconds"),
        "naturaleza": "desarrollo: ids ya mirados, un modelo, contrastes por simulacion",
        "metricas": "registro del 4 nov: FAR y episodios en 161-960, mediana censurada, PR-AUC frente a la gemela, exceso",
        "maquina": cost.machine_info(), "yaml": cfg_info, "torch": torch.__version__,
        "hilos_torch": torch.get_num_threads(), "hp": hp, "percentil_lyu": PERCENTIL_LYU, "h_dpca": H_DPCA,
        "ids": {"entrenar": ids_fit, "parar": ids_es, "calibrar": ids_cal, "prueba": ids_prueba},
        "epocas": len(historia), "curva_validacion": historia, "umbrales": umbrales,
        "componentes": {"pca": int(pca.n_components_), "dpca": int(dpca.n_components_)},
        "tiempo_entrenamiento_s": tiempo["wall_s"],
        "tiempo_inferencia_por_muestra_s": t_inf / max(1, len(ids_prueba) * 21 * 960),
        "tiempo_total_min": (time.time() - t0) / 60,
        "arquitectura": "ConvAutoencoder del cuaderno 26 de Lyu (commit 3294bc4), use_transformer=False: sin paso, sin dropout, sin cuello de botella",
    }
    (SALIDA / f"{PREFIJO}_configuracion.json").write_text(
        json.dumps(conf, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\nListo en {conf['tiempo_total_min']:.1f} min. Ficheros en {SALIDA}/{PREFIJO}_*")


if __name__ == "__main__":
    main()
