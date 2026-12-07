"""OE3 - Tablas y cifras del 5.3.3 (resultados confirmatorios del Conv-AE), generadas desde los CSV.

Regla de la E3: ninguna cifra a mano. Este guion lee las salidas de H1 y H2 (repositorio
tfm-fdd-core, commit 470b03d o posterior) y el analisis descriptivo de la FAR del AE
(oe3_ae_h1_puntuaciones.py) y escribe:

    results/summary/tablas_oe3/TOE3_entrenamiento.csv    epocas y los cuatro limites por replica
    results/summary/tablas_oe3/TOE3_factor1_ae.csv       factor 1 del AE (+ sensibilidad sin Lyu)
    results/summary/tablas_oe3/TOE3_fdr_por_fallo.csv    FDR media por fallo, AE frente a PCA, DPCA, KPCA
    results/summary/tablas_oe3/TOE3_far_ae.csv           FAR del AE por replica y por tramo de muestras
    results/summary/tablas_oe3/TOE3_cifras_texto.json    cada cifra citada en el texto, con su fuente

Uso (entorno tfm con el paquete comun instalado):
    python experiments\\oe3_tablas_e3_ae.py      (desde la raiz del repositorio propio; entradas en data\\entradas_h1)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import sys

import numpy as np
import pandas as pd

from tfmfdd import config, provenance   # paquete comun: pip install "git+https://github.com/pabdus/tfm-fdd-core@v0.5.1"

RAIZ = Path(__file__).resolve().parents[1]
METODOS = {"ae": "Conv-AE", "pca": "PCA (SPE)", "dpca": "DPCA (SPE)", "kpca": "KPCA (SPE)"}
HIPOTESIS, CONTROL = (3, 9, 15), (5, 10, 16, 19, 20)
BRAZOS = {"limpio": "Limpio (20 reservadas)", "en_muestra": "En muestra (10 de entrenamiento)",
          "reservada_14": "Reservada (14 de las 20)", "lyu_p98_65": "Umbral de Lyu (p98,65)"}
FAMILIAS = {"principal_autoencoder": "Confirmatorio (m = 1)", "descriptiva": "Descriptivo",
            "exploratoria": "Exploratorio"}


def f(x, d=3):
    """Numero con coma decimal (como las tablas de la E3); NaN -> guion."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--entradas", default=str(RAIZ / "data" / "entradas_h1"),
                    help="carpeta con H1_modelos.csv, los H2_*.csv del repositorio comun y los C_ae_h1_*.csv")
    ap.add_argument("--salida", default=str(RAIZ / "results" / "summary" / "tablas_oe3"))
    a = ap.parse_args(argv)
    summ = h1 = raw = Path(a.entradas)
    cfg, info_cfg = config.load_baseline(with_info=True)
    contexto = provenance.run_context(__file__)      # estado de git antes de escribir nada
    entradas = []
    out = Path(a.salida)
    out.mkdir(parents=True, exist_ok=True)
    fuentes = {}

    def leer(p: Path, **kw) -> pd.DataFrame:
        fuentes[p.name] = sha(p)
        entradas.append(p)
        return pd.read_csv(p, float_precision="round_trip", **kw)

    mod = leer(h1 / "H1_modelos.csv")
    f1 = leer(summ / "H2_factor1.csv")
    sens = leer(summ / "H2_sensibilidad_lyu.csv")
    desc = leer(summ / "H2_descriptiva.csv")
    comp = leer(summ / "H2_compromiso_deteccion.csv")
    pasos = leer(summ / "H2_compromiso_pasos.csv")
    far_r = leer(raw / "C_ae_h1_far_resumen.csv")
    far_t = leer(raw / "C_ae_h1_far_tramos.csv")
    chk = leer(raw / "C_ae_h1_comprobacion.csv")
    cifras = {}

    # --- 1. Entrenamiento por replica
    ae = mod[mod["method"] == "ae"].pivot(index="replica", columns="arm", values="ae_limit")
    ep = mod[(mod["method"] == "ae") & (mod["arm"] == "limpio")].set_index("replica")
    t1 = pd.DataFrame({"Réplica": ae.index,
                       "Épocas": ep.loc[ae.index, "ae_epochs"].astype(int).to_numpy(),
                       "Mejor época": ep.loc[ae.index, "ae_best_epoch"].astype(int).to_numpy(),
                       **{f"Límite {n}": [f(v, 4) for v in ae[b]] for b, n in
                          (("limpio", "limpio"), ("en_muestra", "en muestra"), ("reservada_14", "reservada (14)"),
                           ("lyu_p98_65", "de Lyu (p98,65)"))}})
    t1.to_csv(out / "TOE3_entrenamiento.csv", index=False)
    cifras["epocas_min_max"] = [int(ep["ae_epochs"].min()), int(ep["ae_epochs"].max())]
    cifras["mejor_epoca_min_max"] = [int(ep["ae_best_epoch"].min()), int(ep["ae_best_epoch"].max())]
    cifras["epocas_en_tope"] = int((ep["ae_epochs"] >= 100).sum())

    # --- 2. Factor 1 del AE
    x = f1[(f1["method"] == "ae") & (f1["metric"] == "far")]
    farb = desc[(desc["method"] == "ae") & (desc["faultNumber"] == 0)].set_index("arm")["far_mean"]
    s = sens[(sens["tabla"] == "factor1") & (sens["method"] == "ae") & (sens["metric"] == "far")].set_index("arm")
    filas = [{"Brazo": BRAZOS["limpio"], "Papel": "Referencia", "FAR media": f(farb["limpio"], 4),
              "Diferencia de FAR (HL)": "—", "IC 95 %": "—", "Resultado": "—", "Sin las simulaciones de Lyu": "—"}]
    for _, r in x.iterrows():
        sl = (f"{f(s.loc[r['arm'], 'hl_estimate'], 4)} [{f(s.loc[r['arm'], 'ci_low'], 4)}; "
              f"{f(s.loc[r['arm'], 'ci_high'], 4)}]" if r["arm"] in s.index else "—")
        filas.append({"Brazo": BRAZOS[r["arm"]], "Papel": FAMILIAS.get(r["familia"], r["familia"]),
                      "FAR media": f(farb[r["arm"]], 4), "Diferencia de FAR (HL)": f(r["hl_estimate"], 4),
                      "IC 95 %": f"[{f(r['ci_low'], 4)}; {f(r['ci_high'], 4)}]", "Resultado": r["outcome"],
                      "Sin las simulaciones de Lyu": sl})
        cifras[f"factor1_{r['arm']}"] = {"hl": r["hl_estimate"], "ci": [r["ci_low"], r["ci_high"]],
                                         "resultado": r["outcome"], "far_media": farb[r["arm"]]}
    cifras["far_limpio"] = farb["limpio"]
    if "en_muestra" in s.index:
        cifras["sensibilidad_lyu_en_muestra"] = {"hl": s.loc["en_muestra", "hl_estimate"],
                                                 "ci": [s.loc["en_muestra", "ci_low"], s.loc["en_muestra", "ci_high"]],
                                                 "resultado": s.loc["en_muestra", "outcome"]}
    pd.DataFrame(filas).to_csv(out / "TOE3_factor1_ae.csv", index=False)

    # --- 3. FDR media por fallo (descriptiva, umbral limpio)
    d = desc[(desc["arm"] == "limpio") & desc["method"].isin(METODOS)]
    fdr = d.pivot(index="faultNumber", columns="method", values="fdr_mean")
    far = d[d["faultNumber"] == 0].set_index("method")["far_mean"]
    cmp = comp.set_index("method")
    t3 = [{"Fallo": "Normal (FAR)", **{METODOS[m]: f(far[m], 3) for m in METODOS}}]
    for k in range(1, 21):
        papel = "Hipótesis" if k in HIPOTESIS else ("Control" if k in CONTROL else "")
        t3.append({"Fallo": str(k), "Papel": papel, **{METODOS[m]: f(fdr.loc[k, m]) for m in METODOS}})
    t3.append({"Fallo": "FDR a FAR igualada (17 fallos)",
               **{METODOS[m]: f(cmp.loc[m, "fdr_far_igualada_17_media"]) for m in METODOS}})
    t3.append({"Fallo": "Exceso sobre la FAR (17 fallos)",
               **{METODOS[m]: f(cmp.loc[m, "exceso_17_media"]) for m in METODOS}})
    t3.append({"Fallo": "Retardo medio (muestras, 17 fallos)",
               **{METODOS[m]: f(cmp.loc[m, "retardo_17_media"], 2) for m in METODOS}})
    pd.DataFrame(t3)[["Fallo", "Papel", *METODOS.values()]].to_csv(out / "TOE3_fdr_por_fallo.csv", index=False)
    cifras["fdr_control"] = {str(k): {m: fdr.loc[k, m] for m in METODOS} for k in CONTROL}
    cifras["fdr_hipotesis_ae"] = {str(k): fdr.loc[k, "ae"] for k in HIPOTESIS}
    cifras["fdr_far_igualada_17"] = {m: cmp.loc[m, "fdr_far_igualada_17_media"] for m in METODOS}
    cifras["retardo_17"] = {m: cmp.loc[m, "retardo_17_media"] for m in METODOS}
    cifras["inferencia_s"] = {m: 10 ** cmp.loc[m, "log10_inferencia_s"] for m in METODOS}
    cifras["far_media"] = {m: far[m] for m in METODOS}
    ep_h = desc[(desc["arm"] == "limpio") & (desc["faultNumber"] == 0)].set_index("method")
    cifras["episodios_hora"] = {m: ep_h.loc[m, "false_alarm_episodes_per_hour_mean"] for m in METODOS}
    paso_far = pasos[pasos["paso"] == "far"]
    cifras["compromiso_sale_en_far"] = paso_far["salen"].iloc[0] if len(paso_far) else None
    cifras["compromiso_elegido"] = comp.loc[comp["elegido"], "method"].tolist()

    # --- 4. FAR del AE por replica y tramo (analisis descriptivo)
    if not chk["reproduce"].all():
        raise SystemExit("alguna replica no reproduce H1 en C_ae_h1_comprobacion.csv")
    tr = ((161, 400), (401, 700), (701, 960))
    t4 = far_r[["replica", "far_prueba_161_960", "razon_cuantil99_prueba_limite",
                *[f"far_{i}_{j}" for i, j in tr]]].copy()
    media = t4.mean(numeric_only=True)
    media["replica"] = np.nan
    t4 = pd.concat([t4, media.to_frame().T], ignore_index=True)
    t4_fmt = pd.DataFrame({
        "Réplica": [str(int(r)) if not np.isnan(r) else "Media" for r in t4["replica"]],
        "FAR (161–960)": [f(v, 4) for v in t4["far_prueba_161_960"]],
        "Cuantil 0,99 de prueba / límite": [f(v, 3) for v in t4["razon_cuantil99_prueba_limite"]],
        **{f"FAR {i}–{j}": [f(v, 4) for v in t4[f"far_{i}_{j}"]] for i, j in tr}})
    t4_fmt.to_csv(out / "TOE3_far_ae.csv", index=False)
    sims = far_t["far_161_960"]
    cifras["far_por_tramo_media"] = {f"{i}-{j}": far_r[f"far_{i}_{j}"].mean() for i, j in tr}
    cifras["far_replica_min_max"] = [far_r["far_prueba_161_960"].min(), far_r["far_prueba_161_960"].max()]
    cifras["razon_cuantil_min_max"] = [far_r["razon_cuantil99_prueba_limite"].min(),
                                       far_r["razon_cuantil99_prueba_limite"].max()]
    cifras["razon_cuantil_media"] = far_r["razon_cuantil99_prueba_limite"].mean()
    cifras["mediana_calibracion_prueba"] = [far_r["mediana_calibracion"].mean(), far_r["mediana_prueba"].mean()]
    cifras["superacion_calibracion_media"] = far_r["superacion_calibracion"].mean()
    cifras["normales_far_cero"] = [int((sims == 0).sum()), int(len(sims))]
    orden = np.sort(sims.to_numpy())[::-1]
    cifras["fraccion_alarmas_10_peores"] = float(orden[:10].sum() / orden.sum())

    def limpio(o):
        if isinstance(o, dict):
            return {k: limpio(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [limpio(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return None if np.isnan(o) else round(float(o), 6)
        if isinstance(o, np.integer):
            return int(o)
        return o

    (out / "TOE3_cifras_texto.json").write_text(json.dumps(
        {"generado": datetime.now().isoformat(timespec="seconds"), "fuentes_sha256_16": fuentes,
         "cifras": limpio(cifras)}, indent=2, ensure_ascii=False), encoding="utf-8")
    titulos = {
        "TOE3_entrenamiento.csv": "Entrenamiento del Conv-AE por replica: epocas y limites de los cuatro brazos",
        "TOE3_factor1_ae.csv": "Factor 1 del Conv-AE (y sensibilidad sin las simulaciones de Lyu)",
        "TOE3_fdr_por_fallo.csv": "FDR media por fallo: Conv-AE frente a PCA, DPCA y KPCA",
        "TOE3_far_ae.csv": "FAR del Conv-AE por replica y por tramo de muestras",
    }
    for nombre, titulo in titulos.items():
        provenance.write_provenance(out / nombre, config={"titulo": titulo},
                                    config_files=[info_cfg], inputs=entradas, script=__file__,
                                    argv=sys.argv[1:] if argv is None else argv,
                                    extra={"entradas_sha256_16": fuentes}, **contexto)
    print(f"Tablas en {out}:")
    for p in sorted(out.glob("TOE3_*")):
        print("  ", p.name)
    print(json.dumps(limpio(cifras), indent=1, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()
