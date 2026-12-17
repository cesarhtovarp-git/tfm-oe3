"""OE3: coste registrado de la LSTM del diagnostico (adenda del 2026-12-16, fila 1, G).

Se corre en la maquina de referencia (coste.maquina_referencia, el PC de Pablo) y su CSV se
anade a la tabla de coste con:
    python experiments/C2_coste_diagnostico.py --root ... --anadir <este CSV>

Hace lo mismo que C2 con RF, kNN y SVM, con los parametros de coste.* del yaml del paquete:

- Ajuste (con el tamano del confirmatorio, sobre simulaciones de DESARROLLO ya miradas): las
  simulaciones 1 a 9 de los ficheros train de las 21 clases, data.split_runs(9, fractions=
  (0.6, 0.2, 0.2), seed=42): 5 de entrenamiento y 2 de validacion (diagnostico.particion_rieth).
  En las clases con fallo, sin las muestras 1 a 20. La funcion medida hace todo el ajuste: el
  escalador con las normales de entrenamiento, las ventanas (paso 10 en entrenamiento, 1 en
  validacion) y el entrenamiento de la LSTM con la configuracion registrada (Adam 0,00196,
  lote 32, hasta 100 epocas con paciencia 10 sobre la validacion), semilla 42 + 1 = 43 (la de
  la replica 1, como C2).
- Inferencia: la simulacion 1 de test_fault00 (desarrollo), ventana por ventana (lote 1): sus
  922 ventanas completas de 39 muestras (de la muestra 39 a la 960), ya escaladas y como
  tensor antes de medir. Una llamada = una muestra = una ventana.
- cost.measure_cost con batch_size, n_repeats_fit, n_warmup_fit, n_repeats_infer y
  n_warmup_infer de coste.*, un hilo de BLAS (threadpoolctl) y coste.hilos_torch hilos de torch,
  y la memoria de la inferencia en un proceso aparte (coste.memoria_reportada).

Salida: un CSV con la fila de measure_cost (method = lstm) y las columnas de contexto de C2, y
un JSON al lado con cost.machine_info y el estado de git de este repositorio.

Uso, desde la raiz del repositorio tfm-oe3, con el entorno activado y tfmfdd de la etiqueta:
    python experiments/oe3_lstm_coste.py --root C:\\ruta\\tep_rieth
    python experiments/oe3_lstm_coste.py --root ... --ensayo      (1 repeticion: solo comprueba que corre)
Tarda: el ajuste se repite 1 (memoria) + n_warmup_fit + n_repeats_fit veces (5 con el yaml).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))           # el proceso aparte de la memoria hereda sys.path
import oe3_lstm_diagnostico as D        # noqa: E402

from tfmfdd import config, cost, data   # noqa: E402

N_SIM = 9
SEMILLA_MODELO = D.SEMILLA_MODELOS_BASE + 1   # replica 1 de referencia, como C2
ID_INFERENCIA = 1
PASO = 10                               # paso de ventana registrado (fila 1, A)
MEMORIA = {"ajuste_e_inferencia": "subprocess"}


def predecir(modelo, xb):
    """Una ventana (lote 1) -> su clase."""
    import torch
    with torch.no_grad():
        return modelo(xb).argmax(dim=1)


def parametros_coste(cfg: dict) -> dict:
    c = {k: config.require(cfg, f"coste.{k}") for k in (
        "maquina_referencia", "hilos_blas", "hilos_torch", "ajuste_incluye", "batch_size",
        "n_repeats_fit", "n_warmup_fit", "n_repeats_infer", "n_warmup_infer", "memoria_reportada")}
    if c["memoria_reportada"] not in MEMORIA:
        raise ValueError(f"coste.memoria_reportada = {c['memoria_reportada']!r}: se implementa {list(MEMORIA)}")
    rep = config.require(cfg, "diagnostico.particion_rieth")
    if rep["reparto_funcion"] != "data.split_runs(9, fractions=(0.6, 0.2, 0.2), seed=42)":
        raise ValueError(f"reparto_funcion = {rep['reparto_funcion']!r}: solo se conoce la registrada")
    return c


def ventanas_inferencia(torch, df_test: pd.DataFrame, escalador) -> "torch.Tensor":
    """Las 922 ventanas completas de la simulacion, escaladas, (922, 39, 52) en float32."""
    X = escalador.transform(data.values(df_test.sort_values("sample"))).astype(np.float32)
    v = np.lib.stride_tricks.sliding_window_view(X, D.VENTANA, axis=0)      # (922, 52, 39)
    return torch.from_numpy(np.ascontiguousarray(v.transpose(0, 2, 1)))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None, help="carpeta de los Parquet de Rieth (o TFM_RIETH_DIR)")
    p.add_argument("--out", default=str(AQUI.parent / "results" / "summary" / "C_coste_lstm.csv"))
    p.add_argument("--ensayo", action="store_true", help="1 repeticion y 2 epocas: solo comprueba que corre")
    p.add_argument("--memoria-mismo-proceso", action="store_true",
                   help="mide la memoria de la inferencia en este proceso (si el proceso aparte falla)")
    a = p.parse_args(argv)

    import torch
    from threadpoolctl import threadpool_limits

    cfg, info_cfg = config.load_baseline(None, with_info=True)
    c = parametros_coste(cfg)
    torch.set_num_threads(int(c["hilos_torch"]))
    epocas = 2 if a.ensayo else D.HP_LSTM["epocas_max"]
    reps = {k: (1 if k.startswith("n_repeats") else 0) if a.ensayo else int(c[k])
            for k in ("n_repeats_fit", "n_warmup_fit", "n_repeats_infer", "n_warmup_infer")}

    # Datos (fuera de la medida): simulaciones 1 a 9 de desarrollo y la 1 de test_fault00
    tr_ids, va_ids, _es = data.split_runs(N_SIM, fractions=D.FRACCIONES, seed=D.SEMILLA_REPARTO)
    tr_ids, va_ids = sorted(int(i) for i in tr_ids), sorted(int(i) for i in va_ids)
    df_tr = D.cargar("train", tr_ids, a.root)
    df_va = D.cargar("train", va_ids, a.root)
    df_te = data.load_rieth(0, "test", runs=[ID_INFERENCIA], root=a.root)

    def ajustar():
        esc = D.ajustar_escalador(df_tr)
        tr = D.Ventanas(df_tr, esc, "train", "ajuste", paso=PASO)
        va = D.Ventanas(df_va, esc, "train", "ajuste", paso=1)
        modelo, _hist, _mejor = D.entrenar(torch, tr, va, SEMILLA_MODELO, epocas, D.HP_LSTM["paciencia"])
        modelo.eval()
        return modelo

    esc = D.ajustar_escalador(df_tr)
    X_inf = ventanas_inferencia(torch, df_te, esc)
    n_tr = len(D.Ventanas(df_tr, esc, "train", "ajuste", paso=PASO))
    print(f"Ajuste: train {tr_ids}, validacion {va_ids} ({n_tr} ventanas de entrenamiento); "
          f"inferencia: test_fault00 simulacion {ID_INFERENCIA}, {len(X_inf)} ventanas; "
          f"hilos torch {torch.get_num_threads()}, BLAS {c['hilos_blas']}", flush=True)

    t0 = time.perf_counter()
    with threadpool_limits(limits=int(c["hilos_blas"])):
        fila = cost.measure_cost(ajustar, predecir, X_inf, method="lstm", batch_size=int(c["batch_size"]),
                                 infer_memory="same_process" if a.memoria_mismo_proceso
                                 else MEMORIA[c["memoria_reportada"]], **reps)
    fila.update({"maquina_referencia": c["maquina_referencia"], "hilos_blas_declarados": c["hilos_blas"],
                 "hilos_torch_declarados": c["hilos_torch"],
                 "ajuste_incluye": "escalador_ventanas_y_entrenamiento_con_parada_temprana",
                 "filas_ajuste": int(n_tr), "inferencia_simulacion": ID_INFERENCIA,
                 "inferencia_entradas": int(len(X_inf)), "semilla_modelo": SEMILLA_MODELO,
                 "configuracion": json.dumps(D.HP_LSTM, sort_keys=True), "ensayo": bool(a.ensayo)})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([fila]).to_csv(out, index=False)
    extra = {"machine_info": cost.machine_info(), "git": D.git_commit(AQUI), "config": info_cfg,
             "script": Path(__file__).name, "argv": sys.argv[1:] if argv is None else argv,
             "minutos": (time.perf_counter() - t0) / 60}
    out.with_suffix(".json").write_text(json.dumps(extra, indent=2, ensure_ascii=False, default=str),
                                        encoding="utf-8")
    print(f"\nlstm: ajuste {fila['fit_time_s_median']:.1f} s (mediana); inferencia "
          f"{fila['infer_time_per_sample_s_median'] * 1e3:.3f} ms por muestra (lote 1)")
    print(f"Guardado en {out} y {out.with_suffix('.json').name}")
    if a.ensayo:
        print("ENSAYO: no es el coste registrado (1 repeticion, 2 epocas)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
