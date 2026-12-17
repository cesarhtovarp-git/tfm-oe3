"""OE3 - LSTM de diagnostico bajo el protocolo comun (prueba de desarrollo y confirmatorio).

Que hace
--------
Entrena la LSTM de Lyu et al. (2026) para diagnosticar las 21 clases de Rieth
(normal y fallos 1 a 20) y la evalua como los clasificadores del OE2:

- Configuracion (4.2.8 y adenda del 2026-12-03): 3 capas LSTM de 32 unidades,
  dropout 0,066 entre capas, salida densa de 21 clases; ventana causal de 39
  muestras dentro de cada simulacion, con la etiqueta del ultimo instante;
  Adam (tasa 0,00196), lote 32, hasta 100 epocas con paciencia 10 sobre la
  perdida de validacion, quedandose con la mejor epoca.
- Escalado: Scaler(normal_label=0) ajustado solo con las simulaciones normales
  de entrenamiento.
- Muestras previas al fallo (diagnostico.etiqueta_prefallo = descartar):
  * entrenamiento y validacion: en las simulaciones con fallo se descartan las
    muestras 1 a 20 antes de formar las ventanas, asi que ninguna ventana mezcla
    normal y fallo; las normales usan sus 500 muestras;
  * evaluacion (estimacion y prueba independiente): la ventana puede usar las
    muestras previas como contexto, pero solo se puntuan las muestras con fallo
    (tras la 20 en entrenamiento, tras la 160 en prueba) y, en las normales,
    todas. Una muestra solo se puntua si su ventana esta completa: en las
    normales se puntua desde la muestra 39 (opcion A, 3/12). En los ficheros de
    entrenamiento eso deja sin puntuar tambien las muestras 21 a 38 de las
    simulaciones con fallo (solo hay 20 muestras previas): DECLARARLO.
- Paso de ventana en entrenamiento: 10 (brazo principal) o 1 (secundario), con
  --paso. Validacion y evaluacion, siempre con todas las ventanas.
- Particion (factor 3, --particion): 'simulacion' (brazo limpio, por defecto)
  o 'muestra' (brazo sucio). El sucio reparte al azar ventanas ya formadas, no
  filas (fila del 2026-12-06, E):
  * la validacion (parada temprana) es por simulacion en los dos brazos: las
    mismas simulaciones de validacion y las mismas ventanas que el limpio
    (acordado con Pablo el 12/12), para que la parada temprana no mire
    ventanas vecinas de las de entrenamiento y solo cambie el factor;
  * se forman todas las ventanas completas de las simulaciones de
    entrenamiento y estimacion de la replica, juntas, con la regla de
    puntuacion de la evaluacion: en las simulaciones con fallo, las que
    terminan tras el inicio; en las normales, desde la muestra 39;
  * se reparten con tfmfdd.ablation.split_by_sample(block_length = 1, semilla
    de la replica) con los mismos tamanos que tiene el brazo limpio sobre esas
    mismas ventanas (las de sus simulaciones de entrenamiento y de estimacion;
    0 de calibracion);
  * del entrenamiento se quitan las ventanas que mezclan normal y fallo (en
    las simulaciones con fallo, las que terminan en las muestras 39 a 58 de
    los ficheros de entrenamiento), igual que el brazo limpio, que las forma
    tras descartar las muestras 1 a 20; la estimacion las conserva, igual que
    la del limpio;
  * en el entrenamiento se toma una de cada --paso ventanas dentro de cada
    clase y simulacion, en orden temporal (como el paso del limpio);
  * el escalador es el mismo del limpio (normales de las simulaciones de
    entrenamiento), para que solo cambie la particion. La prueba independiente
    no cambia.
- Metricas: macro-F1 sin la normal (global, sin 3/9/15 y solo 3/9/15) con
  metrics.diagnosis_metrics; optimismo (estimacion menos prueba independiente);
  y la clase normal: su F1, la falsa alarma (normales predichas como un fallo)
  y los fallos tomados como normales.

Adenda del diagnostico registrada el 16/12 (v8; commit 9e81770, etiqueta v0.6) que aplica este script
--------------------------------------------------------
- Semillas (fila 1, B): el reparto 5/2/2 usa siempre 42 (data.split_runs con
  seed=42, la registrada); la replica r (1 a 8) usa 42 + r (43 a 50) para
  inicializar la LSTM, para el reparto al azar del brazo por muestra y para el
  ruido. En desarrollo todo usa 42 y la replica se rotula 1.
- Prueba independiente (fila 1, D): en todas las simulaciones de prueba,
  tambien en las normales, se puntuan las muestras 161 a 960; la ventana usa
  las previas como contexto. En la estimacion (ficheros de entrenamiento), las
  normales se puntuan desde la muestra 39 (ventana completa).
- Formato comun (fila 2, K): cada ejecucion escribe su matriz de confusion en
  formato largo, C_lstm_<etiqueta>_confusion.csv, con las columnas replica,
  metodo (LSTM), submuestreo (1), particion (b_por_simulacion o
  a_por_muestra), conjunto (estimacion o prueba), eta (1.0 sin ruido),
  clase_real, clase_predicha y n, las 441 celdas de cada matriz.
  --juntar reune todas las de un modo en results/raw/OE2_<modo>_confusion_LSTM.csv
  con su JSON de procedencia (commit, semillas y fecha).
- Robustez (fila 2, J): con --robustez, en la particion por simulacion, se
  predice la prueba con ruido para cada eta de la rejilla 1.0, 1.1, ..., 10.0:
  robustness.noisy_versions(noise_type="gaussian", seed=42 + r, n_repeats=1,
  variables="all", common_random_numbers=True, groups=[faultNumber,
  simulationRun]) sobre la tabla completa de prueba de la replica (sus 12 ids
  x 21 clases, muestras 1 a 960 en orden temporal), en unidades fisicas, antes
  de escalar y con las 52 columnas en el orden de data.VAR_NAMES (registrado el
  2026-12-16): con groups, cada simulacion recibe el mismo ruido en los cuatro
  metodos aunque cada uno ordene la tabla a su manera. Despues se escala y se
  puntuan las muestras 161 a 960 con las 960 como contexto. --comprobar-ruido
  da las tres cifras de control de Pablo (X = 0, sigma_s = 1, seed = 43,
  groups = (1, 402), eta = 2.0). sigma_s: desviacion tipica
  (ddof = 1) de cada variable con las 5 simulaciones normales de entrenamiento
  de la replica, sus 500 muestras, sin submuestreo y sin escalar (acordado con
  Jonathan el 16/12).
- --medir-robustez: tras entrenar, mide cuanto tarda un nivel de eta en la
  prueba (ruido, escalado, ventanas y prediccion) con 1 hilo y con todos, y lo
  extrapola a 12 simulaciones x 91 niveles x 8 replicas.

Modos
-----
desarrollo (por defecto)
    Simulaciones ya miradas: ids 1 a 20 de los ficheros de entrenamiento,
    repartidos con data.split_runs(20, (0.6, 0.2, 0.2), semilla) en 12 de
    entrenamiento, 4 de validacion y 4 de prueba (estimacion), en todas las
    clases; prueba independiente con las simulaciones 1 a 10 de los ficheros
    de prueba. Es la prueba del viernes 4/12 y la Tabla 15 del 5.3.
confirmatorio
    Una replica r de 1 a 8: ids 421 + 9(r - 1) a 429 + 9(r - 1) de los
    ficheros de entrenamiento, repartidos con
    data.split_runs(9, (0.6, 0.2, 0.2), semilla de la replica) en 5/2/2 en todas
    las clases; prueba independiente con los ids de prueba de esa replica, que
    da el ejecutor de Pablo. Exige --confirmo-lectura-confirmatoria, --semilla
    (la de la replica, del ejecutor) y --ids-prueba. NO ejecutar antes de que
    la adenda este registrada y la version etiquetada.

Uso
---
    set TFM_RIETH_DIR=C:\\Users\\FTP\\datos_tfm\\tep_rieth
    python oe3_lstm_diagnostico.py --paso 10                 (prueba de desarrollo)
    python oe3_lstm_diagnostico.py --paso 10 --epocas-max 2  (ensayo rapido: solo comprueba que corre)
    python oe3_lstm_diagnostico.py --paso 10 --particion muestra   (brazo sucio, desarrollo)
    python oe3_lstm_diagnostico.py --paso 10 --medir-robustez          (coste de la robustez)
    python oe3_lstm_diagnostico.py --juntar                             (formato comun de desarrollo)
    python oe3_lstm_diagnostico.py --modo confirmatorio --replica 1 --robustez ^
        --ids-prueba configs\\referencias\\Grupos_prueba_diagnostico_8x12_12dic.csv ^
        --confirmo-lectura-confirmatoria

Salidas, en results/raw (junto a este script):
    C_lstm_<etiqueta>_metricas.csv    una fila por conjunto (estimacion, prueba_indep)
    C_lstm_<etiqueta>_por_clase.csv   F1, precision y recall por clase y conjunto
    C_lstm_<etiqueta>_historia.csv    perdida de entrenamiento y validacion y segundos por epoca
    C_lstm_<etiqueta>_config.json     argumentos, ids, versiones, maquina, tiempos
    C_lstm_<etiqueta>_predicciones.csv.gz   (con --guardar-predicciones)

Verificacion del fallo 3 (--verificar-fallo3, solo en desarrollo)
------------------------------------------------------------------
La LSTM da un F1 de 0,81 en el fallo 3, que ningun detector distingue de la
operacion normal (Tabla 14). Esta opcion comprueba si es un efecto real o un
atajo, con las mismas simulaciones ya miradas:
  1. Tramo previo al fallo: en los ficheros de prueba, las ventanas que
     terminan en las muestras 39 a 160 solo contienen operacion normal. Si en
     test_fault03 se predicen como fallo 3 bastante mas que en test_fault00,
     el modelo reconoce el fichero o la simulacion, no el fallo (atajo).
  2. Matriz de confusion completa (21 x 21) en estimacion y prueba independiente.
  3. Por simulacion: recall de los fallos 3, 9 y 15 en cada simulacion y
     fraccion tomada como normal; en las normales, fraccion predicha como 3, 9 o 15.
  4. Por tramo: recall en las muestras 161-199 (ventana que todavia mezcla
     normal y fallo), 200-399 y 400-960.
Salidas extra: C_lstm_<etiqueta>_verif_prefallo.csv, _verif_confusion.csv,
_verif_por_simulacion.csv y _verif_tramos.csv.
    python oe3_lstm_diagnostico.py --paso 10 --verificar-fallo3
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from tfmfdd import ablation, data, metrics, robustness
from tfmfdd.preprocessing import Scaler

# --------------------------------------------------------------- configuracion
VENTANA = 39
N_CLASES = 21
CLASES = list(range(N_CLASES))
HP_LSTM = {"unidades": 32, "capas": 3, "dropout": 0.066, "lr": 0.00196, "lote": 32,
           "epocas_max": 100, "paciencia": 10}
INICIO = {"train": data.FAULT_ONSET_TRAIN_RIETH, "test": data.FAULT_ONSET_TEST}  # 20 y 160
FRACCIONES = (0.6, 0.2, 0.2)
SEMILLA_POR_DEFECTO = 42           # protocolo.semilla del yaml
SEMILLA_REPARTO = 42               # adenda (2026-12-16), fila 1, B: data.split_runs(9, ..., seed=42) en todas las replicas
SEMILLA_MODELOS_BASE = 42          # adenda (2026-12-16), fila 1, B: la replica r usa 42 + r
REJILLA_ETA = np.round(np.arange(10, 101) / 10, 1)   # 1.0, 1.1, ..., 10.0 (91 niveles, fila 2, J)
CONFIRMATORIO_SIMS_PRUEBA = 12     # 8 grupos de 12 (fila 1, B)


TIPO_RUIDO = "gaussian"
IDS_DESARROLLO = 20                # simulaciones ya miradas (regla 3)
IDS_PRUEBA_DESARROLLO = list(range(1, 11))
BLOQUE_CONFIRMATORIO = {"primer_id": 421, "por_replica": 9, "replicas": 8}
LOTE_EVALUACION = 4096
DIFICILES = (3, 9, 15)
TRAMOS = ((161, 199), (200, 399), (400, 960))


# ------------------------------------------------------------------- datos
def cargar(split: str, ids, root) -> pd.DataFrame:
    """Las 21 clases de un split con los mismos ids (regla de las gemelas)."""
    ids = [int(i) for i in ids]
    partes = [data.load_rieth(c, split, runs=ids, root=root) for c in CLASES]
    return pd.concat(partes, ignore_index=True)


def ajustar_escalador(df_train: pd.DataFrame) -> Scaler:
    """Escalador con las simulaciones normales de entrenamiento (regla 2)."""
    return Scaler(normal_label=0).fit(data.values(df_train), df_train["faultNumber"].to_numpy())


class Ventanas:
    """Simulaciones escaladas, concatenadas, y los finales de ventana que se usan.

    Cada simulacion se guarda entera (o sin sus muestras previas al fallo, en
    modo 'ajuste') en un solo array; una ventana es Xall[fin - 38 : fin + 1] y
    nunca cruza de una simulacion a otra porque los finales se eligen dentro de
    cada una con al menos 39 muestras por detras.
    """

    def __init__(self, df: pd.DataFrame, escalador: Scaler, split: str, uso: str, paso: int = 1):
        if uso not in ("ajuste", "evaluacion", "prefallo"):
            raise ValueError(uso)
        inicio = INICIO[split]
        bloques, finales, etiquetas, info = [], [], [], []
        desplazamiento = 0
        df = df.sort_values(["faultNumber", "simulationRun", "sample"], kind="stable")
        for (clase, run), g in df.groupby(["faultNumber", "simulationRun"], sort=False):
            muestras = g["sample"].to_numpy()
            if uso == "ajuste" and clase != 0:
                g = g[muestras > inicio]          # descartar las previas al fallo
                muestras = g["sample"].to_numpy()
            X = escalador.transform(data.values(g)).astype(np.float32)
            n = len(X)
            locales = np.arange(VENTANA - 1, n)   # ventanas completas
            if uso == "ajuste":
                locales = locales[::paso]
            elif uso == "prefallo":
                # ventanas completas que terminan antes del inicio: solo operacion normal
                locales = locales[muestras[locales] <= inicio]
            else:
                if split == "test" or clase != 0:
                    puntuables = muestras > inicio   # prueba: 161 a 960 en todas (adenda del 2026-12-16, fila 1, D)
                else:
                    puntuables = muestras >= 1       # estimacion: normales desde la 39
                locales = locales[puntuables[locales]]
            bloques.append(X)
            finales.append(locales + desplazamiento)
            etiquetas.append(np.full(locales.size, int(clase), dtype=np.int64))
            info.append(pd.DataFrame({"faultNumber": int(clase), "simulationRun": int(run),
                                      "sample": muestras[locales]}))
            desplazamiento += n
        self.X = np.concatenate(bloques)
        self.finales = np.concatenate(finales)
        self.y = np.concatenate(etiquetas)
        self.info = pd.concat(info, ignore_index=True)
        self._offsets = np.arange(-(VENTANA - 1), 1)

    def __len__(self) -> int:
        return int(self.finales.size)

    def subconjunto(self, mascara: np.ndarray) -> "Ventanas":
        """Las mismas simulaciones escaladas, con solo las ventanas de la mascara."""
        nuevo = object.__new__(Ventanas)
        nuevo.X, nuevo._offsets = self.X, self._offsets
        nuevo.finales = self.finales[mascara]
        nuevo.y = self.y[mascara]
        nuevo.info = self.info.loc[mascara].reset_index(drop=True)
        return nuevo

    def lote(self, posiciones: np.ndarray) -> np.ndarray:
        """Ventanas (B, 39, 52) para esas posiciones de self.finales."""
        return self.X[self.finales[posiciones][:, None] + self._offsets]


def reparto_por_muestra(df_train: pd.DataFrame, escalador: Scaler, ids: dict, semilla: int,
                        paso: int) -> tuple[Ventanas, Ventanas, Ventanas, dict]:
    """Brazo sucio del factor 3: ventanas ya formadas repartidas al azar (ver el modulo).

    La validacion es la del brazo limpio (por simulacion); solo se reparten al
    azar las ventanas de las simulaciones de entrenamiento y estimacion.
    """
    va = Ventanas(df_train[df_train["simulationRun"].isin(ids["validacion"])], escalador,
                  "train", "ajuste", paso=1)
    sims = np.concatenate([ids["entrenamiento"], ids["estimacion"]])
    todas = Ventanas(df_train[df_train["simulationRun"].isin(sims)], escalador, "train", "evaluacion")
    info = todas.info
    run = info["simulationRun"].to_numpy()
    tamanos = (int(np.isin(run, ids["entrenamiento"]).sum()), 0, int(np.isin(run, ids["estimacion"]).sum()))
    trayectoria = info[["faultNumber", "simulationRun"]].to_numpy()
    rs = ablation.split_by_sample(trayectoria, tamanos, semilla, block_length=1)
    # ventanas que mezclan normal y fallo: con fallo y empezando antes de la muestra 21
    mezcla = (info["faultNumber"].to_numpy() != 0) & (info["sample"].to_numpy() < INICIO["train"] + VENTANA)
    pos = np.flatnonzero(rs.fit & ~mezcla)
    orden = np.lexsort((info["sample"].to_numpy()[pos], run[pos], info["faultNumber"].to_numpy()[pos]))
    pos = pos[orden]
    grupo = info.loc[pos, ["faultNumber", "simulationRun"]].to_numpy()
    nuevo = np.r_[True, (grupo[1:] != grupo[:-1]).any(axis=1)]
    rango = np.arange(pos.size) - np.maximum.accumulate(np.where(nuevo, np.arange(pos.size), 0))
    m_tr = np.zeros(len(todas), dtype=bool)
    m_tr[pos[rango % paso == 0]] = True
    resumen = {"block_length": 1, "validacion": "por simulacion (la del brazo limpio)",
               "tamanos_limpio": tamanos, "ventanas_formadas": len(todas),
               "mezcla_quitadas_entrenamiento": int((rs.fit & mezcla).sum())}
    return todas.subconjunto(m_tr), va, todas.subconjunto(rs.eval), resumen


# ------------------------------------------------------------------- modelo
def construir_modelo(torch):
    nn = torch.nn

    class LSTMDiagnostico(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(data.N_VARS, HP_LSTM["unidades"], num_layers=HP_LSTM["capas"],
                                dropout=HP_LSTM["dropout"], batch_first=True)
            self.salida = nn.Linear(HP_LSTM["unidades"], N_CLASES)

        def forward(self, x):
            h, _ = self.lstm(x)
            return self.salida(h[:, -1, :])

    return LSTMDiagnostico()


def perdida_media(torch, modelo, conjunto: Ventanas) -> float:
    modelo.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(conjunto), LOTE_EVALUACION):
            pos = np.arange(i, min(i + LOTE_EVALUACION, len(conjunto)))
            xb = torch.from_numpy(conjunto.lote(pos))
            yb = torch.from_numpy(conjunto.y[pos])
            total += torch.nn.functional.cross_entropy(modelo(xb), yb, reduction="sum").item()
            n += pos.size
    return total / n


def predecir(torch, modelo, conjunto: Ventanas) -> np.ndarray:
    modelo.eval()
    salida = []
    with torch.no_grad():
        for i in range(0, len(conjunto), LOTE_EVALUACION):
            pos = np.arange(i, min(i + LOTE_EVALUACION, len(conjunto)))
            salida.append(modelo(torch.from_numpy(conjunto.lote(pos))).argmax(1).numpy())
    return np.concatenate(salida)


def entrenar(torch, tr: Ventanas, va: Ventanas, semilla: int, epocas_max: int, paciencia: int):
    torch.manual_seed(semilla)
    rng = np.random.default_rng(semilla)
    modelo = construir_modelo(torch)
    opt = torch.optim.Adam(modelo.parameters(), lr=HP_LSTM["lr"])
    mejor, mejor_estado, sin_mejora, historia = np.inf, None, 0, []
    for epoca in range(1, epocas_max + 1):
        t0 = time.perf_counter()
        modelo.train()
        orden = rng.permutation(len(tr))
        suma, vistos = 0.0, 0
        for i in range(0, orden.size, HP_LSTM["lote"]):
            pos = orden[i:i + HP_LSTM["lote"]]
            xb, yb = torch.from_numpy(tr.lote(pos)), torch.from_numpy(tr.y[pos])
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(modelo(xb), yb)
            loss.backward()
            opt.step()
            suma += loss.item() * pos.size
            vistos += pos.size
        t_ent = time.perf_counter() - t0
        p_val = perdida_media(torch, modelo, va)
        t_tot = time.perf_counter() - t0
        historia.append({"epoca": epoca, "perdida_entrenamiento": suma / vistos,
                         "perdida_validacion": p_val, "s_entrenamiento": t_ent, "s_epoca": t_tot})
        print(f"  epoca {epoca:3d}: entrenamiento {suma / vistos:.4f}  validacion {p_val:.4f}  "
              f"({t_tot:.1f} s)", flush=True)
        if p_val < mejor:
            mejor, sin_mejora = p_val, 0
            mejor_estado = {k: v.detach().clone() for k, v in modelo.state_dict().items()}
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia:
                break
    modelo.load_state_dict(mejor_estado)
    hist = pd.DataFrame(historia)
    return modelo, hist, int(hist.loc[hist["perdida_validacion"].idxmin(), "epoca"])


def tiempo_inferencia_lote1(torch, modelo, conjunto: Ventanas, n: int = 300) -> float:
    """Mediana de segundos por muestra con lote 1 (orientativo; el oficial lo mide Pablo)."""
    modelo.eval()
    rng = np.random.default_rng(0)
    pos = rng.choice(len(conjunto), size=min(n, len(conjunto)), replace=False)
    tiempos = []
    with torch.no_grad():
        for p in pos:
            xb = torch.from_numpy(conjunto.lote(np.array([p])))
            t0 = time.perf_counter()
            modelo(xb)
            tiempos.append(time.perf_counter() - t0)
    return float(np.median(tiempos[10:] if len(tiempos) > 20 else tiempos))


# ----------------------------------------------------------------- metricas
def medir(y: np.ndarray, yp: np.ndarray, conjunto: str) -> tuple[dict, pd.DataFrame]:
    r = metrics.diagnosis_metrics(y, yp, include_normal=False, labels=CLASES)
    por_clase = r["per_class"].assign(conjunto=conjunto)
    normal = por_clase.loc[por_clase["faultNumber"] == 0].iloc[0]
    fila = {
        "conjunto": conjunto,
        "macro_f1": r["macro_f1"], "macro_f1_sin_3_9_15": r["macro_f1_rest"],
        "macro_f1_solo_3_9_15": r["macro_f1_hard"], "exactitud": r["accuracy"],
        "f1_normal": float(normal["f1"]),
        "falsa_alarma": float(np.mean(yp[y == 0] != 0)),
        "fallo_tomado_como_normal": float(np.mean(yp[y != 0] == 0)),
        "n_muestras": r["n_samples"],
    }
    return fila, por_clase



# ------------------------------------------------------- verificacion fallo 3
def verificar_prefallo(y: np.ndarray, yp: np.ndarray) -> pd.DataFrame:
    """Para cada fichero de prueba, que se predice en su tramo previo al fallo."""
    filas = []
    for c in CLASES:
        m = y == c
        if not m.any():
            continue
        p = yp[m]
        fila = {"fichero": f"test_fault{c:02d}", "clase_del_fichero": c, "n_ventanas": int(m.sum()),
                "frac_pred_normal": float(np.mean(p == 0)),
                "frac_pred_su_clase": float(np.mean(p == c)) if c != 0 else np.nan,
                "clase_mas_predicha": int(np.bincount(p, minlength=N_CLASES).argmax())}
        for d in DIFICILES:
            fila[f"frac_pred_{d}"] = float(np.mean(p == d))
        filas.append(fila)
    return pd.DataFrame(filas)


def matriz_confusion(y: np.ndarray, yp: np.ndarray, conjunto: str) -> pd.DataFrame:
    cm = np.zeros((N_CLASES, N_CLASES), dtype=np.int64)
    np.add.at(cm, (y, yp), 1)
    real, pred = np.nonzero(cm >= 0)
    return pd.DataFrame({"conjunto": conjunto, "real": real, "predicha": pred, "n": cm[real, pred],
                         "frac_de_la_fila": cm[real, pred] / np.maximum(cm.sum(1)[real], 1)})


def por_simulacion(info: pd.DataFrame, y: np.ndarray, yp: np.ndarray, conjunto: str) -> pd.DataFrame:
    d = info.assign(real=y, pred=yp)
    filas = []
    for (c, run), g in d.groupby(["faultNumber", "simulationRun"]):
        if c in DIFICILES:
            filas.append({"conjunto": conjunto, "clase": int(c), "simulationRun": int(run), "n": len(g),
                          "recall": float(np.mean(g["pred"] == c)),
                          "frac_pred_normal": float(np.mean(g["pred"] == 0))})
        elif c == 0:
            for dd in DIFICILES:
                filas.append({"conjunto": conjunto, "clase": 0, "simulationRun": int(run), "n": len(g),
                              "recall": np.nan, "frac_pred_normal": float(np.mean(g["pred"] == 0)),
                              "normal_predicha_como": dd,
                              "frac_normal_predicha_como": float(np.mean(g["pred"] == dd))})
    return pd.DataFrame(filas)


def por_tramo(info: pd.DataFrame, y: np.ndarray, yp: np.ndarray) -> pd.DataFrame:
    """Recall por tramo de la prueba independiente (inicio en la 160)."""
    d = info.assign(real=y, pred=yp)
    filas = []
    for c in DIFICILES:
        g = d[d["real"] == c]
        for a, b in TRAMOS:
            t = g[(g["sample"] >= a) & (g["sample"] <= b)]
            filas.append({"clase": c, "tramo": f"{a}-{b}", "n": len(t),
                          "recall": float(np.mean(t["pred"] == c)) if len(t) else np.nan,
                          "frac_pred_normal": float(np.mean(t["pred"] == 0)) if len(t) else np.nan})
    return pd.DataFrame(filas)

# -------------------------------------------------------------------- ids
def ids_desarrollo(semilla: int) -> dict:
    tr, va, te = data.split_runs(IDS_DESARROLLO, FRACCIONES, seed=semilla)
    return {"entrenamiento": tr, "validacion": va, "estimacion": te,
            "prueba_indep": np.array(IDS_PRUEBA_DESARROLLO, dtype=np.int64)}


def ids_confirmatorio(replica: int, semilla: int, ruta_ids_prueba: str) -> dict:
    b = BLOQUE_CONFIRMATORIO
    if not 1 <= replica <= b["replicas"]:
        raise SystemExit(f"--replica va de 1 a {b['replicas']}")
    base = b["primer_id"] + b["por_replica"] * (replica - 1) - 1
    tr, va, te = (base + p for p in data.split_runs(b["por_replica"], FRACCIONES, seed=SEMILLA_REPARTO))
    tabla = pd.read_csv(ruta_ids_prueba, comment="#")
    if not {"replica", "simulationRun"} <= set(tabla.columns):
        raise SystemExit("--ids-prueba necesita las columnas replica y simulationRun")
    indep = np.sort(tabla.loc[tabla["replica"] == replica, "simulationRun"].to_numpy(np.int64))
    if indep.size == 0:
        raise SystemExit(f"--ids-prueba no trae ids para la replica {replica}")
    return {"entrenamiento": tr, "validacion": va, "estimacion": te, "prueba_indep": indep}



def imprimir_verificacion(v: dict) -> None:
    pf = v["prefallo"].set_index("clase_del_fichero")
    base3 = float(pf.loc[0, "frac_pred_3"])
    propio3 = float(pf.loc[3, "frac_pred_3"])
    print("\nVerificacion del fallo 3")
    print("1) Tramo previo al fallo (muestras 39-160 de los ficheros de prueba, solo operacion normal):")
    print(v["prefallo"][["fichero", "n_ventanas", "frac_pred_normal", "frac_pred_su_clase", "frac_pred_3",
                         "clase_mas_predicha"]].round(3).to_string(index=False))
    print(f"   predichas como fallo 3: test_fault03 {propio3:.3f} frente a test_fault00 {base3:.3f}")
    if propio3 > max(0.10, 2 * base3):
        print("   ATENCION: el tramo normal de test_fault03 se toma como fallo 3 mucho mas que el de "
              "test_fault00. Posible atajo: el modelo reconoce el fichero, no el fallo.")
    else:
        print("   Sin indicio de atajo en el tramo previo: antes del fallo, test_fault03 se trata como normal.")
    cm = v["confusion"]
    for conj in ("estimacion", "prueba_indep"):
        fila = cm[(cm["conjunto"] == conj) & (cm["real"] == 3)].nlargest(4, "n")
        txt = ", ".join(f"{int(r.predicha)}: {r.frac_de_la_fila:.3f}" for r in fila.itertuples())
        print(f"2) Fallo 3 en {conj}, predicho como -> {txt}")
    ps = v["por_simulacion"]
    f3 = ps[(ps["clase"] == 3) & (ps["conjunto"] == "prueba_indep")]
    print("3) Recall del fallo 3 por simulacion (prueba independiente): "
          + ", ".join(f"{int(r.simulationRun)}: {r.recall:.2f}" for r in f3.itertuples()))
    print("4) Recall por tramo (prueba independiente):")
    print(v["tramos"].round(3).to_string(index=False))

# ------------------------------------------------------------- formato comun
def confusion_larga(y: np.ndarray, yp: np.ndarray, replica: int, particion: str, conjunto: str,
                    eta: float) -> pd.DataFrame:
    """Matriz 21 x 21 en formato largo, con las 441 celdas (tambien las de n = 0)."""
    cm = np.zeros((N_CLASES, N_CLASES), dtype=np.int64)
    np.add.at(cm, (y.astype(int), yp.astype(int)), 1)
    real, pred = np.meshgrid(CLASES, CLASES, indexing="ij")
    return pd.DataFrame({"replica": int(replica), "metodo": "LSTM", "submuestreo": 1,
                         "particion": particion, "conjunto": conjunto, "eta": float(eta),
                         "clase_real": real.ravel(), "clase_predicha": pred.ravel(), "n": cm.ravel()})


def sigma_normales(df_entrenamiento: pd.DataFrame) -> np.ndarray:
    """sigma_s de cada variable con las normales de entrenamiento de la replica, sin escalar, ddof = 1."""
    return data.values(df_entrenamiento[df_entrenamiento["faultNumber"] == 0]).std(axis=0, ddof=1)


def prueba_ordenada(df_prueba: pd.DataFrame) -> pd.DataFrame:
    """La tabla de prueba en el orden comun del ruido (adenda, fila 2, J)."""
    return df_prueba.sort_values(["faultNumber", "simulationRun", "sample"], kind="stable").reset_index(drop=True)


def versiones_con_ruido(df_prueba: pd.DataFrame, niveles, sigma_s: np.ndarray, replica: int):
    """(eta, tabla con ruido) para cada nivel, con robustness.noisy_versions y numeros aleatorios comunes."""
    df = prueba_ordenada(df_prueba)
    X = data.values(df)
    gen = robustness.noisy_versions(X, list(niveles), sigma_s, noise_type=TIPO_RUIDO,
                                    seed=SEMILLA_MODELOS_BASE + replica, n_repeats=1, variables="all",
                                    common_random_numbers=True,
                                    groups=df[["faultNumber", "simulationRun"]].to_numpy())
    for _i, eta, _r, Xn in gen:
        dn = df.copy()
        dn[data.VAR_NAMES] = Xn
        yield round(float(eta), 1), dn


def git_commit(carpeta: Path) -> dict:
    import subprocess
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=carpeta, capture_output=True, text=True).stdout.strip()
        sucio = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=carpeta,
                                    capture_output=True, text=True).stdout.strip())
        return {"commit": h or None, "cambios_sin_confirmar": sucio}
    except OSError:
        return {"commit": None, "cambios_sin_confirmar": None}


def juntar(salida: Path, modo: str) -> None:
    """Reune las matrices de un modo en OE2_<modo>_confusion_LSTM.csv con su JSON de procedencia."""
    partes = sorted(salida.glob(f"C_lstm_{modo}_*_confusion.csv"))
    if not partes:
        raise SystemExit(f"No hay C_lstm_{modo}_*_confusion.csv en {salida}")
    df = pd.concat([pd.read_csv(p) for p in partes], ignore_index=True)
    clave = ["replica", "particion", "conjunto", "eta"]
    if df.duplicated(clave + ["clase_real", "clase_predicha"]).any():
        raise SystemExit("Hay matrices repetidas (misma replica, particion, conjunto y eta): revisa los ficheros")
    assert (df.groupby(clave).size() == N_CLASES ** 2).all(), "alguna matriz no tiene 441 celdas"
    df = df.sort_values(clave + ["clase_real", "clase_predicha"]).reset_index(drop=True)
    estado_git = git_commit(Path(__file__).resolve().parent)   # antes de escribir nada
    destino = salida / f"OE2_{modo}_confusion_LSTM.csv"
    df.to_csv(destino, index=False)
    procedencias = []
    for p in partes:
        cfg = Path(str(p).replace("_confusion.csv", "_config.json"))
        if cfg.exists():
            c = json.loads(cfg.read_text(encoding="utf-8"))
            procedencias.append({"fichero": p.name, "commit": c.get("git", {}).get("commit"),
                                 "cambios_sin_confirmar": c.get("git", {}).get("cambios_sin_confirmar"),
                                 "semillas": c.get("semillas"), "fecha": c.get("fecha")})
    js = {"descripcion": "Formato comun (adenda del 2026-12-16, fila 2, K) de la LSTM", "fichero": destino.name,
          "modo": modo, "script": Path(__file__).name, "fecha": datetime.now().isoformat(timespec="seconds"),
          "juntado_en": estado_git, "partes": procedencias,
          "matrices": int(len(df) // N_CLASES ** 2)}
    destino.with_suffix(".json").write_text(json.dumps(js, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{destino}: {js['matrices']} matrices de {len(partes)} ficheros")
    print(df.groupby(clave)["n"].sum().to_string())


def medir_robustez(torch, modelo, df_test, escalador, sigma_s, replica, n_sims_prueba) -> dict:
    """Segundos de un nivel de eta (ruido, escalado, ventanas y prediccion), extrapolados al confirmatorio."""
    res = {"gpu": bool(torch.cuda.is_available()), "sims_prueba_medidas": int(n_sims_prueba)}
    hilos_orig = torch.get_num_threads()
    for hilos in sorted({1, os.cpu_count() or 1}):
        torch.set_num_threads(hilos)
        tiempos = []
        gen = versiones_con_ruido(df_test, (1.0, 2.0, 5.0, 10.0), sigma_s, replica)
        next(gen)                                         # eta = 1.0, sin ruido
        while True:
            t0 = time.perf_counter()
            try:
                _eta, dn = next(gen)
            except StopIteration:
                break
            pr = Ventanas(dn, escalador, "test", "evaluacion")
            predecir(torch, modelo, pr)
            tiempos.append(time.perf_counter() - t0)
        s_nivel = float(np.median(tiempos))
        escala = CONFIRMATORIO_SIMS_PRUEBA / n_sims_prueba * len(REJILLA_ETA) * 8
        res[f"hilos_{hilos}"] = {"s_por_nivel_medidos": tiempos, "s_por_nivel_mediana": s_nivel,
                                 "ventanas_por_nivel": len(pr),
                                 "h_total_91_niveles_8_replicas": s_nivel * escala / 3600}
    torch.set_num_threads(hilos_orig)
    return res


# -------------------------------------------------------------------- main
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--modo", choices=["desarrollo", "confirmatorio"], default="desarrollo")
    p.add_argument("--paso", type=int, choices=[1, 10], default=10,
                   help="paso de ventana en entrenamiento: 10 principal, 1 secundario")
    p.add_argument("--particion", choices=["simulacion", "muestra"], default="simulacion",
                   help="factor 3: simulacion (limpio) o muestra (sucio: ventanas ya formadas al azar)")
    p.add_argument("--semilla", type=int, default=None,
                   help="semilla del reparto y del modelo; en confirmatorio, la de la replica (obligatoria)")
    p.add_argument("--replica", type=int, default=None, help="(confirmatorio) replica 1..8")
    p.add_argument("--ids-prueba", default=None,
                   help="(confirmatorio) CSV con replica,simulationRun de la prueba independiente")
    p.add_argument("--confirmo-lectura-confirmatoria", action="store_true",
                   help="(confirmatorio) confirma que la adenda esta registrada y la version etiquetada")
    p.add_argument("--datos", default=None, help="carpeta de los Parquet (por defecto, TFM_RIETH_DIR)")
    p.add_argument("--hilos", type=int, default=1, help="hilos de torch (1, como el coste)")
    p.add_argument("--epocas-max", type=int, default=HP_LSTM["epocas_max"])
    p.add_argument("--guardar-predicciones", action="store_true")
    p.add_argument("--verificar-fallo3", action="store_true",
                   help="(desarrollo) comprobaciones del F1 del fallo 3: tramo previo, confusion, "
                        "por simulacion y por tramo")
    p.add_argument("--robustez", action="store_true",
                   help="(particion simulacion) prueba con ruido en la rejilla de eta 1.0..10.0")
    p.add_argument("--eta", type=float, nargs="+", default=None,
                   help="niveles de eta para --robustez (por defecto los 91 de 1.0 a 10.0)")
    p.add_argument("--medir-robustez", action="store_true",
                   help="mide el tiempo de un nivel de eta y lo extrapola a 12 sims x 91 niveles x 8 replicas")
    p.add_argument("--comprobar-ruido", action="store_true",
                   help="imprime las tres cifras de control del ruido (adenda del 2026-12-16) y termina")
    p.add_argument("--comprobar-sigma", type=int, nargs="+", metavar="ID",
                   help="imprime la suma de las 52 sigma_s (ddof = 1) de esas simulaciones de train_fault00 y termina")
    p.add_argument("--juntar", action="store_true",
                   help="reune las matrices C_lstm_<modo>_*_confusion.csv en OE2_<modo>_confusion_LSTM.csv")
    p.add_argument("--salida", default=str(Path(__file__).resolve().parent / "results" / "raw"))
    a = p.parse_args(argv)
    if a.juntar:
        juntar(Path(a.salida), a.modo)
        return
    if a.comprobar_ruido:
        X0 = np.zeros((960, data.N_VARS))
        grupos = np.tile([1, 402], (960, 1))
        for _i, eta, _r, Xn in robustness.noisy_versions(X0, [1.0, 2.0], np.ones(data.N_VARS), noise_type=TIPO_RUIDO,
                                                         seed=43, n_repeats=1, variables="all",
                                                         common_random_numbers=True, groups=grupos):
            if eta == 2.0:
                print(f"suma = {Xn.sum()!r}\nsuma de cuadrados = {(Xn ** 2).sum()!r}\nvalor [160, 0] = {Xn[160, 0]!r}")
                print("Esperado: 165.46390949232074, 50356.575149445656 y 0.7893012266006789")
        return
    if a.comprobar_sigma:
        df0 = data.load_rieth(0, "train", runs=[int(i) for i in a.comprobar_sigma], root=a.datos)
        sig = sigma_normales(df0)
        print(f"train_fault00, ids {a.comprobar_sigma}: {len(df0)} filas; suma de las 52 sigma_s = {sig.sum():.7f}")
        return
    if a.robustez and a.particion != "simulacion":
        raise SystemExit("--robustez es solo con la particion por simulacion (adenda del 2026-12-16, fila 2, J)")

    try:
        import torch
    except ImportError as exc:
        raise SystemExit(f"Hace falta PyTorch: {exc}")
    torch.set_num_threads(a.hilos)

    if a.modo == "confirmatorio":
        if not a.confirmo_lectura_confirmatoria:
            raise SystemExit("Modo confirmatorio: lee simulaciones confirmatorias. Ejecutalo solo con la "
                             "adenda registrada y la version etiquetada, y pasa "
                             "--confirmo-lectura-confirmatoria.")
        if a.replica is None or a.ids_prueba is None:
            raise SystemExit("Modo confirmatorio: hacen falta --replica y --ids-prueba.")
        if a.semilla is not None:
            raise SystemExit("Modo confirmatorio: la semilla no se elige; es 42 + replica (adenda del 2026-12-16, fila 1, B).")
        a.semilla = SEMILLA_MODELOS_BASE + a.replica
        if a.verificar_fallo3:
            raise SystemExit("--verificar-fallo3 es solo para desarrollo (simulaciones ya miradas).")
        ids = ids_confirmatorio(a.replica, a.semilla, a.ids_prueba)
        if ids["prueba_indep"].size != CONFIRMATORIO_SIMS_PRUEBA:
            raise SystemExit(f"La replica {a.replica} trae {ids['prueba_indep'].size} ids de prueba; "
                             f"la adenda del 2026-12-16 fija {CONFIRMATORIO_SIMS_PRUEBA}.")
        replica = a.replica
        etiqueta = f"confirmatorio_r{a.replica}_paso{a.paso}"
    else:
        a.semilla = SEMILLA_POR_DEFECTO if a.semilla is None else a.semilla
        ids = ids_desarrollo(a.semilla)
        replica = 1
        etiqueta = f"desarrollo_s{a.semilla}_paso{a.paso}"
        vistos = set(range(1, IDS_DESARROLLO + 1))
        assert all(set(ids[k].tolist()) <= vistos for k in ids), "desarrollo fuera de los ids 1..20"
    if a.particion == "muestra":
        etiqueta += "_muestra"
    if a.epocas_max != HP_LSTM["epocas_max"]:
        etiqueta += f"_ensayo{a.epocas_max}ep"

    print(f"LSTM de diagnostico - {etiqueta}")
    for k, v in ids.items():
        print(f"  {k}: {v.tolist()}")

    t0 = time.perf_counter()
    ids_train = np.sort(np.concatenate([ids["entrenamiento"], ids["validacion"], ids["estimacion"]]))
    df_train = cargar("train", ids_train, a.datos)
    df_test = cargar("test", ids["prueba_indep"], a.datos)
    en = lambda df, k: df[df["simulationRun"].isin(ids[k])]  # noqa: E731
    escalador = ajustar_escalador(en(df_train, "entrenamiento"))
    reparto = None
    if a.particion == "muestra":
        tr, va, es, reparto = reparto_por_muestra(df_train, escalador, ids, a.semilla, a.paso)
    else:
        tr = Ventanas(en(df_train, "entrenamiento"), escalador, "train", "ajuste", paso=a.paso)
        va = Ventanas(en(df_train, "validacion"), escalador, "train", "ajuste", paso=1)
        es = Ventanas(en(df_train, "estimacion"), escalador, "train", "evaluacion")
    pi = Ventanas(df_test, escalador, "test", "evaluacion")
    t_datos = time.perf_counter() - t0
    print(f"  ventanas: entrenamiento {len(tr)}, validacion {len(va)}, estimacion {len(es)}, "
          f"prueba independiente {len(pi)} ({t_datos:.0f} s de carga)")

    t1 = time.perf_counter()
    modelo, historia, mejor_epoca = entrenar(torch, tr, va, a.semilla, a.epocas_max, HP_LSTM["paciencia"])
    t_ajuste = time.perf_counter() - t1

    filas, por_clase, preds, yps = [], [], [], {}
    for nombre, conj in (("estimacion", es), ("prueba_indep", pi)):
        yp = predecir(torch, modelo, conj)
        yps[nombre] = yp
        fila, pc = medir(conj.y, yp, nombre)
        filas.append(fila)
        por_clase.append(pc)
        if a.guardar_predicciones:
            preds.append(conj.info.assign(conjunto=nombre, prediccion=yp))
    nombre_particion = "b_por_simulacion" if a.particion == "simulacion" else "a_por_muestra"
    confusiones = [confusion_larga(c.y, yps[n], replica, nombre_particion,
                                   "estimacion" if n == "estimacion" else "prueba", 1.0)
                   for n, c in (("estimacion", es), ("prueba_indep", pi))]
    t_rob, coste_rob = None, None
    if a.robustez:
        sigma_s = sigma_normales(en(df_train, "entrenamiento"))
        niveles = REJILLA_ETA if a.eta is None else np.round(np.array(a.eta, dtype=float), 1)
        if niveles[0] != 1.0:
            raise SystemExit("La rejilla de eta tiene que empezar en 1.0 (noisy_versions)")
        t2 = time.perf_counter()
        for eta, dn in versiones_con_ruido(df_test, niveles, sigma_s, replica):
            if eta == 1.0:
                continue                      # eta = 1.0 ya esta (sin ruido)
            pr = Ventanas(dn, escalador, "test", "evaluacion")
            confusiones.append(confusion_larga(pr.y, predecir(torch, modelo, pr), replica, nombre_particion,
                                               "prueba", eta))
            print(f"  robustez eta = {eta:.1f} ({time.perf_counter() - t2:.0f} s)", flush=True)
        t_rob = time.perf_counter() - t2
    if a.medir_robustez:
        coste_rob = medir_robustez(torch, modelo, df_test, escalador,
                                   sigma_normales(en(df_train, "entrenamiento")), replica,
                                   int(ids["prueba_indep"].size))
    res = pd.DataFrame(filas)
    opt = {f"optimismo_{m}": res.loc[0, m] - res.loc[1, m]
           for m in ("macro_f1", "macro_f1_sin_3_9_15", "macro_f1_solo_3_9_15")}
    res = res.assign(**{k: v for k, v in opt.items()}, mejor_epoca=mejor_epoca,
                     epocas=len(historia), s_por_epoca_mediana=float(historia["s_epoca"].median()),
                     s_ajuste_total=t_ajuste, paso=a.paso, particion=a.particion, semilla=a.semilla,
                     hilos=a.hilos)
    inf = tiempo_inferencia_lote1(torch, modelo, pi)

    salida = Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)
    base = salida / f"C_lstm_{etiqueta}"
    res.to_csv(f"{base}_metricas.csv", index=False)
    pd.concat(por_clase, ignore_index=True).to_csv(f"{base}_por_clase.csv", index=False)
    historia.to_csv(f"{base}_historia.csv", index=False)
    pd.concat(confusiones, ignore_index=True).to_csv(f"{base}_confusion.csv", index=False)
    if preds:
        pd.concat(preds, ignore_index=True).to_csv(f"{base}_predicciones.csv.gz", index=False)
    verif, cfg_verif = None, None
    if a.verificar_fallo3:
        pf = Ventanas(df_test, escalador, "test", "prefallo")
        verif = {"prefallo": verificar_prefallo(pf.y, predecir(torch, modelo, pf)),
                 "confusion": pd.concat([matriz_confusion(c.y, yps[n], n)
                                         for n, c in (("estimacion", es), ("prueba_indep", pi))],
                                        ignore_index=True),
                 "por_simulacion": pd.concat([por_simulacion(c.info, c.y, yps[n], n)
                                              for n, c in (("estimacion", es), ("prueba_indep", pi))],
                                             ignore_index=True),
                 "tramos": por_tramo(pi.info, pi.y, yps["prueba_indep"])}
        for k, v in verif.items():
            v.to_csv(f"{base}_verif_{k}.csv", index=False)
        cfg_verif = {"ventanas_prefallo": len(pf),
                     "prefallo": "ventanas completas que terminan en las muestras 39 a 160 de los ficheros de prueba"}
    import tfmfdd
    cfg = {
        "script": Path(__file__).name, "fecha": datetime.now().isoformat(timespec="seconds"),
        "argumentos": vars(a), "hp_lstm": HP_LSTM, "ventana": VENTANA,
        "ids": {k: v.tolist() for k, v in ids.items()},
        "ventanas": {"entrenamiento": len(tr), "validacion": len(va), "estimacion": len(es),
                     "prueba_indep": len(pi)},
        "puntuacion": "solo ventanas completas: normales desde la muestra 39; con fallo, tras el "
                      "inicio (en entrenamiento, desde la 39; en prueba, desde la 161)",
        "tiempos_s": {"carga": t_datos, "ajuste": t_ajuste,
                      "inferencia_lote1_por_muestra_mediana": inf},
        "mejor_epoca": mejor_epoca, "epocas": len(historia),
        "verificacion_fallo3": cfg_verif,
        "particion": a.particion, "reparto_por_muestra": reparto,
        "replica": replica, "git": git_commit(Path(__file__).resolve().parent),
        "semillas": {"reparto": SEMILLA_REPARTO if a.modo == "confirmatorio" else a.semilla,
                     "modelo": a.semilla, "reparto_por_muestra": a.semilla},
        "robustez": {"niveles": None if not a.robustez else
                     [float(x) for x in (REJILLA_ETA if a.eta is None else a.eta)],
                     "segundos": t_rob, "ruido": {"funcion": "robustness.noisy_versions", "seed": SEMILLA_MODELOS_BASE + replica,
                                                    "common_random_numbers": True, "noise_type": TIPO_RUIDO},
                     "sigma_s_suma": None if not (a.robustez or a.medir_robustez) else
                     float(sigma_normales(en(df_train, "entrenamiento")).sum())},
        "coste_robustez": coste_rob,
        "versiones": {"python": sys.version.split()[0], "torch": torch.__version__,
                      "numpy": np.__version__, "pandas": pd.__version__,
                      "tfmfdd": getattr(tfmfdd, "__version__", "?")},
        "maquina": {"plataforma": platform.platform(), "procesador": platform.processor(),
                    "hilos_torch": torch.get_num_threads(), "cpus": os.cpu_count()},
    }
    Path(f"{base}_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False, default=str),
                                           encoding="utf-8")

    pd.set_option("display.width", 200)
    print("\nResultados (macro-F1 sin la clase normal):")
    print(res[["conjunto", "macro_f1", "macro_f1_sin_3_9_15", "macro_f1_solo_3_9_15",
               "f1_normal", "falsa_alarma", "fallo_tomado_como_normal"]].round(3).to_string(index=False))
    print(f"Optimismo macro-F1: {opt['optimismo_macro_f1']:+.3f}")
    print(f"Mejor epoca {mejor_epoca} de {len(historia)}; mediana {historia['s_epoca'].median():.1f} s "
          f"por epoca; ajuste {t_ajuste / 60:.1f} min; inferencia {inf * 1e3:.2f} ms por muestra (lote 1)")
    if verif is not None:
        imprimir_verificacion(verif)
    if coste_rob is not None:
        print(f"\nCoste de la robustez (GPU: {'si' if coste_rob['gpu'] else 'no'}; "
              f"{platform.processor() or platform.machine()}, {os.cpu_count()} nucleos logicos):")
        for k, v in coste_rob.items():
            if k.startswith("hilos_"):
                print(f"  {k.replace('_', ' ')}: {v['s_por_nivel_mediana']:.1f} s por nivel "
                      f"({v['ventanas_por_nivel']} ventanas) -> {v['h_total_91_niveles_8_replicas']:.1f} h "
                      f"para 12 sims x 91 niveles x 8 replicas")
    print(f"Guardado en {base}_*.csv")


if __name__ == "__main__":
    main()
