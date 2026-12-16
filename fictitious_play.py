"""Fictitious play y selección por controles fijos.

El protocolo estabilizado (best-response alternado contra el último
oponente congelado) no apretó la varianza de la espera entre semillas y la
princesa se sobreajustó al oponente congelado. Este módulo prueba las dos
palancas restantes, por separado y combinadas:

1. Fictitious play: quien aprende responde al promedio histórico del
   oponente, no solo a su última versión. Implementación tabular: se
   guardan snapshots de la tabla Q del oponente al cierre de cada ronda en
   la que aprendió (más el de la ronda inicial simultánea) y, durante el
   entrenamiento, cada partida en paralelo muestrea un snapshot de la
   mezcla uniforme y el oponente juega voraz según ese snapshot. La mezcla
   se remuestrea en cada paso del lote.

2. Selección por controles fijos: se guardan checkpoints (Qp, Qm) al
   cierre de cada ronda y la política final se elige por desempeño contra
   controles fijos, no contra el compañero de entrenamiento: la princesa
   que menos es capturada por el monstruo de barrido sistemático y el
   monstruo que más captura a la princesa aleatoria. La selección usa
   posiciones iniciales propias (semilla distinta) para no sobreajustar
   las posiciones de la evaluación final.

Presupuesto idéntico al protocolo estabilizado: 200k pasos simultáneos +
10 rondas alternadas de 100k, α lineal 0.2 -> 0.02, ε decayendo por ronda,
10 semillas, evaluación voraz de 1,000 episodios con posiciones iniciales
comunes. Así, cualquier diferencia es del método, no del presupuesto.

Salida: resultados-fictitious.json con semillas individuales.
"""

import argparse
import json
import time

import numpy as np

from agentes import _choose
from entorno import ACTIONS, B, NA, Config, GridEnv
from protocolo_estabilizado import (
    ALPHA0, ALPHA1, GAMMA, N_EVAL, ROUNDS, TOTAL_STEPS,
    _apply, common_starts, evaluate_crn, resumen,
)

SELECT_SEED = 20261216  # posiciones de selección, distintas a las de evaluación


def _choose_mixture(snapshots, s, mask, rng):
    """Acción voraz según un snapshot muestreado por partida (mezcla)."""
    if len(snapshots) == 1:
        return _choose(snapshots[0], s, mask, 0.0, rng)
    idx = rng.integers(len(snapshots), size=B)
    stack = np.stack(snapshots)                    # (K, estados, NA)
    q = stack[idx, s]                               # (B, NA)
    return np.where(mask, q, -1e9).argmax(1)


def train_con_snapshots(config: Config, seed=1, fictitious=False):
    """Best-response alternado; con fictitious=True el oponente congelado
    es la mezcla uniforme de sus snapshots históricos.

    Devuelve (Qp, Qm, checkpoints), checkpoints = lista de (ronda, Qp, Qm)
    al cierre de cada ronda.
    """
    rng = np.random.default_rng(seed)
    env = GridEnv(config, rng)
    Qp = np.zeros((env.states_p, NA))
    Qm = np.zeros((env.states_m, NA))
    snaps_p, snaps_m = [], []
    checkpoints = []
    pend_p = None
    pend_m = [None] * config.n_monsters
    steps = 0

    for learner, round_steps in ROUNDS:
        learn_p = learner in ("ambos", "princesa")
        learn_m = learner in ("ambos", "monstruo")
        round_done = 0
        while round_done < round_steps:
            frac = steps / TOTAL_STEPS
            alpha = ALPHA0 + (ALPHA1 - ALPHA0) * frac
            eps_round = max(0.05, 0.5 - 0.45 * round_done / round_steps)
            if learner == "ambos":
                eps_round = max(0.05, 1.0 - 0.95 * round_done / round_steps)
            eps_p = eps_round if learn_p else 0.0
            eps_m = eps_round if learn_m else 0.0
            env.t += 1
            done = np.zeros(B, bool)

            # --- princesa ---
            sp, mask_p = env.observe_p(), env.mask(env.p)
            if learn_p and pend_p is not None:
                qn = np.where(mask_p, Qp[sp], -1e9).max(1)
                _apply(Qp, pend_p["s"], pend_p["a"],
                       pend_p["r"] + GAMMA * qn, pend_p["active"], alpha)
            if fictitious and not learn_p and snaps_p:
                ap = _choose_mixture(snaps_p, sp, mask_p, rng)
            else:
                ap = _choose(Qp, sp, mask_p, eps_p, rng)
            env.p = env.p + ACTIONS[ap]
            cap = env.captured()
            if cap.any():
                if learn_p:
                    _apply(Qp, sp, ap, np.full(B, -10.0), cap, alpha)
                if learn_m:
                    for pm in pend_m:
                        if pm is not None:
                            _apply(Qm, pm["s"], pm["a"],
                                   np.full(B, 10.0), cap & pm["active"], alpha)
                done |= cap
            pend_p = {"s": sp, "a": ap, "r": np.ones(B), "active": ~cap}
            alive = ~done

            # --- monstruo(s) ---
            if config.monster_speed >= 2:
                submoves = np.full(B, 2)
            elif config.monster_speed > 1:
                submoves = np.where(env.t % 2 == 0, 2, 1)
            else:
                submoves = np.ones(B, int)
            for k in range(config.n_monsters):
                for sub in range(2):
                    active_sub = alive & (submoves > sub)
                    if not active_sub.any():
                        continue
                    sm, mask_m = env.observe_m(k), env.mask(env.m[:, k])
                    if learn_m and pend_m[k] is not None:
                        qn = np.where(mask_m, Qm[sm], -1e9).max(1)
                        _apply(Qm, pend_m[k]["s"], pend_m[k]["a"],
                               pend_m[k]["r"] + GAMMA * qn,
                               active_sub & pend_m[k]["active"], alpha)
                    if fictitious and not learn_m and snaps_m:
                        am = _choose_mixture(snaps_m, sm, mask_m, rng)
                    else:
                        am = _choose(Qm, sm, mask_m, eps_m, rng)
                    env.m[:, k] = np.where(active_sub[:, None],
                                           env.m[:, k] + ACTIONS[am],
                                           env.m[:, k])
                    cap2 = active_sub & env.captured()
                    if cap2.any():
                        if learn_p:
                            _apply(Qp, pend_p["s"], pend_p["a"],
                                   np.full(B, -10.0),
                                   cap2 & pend_p["active"], alpha)
                        if learn_m:
                            _apply(Qm, sm, am, np.full(B, 10.0), cap2, alpha)
                            for j, pm in enumerate(pend_m):
                                if j != k and pm is not None:
                                    _apply(Qm, pm["s"], pm["a"],
                                           np.full(B, 10.0),
                                           cap2 & pm["active"], alpha)
                        done |= cap2
                        alive &= ~cap2
                        pend_p["active"] &= ~cap2
                    r_m = np.where(submoves > sub + 1, 0.0, -1.0)
                    new_pend = {"s": sm, "a": am, "r": r_m,
                                "active": active_sub & ~cap2}
                    if pend_m[k] is None:
                        pend_m[k] = new_pend
                    else:
                        keep = ~active_sub
                        for key in ("s", "a", "r", "active"):
                            pend_m[k][key] = np.where(keep, pend_m[k][key],
                                                      new_pend[key])

            surv = alive & (env.t >= config.horizon)
            if surv.any():
                if learn_p:
                    _apply(Qp, pend_p["s"], pend_p["a"], np.full(B, 10.0),
                           surv & pend_p["active"], alpha)
                if learn_m:
                    for pm in pend_m:
                        if pm is not None:
                            _apply(Qm, pm["s"], pm["a"], np.full(B, -10.0),
                                   surv & pm["active"], alpha)
                done |= surv
            if done.any():
                pend_p["active"] &= ~done
                for pm in pend_m:
                    if pm is not None:
                        pm["active"] &= ~done
                env.reset(np.where(done)[0])
            steps += B
            round_done += B

        # cierre de ronda: snapshot de quien aprendió + checkpoint del par
        if learn_p:
            snaps_p.append(Qp.copy())
        if learn_m:
            snaps_m.append(Qm.copy())
        checkpoints.append((learner, Qp.copy(), Qm.copy()))
    return Qp, Qm, checkpoints


def select_by_controls(config, checkpoints, select_starts):
    """Elige Qp y Qm por desempeño contra controles fijos.

    Princesa: menor captura contra el barrido sistemático.
    Monstruo: mayor captura contra la princesa aleatoria.
    Devuelve (Qp, Qm, info) con la ronda elegida y los puntajes.
    """
    scores_p, scores_m = [], []
    for _, Qp_c, Qm_c in checkpoints:
        ev_b = evaluate_crn(config, Qp_c, Qm_c, select_starts,
                            monster="barrido")
        ev_a = evaluate_crn(config, Qp_c, Qm_c, select_starts,
                            princess="aleatoria")
        scores_p.append(ev_b["captura_%"])
        scores_m.append(ev_a["captura_%"])
    i_p = int(np.argmin(scores_p))
    i_m = int(np.argmax(scores_m))
    info = {"ronda_princesa": i_p, "ronda_monstruo": i_m,
            "captura_vs_barrido_por_checkpoint": scores_p,
            "captura_vs_aleatoria_por_checkpoint": scores_m}
    return checkpoints[i_p][1], checkpoints[i_m][2], info


def evaluate_pair(config, Qp, Qm, starts, nombre):
    """Evaluación final completa de un par, con controles."""
    ev = evaluate_crn(config, Qp, Qm, starts)
    ev_b = evaluate_crn(config, Qp, Qm, starts, monster="barrido")
    ev_a = evaluate_crn(config, Qp, Qm, starts, princess="aleatoria")
    out = {"aprendida_vs_aprendido": ev, "aprendida_vs_barrido": ev_b,
           "aleatoria_vs_aprendido": ev_a}
    if nombre.startswith("Igual velocidad"):
        for speed in (1.5, 2.0):
            out[f"barrido_{speed}x"] = evaluate_crn(
                Config(monster_speed=speed), Qp, Qm, starts,
                monster="barrido")
    return out


def run_config(nombre, cfg, seeds, metodos):
    """Corre una configuración con los métodos pedidos.

    metodos: subconjunto de {"fictitious", "seleccion", "combinado"}.
    "seleccion" entrena alternado (sin fictitious) y selecciona;
    "combinado" entrena con fictitious y selecciona.
    """
    starts = common_starts(cfg)
    select_starts = common_starts(cfg)
    # posiciones de selección con semilla distinta a las de evaluación
    rng = np.random.default_rng(SELECT_SEED)
    min_d = max(4, cfg.n - 2)
    select_starts = []
    while len(select_starts) < N_EVAL:
        p = rng.integers(cfg.n, size=2)
        ms = rng.integers(cfg.n, size=(cfg.n_monsters, 2))
        if all(abs(p[0] - m[0]) + abs(p[1] - m[1]) >= min_d for m in ms):
            select_starts.append((p, ms))

    filas = {m: [] for m in metodos}
    infos = {m: [] for m in metodos if m != "fictitious"}
    for seed in seeds:
        t0 = time.time()
        if "seleccion" in metodos:
            Qp, Qm, ckpts = train_con_snapshots(cfg, seed=seed,
                                                fictitious=False)
            Qp_s, Qm_s, info = select_by_controls(cfg, ckpts, select_starts)
            filas["seleccion"].append(evaluate_pair(cfg, Qp_s, Qm_s,
                                                    starts, nombre))
            infos["seleccion"].append(info)
        if metodos & {"fictitious", "combinado"}:
            Qp, Qm, ckpts = train_con_snapshots(cfg, seed=seed,
                                                fictitious=True)
            if "fictitious" in metodos:
                filas["fictitious"].append(evaluate_pair(cfg, Qp, Qm,
                                                         starts, nombre))
            if "combinado" in metodos:
                Qp_s, Qm_s, info = select_by_controls(cfg, ckpts,
                                                      select_starts)
                filas["combinado"].append(evaluate_pair(cfg, Qp_s, Qm_s,
                                                        starts, nombre))
                infos["combinado"].append(info)
        msg = " | ".join(
            f"{m}: cap {filas[m][-1]['aprendida_vs_aprendido']['captura_%']}% "
            f"esp {filas[m][-1]['aprendida_vs_aprendido']['espera_%']}% "
            f"barrido {filas[m][-1]['aprendida_vs_barrido']['captura_%']}%"
            for m in metodos)
        print(f"{nombre:28s} seed {seed}: {msg} ({time.time()-t0:.0f}s)",
              flush=True)

    out = {}
    for m in metodos:
        claves = filas[m][0].keys()
        out[m] = {k: resumen([f[k] for f in filas[m]]) for k in claves}
        if m in infos:
            out[m]["seleccion_info"] = infos[m]
        r = out[m]["aprendida_vs_aprendido"]
        rb = out[m]["aprendida_vs_barrido"]
        print(f"{nombre:28s} {m:12s} captura mediana "
              f"{r['captura_%']['mediana']}% rango {r['captura_%']['rango']} | "
              f"espera mediana {r['espera_%']['mediana']}% IQR "
              f"{r['espera_%']['iqr']} rango {r['espera_%']['rango']} "
              f"sd {r['espera_%']['sd']} | vs barrido mediana "
              f"{rb['captura_%']['mediana']}%", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default="resultados-fictitious.json")
    args = ap.parse_args()
    seeds = list(range(1, args.seeds + 1))
    t_inicio = time.time()
    resultados = {
        "protocolo": {
            "base": "mismo presupuesto que protocolo_estabilizado.py",
            "rondas": ROUNDS, "pasos_totales": TOTAL_STEPS,
            "alpha": f"lineal {ALPHA0} -> {ALPHA1}",
            "semillas": seeds, "eval_episodios": N_EVAL,
            "fictitious": "mezcla uniforme de snapshots del oponente, "
                          "remuestreada por partida y paso",
            "seleccion": "checkpoint por controles fijos (princesa vs "
                         "barrido, monstruo vs aleatoria), posiciones de "
                         f"selección con semilla {SELECT_SEED}",
        },
        "base": {},
        "palancas_mejor_metodo": {},
    }
    # 1) base con los tres métodos, por separado y combinado
    resultados["base"] = run_config(
        "Igual velocidad (base)", Config(), seeds,
        {"fictitious", "seleccion", "combinado"})
    # mejor método = menor sd de espera en base; desempate: menor captura
    # mediana contra el barrido
    def clave(m):
        r = resultados["base"][m]
        return (r["aprendida_vs_aprendido"]["espera_%"]["sd"],
                r["aprendida_vs_barrido"]["captura_%"]["mediana"])
    mejor = min(resultados["base"], key=clave)
    resultados["mejor_metodo_base"] = mejor
    print(f"\nmejor método en base (menor sd de espera): {mejor}\n",
          flush=True)
    # 2) palancas clave con el mejor método
    for nombre, cfg in [
            ("Monstruo 1.5x velocidad", Config(monster_speed=1.5)),
            ("Monstruo 2x velocidad", Config(monster_speed=2.0)),
            ("Monstruo sabe la distancia",
             Config(monster_knows_distance=True))]:
        resultados["palancas_mejor_metodo"][nombre] = run_config(
            nombre, cfg, seeds, {mejor})[mejor]
    resultados["tiempo_total_s"] = round(time.time() - t_inicio)
    with open(args.out, "w") as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)
    print(f"guardado en {args.out} ({resultados['tiempo_total_s']}s)")


if __name__ == "__main__":
    main()
