"""Protocolo estabilizado: best-response alternado contra oponente congelado.

Motivación: en el self-play simultáneo cada agente persigue un blanco móvil
y el equilibrio al que llega el par depende de la semilla (espera base
56.7/31.1/36.3% en 3 semillas). Este protocolo ataca esa varianza con:

1. Best-response alternado: una ronda inicial simultánea de calentamiento y
   luego rondas donde solo un agente aprende (ε-greedy) contra el oponente
   congelado (greedy), alternando princesa/monstruo. Presupuesto total
   1.2M pasos = 200k simultáneos + 10 rondas alternadas de 100k (termina el monstruo, para no cerrar con la princesa sobreajustada a un monstruo congelado); cada agente acumula
   ~600k pasos de aprendizaje, comparable a los 600k del self-play original
   (donde ambos aprendían en cada paso).
2. Decaimiento lineal de α de 0.2 a 0.02 a lo largo del entrenamiento, para
   que la tabla se asiente en vez de oscilar al final.
3. 10 semillas por configuración.
4. Números aleatorios comunes en evaluación: las mismas 1,000 posiciones
   iniciales (semilla fija) en todas las condiciones y semillas, para que
   la comparación no cargue ruido de muestreo.
5. Evaluación contra controles fijos (barrido sistemático y princesa
   aleatoria) además del compañero de entrenamiento.
6. Reporte con mediana, IQR y rango además de media y desviación.

Salida: resultados-estabilizado.json con semillas individuales.
"""

import argparse
import json
import time

import numpy as np

from agentes import _choose, _snake_path
from entorno import ACTIONS, B, NA, Config, GridEnv

GAMMA = 0.99
ROUNDS = [("ambos", 200_000)] + [
    (("princesa" if i % 2 == 0 else "monstruo"), 100_000) for i in range(10)]
TOTAL_STEPS = sum(n for _, n in ROUNDS)
ALPHA0, ALPHA1 = 0.2, 0.02
EVAL_SEED = 20261215
N_EVAL = 1000

CONFIGS = [
    ("Igual velocidad (base)", Config()),
    ("Monstruo 1.5x velocidad", Config(monster_speed=1.5)),
    ("Monstruo 2x velocidad", Config(monster_speed=2.0)),
    ("Dos monstruos", Config(n_monsters=2)),
    ("Princesa visión radio 1", Config(radius_p=1)),
    ("Captura a distancia 1", Config(capture_radius=1)),
    ("Monstruo visión radio 4", Config(radius_m=4)),
    ("Cuadrícula 6x6", Config(n=6)),
    ("Monstruo sabe la distancia", Config(monster_knows_distance=True)),
]


def _apply(Q, s, a, target, active, alpha):
    """Q[s,a] += alpha*(target-Q[s,a]) promediando duplicados del lote.
    Devuelve (suma de errores TD al cuadrado, conteo) para el registro."""
    if not active.any():
        return 0.0, 0
    s, a, target = s[active], a[active], target[active]
    td = target - Q[s, a]
    sse, n = float((td ** 2).sum()), len(td)
    key = s * NA + a
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    delta = np.zeros(len(uk))
    np.add.at(delta, inv, target - Q[s, a])
    alpha_eff = 1.0 - (1.0 - alpha) ** cnt
    Q[uk // NA, uk % NA] += alpha_eff * delta / cnt
    return sse, n


def train_estabilizado(config: Config, seed=1):
    """Best-response alternado. Devuelve (Qp, Qm)."""
    rng = np.random.default_rng(seed)
    env = GridEnv(config, rng)
    Qp = np.zeros((env.states_p, NA))
    Qm = np.zeros((env.states_m, NA))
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
            # ε del que aprende: decae dentro de la ronda; el congelado, greedy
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
    return Qp, Qm


def common_starts(config: Config, n=N_EVAL):
    """Posiciones iniciales comunes: mismas para toda condición/semilla."""
    rng = np.random.default_rng(EVAL_SEED)
    min_d = max(4, config.n - 2)
    starts = []
    while len(starts) < n:
        p = rng.integers(config.n, size=2)
        ms = rng.integers(config.n, size=(config.n_monsters, 2))
        if all(abs(p[0] - m[0]) + abs(p[1] - m[1]) >= min_d for m in ms):
            starts.append((p, ms))
    return starts


def evaluate_crn(config: Config, Qp, Qm, starts, monster="aprendido",
                 princess="aprendida"):
    """Evaluación voraz sobre posiciones iniciales comunes (CRN).

    Cada entorno paralelo recorre la lista de inicios en orden; al terminar
    un episodio toma el siguiente inicio de la lista. La princesa aleatoria
    usa un rng con semilla fija, igual entre condiciones.
    """
    rng = np.random.default_rng(EVAL_SEED + 1)
    env = GridEnv(config, np.random.default_rng(0))
    path = _snake_path(config.n)
    path_idx = np.zeros(B, int)
    path_dir = np.ones(B, int)
    next_start = 0

    def assign(idx):
        nonlocal next_start
        for i in idx:
            if next_start >= len(starts):
                return False
            p, ms = starts[next_start]
            next_start += 1
            env.p[i], env.m[i], env.t[i] = p, ms, 0
            if monster == "barrido":
                env.m[i, 0] = path[0]
                path_idx[i], path_dir[i] = 0, 1
        return True

    active = np.zeros(B, bool)
    init = list(range(min(B, len(starts))))
    assign(init)
    active[init] = True
    caps = waits = moves = done_count = 0
    lens, ep_len = [], np.zeros(B, int)

    while done_count < len(starts):
        env.t = np.where(active, env.t + 1, env.t)
        done = np.zeros(B, bool)
        sp, mask_p = env.observe_p(), env.mask(env.p)
        if princess == "aleatoria":
            ap = _choose(np.zeros_like(Qp), sp, mask_p, 1.0, rng)
        else:
            ap = _choose(Qp, sp, mask_p, 0.0, rng)
        waits += int((active & (ap == 0)).sum())
        moves += int(active.sum())
        env.p = np.where(active[:, None], env.p + ACTIONS[ap], env.p)
        cap = active & env.captured()
        cap_total = cap.copy()
        done |= cap
        alive = active & ~done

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
                if monster == "barrido" and k == 0:
                    nxt = path_idx + path_dir
                    flip = (nxt < 0) | (nxt >= len(path))
                    path_dir = np.where(flip, -path_dir, path_dir)
                    nxt = path_idx + path_dir
                    cand = env.m[:, 0][:, None, :] + ACTIONS[None]
                    dist = np.abs(cand - path[nxt][:, None, :]).sum(2)
                    dist = np.where(env.mask(env.m[:, 0]), dist, 10 ** 9)
                    am = dist.argmin(1)
                    on_path = (env.m[:, 0] == path[path_idx]).all(1)
                    path_idx = np.where(active_sub & on_path, nxt, path_idx)
                    sees = (np.abs(env.p - env.m[:, 0]).sum(1)
                            <= config.radius_m)
                    if sees.any():
                        cand = env.m[:, 0][:, None, :] + ACTIONS[None]
                        dist = np.abs(cand - env.p[:, None, :]).sum(2)
                        dist = np.where(env.mask(env.m[:, 0]), dist, 10 ** 9)
                        am = np.where(sees, dist.argmin(1), am)
                else:
                    sm, mask_m = env.observe_m(k), env.mask(env.m[:, k])
                    am = _choose(Qm, sm, mask_m, 0.0, rng)
                env.m[:, k] = np.where(active_sub[:, None],
                                       env.m[:, k] + ACTIONS[am], env.m[:, k])
                cap2 = active_sub & env.captured()
                cap_total |= cap2
                done |= cap2
                alive &= ~cap2

        surv = alive & (env.t >= config.horizon)
        done |= surv
        caps += int(cap_total.sum())
        done_count += int(done.sum())
        ep_len += active.astype(int)
        lens.extend(ep_len[done].tolist())
        ep_len[done] = 0
        idx = np.where(done)[0]
        active[idx] = False
        # reasignar inicios restantes a los entornos que terminaron
        for i in idx:
            if next_start < len(starts):
                assign([i])
                active[i] = True
    return {"captura_%": round(100 * caps / done_count, 1),
            "espera_%": round(100 * waits / moves, 1),
            "turnos_media": round(float(np.mean(lens)), 1)}


def resumen(filas):
    out = {}
    for k in filas[0]:
        v = np.array([f[k] for f in filas], float)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        out[k] = {"media": round(float(v.mean()), 1),
                  "mediana": round(float(med), 1),
                  "iqr": [round(float(q1), 1), round(float(q3), 1)],
                  "rango": [round(float(v.min()), 1), round(float(v.max()), 1)],
                  "sd": round(float(v.std(ddof=1)), 1) if len(v) > 1 else 0.0}
    out["seeds"] = filas
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--configs", type=int, default=len(CONFIGS),
                    help="cuántas configuraciones (para piloto)")
    ap.add_argument("--out", default="resultados-estabilizado.json")
    args = ap.parse_args()
    seeds = list(range(1, args.seeds + 1))
    resultados = {
        "protocolo": {
            "rondas": ROUNDS, "pasos_totales": TOTAL_STEPS,
            "alpha": f"lineal {ALPHA0} -> {ALPHA1}",
            "semillas": seeds, "eval_episodios": N_EVAL,
            "eval_semilla_posiciones_comunes": EVAL_SEED,
        },
        "palancas": {},
    }
    for nombre, cfg in CONFIGS[:args.configs]:
        starts = common_starts(cfg)
        filas, filas_barrido, filas_aleatoria = [], [], []
        for seed in seeds:
            t0 = time.time()
            Qp, Qm = train_estabilizado(cfg, seed=seed)
            ev = evaluate_crn(cfg, Qp, Qm, starts)
            ev_b = evaluate_crn(cfg, Qp, Qm, starts, monster="barrido")
            ev_a = evaluate_crn(cfg, Qp, Qm, starts, princess="aleatoria")
            filas.append(ev)
            filas_barrido.append(ev_b)
            filas_aleatoria.append(ev_a)
            print(f"{nombre:30s} seed {seed}: captura {ev['captura_%']}% "
                  f"espera {ev['espera_%']}% | barrido {ev_b['captura_%']}% "
                  f"| aleatoria {ev_a['captura_%']}% ({time.time()-t0:.0f}s)",
                  flush=True)
            if nombre.startswith("Igual velocidad"):
                # control: barrido con velocidad contra esta princesa
                for speed in (1.5, 2.0):
                    cfg_s = Config(monster_speed=speed)
                    ev_s = evaluate_crn(cfg_s, Qp, Qm, starts,
                                        monster="barrido")
                    resultados.setdefault("base_barrido_velocidad", {}) \
                        .setdefault(f"{speed}x", []).append(ev_s)
        resultados["palancas"][nombre] = {
            "aprendida_vs_aprendido": resumen(filas),
            "aprendida_vs_barrido": resumen(filas_barrido),
            "aleatoria_vs_aprendido": resumen(filas_aleatoria),
        }
        r = resultados["palancas"][nombre]["aprendida_vs_aprendido"]
        print(f"{nombre:30s} captura mediana {r['captura_%']['mediana']}% "
              f"rango {r['captura_%']['rango']} | espera mediana "
              f"{r['espera_%']['mediana']}% IQR {r['espera_%']['iqr']} "
              f"rango {r['espera_%']['rango']}", flush=True)
    if "base_barrido_velocidad" in resultados:
        resultados["base_barrido_velocidad"] = {
            k: resumen(v) for k, v in resultados["base_barrido_velocidad"].items()}
    with open(args.out, "w") as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)
    print(f"guardado en {args.out}")


if __name__ == "__main__":
    main()
