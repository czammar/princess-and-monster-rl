"""PPO actual vs PPO con ventaja normalizada por grupo (idea tipo GRPO).

El PPO de algoritmos.py ya usa ventaja GAE con línea base V(s) y normaliza
la ventaja de forma global en el lote. La variante tipo GRPO agrupa los
rollouts por condición inicial: las 256 partidas en paralelo se organizan
en 32 grupos de 8 réplicas que comparten las mismas posiciones iniciales
(al terminar un episodio, la réplica reinicia en la posición inicial de su
grupo; los inicios de grupo se remuestrean en cada iteración de PPO) y la
ventaja GAE se normaliza dentro de cada grupo en vez de globalmente.

Pregunta: ¿aprieta eso la dispersión entre semillas de captura/espera?
La hipótesis a contrastar es que no mucho: la normalización por grupo
reduce varianza del gradiente, pero la dispersión entre semillas en este
juego es multiplicidad de equilibrios, no ruido de estimación.

Mismo presupuesto que algoritmos.py: 600,000 pasos, self-play, evaluación
muestreando la política, 1,000 episodios.
Salida: resultados-ppo-grpo.json.
"""

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from algoritmos import (TOTAL_STEPS, ActorCritic, _net_act, evaluate_act,
                        masked_logits, run_ppo)
from entorno import B, NA, Config, GridEnv
from protocolo_estabilizado import resumen

GAMMA = 0.99
GROUPS, REPLICAS = 32, B // 32


def _group_starts(rng):
    """Posiciones iniciales por grupo, repetidas en sus réplicas."""
    starts_p, starts_m = [], []
    while len(starts_p) < GROUPS:
        p = rng.integers(10, size=2)
        m = rng.integers(10, size=2)
        if abs(p[0] - m[0]) + abs(p[1] - m[1]) >= 8:
            starts_p.append(p)
            starts_m.append(m)
    return (np.repeat(np.array(starts_p), REPLICAS, axis=0),
            np.repeat(np.array(starts_m), REPLICAS, axis=0))


def run_ppo_grpo(seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = GridEnv(Config(), rng)
    nets = [ActorCritic(), ActorCritic()]
    opts = [torch.optim.Adam(n.parameters(), lr=3e-4) for n in nets]
    T, steps = 64, 0
    group_id = np.repeat(np.arange(GROUPS), REPLICAS)
    while steps < TOTAL_STEPS:
        starts_p, starts_m = _group_starts(rng)
        env.p[:], env.m[:, 0], env.t[:] = starts_p, starts_m, 0
        buf = [dict(s=[], a=[], lp=[], r=[], d=[], v=[], mk=[])
               for _ in range(2)]
        for _ in range(T):
            obs = [env.observe_p(), env.observe_m()]
            mks = [env.mask(env.p), env.mask(env.m[:, 0])]
            acts = []
            for k in range(2):
                with torch.no_grad():
                    logits, v = nets[k](torch.as_tensor(obs[k]))
                    dist = torch.distributions.Categorical(
                        logits=masked_logits(logits, mks[k]))
                    a = dist.sample()
                buf[k]["s"].append(obs[k])
                buf[k]["a"].append(a.numpy())
                buf[k]["lp"].append(dist.log_prob(a).numpy())
                buf[k]["v"].append(v.numpy())
                buf[k]["mk"].append(mks[k])
                acts.append(a.numpy())
            rp, rm, done, _ = env.step_simultaneous(acts[0], acts[1])
            buf[0]["r"].append(rp)
            buf[1]["r"].append(rm)
            buf[0]["d"].append(done)
            buf[1]["d"].append(done)
            # reinicio en la posición inicial del grupo (misma condición)
            idx = np.where(done)[0]
            env.p[idx], env.m[idx, 0], env.t[idx] = \
                starts_p[idx], starts_m[idx], 0
            steps += B
        for k in range(2):
            b = {key: np.array(val) for key, val in buf[k].items()}
            adv = np.zeros_like(b["r"], dtype=np.float32)
            gae = np.zeros(B, np.float32)
            for t in reversed(range(T)):
                nv = b["v"][t + 1] if t + 1 < T else np.zeros(B)
                delta = b["r"][t] + GAMMA * (1 - b["d"][t]) * nv - b["v"][t]
                gae = delta + GAMMA * 0.95 * (1 - b["d"][t]) * gae
                adv[t] = gae
            ret = adv + b["v"]
            # normalización de la ventaja DENTRO de cada grupo de inicios
            adv_g = adv.reshape(T, GROUPS, REPLICAS)
            adv_g = (adv_g - adv_g.mean(axis=(0, 2), keepdims=True)) / \
                (adv_g.std(axis=(0, 2), keepdims=True) + 1e-8)
            adv = adv_g.reshape(T, B)
            s = torch.as_tensor(b["s"].ravel())
            a = torch.as_tensor(b["a"].ravel())
            lp_old = torch.as_tensor(b["lp"].ravel(), dtype=torch.float32)
            adv_t = torch.as_tensor(adv.ravel())
            ret_t = torch.as_tensor(ret.ravel(), dtype=torch.float32)
            mk = torch.as_tensor(b["mk"].reshape(-1, NA))
            for _ in range(4):
                idx = torch.randperm(len(s))
                for i in range(0, len(s), 4096):
                    j = idx[i:i + 4096]
                    logits, v = nets[k](s[j])
                    dist = torch.distributions.Categorical(
                        logits=masked_logits(logits, mk[j].numpy()))
                    lp = dist.log_prob(a[j])
                    ratio = (lp - lp_old[j]).exp()
                    loss = (-torch.min(ratio * adv_t[j],
                                       ratio.clamp(0.8, 1.2) * adv_t[j]).mean()
                            + 0.5 * F.mse_loss(v, ret_t[j])
                            - 0.01 * dist.entropy().mean())
                    opts[k].zero_grad()
                    loss.backward()
                    opts[k].step()
    torch.manual_seed(999)
    return evaluate_act(_net_act(nets[0]), _net_act(nets[1]), greedy=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="resultados-ppo-grpo.json")
    args = ap.parse_args()
    seeds = list(range(1, args.seeds + 1))
    resultados = {"protocolo": {
        "pasos": TOTAL_STEPS, "semillas": seeds,
        "ppo": "GAE + normalización global de ventaja (algoritmos.py)",
        "ppo_grpo": f"{GROUPS} grupos x {REPLICAS} réplicas con mismas "
                    "posiciones iniciales, ventaja normalizada por grupo",
        "eval": "1,000 episodios muestreando la política"}}
    for nombre, fn in [("PPO", run_ppo), ("PPO-GRPO", run_ppo_grpo)]:
        filas = []
        for seed in seeds:
            t0 = time.time()
            r = fn(seed)
            filas.append(r)
            print(nombre, "seed", seed, r, f"({time.time()-t0:.0f}s)",
                  flush=True)
        resultados[nombre] = resumen(filas)
        r = resultados[nombre]
        print(f"{nombre}: captura mediana {r['captura_%']['mediana']}% "
              f"rango {r['captura_%']['rango']} sd {r['captura_%']['sd']} | "
              f"espera mediana {r['espera_%']['mediana']}% rango "
              f"{r['espera_%']['rango']} sd {r['espera_%']['sd']}", flush=True)
    with open(args.out, "w") as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)
    print(f"guardado en {args.out}")


if __name__ == "__main__":
    main()
