"""Comparación de algoritmos en la cuadrícula clásica 10x10 (radio 2):
Q-learning tabular vs PPO vs SAC discreto, self-play, mismo presupuesto
de pasos de entorno (600,000; en cada paso mueven ambos agentes).

Ambos agentes usan el mismo algoritmo. Estado: (mi celda, offset del otro
si está a distancia <= 2; si no, UNKNOWN) = 1,400 estados. La evaluación de
PPO/SAC muestrea la política (es como juegan); la del Q tabular es voraz.
"""

import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agentes import train_q
from entorno import B, NA, Config, GridEnv

GAMMA = 0.99
TOTAL_STEPS = 600_000
NSTATES = 100 * 14  # 10x10 celdas x (13 offsets en radio 2 + UNKNOWN)


def evaluate_act(act_p, act_m, n=1000, greedy=True):
    """act_*(obs, mask, greedy) -> acciones para el lote de entornos."""
    env = GridEnv(Config(), np.random.default_rng(999))
    caps = waits = moves = done_count = 0
    lens, ep_len = [], np.zeros(B, int)
    while done_count < n:
        sp, sm = env.observe_p(), env.observe_m()
        ap = act_p(sp, env.mask(env.p), greedy)
        am = act_m(sm, env.mask(env.m[:, 0]), greedy)
        waits += int((ap == 0).sum())
        moves += B
        _, _, done, cap = env.step_simultaneous(ap, am)
        ep_len += 1
        caps += int(cap.sum())
        done_count += int(done.sum())
        lens.extend(ep_len[done].tolist())
        ep_len[done] = 0
        env.reset(np.where(done)[0])
    return {"captura_%": round(100 * caps / done_count, 1),
            "espera_%": round(100 * waits / moves, 1),
            "turnos_media": round(float(np.mean(lens)), 1)}


def run_tabular(seed):
    Qp, Qm, _ = train_q(Config(), seed=seed, total_steps=TOTAL_STEPS)

    def mk_act(Q):
        return lambda s, mk, greedy: np.where(mk, Q[s], -1e9).argmax(1)

    return evaluate_act(mk_act(Qp), mk_act(Qm))


# ------------------------------------------------------------- redes
class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(NSTATES, 64)
        self.body = nn.Sequential(nn.Linear(64, 128), nn.ReLU(),
                                  nn.Linear(128, 128), nn.ReLU())
        self.pi = nn.Linear(128, NA)
        self.v = nn.Linear(128, 1)

    def forward(self, s):
        h = self.body(self.emb(s))
        return self.pi(h), self.v(h).squeeze(-1)


class QNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(NSTATES, 64)
        self.body = nn.Sequential(nn.Linear(64, 128), nn.ReLU(),
                                  nn.Linear(128, 128), nn.ReLU())
        self.q1 = nn.Linear(128, NA)
        self.q2 = nn.Linear(128, NA)

    def forward(self, s):
        h = self.body(self.emb(s))
        return self.q1(h), self.q2(h)


def masked_logits(logits, mask):
    return logits.masked_fill(~torch.as_tensor(mask), -1e9)


def _net_act(net):
    def act(s, mk, greedy):
        with torch.no_grad():
            logits, _ = net(torch.as_tensor(s))
            logits = masked_logits(logits, mk)
            if greedy:
                return logits.argmax(1).numpy()
            return torch.distributions.Categorical(logits=logits).sample().numpy()
    return act


# ------------------------------------------------------------- PPO
def run_ppo(seed):
    torch.manual_seed(seed)
    env = GridEnv(Config(), np.random.default_rng(seed))
    nets = [ActorCritic(), ActorCritic()]
    opts = [torch.optim.Adam(n.parameters(), lr=3e-4) for n in nets]
    T, steps = 64, 0
    while steps < TOTAL_STEPS:
        buf = [dict(s=[], a=[], lp=[], r=[], d=[], v=[], mk=[]) for _ in range(2)]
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
            env.reset(np.where(done)[0])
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
            s = torch.as_tensor(b["s"].ravel())
            a = torch.as_tensor(b["a"].ravel())
            lp_old = torch.as_tensor(b["lp"].ravel(), dtype=torch.float32)
            adv_t = torch.as_tensor(adv.ravel())
            ret_t = torch.as_tensor(ret.ravel(), dtype=torch.float32)
            mk = torch.as_tensor(b["mk"].reshape(-1, NA))
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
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
    return evaluate_act(_net_act(nets[0]), _net_act(nets[1]), greedy=False)


# ------------------------------------------------------------- SAC discreto
def run_sac(seed, alpha=0.2):
    """SAC discreto con temperatura fija alpha (bono de entropía)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = GridEnv(Config(), rng)
    actors = [ActorCritic(), ActorCritic()]       # solo se usa .pi
    qs = [QNet(), QNet()]
    qt = [QNet(), QNet()]
    for k in range(2):
        qt[k].load_state_dict(qs[k].state_dict())
    opt_a = [torch.optim.Adam(a.parameters(), lr=3e-4) for a in actors]
    opt_q = [torch.optim.Adam(q.parameters(), lr=3e-4) for q in qs]
    CAP = 200_000
    buf = [dict(s=np.zeros(CAP, int), a=np.zeros(CAP, int),
                r=np.zeros(CAP, np.float32), s2=np.zeros(CAP, int),
                d=np.zeros(CAP, bool), mk2=np.zeros((CAP, NA), bool),
                n=0, ptr=0) for _ in range(2)]
    steps = 0
    while steps < TOTAL_STEPS:
        obs = [env.observe_p(), env.observe_m()]
        mks = [env.mask(env.p), env.mask(env.m[:, 0])]
        acts = []
        for k in range(2):
            with torch.no_grad():
                logits, _ = actors[k](torch.as_tensor(obs[k]))
                dist = torch.distributions.Categorical(
                    logits=masked_logits(logits, mks[k]))
                acts.append(dist.sample().numpy())
        rp, rm, done, _ = env.step_simultaneous(acts[0], acts[1])
        obs2 = [env.observe_p(), env.observe_m()]
        mks2 = [env.mask(env.p), env.mask(env.m[:, 0])]
        for k, r in enumerate([rp, rm]):
            b = buf[k]
            idx = (b["ptr"] + np.arange(B)) % CAP
            b["s"][idx], b["a"][idx], b["r"][idx] = obs[k], acts[k], r
            b["s2"][idx], b["d"][idx], b["mk2"][idx] = obs2[k], done, mks2[k]
            b["ptr"] = (b["ptr"] + B) % CAP
            b["n"] = min(CAP, b["n"] + B)
        env.reset(np.where(done)[0])
        steps += B
        if buf[0]["n"] < 5000:
            continue
        for _ in range(4):                        # 4 updates por paso de lote
            for k in range(2):
                b = buf[k]
                j = rng.integers(0, b["n"], 256)
                s = torch.as_tensor(b["s"][j])
                a = torch.as_tensor(b["a"][j])
                r = torch.as_tensor(b["r"][j])
                s2 = torch.as_tensor(b["s2"][j])
                d = torch.as_tensor(b["d"][j], dtype=torch.float32)
                mk2 = torch.as_tensor(b["mk2"][j])
                with torch.no_grad():
                    logits2, _ = actors[k](s2)
                    logits2 = masked_logits(logits2, mk2.numpy())
                    pi2 = F.softmax(logits2, -1)
                    logpi2 = F.log_softmax(logits2, -1)
                    q1t, q2t = qt[k](s2)
                    v2 = (pi2 * (torch.min(q1t, q2t) - alpha * logpi2)).sum(1)
                    target = r + GAMMA * (1 - d) * v2
                q1, q2 = qs[k](s)
                loss_q = (F.mse_loss(q1.gather(1, a[:, None]).squeeze(1), target)
                          + F.mse_loss(q2.gather(1, a[:, None]).squeeze(1), target))
                opt_q[k].zero_grad()
                loss_q.backward()
                opt_q[k].step()
                logits, _ = actors[k](s)
                pi = F.softmax(logits, -1)
                logpi = F.log_softmax(logits, -1)
                with torch.no_grad():
                    q1n, q2n = qs[k](s)
                loss_a = (pi * (alpha * logpi - torch.min(q1n, q2n))).sum(1).mean()
                opt_a[k].zero_grad()
                loss_a.backward()
                opt_a[k].step()
                with torch.no_grad():
                    for p_, pt_ in zip(qs[k].parameters(), qt[k].parameters()):
                        pt_.mul_(0.995).add_(0.005 * p_)
    return evaluate_act(_net_act(actors[0]), _net_act(actors[1]), greedy=False)


def main():
    resultados = {}
    for nombre, fn in [("Q tabular", run_tabular), ("PPO", run_ppo),
                       ("SAC discreto", run_sac)]:
        filas = []
        for seed in [1, 2, 3]:
            t0 = time.time()
            r = fn(seed)
            filas.append(r)
            print(nombre, "seed", seed, r, f"({time.time() - t0:.0f}s)",
                  flush=True)
        resultados[nombre] = {
            k: round(float(np.mean([f[k] for f in filas])), 1) for k in filas[0]}
        resultados[nombre]["seeds"] = filas

    try:
        with open("resultados.json") as f:
            todo = json.load(f)
    except FileNotFoundError:
        todo = {}
    todo["algoritmos"] = resultados
    with open("resultados.json", "w") as f:
        json.dump(todo, f, indent=2, ensure_ascii=False)
    print(json.dumps(resultados, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
