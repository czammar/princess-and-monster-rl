"""Deep Q Learning for the princess and monster on a 10x10 grid.

Local-vision extension: each agent sees the other only within Manhattan
radius 2. Features are own normalized position, a sees-flag, and the
relative displacement when visible; the memory monster adds time phase
and its previous action. Alternating best-response training with replay
buffer and target network (Mnih et al., 2015)."""

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agents import _snake_path
from environment import ACTIONS, B, NA, Config, GridEnv
from stabilized_protocol import EVAL_SEED, N_EVAL, ROUNDS, TOTAL_STEPS, common_starts, resumen

GAMMA = 0.99
PERIODO = 10
HIDDEN = 128
LR = 7e-4
BATCH = 256
REPLAY_CAP = 120_000
REPLAY_MIN = 10_000
UPDATES_PER_ITER = 2     # por lote de 256 partidas en paralelo
TARGET_SYNC = 500        # actualizaciones entre sincronizaciones
REWARD_SCALE = 0.1

torch.set_num_threads(2)  # en CPU, 4 hilos rinden peor en redes chicas


# ---------------------------------------------------------------- features
def features(pos, other, n=10, radius=2):
    """Build (B, 5) features: own position in [-1, 1], sees-flag, displacement/radius.
    
    Args: own positions, other positions, grid size, vision radius.
    Returns: float32 feature array."""
    pos_n = pos / (n - 1) * 2 - 1
    rel = other - pos
    sees = (np.abs(rel).sum(1) <= radius).astype(np.float32)
    rel_n = np.where(sees[:, None] > 0, rel / radius, 0.0)
    return np.concatenate([pos_n, sees[:, None], rel_n], axis=1).astype(np.float32)


def features_m(env, memoria, previa):
    """Build monster features, optionally with own-act memory.
    
    Args: env, memory flag, previous actions.
    Returns: (B, 5) features, or (B, 12) with time phase and previous action."""
    base = features(env.m[:, 0], env.p, env.cfg.n, env.cfg.radius_m)
    if not memoria:
        return base
    fase = 2 * np.pi * (env.t % PERIODO) / PERIODO
    extra = np.concatenate([
        np.stack([np.sin(fase), np.cos(fase)], axis=1),
        np.eye(NA, dtype=np.float32)[previa],
    ], axis=1).astype(np.float32)
    return np.concatenate([base, extra], axis=1)


def dim_m(memoria):
    """Feature dimension of the monster. Args: memory flag. Returns: 12 or 5."""
    return 12 if memoria else 5


# ------------------------------------------------------------------- agente
class QNet(nn.Module):
    """MLP Q-network: two hidden layers of 128 units, one output per action."""
    def __init__(self, dim):
        """Build the network. Args: input feature dimension."""
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(dim, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, NA))

    def forward(self, x):
        """Forward pass. Args: feature batch. Returns: Q values per action."""
        return self.body(x)


class Replay:
    """Fixed-capacity circular replay buffer of transitions."""
    def __init__(self, dim, cap=REPLAY_CAP):
        """Allocate buffer arrays. Args: feature dimension and capacity."""
        self.s = np.zeros((cap, dim), np.float32)
        self.a = np.zeros(cap, np.int64)
        self.r = np.zeros(cap, np.float32)
        self.s2 = np.zeros((cap, dim), np.float32)
        self.mask2 = np.zeros((cap, NA), bool)
        self.done = np.zeros(cap, bool)
        self.cap, self.n, self.ptr = cap, 0, 0

    def add(self, s, a, r, s2, mask2, done, active):
        """Store active transitions, overwriting the oldest when full.
        
        Args: states, actions, rewards, next states/masks, done flags, active mask."""
        idx = np.where(active)[0]
        if len(idx) == 0:
            return
        pos = (self.ptr + np.arange(len(idx))) % self.cap
        self.s[pos], self.a[pos], self.r[pos] = s[idx], a[idx], r[idx]
        self.s2[pos], self.mask2[pos], self.done[pos] = s2[idx], mask2[idx], done[idx]
        self.ptr = (self.ptr + len(idx)) % self.cap
        self.n = min(self.n + len(idx), self.cap)

    def sample(self, rng, batch=BATCH):
        """Sample a uniform random batch.
        
        Args: RNG and batch size.
        Returns: (states, actions, rewards, next states, next masks, done flags)."""
        idx = rng.integers(0, self.n, size=batch)
        return (self.s[idx], self.a[idx], self.r[idx], self.s2[idx],
                self.mask2[idx], self.done[idx])


class AgenteDQN:
    """DQN agent: online/target networks, Adam optimizer, and replay buffer."""
    def __init__(self, dim, seed):
        """Initialize networks and optimizer. Args: feature dimension and seed."""
        torch.manual_seed(seed)
        self.online = QNet(dim)
        self.target = QNet(dim)
        self.target.load_state_dict(self.online.state_dict())
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(self.online.parameters(), lr=LR)
        self.replay = Replay(dim)
        self.updates = 0

    def act(self, feats, mask, eps, rng):
        """Pick epsilon-greedy actions from features.
        
        Args: feature batch, valid-action mask, epsilon, RNG.
        Returns: action index per game."""
        with torch.no_grad():
            q = self.online(torch.as_tensor(feats)).numpy()
        q = np.where(mask, q, -1e9)
        a = q.argmax(1)
        if eps > 0:
            rnd = np.where(mask, rng.random(mask.shape), -1).argmax(1)
            a = np.where(rng.random(len(feats)) < eps, rnd, a)
        return a

    def update(self, rng):
        """Run one DQN gradient update on a replay batch.
        
        Args: RNG. Returns: (mean Huber loss, batch size)."""
        s, a, r, s2, mask2, done = self.replay.sample(rng)
        s_t, a_t = torch.as_tensor(s), torch.as_tensor(a)
        r_t = torch.as_tensor(r)
        q = self.online(s_t).gather(1, a_t[:, None]).squeeze(1)
        with torch.no_grad():
            q2 = self.target(torch.as_tensor(s2))
            q2 = q2.masked_fill(~torch.as_tensor(mask2), -1e9)
            target = r_t + GAMMA * (1 - torch.as_tensor(done, dtype=torch.float32)) * q2.max(1).values
        loss = F.smooth_l1_loss(q, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.opt.step()
        self.updates += 1
        if self.updates % TARGET_SYNC == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item()), len(a)


# -------------------------------------------------------------- entrenamiento
def train_dqn(config: Config, seed=1, memoria=False, rounds=ROUNDS,
              registro=None, log_every=10_000, starts_eval=None,
              updates_per_iter=UPDATES_PER_ITER, verbose=False):
    """Train both agents by alternating best response with DQN.
    
    Args: config, seed, monster-memory flag, rounds, optional logger/eval starts.
    Returns: (princess agent, monster agent)."""
    rng = np.random.default_rng(seed)
    env = GridEnv(config, rng)
    ap_net = AgenteDQN(5, seed * 100 + 1)
    am_net = AgenteDQN(dim_m(memoria), seed * 100 + 2)
    previa = np.zeros(B, int)
    pend_p = None   # dict s, a, active
    pend_m = None
    steps = 0
    next_log, next_eval = log_every, 200_000

    def store(agente, pend, r, s2, mask2, done, active):
        """Store a pending transition in an agent's replay buffer, scaling rewards.
        
        Args: agent, pending dict, reward, next features/mask, done and active masks."""
        agente.replay.add(pend["s"], pend["a"],
                          np.full(B, r, np.float32) * REWARD_SCALE
                          if np.isscalar(r) else r * REWARD_SCALE,
                          s2, mask2, done, active & pend["active"])

    for learner, round_steps in rounds:
        learn_p = learner in ("ambos", "princesa")
        learn_m = learner in ("ambos", "monstruo")
        round_done = 0
        while round_done < round_steps:
            if learner == "ambos":
                eps_round = max(0.05, 1.0 - 0.95 * round_done / round_steps)
            else:
                eps_round = max(0.05, 0.5 - 0.45 * round_done / round_steps)
            eps_p = eps_round if learn_p else 0.0
            eps_m = eps_round if learn_m else 0.0
            env.t += 1
            done = np.zeros(B, bool)
            cap_turno = np.zeros(B, bool)

            # --- princesa ---
            sp = features(env.p, env.m[:, 0], config.n, config.radius_p)
            mask_p = env.mask(env.p)
            if pend_p is not None:
                store(ap_net, pend_p, 1.0, sp, mask_p,
                      np.zeros(B, bool), np.ones(B, bool))
            ap = ap_net.act(sp, mask_p, eps_p, rng)
            env.p = env.p + ACTIONS[ap]
            cap = env.captured()
            if cap.any():
                pend_now = {"s": sp, "a": ap, "active": np.ones(B, bool)}
                store(ap_net, pend_now, -10.0, sp, mask_p, np.ones(B, bool), cap)
                if pend_m is not None:
                    store(am_net, pend_m, 10.0, features_m(env, memoria, previa),
                          env.mask(env.m[:, 0]), np.ones(B, bool), cap)
                    pend_m["active"] &= ~cap
                done |= cap
                cap_turno |= cap
            pend_p = {"s": sp, "a": ap, "active": ~cap}
            alive = ~done

            # --- monstruo ---
            sm = features_m(env, memoria, previa)
            mask_m = env.mask(env.m[:, 0])
            if pend_m is not None:
                store(am_net, pend_m, -1.0, sm, mask_m,
                      np.zeros(B, bool), alive)
            am = am_net.act(sm, mask_m, eps_m, rng)
            previa = np.where(alive, am, previa)
            env.m[:, 0] = np.where(alive[:, None],
                                   env.m[:, 0] + ACTIONS[am], env.m[:, 0])
            cap2 = alive & env.captured()
            if cap2.any():
                store(ap_net, pend_p, -10.0, sp, mask_p, np.ones(B, bool), cap2)
                pend_now = {"s": sm, "a": am, "active": np.ones(B, bool)}
                store(am_net, pend_now, 10.0, sm, mask_m, np.ones(B, bool), cap2)
                done |= cap2
                cap_turno |= cap2
                alive &= ~cap2
                pend_p["active"] &= ~cap2
            pend_m = {"s": sm, "a": am, "active": alive.copy()}

            surv = alive & (env.t >= config.horizon)
            if surv.any():
                store(ap_net, pend_p, 10.0, sp, mask_p, np.ones(B, bool), surv)
                store(am_net, pend_m, -10.0, sm, mask_m, np.ones(B, bool), surv)
                done |= surv
                pend_p["active"] &= ~surv
                pend_m["active"] &= ~surv

            if done.any():
                if registro is not None:
                    t = env.t[done]
                    ret_p = np.where(cap_turno[done], (t - 1) - 10.0, 69.0)
                    registro.episodio(ret_p, -ret_p)
                pend_p["active"] &= ~done
                pend_m["active"] &= ~done
                previa[done] = 0
                env.reset(np.where(done)[0])

            # --- actualizaciones DQN del que aprende ---
            for agente, aprende, nombre in ((ap_net, learn_p, "princesa"),
                                            (am_net, learn_m, "monstruo")):
                if aprende and agente.replay.n >= REPLAY_MIN:
                    for _ in range(updates_per_iter):
                        loss, nb = agente.update(rng)
                        if registro is not None:
                            registro.td(nombre, loss * nb, nb)
            steps += B
            round_done += B
            if registro is not None and steps >= next_log:
                registro.volcar(steps, epsilon=max(eps_p, eps_m), lr=LR)
                next_log += log_every
            if registro is not None and starts_eval and steps >= next_eval:
                ev = evaluate_dqn(config, ap_net, am_net, starts_eval[:500],
                                  memoria=memoria)
                registro.evaluacion(steps, ev)
                if verbose:
                    print(f"  paso {steps}: eval captura {ev['captura_%']}% "
                          f"espera {ev['espera_%']}%", flush=True)
                next_eval += 200_000
    return ap_net, am_net


# ---------------------------------------------------------------- evaluación
def evaluate_dqn(config, ap_net, am_net, starts, memoria=False,
                 monster="aprendido", princess="aprendida", monster_speed=1.0):
    """Greedy evaluation on common starts, with monster coverage metrics.
    
    Args: config, both agents, start positions, monster-memory flag, policy
    names ('sweep' snake sweep that chases when it sees her), monster speed.
    Returns: dict with capture %, waiting %, mean length, and coverage."""
    rng = np.random.default_rng(EVAL_SEED + 1)
    env = GridEnv(config, np.random.default_rng(0))
    path = _snake_path(config.n)
    path_idx = np.zeros(B, int)
    path_dir = np.ones(B, int)
    next_start = 0

    def assign(idx):
        """Assign the next common start positions to the given game slots.
        
        Args: indices of finished games to refill."""
        nonlocal next_start
        for i in idx:
            if next_start >= len(starts):
                return
            p, ms = starts[next_start]
            next_start += 1
            env.p[i], env.m[i], env.t[i] = p, ms, 0
            if monster == "sweep":
                env.m[i, 0] = path[0]
                path_idx[i], path_dir[i] = 0, 1

    active = np.zeros(B, bool)
    init = list(range(min(B, len(starts))))
    assign(init)
    active[init] = True
    previa = np.zeros(B, int)
    visited = [set() for _ in range(B)]
    for i in init:
        visited[i].add(tuple(env.m[i, 0]))
    caps = waits = moves = done_count = m_waits = 0
    lens, ep_len, coverage = [], np.zeros(B, int), []

    while done_count < len(starts):
        env.t = np.where(active, env.t + 1, env.t)
        done = np.zeros(B, bool)
        sp = features(env.p, env.m[:, 0], config.n, config.radius_p)
        mask_p = env.mask(env.p)
        if princess == "aleatoria":
            ap = np.array([rng.choice(np.where(mask_p[i])[0]) for i in range(B)])
        else:
            ap = ap_net.act(sp, mask_p, 0.0, rng)
        waits += int((active & (ap == 0)).sum())
        moves += int(active.sum())
        env.p = np.where(active[:, None], env.p + ACTIONS[ap], env.p)
        cap = active & env.captured()
        cap_total = cap.copy()
        done |= cap
        alive = active & ~done

        if monster_speed >= 2:
            submoves = np.full(B, 2)
        elif monster_speed > 1:
            submoves = np.where(env.t % 2 == 0, 2, 1)
        else:
            submoves = np.ones(B, int)
        for sub in range(2):
            active_sub = alive & (submoves > sub)
            if not active_sub.any():
                continue
            if monster == "sweep":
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
                sees = np.abs(env.p - env.m[:, 0]).sum(1) <= config.radius_m
                if sees.any():
                    cand = env.m[:, 0][:, None, :] + ACTIONS[None]
                    dist = np.abs(cand - env.p[:, None, :]).sum(2)
                    dist = np.where(env.mask(env.m[:, 0]), dist, 10 ** 9)
                    am = np.where(sees, dist.argmin(1), am)
            else:
                sm = features_m(env, memoria, previa)
                am = am_net.act(sm, env.mask(env.m[:, 0]), 0.0, rng)
                previa = np.where(active_sub, am, previa)
            m_waits += int((active_sub & (am == 0)).sum())
            env.m[:, 0] = np.where(active_sub[:, None],
                                   env.m[:, 0] + ACTIONS[am], env.m[:, 0])
            for i in np.where(active_sub)[0]:
                visited[i].add(tuple(env.m[i, 0]))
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
        for i in np.where(done)[0]:
            coverage.append(len(visited[i]))
            visited[i] = set()
        ep_len[done] = 0
        idx = np.where(done)[0]
        active[idx] = False
        for i in idx:
            if next_start < len(starts):
                assign([i])
                previa[i] = 0
                active[i] = True
                visited[i] = {tuple(env.m[i, 0])}
    return {"captura_%": round(100 * caps / done_count, 1),
            "espera_%": round(100 * waits / moves, 1),
            "turnos_media": round(float(np.mean(lens)), 1),
            "monstruo_celdas_unicas": round(float(np.mean(coverage)), 1),
            "monstruo_espera_%": round(100 * m_waits / moves, 1)}


def simular_dqn(ap_net, am_net, p0, m0, memoria=True, turnos=60,
                eps=0.0, rng_seed=0):
    """Simulate one DQN game from fixed starts.
    
    Args: both agents, princess/monster start cells, memory flag, turns,
    epsilon, RNG seed.
    Returns: (princess trajectory, monster trajectory, capture turn or None)."""
    cfg = Config()
    env = GridEnv(cfg, np.random.default_rng(0))
    env.p[:] = p0
    env.m[:, 0] = m0
    env.t[:] = 0
    rng = np.random.default_rng(rng_seed)
    previa = np.zeros(B, int)
    tray_p, tray_m = [tuple(p0)], [tuple(m0)]
    captura_en = None
    for t in range(1, turnos + 1):
        env.t[:] = t
        sp = features(env.p, env.m[:, 0], cfg.n, cfg.radius_p)
        ap = ap_net.act(sp, env.mask(env.p), eps, rng)
        env.p = env.p + ACTIONS[ap]
        tray_p.append(tuple(env.p[0]))
        if env.captured()[0]:
            captura_en = t
            tray_m.append(tuple(env.m[0, 0]))
            break
        sm = features_m(env, memoria, previa)
        am = am_net.act(sm, env.mask(env.m[:, 0]), eps, rng)
        previa[:] = am
        env.m[:, 0] = env.m[:, 0] + ACTIONS[am]
        tray_m.append(tuple(env.m[0, 0]))
        if env.captured()[0]:
            captura_en = t
            break
    return tray_p, tray_m, captura_en


def _espera_partida(tray_p):
    """Waiting share of a trajectory, as a rounded percentage.
    
    Args: princess trajectory. Returns: percent of turns spent staying put."""
    pasos = len(tray_p) - 1
    if pasos <= 0:
        return 0.0
    quieta = sum(1 for a, b in zip(tray_p, tray_p[1:]) if a == b)
    return round(100 * quieta / pasos)


def render_before_after(filas, turnos=60):
    """Render the before/after DQN video (untrained vs trained networks).
    
    Args: rows of (seed, before trajectory, after trajectory, eval dict)
    and turn count. Writes videos/before-after-dqn.gif/.mp4."""
    import os

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
    from matplotlib.patches import Polygon

    from monster_memory import (_icono_monstruo, _icono_princesa,
                                  _mover_monstruo, _mover_princesa)
    ROSA, OSCURO = "#ec4899", "#1f2937"
    n = len(filas)
    fig, axes = plt.subplots(n, 2, figsize=(9.5, 4.4 * n))
    if n == 1:
        axes = axes[None, :]
    fig.suptitle("Antes y después de entrenar (DQN, monstruo with memory)",
                 fontsize=14, fontweight="bold")
    artistas = []
    for fila, (seed, antes, despues, ev) in enumerate(filas):
        for col, (tray_p, tray_m, cap) in enumerate((antes, despues)):
            ax = axes[fila, col]
            ax.set_xlim(-0.5, 9.5)
            ax.set_ylim(9.5, -0.5)
            ax.set_xticks(range(10))
            ax.set_yticks(range(10))
            ax.grid(color="#e5e7eb", linewidth=0.7)
            ax.tick_params(labelsize=0, length=0)
            ax.set_aspect("equal")
            if col == 0:
                titulo = (f"semilla {seed} · antes de entrenar "
                          f"(ε=0.9) · espera {_espera_partida(tray_p):.0f}%")
            else:
                titulo = (f"semilla {seed} · después de entrenar · "
                          f"espera {ev['espera_%']:.0f}% · "
                          f"captura {ev['captura_%']:.1f}%")
            ax.set_title(titulo, fontsize=11, pad=6)
            rombo = Polygon([(0, 0)], closed=True, facecolor=ROSA,
                            alpha=0.13, edgecolor=ROSA, linewidth=0.8,
                            zorder=1)
            ax.add_patch(rombo)
            estela_p, = ax.plot([], [], color=ROSA, alpha=0.5, linewidth=2.2,
                                zorder=2)
            estela_m, = ax.plot([], [], color=OSCURO, alpha=0.55,
                                linewidth=2.2, zorder=2)
            icono_p = _icono_princesa(ax)
            icono_m = _icono_monstruo(ax)
            texto = ax.text(0.03, 0.97, "", transform=ax.transAxes,
                            fontsize=11, va="top", fontweight="bold",
                            color="#dc2626")
            artistas.append((tray_p, tray_m, cap, rombo, estela_p, estela_m,
                             icono_p, icono_m, texto))
    turno_txt = fig.text(0.5, 0.012, "", ha="center", fontsize=12)
    fig.tight_layout(rect=[0.01, 0.035, 0.99, 0.96])

    def frame(t):
        """Draw one animation frame. Args: turn index. Returns: empty artist list."""
        turno_txt.set_text(f"turno {t} de {turnos}   ·   princesa con "
                           f"corona   ·   monstruo DQN with memory   ·   "
                           f"rombo = lo que ella ve")
        for (tray_p, tray_m, cap, rombo, estela_p, estela_m,
             icono_p, icono_m, texto) in artistas:
            i = min(t, len(tray_p) - 1)
            j = min(t, len(tray_m) - 1)
            rp, cp = tray_p[i]
            rm, cm = tray_m[j]
            rombo.set_xy([(cp, rp - 2), (cp + 2, rp), (cp, rp + 2),
                          (cp - 2, rp)])
            estela_p.set_data([c for _, c in tray_p[:i + 1]],
                              [r for r, _ in tray_p[:i + 1]])
            estela_m.set_data([c for _, c in tray_m[:j + 1]],
                              [r for r, _ in tray_m[:j + 1]])
            _mover_princesa(icono_p, cp, rp)
            _mover_monstruo(icono_m, cm, rm)
            texto.set_text("¡capturada!" if cap and t >= cap else "")
        return []

    anim = FuncAnimation(fig, frame, frames=turnos + 1, interval=220,
                         blit=False)
    os.makedirs("videos", exist_ok=True)
    anim.save("videos/before-after-dqn.gif", writer=PillowWriter(fps=4.5))
    print("guardado videos/before-after-dqn.gif")
    try:
        anim.save("videos/before-after-dqn.mp4",
                  writer=FFMpegWriter(fps=4.5, bitrate=2400))
        print("guardado videos/before-after-dqn.mp4")
    except Exception as e:
        print(f"sin MP4 ({e})")


# ---------------------------------------------------------------------- main
def main():
    """CLI entry point: train seeds, evaluate, save results and optional videos."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--condiciones", default="without_memory,with_memory")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--before-after", action="store_true",
                    help="video antes/después (semillas 1-3 with memory)")
    ap.add_argument("--out", default="results-dqn.json")
    args = ap.parse_args()
    cfg = Config()
    starts = common_starts(cfg)
    resultados = {
        "protocolo": {
            "algoritmo": "DQN (MLP 128-128, replay 120k, red objetivo cada "
                         "500 actualizaciones, loss Huber, Adam lr 7e-4, "
                         "recompensas de entrenamiento escaladas /10)",
            "features_princesa": "posición normalizada, bandera lo-veo, "
                                 "desplazamiento relativo/2 (5)",
            "features_monstruo_without_memory": "las mismas, espejo (5)",
            "features_monstruo_with_memory": "+ fase t%10 (sin, cos) y "
                                             "acción previa one-hot (12)",
            "rondas": ROUNDS, "pasos_totales": TOTAL_STEPS,
            "actualizaciones_por_lote": UPDATES_PER_ITER,
            "semillas": list(range(1, args.seeds + 1)),
            "eval_episodios": N_EVAL,
            "eval_semilla_posiciones_comunes": EVAL_SEED,
        },
    }
    partidas = []
    filas_antes = []
    for cond in args.condiciones.split(","):
        memoria = cond == "with_memory"
        filas, barrido, aleatoria = [], {1.0: [], 1.5: [], 2.0: []}, []
        for seed in range(1, args.seeds + 1):
            t0 = time.time()
            from tb_logging import Registro
            import shutil
            run_dir = f"runs/dqn-{cond.replace('_', '-')}-semilla{seed}"
            shutil.rmtree(run_dir, ignore_errors=True)  # logs limpios
            registro = Registro(run_dir)
            ap_net, am_net = train_dqn(cfg, seed=seed, memoria=memoria,
                                       registro=registro, starts_eval=starts)
            registro.cerrar()
            if memoria:
                import os
                os.makedirs("checkpoints", exist_ok=True)
                torch.save({"princesa": ap_net.online.state_dict(),
                            "monstruo": am_net.online.state_dict()},
                           f"checkpoints/dqn-with-memory-seed{seed}.pt")
            ev = evaluate_dqn(cfg, ap_net, am_net, starts, memoria=memoria)
            filas.append(ev)
            for vel in barrido:
                barrido[vel].append(evaluate_dqn(
                    cfg, ap_net, am_net, starts, memoria=memoria,
                    monster="sweep", monster_speed=vel))
            aleatoria.append(evaluate_dqn(cfg, ap_net, am_net, starts,
                                          memoria=memoria,
                                          princess="aleatoria"))
            print(f"{cond} seed {seed}: captura {ev['captura_%']}% espera "
                  f"{ev['espera_%']}% | monstruo celdas "
                  f"{ev['monstruo_celdas_unicas']} espera "
                  f"{ev['monstruo_espera_%']}% | barrido 1x "
                  f"{barrido[1.0][-1]['captura_%']}% 1.5x "
                  f"{barrido[1.5][-1]['captura_%']}% 2x "
                  f"{barrido[2.0][-1]['captura_%']}% | aleatoria "
                  f"{aleatoria[-1]['captura_%']}% ({time.time()-t0:.0f}s)",
                  flush=True)
            if args.before_after and memoria and seed <= 3:
                # redes recién inicializadas con la misma semilla de init
                fresca_p = AgenteDQN(5, seed * 100 + 1)
                fresca_m = AgenteDQN(dim_m(True), seed * 100 + 2)
                antes = simular_dqn(fresca_p, fresca_m, (2, 2), (7, 7),
                                    memoria=True, eps=0.9, rng_seed=seed)
                despues = simular_dqn(ap_net, am_net, (2, 2), (7, 7),
                                      memoria=True)
                filas_antes.append((seed, antes, despues, ev))
                print(f"  antes/después seed {seed}: antes "
                      f"{'capturada turno ' + str(antes[2]) if antes[2] else 'sobrevive'} "
                      f"espera {_espera_partida(antes[0]):.0f}% | después "
                      f"{'capturada turno ' + str(despues[2]) if despues[2] else 'sobrevive'} "
                      f"espera {_espera_partida(despues[0]):.0f}%", flush=True)
            if args.video and memoria:
                tray_p, tray_m, cap = simular_dqn(ap_net, am_net, (2, 2), (7, 7),
                                                  memoria=True)
                partidas.append((seed, tray_p, tray_m, cap, ev))
                print(f"  video seed {seed}: celdas únicas monstruo "
                      f"{len(set(tray_m))}, princesa {len(set(tray_p))}, "
                      f"{'capturada turno ' + str(cap) if cap else 'sobrevive'}",
                      flush=True)
        resultados[cond] = {
            "aprendida_vs_aprendido": resumen(filas),
            "aprendida_vs_barrido": {f"{v}x": resumen(f) for v, f in barrido.items()},
            "aleatoria_vs_aprendido": resumen(aleatoria),
        }
        r = resultados[cond]["aprendida_vs_aprendido"]
        print(f"{cond}: captura mediana {r['captura_%']['mediana']}% IQR "
              f"{r['captura_%']['iqr']} rango {r['captura_%']['rango']} | "
              f"espera mediana {r['espera_%']['mediana']}% IQR "
              f"{r['espera_%']['iqr']} rango {r['espera_%']['rango']} "
              f"sd {r['espera_%']['sd']}", flush=True)
    with open(args.out, "w") as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)
    print(f"guardado en {args.out}")
    if args.before_after and filas_antes:
        render_before_after(filas_antes)
    if args.video and partidas:
        from monster_memory import render_video
        render_video(partidas, out_prefix="equilibria-dqn",
                     titulo="Diez equilibrios con Deep Q Learning "
                            "(monstruo with memory, misma partida, "
                            "distinta semilla)",
                     leyenda_monstruo="monstruo DQN with memory")


if __name__ == "__main__":
    main()
