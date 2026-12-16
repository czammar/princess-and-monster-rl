"""Deep Q Learning con ceguera total: nadie observa al otro, nunca.

La versión fiel al problema clásico de Isaacs y Gal: en el cuarto oscuro
ninguno de los dos sabe dónde está el otro, ni de cerca ni de lejos. A
diferencia de dqn.py (visión local de radio 2, una extensión), aquí las
features de AMBOS agentes son solo memoria de sus propios actos:

- posición propia normalizada a [-1, 1] (conocen la forma del cuarto y
  dónde están ellos, como en el problema clásico),
- reloj interno: fase temporal t % 10 como (sin, cos), para poder
  ejecutar estrategias dependientes del tiempo (esperar un tiempo y
  repetir, como Gal; barrer por tramos, como el monstruo clásico),
- acción previa en one-hot.

Nada del otro: ni distancia, ni dirección, ni bandera de visión. La
estrategia de cada quien solo puede ser una distribución sobre dónde
estar y cuánto esperar, que es exactamente el juego original.

Mismo DQN y protocolo que dqn.py: MLP 128-128, replay 120k, red
objetivo cada 500 actualizaciones, loss Huber, Adam lr 7e-4, recompensas
de entrenamiento escaladas /10, best-response alternado 1.2M
pasos/semilla, evaluación voraz de 1,000 partidas con posiciones
iniciales comunes, TensorBoard (loss y average reward por agente,
captura/espera en evaluación).

Controles: princesa aleatoria contra el monstruo aprendido, y monstruo
de barrido sistemático (serpiente, sin persecución: también es ciego, su
ruta es predeterminada) a 1x/1.5x/2x contra la princesa ciega, que sin
visión no puede huir de él.

Salida: resultados-ciegos.json, runs/dqn-ciegos-semillaN, checkpoints en
checkpoints/dqn-ciegos-semillaN.pt y, con --video, el mosaico 2x5
videos/equilibrios-ciegos.gif/.mp4 con iconos corona/monstruo. Con
--solo-antes-despues (sin reentrenar, desde checkpoints) renderiza
videos/antes-despues-ciegos.gif/.mp4: redes recién inicializadas con
epsilon=0.9 contra las mismas redes entrenadas y voraces, semillas 1-3,
mismas posiciones iniciales, sin rombo de visión.
"""

import argparse
import json
import os
import shutil
import time

import numpy as np
import torch

from agentes import _snake_path
from dqn import (AgenteDQN, LR, PERIODO, REPLAY_MIN, REWARD_SCALE,
                 UPDATES_PER_ITER, _espera_partida)
from entorno import ACTIONS, B, NA, Config, GridEnv
from protocolo_estabilizado import EVAL_SEED, N_EVAL, ROUNDS, TOTAL_STEPS, common_starts, resumen

DIM = 9  # posición (2) + fase sin/cos (2) + acción previa one-hot (5)


def features_ciegas(pos, t, previa, n=10):
    """(B,9): solo lo propio. Sin ninguna información del otro."""
    pos_n = pos / (n - 1) * 2 - 1
    fase = 2 * np.pi * (t % PERIODO) / PERIODO
    extra = np.concatenate([
        np.stack([np.sin(fase), np.cos(fase)], axis=1),
        np.eye(NA, dtype=np.float32)[previa],
    ], axis=1).astype(np.float32)
    return np.concatenate([pos_n, extra], axis=1).astype(np.float32)


# -------------------------------------------------------------- entrenamiento
def train_ciegos(config: Config, seed=1, rounds=ROUNDS, registro=None,
                 log_every=10_000, starts_eval=None, verbose=False):
    """Best-response alternado con DQN y ceguera total."""
    rng = np.random.default_rng(seed)
    env = GridEnv(config, rng)
    ap_net = AgenteDQN(DIM, seed * 100 + 1)
    am_net = AgenteDQN(DIM, seed * 100 + 2)
    previa_p = np.zeros(B, int)
    previa_m = np.zeros(B, int)
    pend_p = pend_m = None
    steps = 0
    next_log, next_eval = log_every, 200_000

    def store(agente, pend, r, s2, mask2, done, active):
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

            # --- princesa (ciega: solo su posición, su reloj, su acción previa)
            sp = features_ciegas(env.p, env.t, previa_p, config.n)
            mask_p = env.mask(env.p)
            if pend_p is not None:
                store(ap_net, pend_p, 1.0, sp, mask_p,
                      np.zeros(B, bool), np.ones(B, bool))
            ap = ap_net.act(sp, mask_p, eps_p, rng)
            previa_p = ap.copy()
            env.p = env.p + ACTIONS[ap]
            cap = env.captured()
            if cap.any():
                pend_now = {"s": sp, "a": ap, "active": np.ones(B, bool)}
                store(ap_net, pend_now, -10.0, sp, mask_p, np.ones(B, bool), cap)
                if pend_m is not None:
                    store(am_net, pend_m, 10.0,
                          features_ciegas(env.m[:, 0], env.t, previa_m, config.n),
                          env.mask(env.m[:, 0]), np.ones(B, bool), cap)
                    pend_m["active"] &= ~cap
                done |= cap
                cap_turno |= cap
            pend_p = {"s": sp, "a": ap, "active": ~cap}
            alive = ~done

            # --- monstruo (ciego: lo mismo, espejo)
            sm = features_ciegas(env.m[:, 0], env.t, previa_m, config.n)
            mask_m = env.mask(env.m[:, 0])
            if pend_m is not None:
                store(am_net, pend_m, -1.0, sm, mask_m,
                      np.zeros(B, bool), alive)
            am = am_net.act(sm, mask_m, eps_m, rng)
            previa_m = np.where(alive, am, previa_m)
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
                previa_p[done] = 0
                previa_m[done] = 0
                env.reset(np.where(done)[0])

            for agente, aprende, nombre in ((ap_net, learn_p, "princesa"),
                                            (am_net, learn_m, "monstruo")):
                if aprende and agente.replay.n >= REPLAY_MIN:
                    for _ in range(UPDATES_PER_ITER):
                        loss, nb = agente.update(rng)
                        if registro is not None:
                            registro.td(nombre, loss * nb, nb)
            steps += B
            round_done += B
            if registro is not None and steps >= next_log:
                registro.volcar(steps, epsilon=max(eps_p, eps_m), lr=LR)
                next_log += log_every
            if registro is not None and starts_eval and steps >= next_eval:
                ev = evaluate_ciegos(config, ap_net, am_net, starts_eval[:500])
                registro.evaluacion(steps, ev)
                if verbose:
                    print(f"  paso {steps}: eval captura {ev['captura_%']}% "
                          f"espera {ev['espera_%']}%", flush=True)
                next_eval += 200_000
    return ap_net, am_net


# ---------------------------------------------------------------- evaluación
def evaluate_ciegos(config, ap_net, am_net, starts, monster="aprendido",
                    princess="aprendida", monster_speed=1.0):
    """Evaluación voraz CRN + cobertura. El barrido no persigue: es ciego."""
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
                return
            p, ms = starts[next_start]
            next_start += 1
            env.p[i], env.m[i], env.t[i] = p, ms, 0
            if monster == "barrido":
                env.m[i, 0] = path[0]
                path_idx[i], path_dir[i] = 0, 1

    active = np.zeros(B, bool)
    init = list(range(min(B, len(starts))))
    assign(init)
    active[init] = True
    previa_p = np.zeros(B, int)
    previa_m = np.zeros(B, int)
    visited = [set() for _ in range(B)]
    visited_p = [set() for _ in range(B)]
    for i in init:
        visited[i].add(tuple(env.m[i, 0]))
        visited_p[i].add(tuple(env.p[i]))
    caps = waits = moves = done_count = m_waits = 0
    lens, ep_len, coverage, coverage_p = [], np.zeros(B, int), [], []

    while done_count < len(starts):
        env.t = np.where(active, env.t + 1, env.t)
        done = np.zeros(B, bool)
        sp = features_ciegas(env.p, env.t, previa_p, config.n)
        mask_p = env.mask(env.p)
        if princess == "aleatoria":
            ap = np.array([rng.choice(np.where(mask_p[i])[0]) for i in range(B)])
        else:
            ap = ap_net.act(sp, mask_p, 0.0, rng)
        previa_p = np.where(active, ap, previa_p)
        waits += int((active & (ap == 0)).sum())
        moves += int(active.sum())
        env.p = np.where(active[:, None], env.p + ACTIONS[ap], env.p)
        for i in np.where(active)[0]:
            visited_p[i].add(tuple(env.p[i]))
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
            if monster == "barrido":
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
            else:
                sm = features_ciegas(env.m[:, 0], env.t, previa_m, config.n)
                am = am_net.act(sm, env.mask(env.m[:, 0]), 0.0, rng)
                previa_m = np.where(active_sub, am, previa_m)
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
            coverage_p.append(len(visited_p[i]))
            visited[i] = set()
            visited_p[i] = set()
        ep_len[done] = 0
        idx = np.where(done)[0]
        active[idx] = False
        for i in idx:
            if next_start < len(starts):
                assign([i])
                previa_p[i] = 0
                previa_m[i] = 0
                active[i] = True
                visited[i] = {tuple(env.m[i, 0])}
                visited_p[i] = {tuple(env.p[i])}
    return {"captura_%": round(100 * caps / done_count, 1),
            "espera_%": round(100 * waits / moves, 1),
            "turnos_media": round(float(np.mean(lens)), 1),
            "monstruo_celdas_unicas": round(float(np.mean(coverage)), 1),
            "princesa_celdas_unicas": round(float(np.mean(coverage_p)), 1),
            "monstruo_espera_%": round(100 * m_waits / moves, 1)}


def simular_ciegos(ap_net, am_net, p0, m0, turnos=60, eps=0.0, rng_seed=0):
    cfg = Config()
    env = GridEnv(cfg, np.random.default_rng(0))
    env.p[:] = p0
    env.m[:, 0] = m0
    env.t[:] = 0
    rng = np.random.default_rng(rng_seed)
    previa_p = np.zeros(B, int)
    previa_m = np.zeros(B, int)
    tray_p, tray_m = [tuple(p0)], [tuple(m0)]
    captura_en = None
    for t in range(1, turnos + 1):
        env.t[:] = t
        sp = features_ciegas(env.p, env.t, previa_p, cfg.n)
        ap = ap_net.act(sp, env.mask(env.p), eps, rng)
        previa_p[:] = ap
        env.p = env.p + ACTIONS[ap]
        tray_p.append(tuple(env.p[0]))
        if env.captured()[0]:
            captura_en = t
            tray_m.append(tuple(env.m[0, 0]))
            break
        sm = features_ciegas(env.m[:, 0], env.t, previa_m, cfg.n)
        am = am_net.act(sm, env.mask(env.m[:, 0]), eps, rng)
        previa_m[:] = am
        env.m[:, 0] = env.m[:, 0] + ACTIONS[am]
        tray_m.append(tuple(env.m[0, 0]))
        if env.captured()[0]:
            captura_en = t
            break
    return tray_p, tray_m, captura_en


def render_video_ciegos(partidas, turnos=60):
    """Mosaico 2x5 con iconos, sin rombo de visión: nadie ve a nadie."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

    from monstruo_memoria import (_icono_monstruo, _icono_princesa,
                                  _mover_monstruo, _mover_princesa)
    ROSA, OSCURO = "#ec4899", "#1f2937"
    fig, axes = plt.subplots(2, 5, figsize=(17, 7.4))
    fig.suptitle("Diez equilibrios totalmente ciegos con Deep Q Learning "
                 "(misma partida, distinta semilla de entrenamiento)",
                 fontsize=15, fontweight="bold")
    artistas = []
    for ax, (seed, tray_p, tray_m, cap, ev) in zip(axes.ravel(), partidas):
        ax.set_xlim(-0.5, 9.5)
        ax.set_ylim(9.5, -0.5)
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.grid(color="#e5e7eb", linewidth=0.7)
        ax.tick_params(labelsize=0, length=0)
        ax.set_aspect("equal")
        ax.set_title(f"semilla {seed} · espera {ev['espera_%']:.0f}% · "
                     f"captura {ev['captura_%']:.1f}%", fontsize=10, pad=6)
        estela_p, = ax.plot([], [], color=ROSA, alpha=0.5, linewidth=2.2,
                            zorder=2)
        estela_m, = ax.plot([], [], color=OSCURO, alpha=0.55,
                            linewidth=2.2, zorder=2)
        icono_p = _icono_princesa(ax)
        icono_m = _icono_monstruo(ax)
        texto = ax.text(0.03, 0.97, "", transform=ax.transAxes, fontsize=10,
                        va="top", fontweight="bold", color="#dc2626")
        artistas.append((estela_p, estela_m, icono_p, icono_m, texto))
    turno_txt = fig.text(0.5, 0.015, "", ha="center", fontsize=12)
    fig.tight_layout(rect=[0.01, 0.04, 0.99, 0.94])
    fig.subplots_adjust(hspace=0.55)

    def frame(t):
        turno_txt.set_text(f"turno {t} de {turnos}   ·   princesa con "
                           f"corona   ·   monstruo ciego   ·   "
                           f"ninguno ve al otro")
        for (seed, tray_p, tray_m, cap, ev), art in zip(partidas, artistas):
            estela_p, estela_m, icono_p, icono_m, texto = art
            i = min(t, len(tray_p) - 1)
            j = min(t, len(tray_m) - 1)
            rp, cp = tray_p[i]
            rm, cm = tray_m[j]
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
    anim.save("videos/equilibrios-ciegos.gif", writer=PillowWriter(fps=4.5))
    print("guardado videos/equilibrios-ciegos.gif")
    try:
        anim.save("videos/equilibrios-ciegos.mp4",
                  writer=FFMpegWriter(fps=4.5, bitrate=2400))
        print("guardado videos/equilibrios-ciegos.mp4")
    except Exception as e:
        print(f"sin MP4 ({e})")


def render_antes_despues_ciegos(filas, turnos=60):
    """Antes/después ciegos: filas = [(seed, tray_antes, tray_despues, ev)].

    Izquierda: redes recién inicializadas con epsilon=0.9 (casi al azar,
    como al inicio del entrenamiento). Derecha: las mismas redes ya
    entrenadas, voraces. Misma semilla y mismas posiciones iniciales,
    sincronizados por turno, iconos corona/monstruo y SIN rombo de
    visión: ninguno observa al otro en ningún panel.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

    from monstruo_memoria import (_icono_monstruo, _icono_princesa,
                                  _mover_monstruo, _mover_princesa)
    ROSA, OSCURO = "#ec4899", "#1f2937"
    n = len(filas)
    fig, axes = plt.subplots(n, 2, figsize=(9.5, 4.4 * n))
    if n == 1:
        axes = axes[None, :]
    fig.suptitle("Antes y después de entrenar "
                 "(DQN, ceguera total: nadie ve a nadie)",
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
                titulo = (f"semilla {seed} · antes de entrenar (ε=0.9)\n"
                          f"espera en la partida "
                          f"{_espera_partida(tray_p):.0f}%")
            else:
                titulo = (f"semilla {seed} · después de entrenar\n"
                          f"espera en la partida "
                          f"{_espera_partida(tray_p):.0f}% · "
                          f"captura eval {ev['captura_%']:.1f}%")
            ax.set_title(titulo, fontsize=10.5, pad=6)
            estela_p, = ax.plot([], [], color=ROSA, alpha=0.5, linewidth=2.2,
                                zorder=2)
            estela_m, = ax.plot([], [], color=OSCURO, alpha=0.55,
                                linewidth=2.2, zorder=2)
            icono_p = _icono_princesa(ax)
            icono_m = _icono_monstruo(ax)
            texto = ax.text(0.03, 0.97, "", transform=ax.transAxes,
                            fontsize=11, va="top", fontweight="bold",
                            color="#dc2626")
            artistas.append((tray_p, tray_m, cap, estela_p, estela_m,
                             icono_p, icono_m, texto))
    turno_txt = fig.text(0.5, 0.012, "", ha="center", fontsize=12)
    fig.tight_layout(rect=[0.01, 0.035, 0.99, 0.96])
    fig.subplots_adjust(hspace=0.65, wspace=0.18)

    def frame(t):
        turno_txt.set_text(f"turno {t} de {turnos}   ·   princesa con "
                           f"corona   ·   monstruo ciego   ·   "
                           f"ninguno ve al otro")
        for (tray_p, tray_m, cap, estela_p, estela_m,
             icono_p, icono_m, texto) in artistas:
            i = min(t, len(tray_p) - 1)
            j = min(t, len(tray_m) - 1)
            rp, cp = tray_p[i]
            rm, cm = tray_m[j]
            estela_p.set_data([c for _, c in tray_p[:i + 1]],
                              [r for r, _ in tray_p[:i + 1]])
            estela_m.set_data([c for _, c in tray_m[:j + 1]],
                              [r for r, _ in tray_m[:j + 1]])
            _mover_princesa(icono_p, cp, rp)
            _mover_monstruo(icono_m, cm, rm)
            if cap and t >= cap:
                texto.set_text(f"¡capturada en el turno {cap}!")
                texto.set_color("#dc2626")
            elif t >= turnos:
                texto.set_text("sobrevive")
                texto.set_color("#16a34a")
            else:
                texto.set_text("")
        return []

    anim = FuncAnimation(fig, frame, frames=turnos + 1, interval=220,
                         blit=False)
    os.makedirs("videos", exist_ok=True)
    anim.save("videos/antes-despues-ciegos.gif", writer=PillowWriter(fps=4.5))
    print("guardado videos/antes-despues-ciegos.gif")
    try:
        anim.save("videos/antes-despues-ciegos.mp4",
                  writer=FFMpegWriter(fps=4.5, bitrate=2400))
        print("guardado videos/antes-despues-ciegos.mp4")
    except Exception as e:
        print(f"sin MP4 ({e})")


def generar_antes_despues_ciegos(seeds=(1, 2, 3),
                                 resultados="resultados-ciegos.json"):
    """Antes/después desde checkpoints, sin reentrenar.

    Las redes «antes» se reinicializan con la misma semilla de init que
    usó el entrenamiento (seed*100+1/+2) y juegan con epsilon=0.9; las
    «después» cargan checkpoints/dqn-ciegos-semillaN.pt y juegan voraces.
    """
    with open(resultados) as f:
        evs = json.load(f)["aprendida_vs_aprendido"]["seeds"]
    filas = []
    for seed in seeds:
        fresca_p = AgenteDQN(DIM, seed * 100 + 1)
        fresca_m = AgenteDQN(DIM, seed * 100 + 2)
        antes = simular_ciegos(fresca_p, fresca_m, (2, 2), (7, 7),
                               eps=0.9, rng_seed=seed)
        ckpt = torch.load(f"checkpoints/dqn-ciegos-semilla{seed}.pt",
                          weights_only=True)
        ap_net = AgenteDQN(DIM, seed * 100 + 1)
        am_net = AgenteDQN(DIM, seed * 100 + 2)
        ap_net.online.load_state_dict(ckpt["princesa"])
        am_net.online.load_state_dict(ckpt["monstruo"])
        despues = simular_ciegos(ap_net, am_net, (2, 2), (7, 7))
        ev = evs[seed - 1]
        filas.append((seed, antes, despues, ev))
        print(f"antes/después ciegos seed {seed}: antes "
              f"{'capturada turno ' + str(antes[2]) if antes[2] else 'sobrevive'} "
              f"espera partida {_espera_partida(antes[0]):.0f}% | después "
              f"{'capturada turno ' + str(despues[2]) if despues[2] else 'sobrevive'} "
              f"espera partida {_espera_partida(despues[0]):.0f}% | "
              f"eval espera {ev['espera_%']}% captura {ev['captura_%']}%",
              flush=True)
    render_antes_despues_ciegos(filas)
    return filas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--solo-antes-despues", action="store_true",
                    help="solo renderiza videos/antes-despues-ciegos.* "
                         "desde checkpoints, sin reentrenar")
    ap.add_argument("--out", default="resultados-ciegos.json")
    args = ap.parse_args()
    if args.solo_antes_despues:
        generar_antes_despues_ciegos(resultados=args.out)
        return
    cfg = Config()
    starts = common_starts(cfg)
    filas, barrido, aleatoria, partidas = [], {1.0: [], 1.5: [], 2.0: []}, [], []
    for seed in range(1, args.seeds + 1):
        t0 = time.time()
        from registro import Registro
        run_dir = f"runs/dqn-ciegos-semilla{seed}"
        shutil.rmtree(run_dir, ignore_errors=True)
        registro = Registro(run_dir)
        ap_net, am_net = train_ciegos(cfg, seed=seed, registro=registro,
                                      starts_eval=starts)
        registro.cerrar()
        os.makedirs("checkpoints", exist_ok=True)
        torch.save({"princesa": ap_net.online.state_dict(),
                    "monstruo": am_net.online.state_dict()},
                   f"checkpoints/dqn-ciegos-semilla{seed}.pt")
        ev = evaluate_ciegos(cfg, ap_net, am_net, starts)
        filas.append(ev)
        for vel in barrido:
            barrido[vel].append(evaluate_ciegos(
                cfg, ap_net, am_net, starts, monster="barrido",
                monster_speed=vel))
        aleatoria.append(evaluate_ciegos(cfg, ap_net, am_net, starts,
                                         princess="aleatoria"))
        print(f"ciegos seed {seed}: captura {ev['captura_%']}% espera "
              f"{ev['espera_%']}% | princesa celdas "
              f"{ev['princesa_celdas_unicas']} | monstruo celdas "
              f"{ev['monstruo_celdas_unicas']} espera "
              f"{ev['monstruo_espera_%']}% | barrido 1x "
              f"{barrido[1.0][-1]['captura_%']}% 1.5x "
              f"{barrido[1.5][-1]['captura_%']}% 2x "
              f"{barrido[2.0][-1]['captura_%']}% | aleatoria "
              f"{aleatoria[-1]['captura_%']}% ({time.time()-t0:.0f}s)",
              flush=True)
        if args.video:
            tray_p, tray_m, cap = simular_ciegos(ap_net, am_net, (2, 2), (7, 7))
            partidas.append((seed, tray_p, tray_m, cap, ev))
            print(f"  video seed {seed}: celdas únicas monstruo "
                  f"{len(set(tray_m))}, princesa {len(set(tray_p))}, "
                  f"{'capturada turno ' + str(cap) if cap else 'sobrevive'}",
                  flush=True)
    resultados = {
        "protocolo": {
            "algoritmo": "DQN (MLP 128-128, replay 120k, red objetivo cada "
                         "500 actualizaciones, loss Huber, Adam lr 7e-4, "
                         "recompensas de entrenamiento escaladas /10)",
            "ceguera": "total: ningún agente observa al otro en ningún "
                       "momento; sin distancia, dirección ni bandera",
            "features_ambos": "posición propia normalizada, fase t%10 "
                              "(sin, cos), acción previa one-hot (9)",
            "rondas": ROUNDS, "pasos_totales": TOTAL_STEPS,
            "actualizaciones_por_lote": UPDATES_PER_ITER,
            "semillas": list(range(1, args.seeds + 1)),
            "eval_episodios": N_EVAL,
            "eval_semilla_posiciones_comunes": EVAL_SEED,
            "barrido": "serpiente predeterminada sin persecución (ciego)",
        },
        "aprendida_vs_aprendido": resumen(filas),
        "aprendida_vs_barrido": {f"{v}x": resumen(f) for v, f in barrido.items()},
        "aleatoria_vs_aprendido": resumen(aleatoria),
    }
    r = resultados["aprendida_vs_aprendido"]
    print(f"ciegos: captura mediana {r['captura_%']['mediana']}% IQR "
          f"{r['captura_%']['iqr']} rango {r['captura_%']['rango']} | "
          f"espera mediana {r['espera_%']['mediana']}% IQR "
          f"{r['espera_%']['iqr']} rango {r['espera_%']['rango']} "
          f"sd {r['espera_%']['sd']}", flush=True)
    with open(args.out, "w") as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)
    print(f"guardado en {args.out}")
    if args.video and partidas:
        render_video_ciegos(partidas)


if __name__ == "__main__":
    main()
