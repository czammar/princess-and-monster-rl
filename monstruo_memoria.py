"""Monstruo con memoria: fase temporal en el estado.

Diagnóstico del video de equilibrios: el monstruo ciego sin memoria tiene
estado (celda, observación radio 2) y política voraz determinista, así que
sin ver a la princesa solo puede esperar u oscilar entre casillas vecinas:
no puede ejecutar una búsqueda sistemática porque no recuerda dónde ya
buscó ni en qué punto de su recorrido va.

Arreglo: el estado del monstruo suma dos memorias mínimas, la fase
temporal (``t % 10``, un reloj interno) y la acción previa (de dónde
viene). Son 100 celdas x 14 observaciones x 10 fases x 5 acciones previas
= 70,000 estados. En pilotos, la fase sola (periodo 10, 20 o 60) y la
acción previa sola movían al monstruo pero menos; la combinación fue la
que más cuarto recorrió. La princesa queda como estaba (ciega radio 2,
sin memoria: su observación ya la mueve cuando lo ve cerca).

Protocolo: el mismo best-response alternado del protocolo estabilizado
(200k pasos simultáneos + 10 rondas de 100k alternando quién aprende,
termina el monstruo), α lineal 0.2 -> 0.02, 10 semillas, evaluación voraz
de 1,000 episodios con posiciones iniciales comunes, controles fijos
(barrido sistemático, princesa aleatoria) y métricas de búsqueda del
monstruo (celdas únicas visitadas por episodio y fracción de turnos en
que espera), para verificar que de verdad recorre el cuarto.

Salida: resultados-memoria.json y, con --video, el mosaico 2x5 de las 10
semillas en videos/equilibrios-memoria.gif/.mp4.
"""

import argparse
import json
import os
import time

import numpy as np

from agentes import _choose, _snake_path
from entorno import ACTIONS, B, NA, Config, GridEnv
from protocolo_estabilizado import (ALPHA0, ALPHA1, EVAL_SEED, GAMMA, N_EVAL,
                                    ROUNDS, TOTAL_STEPS, _apply,
                                    common_starts, resumen)

PERIODO = 10
MODO = "fase_previa"


def observe_m_mem(env, periodo=PERIODO, previa=None, modo="fase"):
    """Estado del monstruo con memoria.

    modo="fase": (celda, observación, t % periodo).
    modo="previa": (celda, observación, acción previa) — recuerda de dónde
    viene, lo que le permite no oscilar entre dos casillas.
    modo="fase_previa": ambas.
    """
    base = env.observe_m()
    if modo == "fase":
        return base * periodo + (env.t % periodo)
    if modo == "previa":
        return base * NA + previa
    return (base * periodo + (env.t % periodo)) * NA + previa


def n_estados_m(env, periodo, modo):
    if modo == "fase":
        return env.states_m * periodo
    if modo == "previa":
        return env.states_m * NA
    return env.states_m * periodo * NA


def train_memoria(config: Config, seed=1, periodo=PERIODO, rounds=ROUNDS, modo="fase",
                  registro=None, log_every=10_000, starts_eval=None):
    """Best-response alternado con monstruo con fase. Devuelve (Qp, Qm)."""
    rng = np.random.default_rng(seed)
    env = GridEnv(config, rng)
    Qp = np.zeros((env.states_p, NA))
    Qm = np.zeros((n_estados_m(env, periodo, modo), NA))
    previa = np.zeros(B, int)
    pend_p = None
    pend_m = None
    steps = 0
    total = sum(n for _, n in rounds)
    next_log, next_eval = log_every, 200_000
    ret_p, ret_m = np.zeros(B), np.zeros(B)

    def _td(agente, resultado):
        if registro is not None and resultado is not None:
            registro.td(agente, *resultado)

    for learner, round_steps in rounds:
        learn_p = learner in ("ambos", "princesa")
        learn_m = learner in ("ambos", "monstruo")
        round_done = 0
        while round_done < round_steps:
            frac = steps / total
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
                _td("princesa", _apply(Qp, pend_p["s"], pend_p["a"],
                       pend_p["r"] + GAMMA * qn, pend_p["active"], alpha))
            ap = _choose(Qp, sp, mask_p, eps_p, rng)
            env.p = env.p + ACTIONS[ap]
            cap = env.captured()
            if cap.any():
                if learn_p:
                    _td("princesa", _apply(Qp, sp, ap, np.full(B, -10.0), cap, alpha))
                if learn_m and pend_m is not None:
                    _td("monstruo", _apply(Qm, pend_m["s"], pend_m["a"], np.full(B, 10.0),
                           cap & pend_m["active"], alpha))
                done |= cap
            pend_p = {"s": sp, "a": ap, "r": np.ones(B), "active": ~cap}
            alive = ~done

            # --- monstruo con memoria (un movimiento por turno) ---
            sm, mask_m = observe_m_mem(env, periodo, previa, modo), env.mask(env.m[:, 0])
            if learn_m and pend_m is not None:
                qn = np.where(mask_m, Qm[sm], -1e9).max(1)
                _td("monstruo", _apply(Qm, pend_m["s"], pend_m["a"],
                       pend_m["r"] + GAMMA * qn,
                       alive & pend_m["active"], alpha))
            am = _choose(Qm, sm, mask_m, eps_m, rng)
            previa = np.where(alive, am, previa)
            env.m[:, 0] = np.where(alive[:, None],
                                   env.m[:, 0] + ACTIONS[am], env.m[:, 0])
            cap2 = alive & env.captured()
            if cap2.any():
                if learn_p:
                    _td("princesa", _apply(Qp, pend_p["s"], pend_p["a"], np.full(B, -10.0),
                           cap2 & pend_p["active"], alpha))
                if learn_m:
                    _td("monstruo", _apply(Qm, sm, am, np.full(B, 10.0), cap2, alpha))
                done |= cap2
                alive &= ~cap2
                pend_p["active"] &= ~cap2
            new_pend = {"s": sm, "a": am, "r": -np.ones(B),
                        "active": alive.copy()}
            if pend_m is None:
                pend_m = new_pend
            else:
                keep = ~alive & ~cap2 & done  # episodios que ya terminaron
                keep = done & ~cap2
                for key in ("s", "a", "r", "active"):
                    pend_m[key] = np.where(keep, pend_m[key], new_pend[key])
                pend_m["active"] = np.where(keep, False, new_pend["active"])

            surv = alive & (env.t >= config.horizon)
            if surv.any():
                if learn_p:
                    _td("princesa", _apply(Qp, pend_p["s"], pend_p["a"], np.full(B, 10.0),
                           surv & pend_p["active"], alpha))
                if learn_m:
                    _td("monstruo", _apply(Qm, pend_m["s"], pend_m["a"], np.full(B, -10.0),
                           surv & pend_m["active"], alpha))
                done |= surv
            ret_p += np.where(done, 0.0, 1.0)
            ret_m += np.where(done, 0.0, -1.0)
            cap_done = done & ~surv
            ret_p = np.where(cap_done, ret_p - 10.0, ret_p)
            ret_m = np.where(cap_done, ret_m + 10.0, ret_m)
            ret_p = np.where(surv, ret_p + 10.0, ret_p)
            ret_m = np.where(surv, ret_m - 10.0, ret_m)
            if done.any():
                if registro is not None:
                    registro.episodio(ret_p[done], ret_m[done])
                ret_p[done] = 0.0
                ret_m[done] = 0.0
                pend_p["active"] &= ~done
                pend_m["active"] &= ~done
                previa[done] = 0
                env.reset(np.where(done)[0])
            steps += B
            round_done += B
            if registro is not None and steps >= next_log:
                registro.volcar(steps, epsilon=max(eps_p, eps_m), alpha=alpha)
                next_log += log_every
            if registro is not None and starts_eval and steps >= next_eval:
                ev = evaluate_memoria(config, Qp, Qm, starts_eval[:500],
                                      periodo=periodo, modo=modo)
                registro.evaluacion(steps, ev)
                next_eval += 200_000
    return Qp, Qm


def evaluate_memoria(config, Qp, Qm, starts, periodo=PERIODO,
                     monster="aprendido", princess="aprendida", modo="fase"):
    """Evaluación voraz CRN + métricas de búsqueda del monstruo."""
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
    previa = np.zeros(B, int)
    visited = [set() for _ in range(B)]
    for i in init:
        visited[i].add(tuple(env.m[i, 0]))
    caps = waits = moves = done_count = 0
    m_waits = 0
    lens, ep_len = [], np.zeros(B, int)
    coverage = []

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
            path_idx = np.where(alive & on_path, nxt, path_idx)
            sees = np.abs(env.p - env.m[:, 0]).sum(1) <= config.radius_m
            if sees.any():
                cand = env.m[:, 0][:, None, :] + ACTIONS[None]
                dist = np.abs(cand - env.p[:, None, :]).sum(2)
                dist = np.where(env.mask(env.m[:, 0]), dist, 10 ** 9)
                am = np.where(sees, dist.argmin(1), am)
        else:
            sm = observe_m_mem(env, periodo, previa, modo)
            am = _choose(Qm, sm, env.mask(env.m[:, 0]), 0.0, rng)
            previa = np.where(alive, am, previa)
        m_waits += int((alive & (am == 0)).sum())
        env.m[:, 0] = np.where(alive[:, None],
                               env.m[:, 0] + ACTIONS[am], env.m[:, 0])
        for i in np.where(alive)[0]:
            visited[i].add(tuple(env.m[i, 0]))
        cap2 = alive & env.captured()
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


# ------------------------------------------------------------------ video
def simular(Qp, Qm, p0, m0, periodo=PERIODO, turnos=60, modo="fase"):
    cfg = Config()
    env = GridEnv(cfg, np.random.default_rng(0))
    env.p[:] = p0
    env.m[:, 0] = m0
    env.t[:] = 0
    rng = np.random.default_rng(0)
    previa = np.zeros(B, int)
    tray_p, tray_m = [tuple(p0)], [tuple(m0)]
    captura_en = None
    for t in range(1, turnos + 1):
        env.t[:] = t
        sp, mask_p = env.observe_p(), env.mask(env.p)
        ap = _choose(Qp, sp, mask_p, 0.0, rng)
        env.p = env.p + ACTIONS[ap]
        tray_p.append(tuple(env.p[0]))
        if env.captured()[0]:
            captura_en = t
            tray_m.append(tuple(env.m[0, 0]))
            break
        sm = observe_m_mem(env, periodo, previa, modo)
        am = _choose(Qm, sm, env.mask(env.m[:, 0]), 0.0, rng)
        previa[:] = am
        env.m[:, 0] = env.m[:, 0] + ACTIONS[am]
        tray_m.append(tuple(env.m[0, 0]))
        if env.captured()[0]:
            captura_en = t
            break
    return tray_p, tray_m, captura_en


ROSA, OSCURO = "#ec4899", "#1f2937"
DORADO, ROJO = "#f5c542", "#dc2626"


# Iconos vectoriales (estilo de las animaciones previas del teaser:
# princesa rosa con corona dorada, monstruo con cuernos, ojos y
# colmillos), dibujados en coordenadas de datos para no depender de
# fuentes emoji. Cada icono es un grupo de parches que se traslada.
def _icono_princesa(ax):
    from matplotlib.patches import Circle, Polygon
    cuerpo = Circle((0, 0), 0.40, facecolor=ROSA, edgecolor="white",
                    linewidth=1.4, zorder=5)
    corona = Polygon([(0, 0)], closed=True, facecolor=DORADO,
                     edgecolor="#b48214", linewidth=1.0, zorder=6)
    ojo_i = Circle((0, 0), 0.055, facecolor="white", zorder=7)
    ojo_d = Circle((0, 0), 0.055, facecolor="white", zorder=7)
    for p in (cuerpo, corona, ojo_i, ojo_d):
        ax.add_patch(p)
    return cuerpo, corona, ojo_i, ojo_d

def _mover_princesa(icono, cx, cy):
    cuerpo, corona, ojo_i, ojo_d = icono
    cuerpo.center = (cx, cy)
    # corona sobre la cabeza (y crece hacia abajo: arriba es cy menor)
    corona.set_xy([(cx - 0.32, cy - 0.34), (cx - 0.32, cy - 0.66),
                   (cx - 0.11, cy - 0.46), (cx, cy - 0.74),
                   (cx + 0.11, cy - 0.46), (cx + 0.32, cy - 0.66),
                   (cx + 0.32, cy - 0.34)])
    ojo_i.center = (cx - 0.14, cy - 0.05)
    ojo_d.center = (cx + 0.14, cy - 0.05)

def _icono_monstruo(ax):
    from matplotlib.patches import Circle, Polygon
    cuerno_i = Polygon([(0, 0)], closed=True, facecolor=ROJO,
                       edgecolor="#991b1b", linewidth=0.8, zorder=4)
    cuerno_d = Polygon([(0, 0)], closed=True, facecolor=ROJO,
                       edgecolor="#991b1b", linewidth=0.8, zorder=4)
    cuerpo = Circle((0, 0), 0.42, facecolor=OSCURO, edgecolor="white",
                    linewidth=1.4, zorder=5)
    ojo_i = Circle((0, 0), 0.11, facecolor="white", zorder=6)
    ojo_d = Circle((0, 0), 0.11, facecolor="white", zorder=6)
    pup_i = Circle((0, 0), 0.05, facecolor="black", zorder=7)
    pup_d = Circle((0, 0), 0.05, facecolor="black", zorder=7)
    colm_i = Polygon([(0, 0)], closed=True, facecolor="white", zorder=6)
    colm_d = Polygon([(0, 0)], closed=True, facecolor="white", zorder=6)
    for p in (cuerno_i, cuerno_d, cuerpo, ojo_i, ojo_d, pup_i, pup_d,
              colm_i, colm_d):
        ax.add_patch(p)
    return (cuerno_i, cuerno_d, cuerpo, ojo_i, ojo_d, pup_i, pup_d,
            colm_i, colm_d)

def _mover_monstruo(icono, cx, cy):
    (cuerno_i, cuerno_d, cuerpo, ojo_i, ojo_d, pup_i, pup_d,
     colm_i, colm_d) = icono
    cuerno_i.set_xy([(cx - 0.34, cy - 0.26), (cx - 0.52, cy - 0.68),
                     (cx - 0.08, cy - 0.42)])
    cuerno_d.set_xy([(cx + 0.34, cy - 0.26), (cx + 0.52, cy - 0.68),
                     (cx + 0.08, cy - 0.42)])
    cuerpo.center = (cx, cy)
    ojo_i.center = (cx - 0.16, cy - 0.10)
    ojo_d.center = (cx + 0.16, cy - 0.10)
    pup_i.center = (cx - 0.16, cy - 0.08)
    pup_d.center = (cx + 0.16, cy - 0.08)
    colm_i.set_xy([(cx - 0.16, cy + 0.14), (cx - 0.04, cy + 0.14),
                   (cx - 0.10, cy + 0.30)])
    colm_d.set_xy([(cx + 0.04, cy + 0.14), (cx + 0.16, cy + 0.14),
                   (cx + 0.10, cy + 0.30)])

def render_video(partidas, turnos=60, out_prefix="equilibrios-memoria",
                 titulo=None, leyenda_monstruo="monstruo con memoria"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
    from matplotlib.patches import Circle, Polygon

    ROSA, OSCURO = "#ec4899", "#1f2937"
    DORADO, ROJO = "#f5c542", "#dc2626"

    fig, axes = plt.subplots(2, 5, figsize=(17, 7.4))
    fig.suptitle(titulo or "Diez equilibrios con monstruo con memoria "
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
        rombo = Polygon([(0, 0)], closed=True, facecolor=ROSA, alpha=0.13,
                        edgecolor=ROSA, linewidth=0.8, zorder=1)
        ax.add_patch(rombo)
        estela_p, = ax.plot([], [], color=ROSA, alpha=0.5, linewidth=2.2,
                            zorder=2)
        estela_m, = ax.plot([], [], color=OSCURO, alpha=0.55, linewidth=2.2,
                            zorder=2)
        icono_p = _icono_princesa(ax)
        icono_m = _icono_monstruo(ax)
        texto = ax.text(0.03, 0.97, "", transform=ax.transAxes, fontsize=10,
                        va="top", fontweight="bold", color="#dc2626")
        artistas.append((rombo, estela_p, estela_m, icono_p, icono_m, texto))
    turno_txt = fig.text(0.5, 0.015, "", ha="center", fontsize=12)
    fig.tight_layout(rect=[0.01, 0.04, 0.99, 0.94])
    fig.subplots_adjust(hspace=0.55)

    def frame(t):
        turno_txt.set_text(f"turno {t} de {turnos}   ·   princesa con "
                           f"corona   ·   {leyenda_monstruo}   ·   "
                           f"rombo = lo que ella ve")
        for (seed, tray_p, tray_m, cap, ev), art in zip(partidas, artistas):
            rombo, estela_p, estela_m, icono_p, icono_m, texto = art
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
    anim.save(f"videos/{out_prefix}.gif", writer=PillowWriter(fps=4.5))
    print(f"guardado videos/{out_prefix}.gif")
    try:
        anim.save(f"videos/{out_prefix}.mp4",
                  writer=FFMpegWriter(fps=4.5, bitrate=2400))
        print(f"guardado videos/{out_prefix}.mp4")
    except Exception as e:
        print(f"sin MP4 ({e})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--periodo", type=int, default=PERIODO)
    ap.add_argument("--modo", default=MODO)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--out", default="resultados-memoria.json")
    args = ap.parse_args()
    cfg = Config()
    starts = common_starts(cfg)
    filas, filas_barrido, filas_aleatoria = [], [], []
    partidas = []
    for seed in range(1, args.seeds + 1):
        t0 = time.time()
        from registro import Registro
        registro = Registro(f"runs/memoria-semilla{seed}")
        Qp, Qm = train_memoria(cfg, seed=seed, periodo=args.periodo, modo=args.modo,
                               registro=registro, starts_eval=starts)
        registro.cerrar()
        ev = evaluate_memoria(cfg, Qp, Qm, starts, periodo=args.periodo, modo=args.modo)
        ev_b = evaluate_memoria(cfg, Qp, Qm, starts, periodo=args.periodo,
                                monster="barrido", modo=args.modo)
        ev_a = evaluate_memoria(cfg, Qp, Qm, starts, periodo=args.periodo,
                                princess="aleatoria", modo=args.modo)
        filas.append(ev)
        filas_barrido.append(ev_b)
        filas_aleatoria.append(ev_a)
        print(f"seed {seed}: captura {ev['captura_%']}% espera "
              f"{ev['espera_%']}% | monstruo celdas únicas "
              f"{ev['monstruo_celdas_unicas']} espera "
              f"{ev['monstruo_espera_%']}% | barrido {ev_b['captura_%']}% "
              f"| aleatoria {ev_a['captura_%']}% ({time.time()-t0:.0f}s)",
              flush=True)
        if args.video:
            tray_p, tray_m, cap = simular(Qp, Qm, (2, 2), (7, 7),
                                          periodo=args.periodo, modo=args.modo)
            partidas.append((seed, tray_p, tray_m, cap, ev))
            print(f"  video seed {seed}: celdas únicas monstruo "
                  f"{len(set(tray_m))}, princesa {len(set(tray_p))}, "
                  f"{'capturada turno ' + str(cap) if cap else 'sobrevive'}",
                  flush=True)
    resultados = {
        "protocolo": {
            "memoria": f"modo {args.modo}: fase temporal t % {args.periodo} "
                       f"y acción previa en el estado del monstruo "
                       f"(100 x 14 x {args.periodo} x 5 = "
                       f"{100 * 14 * args.periodo * 5} estados)",
            "rondas": ROUNDS, "pasos_totales": TOTAL_STEPS,
            "alpha": f"lineal {ALPHA0} -> {ALPHA1}",
            "semillas": list(range(1, args.seeds + 1)),
            "eval_episodios": N_EVAL,
            "eval_semilla_posiciones_comunes": EVAL_SEED,
        },
        "aprendida_vs_memoria": resumen(filas),
        "aprendida_vs_barrido": resumen(filas_barrido),
        "aleatoria_vs_memoria": resumen(filas_aleatoria),
    }
    with open(args.out, "w") as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)
    print(f"guardado en {args.out}")
    r = resultados["aprendida_vs_memoria"]
    print(f"captura mediana {r['captura_%']['mediana']}% IQR "
          f"{r['captura_%']['iqr']} rango {r['captura_%']['rango']} | "
          f"espera mediana {r['espera_%']['mediana']}% IQR "
          f"{r['espera_%']['iqr']} rango {r['espera_%']['rango']} "
          f"sd {r['espera_%']['sd']}")
    if args.video:
        render_video(partidas)


if __name__ == "__main__":
    main()
