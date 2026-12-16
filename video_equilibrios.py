"""Video en mosaico: los 10 equilibrios de la base, en paralelo.

Re-entrena las 10 semillas base del protocolo estabilizado (best-response
alternado, determinista por semilla, mismas políticas que
resultados-estabilizado.json) y renderiza una partida de 60 turnos por
semilla en un mosaico 2x5, todas desde las mismas posiciones iniciales.
Cada panel se etiqueta con semilla, espera % y captura % de su evaluación.
Princesa rosa, monstruo oscuro, rombo de visión radio 2 tenue y estela.

La idea es visualizar la multiplicidad de equilibrios: diez princesas
inatrapables distintas, cada una con su nivel de paciencia.

Salida: videos/equilibrios.gif y videos/equilibrios.mp4 (si hay ffmpeg).
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.patches import Polygon, Rectangle

from agentes import _choose
from entorno import ACTIONS, B, Config, GridEnv
from protocolo_estabilizado import train_estabilizado

ROSA = "#ec4899"
OSCURO = "#1f2937"
TURNOS = 60


def simular(Qp, Qm, p0, m0):
    """Una partida voraz de 60 turnos; devuelve trayectorias y captura."""
    cfg = Config()
    env = GridEnv(cfg, np.random.default_rng(0))
    env.p[:] = p0
    env.m[:, 0] = m0
    env.t[:] = 0
    rng = np.random.default_rng(0)
    tray_p, tray_m = [tuple(p0)], [tuple(m0)]
    captura_en = None
    for t in range(1, TURNOS + 1):
        sp, mask_p = env.observe_p(), env.mask(env.p)
        ap = _choose(Qp, sp, mask_p, 0.0, rng)
        env.p = env.p + ACTIONS[ap]
        tray_p.append(tuple(env.p[0]))
        if env.captured()[0]:
            captura_en = t
            tray_m.append(tuple(env.m[0, 0]))
            break
        sm, mask_m = env.observe_m(), env.mask(env.m[:, 0])
        am = _choose(Qm, sm, mask_m, 0.0, rng)
        env.m[:, 0] = env.m[:, 0] + ACTIONS[am]
        tray_m.append(tuple(env.m[0, 0]))
        if env.captured()[0]:
            captura_en = t
            break
    return tray_p, tray_m, captura_en


def main():
    with open("resultados-estabilizado.json") as f:
        est = json.load(f)
    semillas = est["palancas"]["Igual velocidad (base)"][
        "aprendida_vs_aprendido"]["seeds"]
    # mismas posiciones iniciales para los 10 paneles
    p0, m0 = (2, 2), (7, 7)
    partidas = []
    for seed in range(1, 11):
        Qp, Qm = train_estabilizado(Config(), seed=seed)
        tray_p, tray_m, cap = simular(Qp, Qm, p0, m0)
        ev = semillas[seed - 1]
        partidas.append((seed, tray_p, tray_m, cap, ev))
        print(f"semilla {seed}: espera {ev['espera_%']}% captura "
              f"{ev['captura_%']}% (en el video: "
              f"{'capturada turno ' + str(cap) if cap else 'sobrevive'})",
              flush=True)

    fig, axes = plt.subplots(2, 5, figsize=(15, 6.8))
    fig.suptitle("Diez equilibrios, diez princesas inatrapables "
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
                     f"captura {ev['captura_%']:.1f}%", fontsize=11)
        # rombo de visión radio 2 de la princesa (tenue)
        rombo = Polygon([(0, 0)], closed=True, facecolor=ROSA, alpha=0.13,
                        edgecolor=ROSA, linewidth=0.8, zorder=1)
        ax.add_patch(rombo)
        estela_p, = ax.plot([], [], color=ROSA, alpha=0.45, linewidth=2,
                            zorder=2)
        estela_m, = ax.plot([], [], color=OSCURO, alpha=0.35, linewidth=2,
                            zorder=2)
        punto_p, = ax.plot([], [], "o", color=ROSA, markersize=13,
                           markeredgecolor="white", markeredgewidth=1.2,
                           zorder=4)
        punto_m, = ax.plot([], [], "s", color=OSCURO, markersize=12,
                           markeredgecolor="white", markeredgewidth=1.2,
                           zorder=3)
        texto = ax.text(0.03, 0.97, "", transform=ax.transAxes, fontsize=10,
                        va="top", fontweight="bold", color="#dc2626")
        artistas.append((rombo, estela_p, estela_m, punto_p, punto_m, texto))
    turno_txt = fig.text(0.5, 0.02, "", ha="center", fontsize=12)
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])

    def frame(t):
        turno_txt.set_text(f"turno {t} de {TURNOS}   ·   ● princesa   "
                           f"■ monstruo   ·   rombo = lo que ella ve")
        for (seed, tray_p, tray_m, cap, ev), art in zip(partidas, artistas):
            rombo, estela_p, estela_m, punto_p, punto_m, texto = art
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
            punto_p.set_data([cp], [rp])
            punto_m.set_data([cm], [rm])
            texto.set_text("¡capturada!" if cap and t >= cap else "")
        return []

    anim = FuncAnimation(fig, frame, frames=TURNOS + 1, interval=220,
                         blit=False)
    os.makedirs("videos", exist_ok=True)
    anim.save("videos/equilibrios.gif", writer=PillowWriter(fps=4.5))
    print("guardado videos/equilibrios.gif")
    try:
        anim.save("videos/equilibrios.mp4",
                  writer=FFMpegWriter(fps=4.5, bitrate=2400))
        print("guardado videos/equilibrios.mp4")
    except Exception as e:  # sin ffmpeg, el GIF basta
        print(f"sin MP4 ({e})")


if __name__ == "__main__":
    main()
