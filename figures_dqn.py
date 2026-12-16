"""DQN figures for the post, with seaborn, from results and TensorBoard.

Writes figures/dqn-loss-reward.png (Huber loss, average reward, periodic
evaluation) and figures/dqn-comparison.png (capture/waiting per seed,
table vs DQN, with and without monster memory)."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from figures import AZUL, GRIS, ROJO, _save, _serie

sns.set_theme(style="whitegrid", palette=[AZUL, ROJO, GRIS], font_scale=1.15)
plt.rcParams.update({"axes.titlesize": 15, "axes.labelsize": 12,
                     "xtick.labelsize": 11, "ytick.labelsize": 11})


def figura_loss_reward_dqn(run_dir="runs/dqn-with-memory-seed1"):
    """Plot loss, average reward, and periodic evaluation from TensorBoard logs.
    
    Args: run directory. Writes figures/dqn-loss-reward.png."""
    paneles = [
        ("Loss Huber (DQN)", [("loss/princesa", "princesa", AZUL),
                              ("loss/monstruo", "monstruo", ROJO)], True),
        ("Average reward por episodio",
         [("reward/princesa", "princesa", AZUL),
          ("reward/monstruo", "monstruo", ROJO)], False),
        ("Evaluación voraz periódica (%)",
         [("eval/captura_%", "captura del monstruo", ROJO),
          ("eval/espera_%", "espera de la princesa", AZUL)], False),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, (titulo, series, logy) in zip(axes, paneles):
        for tag, etiqueta, color in series:
            df = _serie(run_dir, tag)
            if df.empty:
                continue
            df["suave"] = (df["valor"].rolling(5, min_periods=1).mean()
                           if len(df) > 20 else df["valor"])
            ax.plot(df["pasos"], df["valor"], color=color, alpha=0.25,
                    linewidth=1)
            ax.plot(df["pasos"], df["suave"], color=color, linewidth=2.5,
                    label=etiqueta)
        ax.set_title(titulo)
        ax.set_xlabel("pasos de entrenamiento")
        ax.set_ylabel("")
        if logy:
            ax.set_yscale("log")
        ax.legend(frameon=True)
    fig.suptitle("Entrenamiento DQN with memory (semilla 1): "
                 "loss, reward y evaluación",
                 fontsize=15, fontweight="bold")
    _save(fig, "dqn-loss-reward.png")


def _filas(nombre, resumen_dict):
    """Flatten per-seed results into plotting rows.
    
    Args: condition label and summary dict with a 'seeds' list.
    Returns: list of dicts with condition, capture %, and waiting %."""
    return [{"condición": nombre, "captura_%": f["captura_%"],
             "espera_%": f["espera_%"]}
            for f in resumen_dict["seeds"]]


def figura_comparacion(dqn):
    """Plot capture and waiting per seed: table vs DQN, with/without memory.
    
    Args: parsed results-dqn.json dict. Writes figures/dqn-comparison.png."""
    filas = []
    with open("results-stabilized.json") as f:
        est = json.load(f)
    filas += _filas("Tabla\nwithout memory",
                    est["palancas"]["Igual velocidad (base)"]
                       ["aprendida_vs_aprendido"])
    with open("results-memory.json") as f:
        mem = json.load(f)
    filas += _filas("Tabla\nwith memory", mem["aprendida_vs_memoria"])
    filas += _filas("DQN\nwithout memory",
                    dqn["without_memory"]["aprendida_vs_aprendido"])
    filas += _filas("DQN\nwith memory",
                    dqn["with_memory"]["aprendida_vs_aprendido"])
    df = pd.DataFrame(filas)
    orden = ["Tabla\nwithout memory", "Tabla\nwith memory",
             "DQN\nwithout memory", "DQN\nwith memory"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True)
    for ax, col, titulo, color in (
            (axes[0], "captura_%", "Captura del monstruo (%)", ROJO),
            (axes[1], "espera_%", "Espera de la princesa (%)", AZUL)):
        sns.stripplot(data=df, x="condición", y=col, order=orden,
                      color=color, size=7, alpha=0.75, jitter=0.25, ax=ax)
        med = df.groupby("condición")[col].median().reindex(orden)
        for i, v in enumerate(med):
            ax.plot([i - 0.32, i + 0.32], [v, v], color="#111827",
                    linewidth=2.5)
            ax.text(i, v + (2.2 if col == "espera_%" else 0.7),
                    f"{v:.1f}%", ha="center", fontweight="bold")
        ax.set_title(titulo)
        ax.set_xlabel("")
        ax.set_ylabel("")
    axes[0].set_ylim(-1, max(12, df["captura_%"].max() * 1.3))
    axes[1].set_ylim(0, 100)
    fig.suptitle("Tabla vs Deep Q Learning: cada punto es una semilla "
                 "(línea = mediana)", fontsize=15, fontweight="bold")
    _save(fig, "dqn-comparison.png")



def main():
    """Load DQN results and save the DQN figures."""
    with open("results-dqn.json") as f:
        dqn = json.load(f)
    if os.path.isdir("runs/dqn-with-memory-seed1"):
        figura_loss_reward_dqn()
    figura_comparacion(dqn)


if __name__ == "__main__":
    main()
