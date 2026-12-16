"""Seaborn figure: local-vision DQN (radius 2) vs total blindness, per seed.

Reads results-dqn.json and results-blind.json.
Writes figures/blind-comparison.png."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from figures import AZUL, GRIS, ROJO, _save

sns.set_theme(style="whitegrid", palette=[AZUL, ROJO, GRIS], font_scale=1.15)
plt.rcParams.update({"axes.titlesize": 15, "axes.labelsize": 12,
                     "xtick.labelsize": 11, "ytick.labelsize": 11})


def _filas(nombre, resumen_dict):
    """Flatten per-seed results into plotting rows.
    
    Args: condition label and summary dict with a 'seeds' list.
    Returns: list of dicts with condition, capture %, and waiting %."""
    return [{"condición": nombre, "captura_%": f["captura_%"],
             "espera_%": f["espera_%"]}
            for f in resumen_dict["seeds"]]


def main():
    """Load both result files and save the blind-comparison figure."""
    with open("results-dqn.json") as f:
        dqn = json.load(f)
    with open("results-blind.json") as f:
        ciegos = json.load(f)
    filas = (_filas("DQN con visión\nlocal radio 2",
                    dqn["without_memory"]["aprendida_vs_aprendido"])
             + _filas("DQN totalmente\nciegos",
                      ciegos["aprendida_vs_aprendido"]))
    df = pd.DataFrame(filas)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharex=True)
    for ax, col, titulo in zip(axes, ["captura_%", "espera_%"],
                               ["Captura del monstruo (%)",
                                "Espera de la princesa (%)"]):
        sns.stripplot(data=df, x="condición", y=col, ax=ax, size=9,
                      jitter=0.18, color=AZUL, alpha=0.85)
        med = df.groupby("condición")[col].median()
        for i, (cond, m) in enumerate(med.items()):
            ax.plot([i - 0.32, i + 0.32], [m, m], color=ROJO, linewidth=3)
            ax.text(i + 0.36, m, f"mediana {m:.1f}%", va="center",
                    fontsize=11, color=ROJO, fontweight="bold")
        ax.set_title(titulo)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_ylim(-4, 104)
    fig.suptitle("Visión local radio 2 contra ceguera total (DQN, 10 semillas)",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    _save(fig, "blind-comparison.png")
    print("guardada figures/blind-comparison.png")


if __name__ == "__main__":
    main()
