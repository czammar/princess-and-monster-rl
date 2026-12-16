"""Figura seaborn: DQN con visión local radio 2 vs ceguera total, por semilla.

Lee resultados-dqn.json (sin memoria, radio 2) y resultados-ciegos.json
(ceguera total). Salida: figuras/ciegos-comparacion.png (1200 px).
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from figuras import AZUL, GRIS, ROJO, _save

sns.set_theme(style="whitegrid", palette=[AZUL, ROJO, GRIS], font_scale=1.15)
plt.rcParams.update({"axes.titlesize": 15, "axes.labelsize": 12,
                     "xtick.labelsize": 11, "ytick.labelsize": 11})


def _filas(nombre, resumen_dict):
    return [{"condición": nombre, "captura_%": f["captura_%"],
             "espera_%": f["espera_%"]}
            for f in resumen_dict["seeds"]]


def main():
    with open("resultados-dqn.json") as f:
        dqn = json.load(f)
    with open("resultados-ciegos.json") as f:
        ciegos = json.load(f)
    filas = (_filas("DQN con visión\nlocal radio 2",
                    dqn["sin_memoria"]["aprendida_vs_aprendido"])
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
    _save(fig, "ciegos-comparacion.png")
    print("guardada figuras/ciegos-comparacion.png")


if __name__ == "__main__":
    main()
