"""Figuras DQN del post, con seaborn, desde resultados-dqn.json y TensorBoard.

- figuras/dqn-loss-reward.png   loss Huber, average reward y evaluación
                                (semilla 1 con memoria, desde runs/)
- figuras/dqn-comparacion.png   captura y espera por semilla: tabla vs DQN,
                                sin memoria y con memoria (mediana + puntos)
- figuras/dqn-algoritmos.png    captura/espera medianas: tabla, DQN, PPO, SAC
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from figuras import AZUL, GRIS, ROJO, _save, _serie

sns.set_theme(style="whitegrid", palette=[AZUL, ROJO, GRIS], font_scale=1.15)
plt.rcParams.update({"axes.titlesize": 15, "axes.labelsize": 12,
                     "xtick.labelsize": 11, "ytick.labelsize": 11})


def figura_loss_reward_dqn(run_dir="runs/dqn-con-memoria-semilla1"):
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
    fig.suptitle("Entrenamiento DQN con memoria (semilla 1): "
                 "loss, reward y evaluación",
                 fontsize=15, fontweight="bold")
    _save(fig, "dqn-loss-reward.png")


def _filas(nombre, resumen_dict):
    return [{"condición": nombre, "captura_%": f["captura_%"],
             "espera_%": f["espera_%"]}
            for f in resumen_dict["seeds"]]


def figura_comparacion(dqn):
    filas = []
    with open("resultados-estabilizado.json") as f:
        est = json.load(f)
    filas += _filas("Tabla\nsin memoria",
                    est["palancas"]["Igual velocidad (base)"]
                       ["aprendida_vs_aprendido"])
    with open("resultados-memoria.json") as f:
        mem = json.load(f)
    filas += _filas("Tabla\ncon memoria", mem["aprendida_vs_memoria"])
    filas += _filas("DQN\nsin memoria",
                    dqn["sin_memoria"]["aprendida_vs_aprendido"])
    filas += _filas("DQN\ncon memoria",
                    dqn["con_memoria"]["aprendida_vs_aprendido"])
    df = pd.DataFrame(filas)
    orden = ["Tabla\nsin memoria", "Tabla\ncon memoria",
             "DQN\nsin memoria", "DQN\ncon memoria"]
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
    _save(fig, "dqn-comparacion.png")


def figura_algoritmos_dqn(dqn):
    with open("resultados.json") as f:
        todo = json.load(f)
    algos = todo.get("algoritmos", {})
    filas = []
    datos = [("Q tabular", algos.get("Q tabular")),
             ("DQN con memoria",
              {"captura_%": dqn["con_memoria"]["aprendida_vs_aprendido"]
                            ["captura_%"]["mediana"],
               "espera_%": dqn["con_memoria"]["aprendida_vs_aprendido"]
                           ["espera_%"]["mediana"]}),
             ("PPO", algos.get("PPO")),
             ("SAC discreto", algos.get("SAC discreto"))]
    for nombre, d in datos:
        if not d:
            continue
        filas.append({"algoritmo": nombre, "métrica": "captura del monstruo",
                      "valor": d["captura_%"]})
        filas.append({"algoritmo": nombre, "métrica": "espera de la princesa",
                      "valor": d["espera_%"]})
    df = pd.DataFrame(filas)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.barplot(data=df, x="algoritmo", y="valor", hue="métrica",
                palette=[ROJO, AZUL], ax=ax)
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.1f%%", padding=3, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("%")
    ax.set_title("Tabla, DQN, PPO y SAC en el mismo cuarto oscuro")
    ax.set_ylim(0, max(65, df["valor"].max() * 1.25))
    ax.legend(frameon=True, title="")
    _save(fig, "dqn-algoritmos.png")


def main():
    with open("resultados-dqn.json") as f:
        dqn = json.load(f)
    if os.path.isdir("runs/dqn-con-memoria-semilla1"):
        figura_loss_reward_dqn()
    figura_comparacion(dqn)
    figura_algoritmos_dqn(dqn)


if __name__ == "__main__":
    main()
