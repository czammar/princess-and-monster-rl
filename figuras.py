"""Figuras del post, generadas con seaborn desde resultados.json.

PNG estáticos de ~1200 px de ancho, paleta consistente y etiquetas en
español, listos para Substack:
- figuras/curva-entrenamiento.png  captura y espera durante el entrenamiento
- figuras/palancas.png             % de captura por palanca del monstruo
- figuras/algoritmos.png           Q tabular vs PPO vs SAC discreto
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

AZUL = "#2563eb"
ROJO = "#dc2626"
GRIS = "#9ca3af"
AMBAR = "#f59e0b"

sns.set_theme(style="whitegrid", palette=[AZUL, ROJO, AMBAR, GRIS],
              font_scale=1.15)
plt.rcParams.update({"axes.titlesize": 15, "axes.labelsize": 12,
                     "xtick.labelsize": 11, "ytick.labelsize": 11})


def _save(fig, nombre):
    os.makedirs("figuras", exist_ok=True)
    fig.tight_layout()
    fig.savefig(f"figuras/{nombre}", dpi=150)
    plt.close(fig)
    print(f"figura guardada: figuras/{nombre}")


def figura_curva(todo):
    curva = todo["base"]["curva_semilla_1"]
    df = pd.DataFrame(curva)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    sns.lineplot(data=df, x="pasos", y="espera_%", marker="o", color=AZUL,
                 linewidth=2.5, ax=ax, label="% de turnos que la princesa espera")
    sns.lineplot(data=df, x="pasos", y="captura_%", marker="s", color=ROJO,
                 linewidth=2.5, ax=ax, label="% de captura del monstruo")
    ax.set_xlabel("pasos de entrenamiento (self-play)")
    ax.set_ylabel("%")
    ax.set_title("La princesa aprende a esperar y el monstruo deja de atraparla")
    ax.set_ylim(-3, 100)
    ax.legend(frameon=True, loc="center right")
    _save(fig, "curva-entrenamiento.png")


def figura_palancas(todo):
    palancas = todo["palancas"]
    filas = [{"palanca": nombre, "captura_%": d["captura_%"],
              "espera_%": d["espera_%"]} for nombre, d in palancas.items()]
    df = pd.DataFrame(filas).sort_values("captura_%")
    fig, ax = plt.subplots(figsize=(8, 5.2))
    colores = [GRIS if "base" in p else AZUL for p in df["palanca"]]
    sns.barplot(data=df, y="palanca", x="captura_%", palette=colores,
                hue="palanca", legend=False, ax=ax)
    if df["captura_%"].max() > 25:
        ax.axvline(50, color=ROJO, linestyle="--", linewidth=1.5,
                   label="balance 50%")
    for i, v in enumerate(df["captura_%"]):
        ax.text(v + 1, i, f"{v:.1f}%", va="center", fontweight="bold")
    ax.set_xlabel("% de captura del monstruo (evaluación voraz, 1,000 episodios)")
    ax.set_ylabel("")
    ax.set_title("¿Qué ventaja necesita el monstruo para capturar?")
    ax.set_xlim(0, max(8, df["captura_%"].max() * 1.35))
    if df["captura_%"].max() > 25:
        ax.legend(frameon=True, loc="lower right")
    _save(fig, "palancas.png")


def figura_algoritmos(todo):
    algos = todo["algoritmos"]
    filas = []
    for nombre, d in algos.items():
        filas.append({"algoritmo": nombre, "métrica": "captura del monstruo",
                      "valor": d["captura_%"]})
        filas.append({"algoritmo": nombre, "métrica": "espera de la princesa",
                      "valor": d["espera_%"]})
    df = pd.DataFrame(filas)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.barplot(data=df, x="algoritmo", y="valor", hue="métrica",
                palette=[ROJO, AZUL], ax=ax)
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.1f%%", padding=3, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("%")
    ax.set_title("Q tabular vs PPO vs SAC discreto (mismo presupuesto de pasos)")
    ax.set_ylim(0, max(65, df["valor"].max() * 1.25))
    ax.legend(frameon=True, title="")
    _save(fig, "algoritmos.png")


def figura_palancas_estabilizado(est):
    """Palancas del protocolo estabilizado: mediana, IQR y semillas."""
    filas, puntos = [], []
    for nombre, d in est["palancas"].items():
        r = d["aprendida_vs_aprendido"]["captura_%"]
        filas.append({"palanca": nombre, "mediana": r["mediana"],
                      "q1": r["iqr"][0], "q3": r["iqr"][1]})
        for f in d["aprendida_vs_aprendido"]["seeds"]:
            puntos.append({"palanca": nombre, "captura_%": f["captura_%"]})
    df = pd.DataFrame(filas).sort_values("mediana")
    dfp = pd.DataFrame(puntos)
    orden = list(df["palanca"])
    fig, ax = plt.subplots(figsize=(8, 5.2))
    colores = [GRIS if "base" in p else AZUL for p in df["palanca"]]
    sns.barplot(data=df, y="palanca", x="mediana", order=orden,
                palette=colores, hue="palanca", legend=False, ax=ax)
    ax.errorbar(df["mediana"], range(len(df)),
                xerr=[df["mediana"] - df["q1"], df["q3"] - df["mediana"]],
                fmt="none", ecolor="#374151", capsize=4, linewidth=1.5)
    sns.stripplot(data=dfp, y="palanca", x="captura_%", order=orden,
                  color=ROJO, size=5, alpha=0.7, jitter=0.25, ax=ax)
    for i, v in enumerate(df["mediana"]):
        ax.text(max(v, df["q3"].iloc[i]) + 0.4, i, f"{v:.1f}%",
                va="center", fontweight="bold")
    ax.set_xlabel("% de captura (mediana de 10 semillas; barras IQR, puntos semillas)")
    ax.set_ylabel("")
    ax.set_title("¿Qué ventaja necesita el monstruo para capturar?")
    ax.set_xlim(0, max(8, dfp["captura_%"].max() * 1.25))
    _save(fig, "palancas.png")


def main():
    with open("resultados.json") as f:
        todo = json.load(f)
    if "base" in todo:
        figura_curva(todo)
    if os.path.exists("resultados-estabilizado.json"):
        with open("resultados-estabilizado.json") as f:
            figura_palancas_estabilizado(json.load(f))
    elif "palancas" in todo:
        figura_palancas(todo)
    if "algoritmos" in todo:
        figura_algoritmos(todo)
    if os.path.isdir("runs/base-semilla1"):
        figura_loss_reward()


if __name__ == "__main__":
    main()


def _serie(run_dir, tag):
    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator)
    acc = EventAccumulator(run_dir)
    acc.Reload()
    if tag not in acc.Tags()["scalars"]:
        return pd.DataFrame(columns=["pasos", "valor"])
    evs = acc.Scalars(tag)
    return pd.DataFrame({"pasos": [e.step for e in evs],
                         "valor": [e.value for e in evs]})


def figura_loss_reward(run_dir="runs/base-semilla1"):
    """Loss TD, average reward y evaluación, desde los logs de TensorBoard."""
    paneles = [
        ("loss", "Loss TD (error de Bellman al cuadrado)",
         [("loss/princesa", "princesa", AZUL),
          ("loss/monstruo", "monstruo", ROJO)], True),
        ("reward", "Average reward por episodio",
         [("reward/princesa", "princesa", AZUL),
          ("reward/monstruo", "monstruo", ROJO)], False),
        ("eval", "Evaluación voraz periódica (%)",
         [("eval/captura_%", "captura del monstruo", ROJO),
          ("eval/espera_%", "espera de la princesa", AZUL)], False),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, (_, titulo, series, logy) in zip(axes, paneles):
        for tag, etiqueta, color in series:
            df = _serie(run_dir, tag)
            if df.empty:
                continue
            df["suave"] = df["valor"].rolling(5, min_periods=1).mean()
            sns.lineplot(data=df, x="pasos", y="valor", color=color,
                         alpha=0.25, linewidth=1, ax=ax)
            sns.lineplot(data=df, x="pasos", y="suave", color=color,
                         linewidth=2.5, ax=ax, label=etiqueta)
        ax.set_title(titulo)
        ax.set_xlabel("pasos de entrenamiento")
        ax.set_ylabel("")
        if logy:
            ax.set_yscale("log")
        ax.legend(frameon=True)
    fig.suptitle("Entrenamiento base (semilla 1): loss, reward y evaluación",
                 fontsize=15, fontweight="bold")
    _save(fig, "entrenamiento-loss-reward.png")
