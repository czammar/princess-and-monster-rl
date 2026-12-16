"""Barrido de palancas: ¿qué ventaja necesita el monstruo para capturar?

Cada palanca cambia una sola cosa respecto a la base (10x10, radio 2,
igual velocidad) y se entrena desde cero en self-play con el mismo
presupuesto. La métrica es el % de captura en evaluación voraz de
1,000 episodios, promediado en 3 semillas.
"""

import json
import time

import numpy as np

from agentes import evaluate, train_q
from entorno import Config

TOTAL_STEPS = 600_000
SEEDS = [1, 2, 3]

CONFIGS = [
    ("Igual velocidad (base)", Config()),
    ("Monstruo 1.5x velocidad", Config(monster_speed=1.5)),
    ("Monstruo 2x velocidad", Config(monster_speed=2.0)),
    ("Dos monstruos", Config(n_monsters=2)),
    ("Princesa visión radio 1", Config(radius_p=1)),
    ("Captura a distancia 1", Config(capture_radius=1)),
    ("Monstruo visión radio 4", Config(radius_m=4)),
    ("Cuadrícula 6x6", Config(n=6)),
    ("Monstruo sabe la distancia", Config(monster_knows_distance=True)),
]


def main():
    resultados = {}
    for nombre, cfg in CONFIGS:
        filas = []
        for seed in SEEDS:
            t0 = time.time()
            Qp, Qm, _ = train_q(cfg, seed=seed, total_steps=TOTAL_STEPS)
            ev = evaluate(cfg, Qp, Qm)
            filas.append(ev)
            print(f"{nombre:30s} seed {seed}: {ev} ({time.time() - t0:.0f}s)",
                  flush=True)
        resumen = {k: round(float(np.mean([f[k] for f in filas])), 1)
                   for k in filas[0]}
        resumen["seeds"] = filas
        resultados[nombre] = resumen
        print(f"{nombre:30s} media: captura {resumen['captura_%']}%  "
              f"espera {resumen['espera_%']}%", flush=True)

    try:
        with open("resultados.json") as f:
            todo = json.load(f)
    except FileNotFoundError:
        todo = {}
    todo["palancas"] = resultados
    with open("resultados.json", "w") as f:
        json.dump(todo, f, indent=2, ensure_ascii=False)
    print("guardado en resultados.json")


if __name__ == "__main__":
    main()
