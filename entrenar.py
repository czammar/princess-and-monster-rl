"""Entrenamiento base: cuadrícula 10x10, radio 2, igual velocidad.

Q-learning tabular en self-play, 600,000 pasos de entorno por semilla
(3 semillas), evaluación voraz de 1,000 episodios. Incluye dos controles:
la princesa aprendida contra el monstruo de barrido sistemático (recorre
la cuadrícula en serpiente y persigue si la ve) y la princesa aleatoria
contra el monstruo aprendido.

Guarda las tablas Q de la semilla 1 (Q_princesa.npy, Q_monstruo.npy), la
curva de entrenamiento y su parte de resultados.json.
"""

import json
import time

import numpy as np

from agentes import evaluate, train_q
from registro import Registro
from entorno import Config

TOTAL_STEPS = 600_000
SEEDS = [1, 2, 3]


def _mean(rows):
    return {k: round(float(np.mean([r[k] for r in rows])), 1) for k in rows[0]}


def main():
    cfg = Config()
    filas, filas_barrido, filas_aleatoria, curva = [], [], [], None
    filas_barrido_vel = {1.5: [], 2.0: []}
    for seed in SEEDS:
        t0 = time.time()
        registro = Registro(f"runs/base-semilla{seed}")
        Qp, Qm, historia = train_q(cfg, seed=seed, total_steps=TOTAL_STEPS,
                                   eval_every=50_000, registro=registro)
        registro.cerrar()
        ev = evaluate(cfg, Qp, Qm)
        ev_b = evaluate(cfg, Qp, Qm, monster="barrido")
        ev_a = evaluate(cfg, Qp, Qm, princess="aleatoria")
        filas.append(ev)
        filas_barrido.append(ev_b)
        for vel in filas_barrido_vel:
            filas_barrido_vel[vel].append(
                evaluate(Config(monster_speed=vel), Qp, Qm, monster="barrido"))
        filas_aleatoria.append(ev_a)
        print(f"seed {seed}: {ev} | vs barrido {ev_b} | aleatoria {ev_a} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if seed == SEEDS[0]:
            np.save("Q_princesa.npy", Qp)
            np.save("Q_monstruo.npy", Qm)
            curva = historia

    base = _mean(filas)
    base["seeds"] = filas
    barrido = _mean(filas_barrido)
    barrido["seeds"] = filas_barrido
    aleatoria = _mean(filas_aleatoria)
    aleatoria["seeds"] = filas_aleatoria

    try:
        with open("resultados.json") as f:
            todo = json.load(f)
    except FileNotFoundError:
        todo = {}
    todo["base"] = {"config": "10x10, radio 2, igual velocidad, horizonte 60",
                    "pasos_entrenamiento": TOTAL_STEPS,
                    "aprendida_vs_aprendido": base,
                    "aprendida_vs_barrido": barrido,
                    "aprendida_vs_barrido_velocidad": {
                        f"{vel}x": {**_mean(f), "seeds": f}
                        for vel, f in filas_barrido_vel.items()},
                    "aleatoria_vs_aprendido": aleatoria,
                    "curva_semilla_1": curva}
    with open("resultados.json", "w") as f:
        json.dump(todo, f, indent=2, ensure_ascii=False)
    print(json.dumps(todo["base"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
