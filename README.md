# Princess and Monster RL

Código del post de Substack de [@cesarzammar](https://cesarzammar.substack.com):
Deep Q Learning en el problema clásico de la princesa y el monstruo
(Isaacs, 1965; Gal, 1979), discretizado en una cuadrícula de 10x10.
Lo chistoso es que es un problema donde los dos son ciegos.

**Resultado:** la princesa aprende a esperar, como manda Gal, pero no
aparece una sola: aparece una familia entera. En ceguera total, captura
mediana 15.4% y espera de 0.2% a 95.8% según la semilla (10 semillas).
Con visión local radio 2, captura 0.0% en las 10 semillas.

## Correr

```bash
make                 # instala uv si falta y sincroniza dependencias
make help            # todos los targets
make dqn-blind      # DQN totalmente ciegos, versión fiel al original
make dqn             # DQN con visión local radio 2 (extensión)
make tensorboard     # loss y average reward en http://localhost:6006
make decode-assets   # recupera figuras y videos desde base64
```

Python 3.12.3, dependencias en `pyproject.toml` / `uv.lock`.

## Archivos clave

| Archivo | Qué es |
|---|---|
| `dqn_blind.py` | DQN totalmente ciegos + video antes/después |
| `dqn.py` | DQN con visión local, sin/con memoria del monstruo |
| `environment.py` | Entorno vectorizado, 256 partidas en paralelo |
| `agents.py` | Q-learning tabular, línea base y controles |
| `post-draft.md` | Borrador del post |
| `results-*.json` | Números de cada corrida, por semilla |
| `figures/`, `videos/` | Figuras seaborn y videos con iconos |

El resto de scripts (`sweep.py`, `stabilized_protocol.py`,
`fictitious_play.py`, `monster_memory.py`) son los experimentos de
varianza que se cuentan en el post.

> Las figuras (`.png`) y videos (`.mp4`) se guardan en base64
> (`.b64`) para versionarlos en el repo. `make decode-assets` los
> recupera.
