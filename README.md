# La princesa y el monstruo en un cuarto oscuro, con Deep Q Learning

Código del post de Substack de [@cesarzammar](https://cesarzammar.substack.com):
dos agentes de Reinforcement Learning juegan el problema clásico de la
princesa y el monstruo (Isaacs, 1965) discretizado en una cuadrícula.
Lo chistoso es que es un problema donde los dos son ciegos.

## El juego

- Cuadrícula de 10x10. La princesa mueve primero en cada turno; el monstruo
  responde. Acciones: quedarse, arriba, abajo, izquierda, derecha.
- Cuarto oscuro, versión fiel al original (`dqn_ciegos.py`): ningún agente
  observa al otro en ningún momento. La extensión con visión local
  (radio Manhattan <= 2) vive en `dqn.py` y el resto de experimentos.
- Captura: compartir celda tras un movimiento. Si la princesa sobrevive
  60 turnos, gana el episodio. Sin metas: el pago es el tiempo de captura,
  como en el problema clásico.
- Estado de cada agente: (mi celda, posición relativa del otro si lo ve;
  si no, UNKNOWN) = 1,400 estados. Recompensas: princesa +1 por turno vivo,
  -10 si la capturan, +10 si sobrevive; monstruo, el espejo.

## Archivos

| Archivo | Qué es |
|---|---|
| `entorno.py` | El entorno vectorizado (256 partidas en paralelo) y su configuración: velocidad, radios de visión, radio de captura, tamaño, dos monstruos, monstruo que sabe la distancia. |
| `agentes.py` | Q-learning tabular en self-play, evaluación voraz y controles (monstruo de barrido sistemático, princesa aleatoria). Incluye también la versión escalar episodio a episodio. |
| `entrenar.py` | Entrenamiento base (igual velocidad) + controles + barrido con velocidad. Guarda tablas Q y la curva. |
| `barrido.py` | Barrido de palancas: qué ventaja necesita el monstruo para capturar. |
| `algoritmos.py` | Comparación Q tabular vs PPO vs SAC discreto, mismo presupuesto de pasos. |
| `protocolo_estabilizado.py` | Protocolo estabilizado: best-response alternado contra oponente congelado, α con decaimiento, 10 semillas, posiciones iniciales comunes en evaluación y controles fijos. |
| `fictitious_play.py` | Fictitious play (mezcla de snapshots históricos) y selección de checkpoints por controles fijos, por separado y combinados. |
| `ppo_grpo.py` | PPO actual vs PPO con ventaja normalizada por grupo de posiciones iniciales (idea tipo GRPO). |
| `video_equilibrios.py` | Video en mosaico de los 10 equilibrios base en paralelo (`videos/equilibrios.gif/.mp4`). |
| `monstruo_memoria.py` | Monstruo con memoria (fase temporal + acción previa en el estado), evaluación con métricas de búsqueda y video mosaico (`videos/equilibrios-memoria.gif/.mp4`). |
| `registro.py` | Registro en TensorBoard: loss TD y average reward por agente, captura/espera en evaluación periódica, epsilon y alpha. Logs en `runs/` (base y memoria, por semilla). |
| `figuras.py` | Figuras del post con seaborn, desde `resultados.json` y `resultados-estabilizado.json` (palancas con mediana, IQR y semillas). |
| `resultados.json` | Los números de la corrida reportada en el post. |
| `dqn.py` | Deep Q Learning para ambos agentes (MLP 128-128, replay, red objetivo), sin memoria y con memoria del monstruo, 10 semillas, controles, videos `videos/equilibrios-dqn.*` y `videos/antes-despues-dqn.*`, checkpoints en `checkpoints/`. |
| `figuras_dqn.py` | Figuras DQN del post con seaborn: loss/reward desde TensorBoard, tabla vs DQN por semilla, tabla/DQN/PPO/SAC. |
| `resultados-dqn.json` | Los números de la corrida DQN reportada en el post. |
| `dqn_ciegos.py` | Deep Q Learning totalmente ciegos: nadie observa al otro; features solo propias (posición, reloj t%10, acción previa) para ambos, 10 semillas, controles, videos `videos/equilibrios-ciegos.*` y `videos/antes-despues-ciegos.*` (este último con `--solo-antes-despues`, desde checkpoints), checkpoints en `checkpoints/`. |
| `figuras_ciegos.py` | Figura seaborn visión local radio 2 vs ceguera total por semilla (`figuras/ciegos-comparacion.png`). |
| `resultados-ciegos.json` | Los números de la corrida totalmente ciega reportada en el post. |
| `borrador-post.md` | Borrador del post de Substack (protagonista: Deep Q Learning). |

## Cómo correrlo

Todo se maneja con `make`, con aprovisionamiento por `uv` y Python 3.12.3
(misma plantilla que mis otros proyectos):

```bash
make                 # instala uv si falta y sincroniza dependencias (uv sync)
make help            # lista todos los targets
make train           # entrenamiento base + controles (segundos)
make sweep           # barrido de palancas (~1-2 min)
make estabilizado    # protocolo estabilizado, 10 semillas x 9 configuraciones (~8 min)
make fictitious      # fictitious play + selección por controles (~6 min)
make ppo-grpo        # PPO vs ventaja normalizada por grupo, 5 semillas
make video           # mosaico de los 10 equilibrios en videos/
make memoria         # monstruo con memoria, 10 semillas + video (~3 min)
make algoritmos      # Q vs PPO vs SAC (~25 min en CPU, SAC es el lento)
make dqn             # Deep Q Learning, 10 semillas sin/con memoria + videos (~19 min)
make figuras-dqn     # figuras DQN del post con seaborn
make dqn-ciegos      # DQN totalmente ciegos, 10 semillas + video (~10 min)
make antes-despues-ciegos  # antes/después ciegos desde checkpoints, sin reentrenar
make figuras-ciegos  # figura radio 2 vs ceguera total con seaborn
make figuras         # figuras del post con seaborn (incluye loss/reward desde TensorBoard)
make tensorboard     # servidor TensorBoard en http://localhost:6006 (logs en runs/)
make todo            # todo el pipeline
make clean           # borra el .venv
```

Las dependencias viven en `pyproject.toml` y están fijadas en `uv.lock`.
Python 3.12.3 queda fijado en `.python-version`.

## Hiperparámetros (los que se reportan en el post)

- Q tabular: α = 0.2, γ = 0.99, ε lineal de 1.0 a 0.05, 600,000 pasos de
  entorno por semilla, 3 semillas, evaluación voraz de 1,000 episodios.
- Las actualizaciones Q del lote se promedian por par (estado, acción)
  único: con índices repetidos, `Q[s, a] += ...` descarta duplicados en
  silencio y `np.add.at` con el paso completo diverge.
- PPO y SAC discreto: redes con embedding de estado (64) + MLP 128-128,
  Adam lr = 3e-4, mismo presupuesto de 600,000 pasos, 3 semillas.
  SAC con temperatura de entropía fija α = 0.2. Su evaluación muestrea la
  política; la del Q tabular es voraz.

## Resultados (corrida real, 2026-12-15)

Base, igual velocidad, media de 3 semillas, evaluación voraz de 1,000
episodios: **captura 0.0%, la princesa espera el 41.4% de los turnos**
(semillas: 56.7%, 31.1%, 36.3%). Contra el monstruo de barrido sistemático
a igual velocidad la captura es 2.3%; si ese mismo barrido va a 1.5x
velocidad captura 99.6% y a 2x, 100%. Una princesa aleatoria contra el
monstruo aprendido es capturada el 46.0% de las veces: esperar y huir a
tiempo es lo que la salva, no el azar.

En el barrido de palancas con ambos agentes aprendiendo desde cero y el
mismo presupuesto, ninguna ventaja de información mueve la captura
(visión radio 4 del monstruo: 0.0%; saber la distancia exacta: 0.0%;
cuadrícula 6x6: 0.0%), y las ventajas físicas apenas la mueven
(1.5x velocidad: 3.7%; 2x: 2.5%; dos monstruos: 1.3%; princesa con
visión radio 1: 3.1%; captura a distancia 1: 3.7%). La ventaja existe
—el barrido rápido lo demuestra—, pero al monstruo aprendido le cuesta
descubrir solo el patrón de búsqueda que la aprovecha.

Los números completos, por semilla, están en `resultados.json` y las
figuras en `figuras/`.


## Protocolo estabilizado (corrida real, 2026-12-15)

Best-response alternado (200k pasos simultáneos + 10 rondas de 100k
alternando quién aprende contra el oponente congelado; termina el
monstruo), α lineal de 0.2 a 0.02, 10 semillas por configuración,
evaluación voraz de 1,000 episodios con las mismas posiciones iniciales
en todas las condiciones, más controles fijos (barrido sistemático y
princesa aleatoria). Números completos por semilla en
`resultados-estabilizado.json`.

Resultado honesto: la varianza de la espera **no se apretó** de forma
clara. Base: captura mediana 0.1% (IQR 0.0–0.3, rango 0.0–2.4) y espera
mediana 51.2% (IQR 42.0–59.5, rango 33.9–74.6, sd 12.2, contra sd 13.5
del self-play simultáneo con 3 semillas). Hay muchos equilibrios casi
igual de buenos con niveles de espera muy distintos; lo estable es la
captura pegada a cero. En palancas las medianas se parecen a las del
self-play (1.5x: 6.0%; 2x: 3.3%; dos monstruos: 1.6%; visión princesa
radio 1: 2.8%; captura a distancia 1: 0.4%; visión monstruo radio 4:
0.0%; 6x6: 0.0%; sabe la distancia: 3.5%), pero con semillas atípicas
altas (1.5x llegó a 42.8% en una semilla, dos monstruos a 34.3%).
Además, la princesa alternada se sobreajusta al oponente congelado:
contra el barrido sistemático a igual velocidad la captura sube a
mediana 24.4% (antes 2.3%), aunque el barrido a 1.5x y 2x sigue
capturando 100% en las 10 semillas.

## Fictitious play y selección por controles (corrida real, 2026-12-15)

Dos intentos más de apretar la varianza de la espera, mismo presupuesto que
el protocolo estabilizado, 10 semillas base: fictitious play (mezcla
uniforme de snapshots históricos del oponente), selección de checkpoints
por controles fijos (princesa vs barrido, monstruo vs aleatoria, con
posiciones de selección distintas a las de evaluación) y la combinación.
Números completos por semilla en `resultados-fictitious.json`; se corre
con `make fictitious` (~6 min).

Veredicto honesto: **ninguno apretó la espera**. Base: alternado espera
mediana 51.2% sd 12.2; fictitious 50.8% sd 17.3; selección 49.5% sd 17.4;
combinado 29.1% sd 17.5. La captura mediana se queda en ~0% en todos,
pero fictitious/combinado introducen semillas atípicas de captura alta
(15.7%). Lo que sí mejora la selección es el sobreajuste: contra el
barrido a igual velocidad la captura mediana baja de 24.4% (alternado) a
17.2% (selección) y 16.1% (combinado). Con el mejor método por sd
(fictitious) las palancas 1.5x/2x dan captura mediana 1.3%/1.2% y el
barrido rápido sigue en 100%; sabe-distancia 0.4%.

## Video de los equilibrios

`videos/equilibrios.gif` y `videos/equilibrios.mp4`: mosaico 2x5 con las
10 semillas base del protocolo estabilizado jugando en paralelo desde las
mismas posiciones iniciales, princesa rosa con su rombo de visión radio 2
y monstruo oscuro, cada panel etiquetado con semilla, espera % y captura
%. Se regenera con `make video` (re-entrena las 10 semillas, determinista,
y renderiza; unos minutos).

## PPO con ventaja normalizada por grupo, tipo GRPO (corrida real)

El PPO de `algoritmos.py` ya usa ventaja GAE con línea base V(s) y la
normaliza globalmente. `ppo_grpo.py` prueba la variante tipo GRPO: 32
grupos de 8 réplicas con las mismas posiciones iniciales y ventaja
normalizada dentro de cada grupo. 5 semillas, 600k pasos, evaluación
muestreando la política. Números por semilla en
`resultados-ppo-grpo.json`; se corre con `make ppo-grpo`.

Resultado: no aprieta de forma clara. PPO captura mediana 9.5% (sd 1.0),
espera mediana 33.6% (sd 7.6); PPO-GRPO captura mediana 10.4% (sd 5.0,
una semilla en 21.1%), espera mediana 41.3% (sd 5.6). La espera se
dispersa un poco menos y la captura más: la normalización por grupo
reduce varianza del gradiente, pero la dispersión entre semillas aquí es
multiplicidad de equilibrios, no ruido de estimación.

## Monstruo con memoria (corrida real)

El video de equilibrios dejó ver un defecto: el monstruo sin memoria se
queda atascado u oscilando. Es ciego y su política voraz determinista,
con estado (celda, observación), no puede barrer el cuarto: sin recordar
dónde ya buscó, solo espera o va y viene entre casillas. En evaluación
visita apenas ~3.6 celdas únicas por episodio y espera ~64% de los
turnos (piloto, 2 semillas).

`monstruo_memoria.py` le da dos memorias mínimas en el estado: la fase
temporal `t % 10` (un reloj interno) y la acción previa (de dónde viene):
100 x 14 x 10 x 5 = 70,000 estados. Mismo protocolo alternado, 10
semillas, evaluación CRN y controles. Se corre con `make memoria`
(entrena, evalúa y renderiza el video; ~3 min). Números por semilla en
`resultados-memoria.json`; video en `videos/equilibrios-memoria.gif/.mp4`
(el `equilibrios.*` anterior es el monstruo sin memoria).

Resultado: ahora sí busca. Visita mediana 19.2 celdas únicas por episodio
(IQR 17.4–21.1) y espera solo 22.0% de los turnos; en el video su estela
recorre el cuarto en las 10 semillas. Pero capturar sigue costándole:
captura mediana 1.2% (IQR 0.4–1.8, rango 0.0–2.9), contra 0.1% del
monstruo sin memoria. La princesa espera menos, mediana 41.6% (IQR
35.9–44.4, rango 9.5–69.4, sd 15.3, contra mediana 51.2% y sd 12.2 sin
memoria): un cazador que se mueve la obliga a reaccionar más, pero la
familia de princesas sigue ahí, con la misma dispersión. Contra el
barrido sistemático esta princesa cae mediana 27.9%; una princesa
aleatoria contra el monstruo con memoria cae 26.0%.


## TensorBoard (loss y average reward)

`make train` y `make memoria` registran en `runs/base-semilla<N>/` y
`runs/memoria-semilla<N>/`: `loss/princesa` y `loss/monstruo` (MSE del
error TD de Bellman por ventana de 10,000 pasos), `reward/princesa` y
`reward/monstruo` (retorno medio por episodio terminado en la ventana;
princesa +1/turno, -10 captura, +10 supervivencia; monstruo en espejo),
`eval/captura_%` y `eval/espera_%` en evaluación voraz periódica, e
`hiper/epsilon` e `hiper/alpha`. Para verlo:

```bash
make tensorboard   # http://localhost:6006
```

Corrida real base semilla 1 (600,000 pasos): reward princesa 12.8 -> 67.7
por episodio, monstruo -12.8 -> -67.7 (suma cero); loss princesa 3.3 ->
192.1 (sube y se estabiliza: sus valores Q crecen hasta la escala del
retorno total), loss monstruo 1.0 -> 3.4; captura en evaluación 0.0% todo
el camino, espera 70.5% -> 55.6%. La figura del post
`figuras/entrenamiento-loss-reward.png` se exporta desde estos logs con
`make figuras`.


## Deep Q Learning (corrida real, 2026-12-15)

`make dqn` entrena ambos agentes con DQN en el mismo entorno: features
(posición propia normalizada, bandera "lo veo" y desplazamiento relativo;
el monstruo con memoria suma fase temporal sin/cos y acción previa
one-hot), MLP 128-128, replay de 120,000, batch 256, Adam lr 7e-4, loss
Huber, gamma 0.99, red objetivo cada 500 actualizaciones, recompensas de
entrenamiento escaladas /10. Protocolo best-response alternado comparable
al estabilizado tabular: 200,000 pasos simultáneos + 10 rondas de 100,000
alternadas = 1,200,000 pasos por semilla, 10 semillas sin memoria y 10
con memoria, evaluación voraz de 1,000 partidas con posiciones iniciales
comunes. Logs TensorBoard en `runs/dqn-sin-memoria-semilla<N>/` y
`runs/dqn-con-memoria-semilla<N>/` (loss Huber, average reward, captura y
espera en evaluación); checkpoints con memoria en `checkpoints/`.
Corrida completa: 19 min 15 s. No se re-corrieron las 7 palancas con DQN;
solo base + memoria + controles (aleatoria y barrido 1x/1.5x/2x).

Resultados (mediana [IQR], rango, sd entre semillas):

| Condición | Captura | Espera princesa | Celdas únicas monstruo |
|---|---|---|---|
| DQN sin memoria | 0.0% [0.0, 0.0], rango 0.0–0.0 | 50.2% [16.3, 80.9], rango 0.0–90.1, sd 34.3 | 8.6 |
| DQN con memoria | 0.0% [0.0, 0.0], rango 0.0–0.0 | 34.1% [16.6, 59.1], rango 0.0–90.3, sd 30.9 | 13.6 |
| Tabla sin memoria | 0.1%, rango 0.0–2.4 | 51.2% [42.0, 59.5], rango 33.9–74.6, sd 12.2 | ~3.6 (piloto) |
| Tabla con memoria | 1.2% [0.4, 1.8], rango 0.0–2.9 | 41.6%, rango 9.5–69.4, sd 15.3 | 19.2 |

Controles contra la princesa DQN: barrido 1x captura 2.1% en todas las
semillas (ambas condiciones), 1.5x 100.0%, 2x 100.0% (una semilla sin
memoria 98.9%). Princesa aleatoria contra el monstruo DQN: captura
mediana 35.6% sin memoria, 51.9% con memoria. Lectura: la familia de
princesas sobrevive al cambio de algoritmo y se ensancha (sd de espera
~31–34 vs ~12–15 tabular); hay semillas con espera 0.0% que sobreviven.
DQN no supera a la tabla en captura (empate en cero) y su monstruo con
memoria cubre menos que el tabular (13.6 vs 19.2 celdas).

Videos: `videos/equilibrios-dqn.gif/.mp4` (mosaico 2x5 con iconos, monstruo
con memoria, mismas posiciones iniciales) y
`videos/antes-despues-dqn.gif/.mp4` (3 semillas en filas: izquierda redes
sin entrenar con epsilon 0.9, derecha entrenadas voraces, sincronizados;
antes espera en la partida mostrada 32/20/22%, después 93/88/0%; las tres
sobreviven también antes). Figuras: `figuras/dqn-loss-reward.png`,
`figuras/dqn-comparacion.png`, `figuras/dqn-algoritmos.png` con
`make figuras-dqn`.

## Deep Q Learning totalmente ciegos (corrida real, 2026-12-15)

`make dqn-ciegos` entrena ambos agentes sin observarse nunca: features
solo propias para los dos (posición normalizada, fase t%10 sin/cos,
acción previa one-hot; 9 features), mismo DQN y protocolo alternado de
`dqn.py` (1,200,000 pasos/semilla, 10 semillas, evaluación voraz de
1,000 partidas con posiciones iniciales comunes). Logs TensorBoard en
`runs/dqn-ciegos-semilla<N>/`, checkpoints en
`checkpoints/dqn-ciegos-semilla<N>.pt`. Corrida completa: 10 min 12 s.
El control de barrido es serpiente predeterminada sin persecución
(también es ciego).

Resultados (mediana [IQR], rango, sd entre semillas):

| Condición | Captura | Espera princesa | Celdas únicas princesa/monstruo |
|---|---|---|---|
| DQN totalmente ciegos | 15.4% [6.7, 25.9], rango 3.9–68.4, sd 20.5 | 25.2% [14.4, 77.2], rango 0.2–95.8, sd 36.6 | 8.9 / 14.2 |
| DQN visión local radio 2 | 0.0% en las 10 semillas | 50.2% [16.3, 80.9], rango 0.0–90.1, sd 34.3 | — / 8.6 |

Controles contra la princesa ciega: barrido 1x captura mediana 47.5%
(rango 33.4–84.7), 1.5x 79.6%, 2x 85.1% (rango 51.4–100.0). Princesa
aleatoria contra el monstruo ciego aprendido: captura mediana 28.8%
(rango 21.0–35.6). Lectura: la familia sobrevive en dispersión (espera
0.2–95.8%), pero ya no es inatrapable: sin visión local la captura deja
de ser cero en todas las semillas y el barrido a igual velocidad la
castiga (47.5% vs 2.1% con radio 2). La visión local era la que
sostenía el cero.

Videos: `videos/equilibrios-ciegos.gif/.mp4` (mosaico 2x5 con iconos,
sin rombo de visión; en la partida mostrada caen 5 de 10) y
`videos/antes-despues-ciegos.gif/.mp4` (3 semillas en filas: izquierda
redes sin entrenar con epsilon 0.9, derecha entrenadas voraces desde
checkpoints, sincronizados, sin rombo de visión; regenerable con
`make antes-despues-ciegos` sin reentrenar. Antes espera en la partida
mostrada 27/18/23% y las tres sobreviven; después 0/73/18%, con la
semilla 2 capturada en el turno 22). Figura:
`figuras/ciegos-comparacion.png` con `make figuras-ciegos`.
> Nota: las figuras (`.png`) y los videos (`.mp4`) son binarios y se guardan
> como base64 (`.png.b64`, `.mp4.b64`) para poder versionarlos en el repo.
> Para recuperarlos: `make decode-assets`.
