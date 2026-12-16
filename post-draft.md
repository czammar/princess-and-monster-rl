# La princesa que aprendió a esperar: Deep Q Learning en un cuarto oscuro

**TL;DR:** Con Deep Q Learning y ceguera total, la princesa aprendió a esperar como manda Shmuel Gal, pero no apareció una sola, apareció una familia entera, y no todas sobreviven.

Una princesa y un monstruo están en un cuarto totalmente oscuro. Los dos conocen la forma del cuarto, pero ninguno puede ver al otro. El monstruo gana si la atrapa; la princesa, si tarda lo más posible en ser atrapada. Y es un problema que tardó 14 años en resolverse.

La primera vez que vi este problema fue en una presentación de un estudiante, en un congreso, cuando estaba en la licenciatura. Nunca se me salió de la cabeza. Rufus Isaacs lo planteó en 1965. Shmuel Gal lo resolvió en 1979 y su respuesta fue que la princesa tiene que esconderse y esperar. Lo chistoso es que es un problema donde los dos son ciegos. Aquí nadie les programa la estrategia. La princesa aprende a esconderse y el monstruo aprende a buscar, los dos jugando contra el otro. Conforme entrenan se nota que ella se esconde mejor, él caza mejor. Cada uno obliga al otro a afinar lo suyo.

¿Qué pasa si nadie le cuenta la teoría a nadie? ¿Dos agentes de Deep Q Learning llegan solos a la misma conclusión?

## El juego

El problema clásico es continuo, sin celdas ni turnos.

Para entrenar agentes lo discretizamos. Cada regla que cambiamos es decisión nuestra, no de Isaacs.

- Cuadrícula de 10x10. En cada turno la princesa mueve primero y el monstruo responde. Cada quien se mueve a una celda vecina o se queda quieto.
- Cuarto oscuro, en serio. **Ninguno observa al otro en ningún momento**. Cada quien sabe dónde está y conoce la forma del cuarto. Nada más.
- Hay captura si comparten celda después de un movimiento. Si la princesa sobrevive 60 turnos, gana.
- Sin metas ni tesoros. Solo importa cuánto tarda el monstruo en atraparla, como en el problema clásico.
- La princesa recibe +1 por turno viva, -10 si la capturan y +10 si sobrevive los 60 turnos. El monstruo, el espejo.

Ojo, no es el original, es una cuadrícula 10x10 con horizonte de 60 turnos. Lo que se conserva es que los dos son ciegos. Y hay dos capas. Primero la fiel, ceguera total. Después una extensión nuestra, visión local a distancia 2 o menos. Esa no está en Isaacs ni en Gal, y cambia el resultado más de lo que esperábamos.

La princesa de Gal elige un lugar al azar, se queda quieta un tiempo ni muy corto ni muy largo y repite. El monstruo parte el cuarto en rectángulos angostos y los barre uno por uno. Guarden eso.

## Deep Q Learning en vez de tabla

Qué es Reinforcement Learning y la intuición de Bellman ya lo contamos en el post del dinosaurio de Chrome. Aquí lo nuevo es el algoritmo, Deep Q Learning o DQN.

Vamos por partes. En cada turno, cada agente está en una situación, que es dónde está parado y qué sabe en ese momento. Y tiene cinco acciones posibles, quedarse quieto, arriba, abajo, izquierda o derecha.

En cada turno el agente se pregunta cuál de las cinco acciones le conviene más. Para responderla necesita un número por acción, una calificación de qué tan buena es. A esa calificación se le llama valor Q. Si quedarse quieto tiene Q alto y moverse a la izquierda tiene Q bajo, se queda quieto.

¿De dónde sale ese número? De la experiencia. Cada vez que el agente actúa, el juego le responde si sobrevivió un turno más, o lo atraparon, o atrapó. Con eso corrige su calificación según cómo salió. Si la acción salió mejor de lo que esperaba, sube su Q; si salió peor, lo baja. Después de miles de partidas, las calificaciones se acomodan y el agente empieza a elegir bien casi siempre. Eso es Q Learning.

La forma clásica de guardar esos números es una tabla con una fila por situación, una columna por acción, y en cada celda su valor Q. Funciona mientras las situaciones quepan en una tabla.

DQN guarda esos números en otro mueble, una red neuronal que recibe la situación y devuelve los cinco valores Q, uno por acción. La red aprende igual, corrigiéndose con lo que pasa en el juego, pero no memoriza situación por situación, aprende patrones. Si quedarse quieto en una esquina es bueno, la red sospecha que en la esquina vecina también, sin haberlo probado ahí. De ahí el nombre, Deep Q Learning, Q Learning con una red profunda.

¿Por qué DQN y no una tabla? En la extensión con visión local la tabla cabe porque hay 1,400 situaciones por agente. Esa tabla la entrenamos solo en la versión con visión local, donde cada quien ve al otro si está a distancia 2 o menos y las situaciones son pocas. Su resultado aparece en la tabla de resultados como punto de comparación. Si DQN con visión local captura casi lo mismo que la tabla, sabemos que la red aprendió tan bien como ella. Sin ese punto de comparación no sabríamos si el resultado de DQN es bueno o malo. El problema es a ciegas. Ahí el mismo estado propio esconde decenas de mundos posibles, con el monstruo en cualquier parte, y la tabla no comparte nada entre celdas vecinas.

DQN aproxima el valor de cada acción con una red neuronal, desde unas cuantas features. A ciegas son solo memoria de sus propios actos, su posición, reloj interno, acción anterior. Nada del otro. Lo que la red puede expresar es una distribución sobre dónde estar y cuánto esperar. El juego de Gal, pues. Además generaliza entre posiciones parecidas. La duda es si eso ayuda o estorba.

Para que eso entrene sin desarmarse hacen falta tres piezas.

La primera es el replay buffer, una memoria donde se guardan las jugadas pasadas. En vez de aprender solo de la partida que se está jugando, la red repasa jugadas viejas tomadas al azar, como estudiar con exámenes anteriores y no solo con el último.

La segunda es la red objetivo. Para aprender, la red necesita saber si su calificación de una acción estuvo bien o mal. Esa respuesta la calcula comparando con lo que ella misma cree que vale la siguiente situación. El problema es que la red cambia en cada paso de aprendizaje, así que la respuesta correcta también cambia a cada rato. Es como estudiar con una clave de respuestas que se reescribe mientras contestas y nunca sabes si vas bien.

La solución es tener dos redes. Una es la que aprende y cambia todo el tiempo. La otra, la red objetivo, es una copia que se queda quieta y solo se actualiza de vez en cuando. La clave de respuestas se queda fija por ratos, la red puede aprender contra algo estable, y cuando ya avanzó, la copia se pone al día.

La tercera es la exploración epsilon-greedy. Si el agente siempre hace lo que cree mejor, nunca descubre que otra acción era todavía mejor. Entonces, de vez en cuando, actúa al azar a propósito. Al principio lo hace casi siempre, porque no sabe nada; conforme aprende, el azar baja y cada vez juega más en serio. A esa probabilidad de actuar al azar se le llama epsilon.

## Qué se implementó

Todo en Python, con el entorno vectorizado para jugar 256 partidas en paralelo.

Hay dos agentes y cada uno representa a un personaje. Un agente hace de princesa y el otro hace de monstruo. No comparten red ni información. Cada uno aprende su propia estrategia jugando contra el otro.

- **La red de cada agente** es chica, de dos capas de 128 neuronas. Recibe dónde está el personaje y su reloj interno, y devuelve qué tan buena le parece cada jugada.
- **La memoria de partidas** guarda las últimas 120,000 jugadas de cada agente. Al aprender, la red repasa lotes tomados al azar de esa memoria. Entrenar solo con la partida en curso sería estudiar solo el último examen, y una captura rara se olvidaría al terminar la partida.
- **La función de pérdida es Huber.** Al principio la red se equivoca feo y esos errores grandes, con la pérdida cuadrática de siempre, dominarían todo el aprendizaje y desestabilizarían el entrenamiento. Huber castiga fuerte los errores chicos y suave los grandes, así que una captura rara no revienta la red. Es la elección del DQN original de DeepMind.
- **La red objetivo** es una copia congelada de la red de cada agente, y se actualiza cada 500 pasos. Sin ella la clave de respuestas cambiaría a cada paso. Con ella se queda fija por ratos.
- **Nadie trae la estrategia puesta.** La agente princesa no sabe que debe esperar y el agente monstruo no sabe que debe barrer el cuarto. Si esos comportamientos aparecen, aparecieron jugando.
- **El protocolo de entrenamiento** alterna rondas porque, si los dos agentes aprenden al mismo tiempo, cada uno persigue a un rival que cambia a cada rato. En una ronda aprende la princesa mientras el monstruo se queda congelado, es decir, juega con lo que ya aprendió pero no aprende nada nuevo. En la siguiente ronda se invierten los papeles y aprende el monstruo contra la princesa congelada. En total son 1,200,000 pasos por semilla y diez semillas por condición. Con una sola corrida, cualquier conclusión sería anécdota.
- **La evaluación** son 1,000 partidas sin explorar. Cada agente elige siempre lo que cree mejor y todos parten de las mismas posiciones iniciales en todas las semillas.
- **Los controles** son una princesa que se mueve al azar y un monstruo de barrido que recorre la cuadrícula en serpiente con una ruta fija. A ciegas ese monstruo no persigue a nadie porque también es ciego y solo sigue su ruta. Lo probamos además a 1.5 y 2 veces la velocidad de la princesa.

Todo quedó registrado en TensorBoard (loss, average reward, captura y espera en evaluación periódica); los logs están en el repo, `make tensorboard`.

## A ciegas: una familia, pero no inatrapable

Los números van en una tabla, porque en prosa se pierde uno. Diez semillas por condición, salvo donde se indica.

| Condición | Captura mediana (rango) | Espera mediana (rango) | Controles |
|---|---|---|---|
| DQN, ceguera total | 15.4% (3.9% a 68.4%; intercuartílico 6.7% a 25.9%) | 25.2% (0.2% a 95.8%; desviación 36.6) | Princesa aleatoria: 28.8%. Barrido: 47.5% (33.4% a 84.7%); a 1.5x, 79.6%; a 2x, 85.1% |
| DQN, visión local radio 2 | 0.0% en las 10 semillas | 50.2% (0.0% a 90.1%) | Barrido: 2.1%; a 1.5x o 2x, 100% |
| DQN, visión local + memoria del monstruo | 0.0% en las 10 semillas | 34.1% | — |
| Tabla con visión local (comparación) | 0.1% | 33.9% a 74.6% | — |

La familia sigue ahí, con princesas que casi no esperan, otras que esperan casi siempre, y todo lo de en medio. Cada estrategia tiene su espera; no hay un número universal. Ni los extremos se salvan a ciegas. La que más espera es capturada el 26.7%; la que menos, el 12.3%; la mejor semilla, solo 3.9% esperando el 13.8%. Sin ver venir al monstruo, esperar es quedarse a que te encuentren y moverse es caminar hacia él sin saberlo.

La princesa aprendida juega mejor que el azar, aunque no por tanto como quisiéramos. Contra el barrido, a ciegas, no hay huida porque o tu patrón no se cruza con su ruta, o caes. Eso ya es suerte de la semilla. Y la velocidad mata en las dos capas.

Así se ven las diez princesas ciegas, en la misma partida y con distinta semilla.

![Diez equilibrios totalmente ciegos](videos/equilibria-blind.mp4)

*Video. Diez semillas, mismas posiciones iniciales, nadie ve a nadie. En la partida mostrada caen cinco de diez. Unas esperan en un rincón, otras recorren patrones largos; el monstruo busca a ciegas en todas.*

Y este es el antes y después de entrenar, con tres semillas en la misma partida.

![Antes y después de entrenar, totalmente ciegos](videos/before-after-blind.mp4)

*Video. Ceguera total. Antes las tres sobreviven esperando 27%, 18% y 23% — ojo, el monstruo sin entrenar también es malo buscando, y una partida suelta no prueba nada. Después ya hay firma, porque una no espera nunca y sobrevive, otra espera 73% y aun así cae en el turno 22, la tercera espera 18% y sobrevive. Entrenar a ciegas no produce una princesa inatrapable; produce patrones.*

## La extensión: ¿y si ven de cerca?

Con visión local la captura desaparece en todas las semillas, con o sin memoria del monstruo. La familia de esperas, además, se ensancha respecto a la tabla de comparación.

![Visión local contra ceguera total](figures/blind-comparison.png)

*Figura. Captura y espera por semilla, con visión local radio 2 contra ceguera total. La espera es una nube en ambos casos; la captura solo vive pegada a cero cuando la princesa ve venir al monstruo.*

Ese cero era en buena parte un regalo de la extensión. Ver al monstruo a distancia 2 alcanza para no dejarse atrapar a igual velocidad. Sin esa vista la misma familia paga captura. Lo que no cambia entre capas es la velocidad.

Este es el antes y después en la extensión, con memoria.

![Antes y después de entrenar](videos/before-after-dqn.mp4)

*Video. Tres semillas, visión local y monstruo con memoria. Antes, sin rumbo; después se asoma la familia y dos princesas esperan 93% y 88%, la tercera no espera nunca. Las tres sobreviven también antes, aunque una partida suelta no prueba nada.*

Y así se vio el entrenamiento de la extensión en la semilla 1 con memoria.

![Loss, average reward y evaluación durante el entrenamiento DQN](figures/dqn-loss-reward.png)

*Figura. Loss Huber, average reward y evaluación voraz, desde TensorBoard. El reward de la princesa sube de unos 14 a 69 por episodio, el máximo posible; el del monstruo cae en espejo, suma cero. Los dientes de sierra son las rondas alternadas. La captura en evaluación se queda en cero, justo lo que la ceguera total ya no permite.*

La varianza intentamos apretarla de varias maneras. Ninguna funcionó, y a ciegas la dispersión es mayor todavía. No creo que sea ruido que se pueda pulir. Hay muchos equilibrios, con esperas muy distintas y, a ciegas, capturas también muy distintas.

Dos cosas, para ser honestos. Que a ciegas haya captura no significa que Gal esté mal. Es este monstruo, en cuadrícula 10x10 y horizonte de 60 turnos, encontrando a esta princesa con esa frecuencia; el continuo de Isaacs no tiene celdas ni horizonte. Y nuestras princesas no eligen lugar al azar como manda Gal, porque juegan una política determinista, en principio predecible. Que aun así la captura sea baja dice algo del juego, pero no es la estrategia clásica tal cual.

## Conclusión

El problema lleva 60 años en los libros y todavía se deja jugar. Dos agentes que no saben teoría de juegos, solo recompensas y castigos, llegan a que la princesa debe esperar. También llegan al límite, porque a ciegas esperar no basta para ser inatrapable. El cero lo sostenía la visión local. Gal encontró una princesa. Aquí aparecen muchas, y cuál aparece depende del azar de los primeros encuentros.

El código completo —entorno, DQN a ciegas y con visión local, tabla de comparación, controles, videos y figuras— está en el repo del proyecto. Todo se corre con `make`.

¿Ustedes qué harían en el cuarto oscuro, correr o esperar?

**Referencias**

Isaacs, R. (1965). *Differential Games: A Mathematical Theory with Applications to Warfare and Pursuit, Control and Optimization*. John Wiley & Sons. — Aquí nace el problema.

Gal, S. (1979). Search games with mobile and immobile hider. *SIAM Journal on Control and Optimization*, 17(1), 99–122. — La solución clásica, donde la princesa espera, el monstruo subdivide y barre.

Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533. — DQN, con replay buffer y red objetivo.

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). The MIT Press. — Bellman, Q-learning y todo lo demás.
