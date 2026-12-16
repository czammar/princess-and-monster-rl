# La princesa que aprendió a esperar: Deep Q Learning en un cuarto oscuro

**TL;DR:** Con Deep Q Learning y ceguera total, la princesa aprendió a esperar como manda Shmuel Gal, pero no apareció una sola: apareció una familia entera, y no todas sobreviven.

Un monstruo, una princesa, un cuarto oscuro. Y un problema que tardó 14 años en resolverse.

La primera vez que vi este problema fue en una presentación de un estudiante, en un congreso, cuando estaba en la licenciatura. Nunca se me salió de la cabeza. Rufus Isaacs lo planteó en 1965. Shmuel Gal lo resolvió en 1979: la princesa tiene que esconderse y esperar. Lo chistoso es que es un problema donde los dos son ciegos. Y ojo con esto: aquí nadie les programa la estrategia. La princesa aprende a esconderse y el monstruo aprende a buscar, los dos jugando contra el otro. Por eso, conforme entrenan, se ven los comportamientos mejorar: ella se esconde mejor, él caza mejor, y cada uno obliga al otro a afinar lo suyo.

¿Qué pasa si nadie le cuenta la teoría a nadie? ¿Dos agentes de Deep Q Learning llegan solos a la misma conclusión?

## El juego

El problema clásico es continuo: una princesa y un monstruo están en un cuarto totalmente oscuro. Los dos conocen la forma del cuarto, pero ninguno puede ver al otro. El monstruo gana si la atrapa; la princesa, si tarda lo más posible en ser atrapada.

Para entrenar agentes lo discretizamos. Cada regla que cambiamos es decisión nuestra, no de Isaacs:

- Cuadrícula de 10x10. En cada turno la princesa mueve primero y el monstruo responde. Cada quien se mueve a una celda vecina o se queda quieto.
- Cuarto oscuro, en serio: **ninguno observa al otro en ningún momento**. Cada quien sabe dónde está y conoce la forma del cuarto. Nada más.
- Hay captura si comparten celda después de un movimiento. Si la princesa sobrevive 60 turnos, gana.
- Sin metas ni tesoros. Solo importa cuánto tarda el monstruo en atraparla, como en el problema clásico.
- Recompensas: la princesa recibe +1 por turno viva, -10 si la capturan y +10 si sobrevive los 60 turnos. El monstruo, el espejo.

Alcance, para no vender humo: no es el original, es una cuadrícula 10x10 con horizonte de 60 turnos. Lo esencial se conserva: los dos ciegos. Dos capas, sin confundirlas: primero la fiel, ceguera total; después una extensión nuestra, visión local a distancia 2 o menos, que no está en Isaacs ni en Gal y cambia el resultado más de lo esperado.

Gal: lugar al azar, quedarse quieta un tiempo ni muy corto ni muy largo, repetir. El monstruo: partir el cuarto en rectángulos angostos y barrerlos. Guarden eso: es lo que veremos aparecer. O no.

## Deep Q Learning en vez de tabla

Qué es Reinforcement Learning y la intuición de Bellman ya lo contamos en el post del dinosaurio de Chrome. Aquí lo nuevo es el algoritmo: Deep Q Learning, DQN.

Vamos por partes. En cada turno, cada agente está en una situación: dónde está parado y qué sabe en ese momento. Y tiene cinco acciones posibles: quedarse quieto, arriba, abajo, izquierda o derecha.

La pregunta que el agente se hace en cada turno es simple: de estas cinco acciones, ¿cuál me conviene más? Para responderla necesita un número por acción, una calificación de qué tan buena es. A esa calificación se le llama valor Q. Si quedarse quieto tiene Q alto y moverse a la izquierda tiene Q bajo, se queda quieto.

¿De dónde sale ese número? De la experiencia. Cada vez que el agente actúa, el juego le responde: sobrevivió un turno más, o lo atraparon, o atrapó. Con eso corrige su calificación: si la acción salió mejor de lo que esperaba, sube su Q; si salió peor, lo baja. Después de miles de partidas, las calificaciones se acomodan y el agente empieza a elegir bien casi siempre. Eso es Q Learning.

La forma clásica de guardar esos números es una tabla: una fila por situación, una columna por acción, y en cada celda su valor Q. Funciona mientras las situaciones quepan en una tabla.

DQN cambia solo el mueble donde se guardan los números. En vez de tabla, una red neuronal: recibe la situación y devuelve los cinco valores Q, uno por acción. La red aprende igual, corrigiéndose con lo que pasa en el juego, pero no memoriza situación por situación: aprende patrones. Si quedarse quieto en una esquina es bueno, la red sospecha que en la esquina vecina también, sin haberlo probado ahí. De ahí el nombre: Deep Q Learning, Q Learning con una red profunda.

¿Por qué DQN y no una tabla? En la extensión con visión local la tabla cabe: 1,400 situaciones por agente. Ya la entrenamos como línea base y funciona muy bien. El problema es a ciegas. Ahí el mismo estado propio esconde decenas de mundos posibles, con el monstruo en cualquier parte, y la tabla no comparte nada entre celdas vecinas.

DQN aproxima el valor de cada acción con una red neuronal, desde unas cuantas features. A ciegas son solo memoria de sus propios actos: posición, reloj interno, acción anterior. Nada del otro. La estrategia expresable es una distribución sobre dónde estar y cuánto esperar: el juego de Gal. Y generaliza entre posiciones parecidas. ¿Ayuda, estorba, o cambia la familia que aparece?

Tres piezas hacen que entrene sin desarmarse.

La primera es el replay buffer: una memoria donde se guardan las jugadas pasadas. En vez de aprender solo de la partida que se está jugando, la red repasa jugadas viejas tomadas al azar, como estudiar con exámenes anteriores y no solo con el último.

La segunda es la red objetivo. Para aprender, la red necesita saber si su calificación de una acción estuvo bien o mal. Esa respuesta la calcula comparando con lo que ella misma cree que vale la siguiente situación. El problema es que la red cambia en cada paso de aprendizaje, así que la respuesta correcta también cambia a cada rato. Es como estudiar con una clave de respuestas que se reescribe mientras contestas: nunca sabes si vas bien.

La solución es tener dos redes. Una es la que aprende y cambia todo el tiempo. La otra, la red objetivo, es una copia que se queda quieta y solo se actualiza de vez en cuando. La clave de respuestas se queda fija por ratos, la red puede aprender contra algo estable, y cuando ya avanzó, la copia se pone al día.

La tercera es la exploración epsilon-greedy. Si el agente siempre hace lo que cree mejor, nunca descubre que otra acción era todavía mejor. Entonces, de vez en cuando, actúa al azar a propósito. Al principio lo hace casi siempre, porque no sabe nada; conforme aprende, el azar baja y cada vez juega más en serio. A esa probabilidad de actuar al azar se le llama epsilon.

## Qué se implementó

Todo en Python, con el entorno vectorizado para jugar 256 partidas en paralelo:

- **Agentes:** una red chica por agente, dos capas de 128 neuronas. Recibe dónde está y su reloj interno; devuelve qué tan buena le parece cada jugada.
- **Memoria de partidas:** guardamos las últimas 120,000 jugadas y repasamos lotes al azar. Entrenar solo con la partida en curso es estudiar solo el último examen; una captura rara no debe olvidarse al terminar la partida.
- **Red objetivo:** una copia congelada de la red que se actualiza cada 500 pasos. Sin ella la clave de respuestas cambia a cada paso; con ella se queda fija por ratos.
- **Dos agentes, no uno:** cada quien tiene su propia red y aprende su propia estrategia. La princesa no sabe que debe esperar y el monstruo no sabe que debe barrer; si eso aparece, apareció jugando.
- **Protocolo:** si ambos aprenden a la vez, cada uno persigue un oponente que cambia. Alternamos rondas: uno aprende contra el otro congelado, como entrenar contra una foto del rival. Total: 1,200,000 pasos por semilla, diez semillas por condición. Con una sola corrida, cualquier conclusión sería anécdota.
- **Evaluación:** 1,000 partidas sin explorar, eligiendo siempre lo que cree mejor, mismas posiciones iniciales para todas las semillas.
- **Controles:** una princesa aleatoria y un monstruo de barrido que recorre la cuadrícula en serpiente con ruta fija. A ciegas no persigue, también es ciego: solo sigue su ruta. Lo probamos además a 1.5 y 2 veces la velocidad de la princesa.

Todo quedó registrado en TensorBoard (loss, average reward, captura y espera en evaluación periódica); los logs están en el repo, `make tensorboard`.

## A ciegas: una familia, pero no inatrapable

Los números van en una tabla, porque en prosa se pierde uno. Diez semillas por condición, salvo donde se indica:

| Condición | Captura mediana (rango) | Espera mediana (rango) | Controles |
|---|---|---|---|
| DQN, ceguera total | 15.4% (3.9% a 68.4%; intercuartílico 6.7% a 25.9%) | 25.2% (0.2% a 95.8%; desviación 36.6) | Princesa aleatoria: 28.8%. Barrido: 47.5% (33.4% a 84.7%); a 1.5x, 79.6%; a 2x, 85.1% |
| DQN, visión local radio 2 | 0.0% en las 10 semillas | 50.2% (0.0% a 90.1%) | Barrido: 2.1%; a 1.5x o 2x, 100% |
| DQN, visión local + memoria del monstruo | 0.0% en las 10 semillas | 34.1% | — |
| Tabla, visión local (línea base) | 0.1% | 33.9% a 74.6% | — |

La familia sigue ahí: princesas que casi no esperan, otras que esperan casi siempre, y todo lo de en medio. La espera es la firma de cada estrategia, no una constante universal. Ni los extremos se salvan a ciegas: la que más espera es capturada el 26.7%; la que menos, el 12.3%; la mejor semilla, solo 3.9% esperando el 13.8%. Sin ver venir al monstruo, esperar es quedarse a que te encuentren y moverse es caminar hacia él sin saberlo.

Los controles dicen dos cosas. La princesa aprendida juega mejor que el azar, pero no por tanto como quisiéramos. Y contra el barrido no hay huida posible a ciegas: la única defensa es que tu patrón y su ruta no se crucen, y eso es suerte de la semilla. La velocidad es la palanca que mata, en ambas capas.

Así se ven las diez princesas ciegas, misma partida, distinta semilla:

![Diez equilibrios totalmente ciegos](videos/equilibria-blind.mp4)

*Video. Diez semillas, mismas posiciones iniciales, nadie ve a nadie. En la partida mostrada caen cinco de diez: unas esperan en un rincón, otras recorren patrones largos; el monstruo busca a ciegas en todas.*

Y el antes y después de entrenar, tres semillas, misma partida:

![Antes y después de entrenar, totalmente ciegos](videos/before-after-blind.mp4)

*Video. Ceguera total. Antes las tres sobreviven esperando 27%, 18% y 23% — ojo, el monstruo sin entrenar también es malo buscando, y una partida suelta no prueba nada. Después ya hay firma: una no espera nunca y sobrevive, otra espera 73% y aun así cae en el turno 22, la tercera espera 18% y sobrevive. Entrenar a ciegas no produce una princesa inatrapable; produce patrones.*

## La extensión: ¿y si ven de cerca?

Aquí la historia se corrige: con visión local la captura desaparece en todas las semillas, con o sin memoria del monstruo, y la familia de esperas se ensancha respecto a la tabla de línea base (tabla de arriba).

![Visión local contra ceguera total](figures/blind-comparison.png)

*Figura. Captura y espera por semilla: visión local radio 2 contra ceguera total. La espera es una nube en ambos casos; la captura solo vive pegada a cero cuando la princesa ve venir al monstruo.*

El cero era, en buena parte, un regalo de la extensión: ver al monstruo a distancia 2 alcanza para no dejarse atrapar a igual velocidad. Sin esa vista, la misma familia paga captura, y contra el barrido la diferencia es brutal. Lo que se sostiene en ambas capas es la velocidad.

Antes y después en la extensión, con memoria:

![Antes y después de entrenar](videos/before-after-dqn.mp4)

*Video. Tres semillas, visión local y monstruo con memoria. Antes, sin rumbo; después se asoma la familia: dos princesas esperan 93% y 88%, la tercera no espera nunca. Las tres sobreviven también antes: una partida suelta no prueba nada.*

Y el entrenamiento de la extensión, semilla 1 con memoria:

![Loss, average reward y evaluación durante el entrenamiento DQN](figures/dqn-loss-reward.png)

*Figura. Loss Huber, average reward y evaluación voraz, desde TensorBoard. El reward de la princesa sube de unos 14 a 69 por episodio, el máximo posible; el del monstruo cae en espejo, suma cero. Los dientes de sierra son las rondas alternadas. La captura en evaluación se queda en cero: justo lo que la ceguera total ya no permite.*

¿Y la varianza? Intentamos apretarla de varias maneras y ninguna funcionó. Con DQN a ciegas la dispersión es mayor todavía. No parece ruido pulible: hay muchos equilibrios con esperas muy distintas, y a ciegas también con capturas muy distintas.

Dos honestidades. La captura a ciegas no significa que Gal esté mal: es este monstruo, en cuadrícula 10x10 y horizonte de 60 turnos, encontrando a esta princesa con esa frecuencia; el continuo de Isaacs no tiene celdas ni horizonte. Y nuestras princesas no eligen lugar al azar como manda Gal: juegan una política determinista, en principio predecible. Que aun así la captura sea baja dice algo del juego, pero no es la estrategia clásica tal cual.

## Conclusión

Lleva 60 años en los libros y todavía se deja jugar. Dos agentes sin teoría de juegos, solo recompensas y castigos, redescubren que la princesa debe esperar, y también el límite: a ciegas, como manda el original, esperar no basta para ser inatrapable. La visión local era la que sostenía el cero. Y en ambas capas, la velocidad decide. Gal encontró una princesa; el aprendizaje muestra que hay muchas, y que el azar de los primeros encuentros decide cuál aparece.

El código completo —entorno, DQN a ciegas y con visión local, tabla de línea base, controles, videos y figuras— está en el repo del proyecto. Todo se corre con `make`.

¿Ustedes qué harían en el cuarto oscuro, correr o esperar?

**Referencias**

Isaacs, R. (1965). *Differential Games: A Mathematical Theory with Applications to Warfare and Pursuit, Control and Optimization*. John Wiley & Sons. — Aquí nace el problema.

Gal, S. (1979). Search games with mobile and immobile hider. *SIAM Journal on Control and Optimization*, 17(1), 99–122. — La solución clásica: la princesa espera, el monstruo subdivide y barre.

Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533. — DQN: replay buffer y red objetivo.

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). The MIT Press. — Bellman, Q-learning y todo lo demás.
