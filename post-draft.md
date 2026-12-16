# La princesa que aprendió a esperar: Deep Q Learning en un cuarto oscuro

**TL;DR:** Con Deep Q Learning y ceguera total, la princesa aprendió a esperar como manda Shmuel Gal, pero no apareció una sola: apareció una familia entera, y no todas sobreviven.

Un monstruo, una princesa, un cuarto oscuro, y un problema que tardó 14 años en resolverse.

La primera vez que vi este problema fue en una presentación de un estudiante, en un congreso durante mi licenciatura. Nunca se me salió de la cabeza. En 1965, Rufus Isaacs planteó el juego. En 1979, Shmuel Gal demostró la estrategia óptima de la princesa: esconderse y esperar. Lo chistoso es que es un problema donde los dos son ciegos.

¿Y si nadie le cuenta la teoría a nadie? ¿Dos agentes de Deep Q Learning llegan solos a la misma conclusión?

## El juego

El problema clásico es continuo: princesa y monstruo en un cuarto oscuro, ambos conocen su forma, ninguno ve al otro, y el pago es el tiempo de captura. Lo discretizamos para entrenar agentes, y conviene decir cómo: cada regla que cambiamos es decisión nuestra, no de Isaacs:

- Cuadrícula de 10x10. Cada turno la princesa mueve primero y el monstruo responde: celda vecina o quedarse quieto.
- Cuarto oscuro, en serio: **ninguno observa al otro en ningún momento**. Cada quien sabe dónde está él y conoce la forma del cuarto, y nada más.
- Captura si comparten celda tras un movimiento. Si la princesa sobrevive 60 turnos, gana.
- Sin metas ni tesoros: el pago es el tiempo de captura, como en el clásico.
- Recompensas: princesa +1 por turno viva, -10 si la capturan, +10 si sobrevive los 60 turnos. El monstruo, el espejo.

Alcance honesto: no es el original, es una cuadrícula 10x10 con horizonte de 60 turnos. Se conserva lo esencial: los dos ciegos. Dos capas, sin confundirlas: primero la fiel, ceguera total; después una extensión nuestra, visión local a distancia 2 o menos, que no está en Isaacs ni en Gal y cambia el resultado más de lo esperado.

Gal: lugar al azar, quedarse quieta un tiempo ni muy corto ni muy largo, repetir. El monstruo: subdividir el cuarto en rectángulos angostos y barrerlos. Guarden eso: es lo que veremos emerger, o no.

## Deep Q Learning en vez de tabla

Qué es Reinforcement Learning y la intuición de Bellman ya lo contamos en el post del dinosaurio de Chrome. Lo nuevo es el algoritmo: Deep Q Learning, DQN.

¿Por qué DQN y no una tabla? En la extensión con visión local la tabla cabe: 1,400 situaciones por agente. Ya la entrenamos como línea base y funciona muy bien. Pero a ciegas el mismo estado propio esconde decenas de mundos posibles, y la tabla no comparte nada entre celdas vecinas.

DQN aproxima el valor de cada acción con una red neuronal, desde unas cuantas features. A ciegas son solo memoria de sus propios actos: posición, reloj interno, acción anterior. Nada del otro. La estrategia expresable es una distribución sobre dónde estar y cuánto esperar: el juego de Gal. Y generaliza entre posiciones parecidas. ¿Ayuda, estorba, o cambia la familia que aparece?

Tres piezas lo estabilizan: el replay buffer, que entrena con jugadas pasadas al azar; la red objetivo, copia congelada que fija el blanco por ratos; y la exploración epsilon-greedy, que empieza casi al azar y va bajando.

## Qué se implementó

Todo en Python, entorno vectorizado con 256 partidas en paralelo:

- **Agentes:** una red chica por agente, dos capas de 128 neuronas. Recibe dónde está y qué hora es en su reloj interno; devuelve qué tan buena le parece cada jugada.
- **Memoria de partidas:** guardamos las últimas 120,000 jugadas de cada agente y repasamos lotes al azar. Es el replay: entrenar solo con la partida en curso es estudiar solo el último examen, y una captura rara no debe olvidarse al terminar la partida.
- **Red objetivo:** copia congelada de la red, actualizada cada 500 pasos. Sin ella, la red persigue su propia sombra; con ella, el blanco se mueve despacio.
- **Protocolo:** si ambos aprenden a la vez, cada uno persigue un oponente que cambia. Alternamos rondas: uno aprende contra el otro congelado, como entrenar contra una foto del rival. Total: 1,200,000 pasos por semilla, diez semillas por condición. Con una sola corrida, cualquier conclusión sería anécdota.
- **Evaluación:** 1,000 partidas sin explorar, eligiendo siempre lo que cree mejor, mismas posiciones iniciales para todas las semillas.
- **Controles:** una princesa aleatoria y un monstruo de barrido que recorre la cuadrícula en serpiente con ruta fija. A ciegas ese barrido no persigue, también es ciego: solo sigue su ruta. Lo probamos además a 1.5 y 2 veces la velocidad de la princesa.

Todo quedó registrado en TensorBoard (loss, average reward, captura y espera en evaluación periódica); los logs están en el repo, `make tensorboard`.

## A ciegas: una familia, pero no inatrapable

Con ceguera total, **la captura tuvo mediana de 15.4%** en 10 semillas (intercuartílico 6.7% a 25.9%, rango 3.9% a 68.4%). La princesa **esperó una mediana del 25.2% de los turnos** (rango 0.2% a 95.8%, desviación 36.6).

La familia sigue ahí: una princesa espera el 95.8%, casi la estrategia pura de Gal; otra no espera prácticamente nunca (0.2%); y todo lo de en medio. La espera es la firma de cada estrategia, no una constante universal.

Pero ya no son inatrapables: la que más espera es capturada el 26.7%; la que menos, el 12.3%; la mejor semilla, solo 3.9% esperando el 13.8%. Sin ver venir al monstruo, esperar es quedarse a que te encuentren y moverse es caminar hacia él sin saberlo. Ninguna paciencia sale gratis sin poder reaccionar.

Los controles lo confirman. La princesa aleatoria es capturada una mediana del 28.8%: la aprendida juega mejor que el azar, pero no por tanto como quisiéramos. Contra el barrido a igual velocidad, la captura sube a mediana de **47.5%** (rango 33.4% a 84.7%); a 1.5x, 79.6%; a 2x, 85.1%. Sin visión no hay huida posible: la única defensa es que tu patrón y la ruta del barrido no se crucen, y eso es suerte de la semilla.

Así se ven las diez princesas ciegas, misma partida, distinta semilla:

![Diez equilibrios totalmente ciegos](videos/equilibria-blind.mp4)

*Video. Diez semillas, mismas posiciones iniciales, nadie ve a nadie. En la partida mostrada caen cinco de diez: unas esperan en un rincón, otras recorren patrones largos; el monstruo busca a ciegas en todas.*

Y el antes y después de entrenar, tres semillas, misma partida:

![Antes y después de entrenar, totalmente ciegos](videos/before-after-blind.mp4)

*Video. Ceguera total. Antes las tres sobreviven esperando 27%, 18% y 23% — ojo, el monstruo sin entrenar también es malo buscando, y una partida suelta no prueba nada. Después ya hay firma: una no espera nunca y sobrevive, otra espera 73% y aun así cae en el turno 22, la tercera espera 18% y sobrevive. Entrenar a ciegas no produce una princesa inatrapable; produce patrones.*

## La extensión: ¿y si ven de cerca?

Aquí la historia se corrige. Con visión local de radio 2, **la captura fue 0.0% en las 10 semillas** y la espera mediana, 50.2% (rango 0.0% a 90.1%). La familia también aparece, más ancha que en la tabla de línea base (captura mediana 0.1%, espera de 33.9% a 74.6%). Con memoria del monstruo —reloj interno y acción anterior— la captura siguió en 0.0% y la espera mediana bajó a 34.1%.

![Visión local contra ceguera total](figures/blind-comparison.png)

*Figura. Captura y espera por semilla: visión local radio 2 contra ceguera total. La espera es una nube en ambos casos; la captura solo vive pegada a cero cuando la princesa ve venir al monstruo.*

El cero era, en buena parte, un regalo de la extensión: ver al monstruo a distancia 2 alcanza para no dejarse atrapar; sin esa vista, la misma familia paga entre 3.9% y 68.4% de captura. Contra el barrido a igual velocidad: visión local 2.1%, ciegas 47.5%. Lo que se sostiene en ambas capas es la velocidad: barrido a 1.5x o 2x captura 100% con visión local, y 79.6% y 85.1% de mediana a ciegas. Es la palanca que mata.

Antes y después en la extensión, con memoria:

![Antes y después de entrenar](videos/before-after-dqn.mp4)

*Video. Tres semillas, visión local y monstruo con memoria. Antes, sin rumbo; después se asoma la familia: dos princesas esperan 93% y 88%, la tercera no espera nunca. Las tres sobreviven también antes: una partida suelta no prueba nada.*

El entrenamiento de la extensión, semilla 1 con memoria:

![Loss, average reward y evaluación durante el entrenamiento DQN](figures/dqn-loss-reward.png)

*Figura. Loss Huber, average reward y evaluación voraz, desde TensorBoard. El reward de la princesa sube de unos 14 a 69 por episodio, el máximo posible; el del monstruo cae en espejo, suma cero. Los dientes de sierra son las rondas alternadas. La captura en evaluación se queda en cero: justo lo que la ceguera total ya no permite.*

¿Y la varianza? Intentamos apretarla en la versión tabular con visión local: best-response alternado, fictitious play, selección por controles fijos y ventaja de PPO normalizada por grupo, estilo GRPO. Ninguna la apretó. Con DQN a ciegas la dispersión es mayor, desviación 36.6 en la espera. No parece ruido pulible: hay muchos equilibrios con esperas muy distintas, y a ciegas también con capturas muy distintas.

Dos honestidades. Captura de 15.4% no significa que Gal esté mal: es este monstruo, en cuadrícula 10x10 y horizonte de 60 turnos, encontrando a esta princesa con esa frecuencia; el continuo de Isaacs no tiene celdas ni horizonte. Y nuestras princesas no eligen lugar al azar como manda Gal: juegan una política determinista, en principio predecible. Que aun así la captura mediana sea 15.4% dice algo del juego, pero no es la estrategia clásica tal cual.

## ¿Y los demás algoritmos?

En la extensión con visión local: la tabla dio captura de 0.1% y espera de 43.2% (comparación original, tres semillas); PPO, captura 9.6% y espera 35.8%; SAC discreto, 8.2% y 26.4%; DQN con memoria, 0.0% y espera mediana 34.1% en diez semillas. Ojo: PPO y SAC entrenaron en simultáneo y evalúan muestreando la política; DQN y la tabla usaron best-response alternado y evaluación voraz. No es una carrera pareja, es el mapa de lo que cada método encontró.

![Tabla, DQN, PPO y SAC](figures/dqn-algorithms.png)

*Figura. Captura y espera por algoritmo, visión local. DQN se pega a la tabla en captura, queda entre PPO y SAC en espera, y su dispersión entre semillas es la más ancha.*

SAC premia la entropía: le paga al agente por no volverse predecible. ¿No es eso lo de Gal? No: su princesa esperó solo el 26.4%, menos que tabla, PPO y DQN. La entropía se expresa moviéndose al azar, no quedándose quieta. Impredecible y paciente son cosas distintas; el bono compra la primera, no la segunda.

## Conclusión

Lleva 60 años en los libros y todavía se deja jugar. Dos agentes sin teoría de juegos, solo recompensas y castigos, redescubren que la princesa debe esperar, y también el límite: a ciegas, como manda el original, esperar no basta para ser inatrapable. La visión local era la que sostenía el cero. Y en ambas capas, la velocidad decide. Gal encontró una princesa; el aprendizaje muestra que hay muchas, y que el azar de los primeros encuentros decide cuál aparece.

El código completo —entorno, DQN a ciegas y con visión local, tabla de línea base, controles, videos y figuras— está en el repo del proyecto. Todo se corre con `make`.

¿Ustedes qué harían en el cuarto oscuro, correr o esperar?

**Referencias**

Isaacs, R. (1965). *Differential Games: A Mathematical Theory with Applications to Warfare and Pursuit, Control and Optimization*. John Wiley & Sons. — Aquí nace el problema.

Gal, S. (1979). Search games with mobile and immobile hider. *SIAM Journal on Control and Optimization*, 17(1), 99–122. — La solución clásica: la princesa espera, el monstruo subdivide y barre.

Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533. — DQN: replay buffer y red objetivo.

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). The MIT Press. — Bellman, Q-learning y todo lo demás.
