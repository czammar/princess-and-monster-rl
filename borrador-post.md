# La princesa que aprendió a esperar: Deep Q Learning en un cuarto oscuro

**TL;DR:** Con Deep Q Learning y ceguera total, la princesa aprendió a esperar como manda Gal, pero no apareció una sola: apareció una familia entera, y no todas sobreviven.

Un monstruo + una princesa en cuarto oscuro, y un problema que tardó 14 años en resolverse.

La primera vez que vi este problema fue en una presentación de un estudiante, en un congreso durante mi licenciatura. Hace años de eso y nunca se me salió de la cabeza. En 1965, Isaacs planteó este juego. En 1979, Gal demostró la estrategia óptima de la princesa: esconderse y esperar. Lo chistoso es que es un problema donde los dos son ciegos.

La pregunta que nos hicimos ahora es otra: si nadie le cuenta la teoría a nadie, ¿dos agentes de Deep Q Learning llegan solos a la misma conclusión?

## El juego

El problema clásico es continuo: una princesa y un monstruo en un cuarto totalmente oscuro, ambos conocen la forma del cuarto, ninguno ve al otro, y el pago es el tiempo que tarda el monstruo en atraparla. Para poder entrenar agentes lo discretizamos, y conviene decir exactamente cómo, porque cada regla que cambiamos es una decisión nuestra, no de Isaacs:

- El cuarto es una cuadrícula de 10x10. En cada turno la princesa mueve primero y el monstruo responde. Moverse es ir a una celda vecina, o quedarse quieto.
- Cuarto oscuro, en serio: **ninguno de los dos observa al otro en ningún momento**. Ni de cerca ni de lejos. Cada quien sabe dónde está él y conoce la forma del cuarto, como en el problema clásico, y nada más.
- Hay captura si comparten celda después de un movimiento. Si la princesa sobrevive 60 turnos, gana la partida.
- No hay metas ni tesoros: como en el problema clásico, el pago es el tiempo de captura.
- Recompensas: la princesa gana +1 por cada turno viva, -10 si la capturan y +10 si sobrevive los 60 turnos. El monstruo gana exactamente el espejo.

Una línea de alcance, para ser honestos: esto no es el problema original tal cual, es una versión en cuadrícula 10x10 con horizonte de 60 turnos. Lo que se conserva es lo esencial: los dos ciegos, nadie sabe dónde está el otro. El experimento tiene dos capas y conviene no confundirlas: primero la versión fiel, ceguera total; después una extensión nuestra, donde cada quien ve al otro si está a distancia 2 o menos. Esa visión local no está en Isaacs ni en Gal, y como vamos a ver, cambia el resultado más de lo que esperábamos.

La estrategia de Gal para la princesa, en el problema continuo, es ir a un lugar al azar, quedarse quieta un tiempo que no sea ni muy corto ni muy largo, y repetir. La del monstruo es subdividir el cuarto en rectángulos angostos y barrerlos uno por uno. Guarden eso, porque es justo lo que vamos a ver emerger, o no.

## Deep Q Learning en vez de tabla

Qué es Reinforcement Learning y la intuición de Bellman ya lo contamos en el post del dinosaurio de Chrome; aquí no lo repetimos. Lo nuevo es el algoritmo: Deep Q Learning, DQN.

En la extensión con visión local cabría una tabla exacta: 1,400 situaciones posibles por agente, su celda y la posición del otro cuando lo ve, o "no lo veo" cuando no. Esa tabla ya la entrenamos como línea base y funciona muy bien. DQN hace otra cosa: en vez de guardar un número por situación, una red neuronal aproxima el valor de cada acción desde unas cuantas features. Y aquí viene lo importante para la ceguera total: las features de cada agente son solo memoria de sus propios actos. Su posición normalizada, un reloj interno (la fase del turno) y su acción anterior. Nada del otro: ni distancia, ni dirección, ni una bandera de "lo veo". La estrategia que la red puede expresar es, por construcción, una distribución sobre dónde estar y cuánto esperar, que es exactamente el juego de Gal.

Tres piezas hacen que eso entrene sin desarmarse. El replay buffer guarda transiciones pasadas y entrena con muestras al azar, para que la red no aprenda solo de la racha inmediata. La red objetivo es una copia congelada de la red que se actualiza cada cierto número de pasos, para que el blanco contra el que aprende no se mueva en cada actualización. Y la exploración epsilon-greedy empieza casi al azar y va bajando, para que al final cada quien juegue lo mejor que aprendió.

¿Por qué vale la pena probarlo aquí, si en la extensión la tabla cabe? Por la observabilidad parcial. Sin ver al otro, el mismo estado propio esconde decenas de mundos posibles con el monstruo en cualquier parte, y la tabla los trata sin compartir nada entre celdas vecinas. La red sí comparte: generaliza entre posiciones parecidas y puede descubrir estructura que la tabla tiene que aprender celda por celda. La pregunta es si esa generalización ayuda, estorba, o cambia la familia de princesas que aparece.

## Qué se implementó

Todo en Python, con el entorno vectorizado para jugar 256 partidas en paralelo:

- Los agentes: cada quien tiene su propia red neuronal, chica, de dos capas de 128 neuronas. La red recibe dónde está el agente y qué hora es en su reloj interno, y devuelve qué tan buena le parece cada jugada posible: quedarse quieto o moverse a una celda vecina.
- La memoria de partidas: entrenar solo con la partida que se está jugando es como estudiar únicamente el último examen. Por eso guardamos las últimas 120,000 jugadas de cada agente y en cada paso de aprendizaje repasamos un lote al azar de esa memoria. A eso se le llama replay, y sirve para que una captura rara, que pasa una vez en mil turnos, no se olvide en cuanto termina la partida.
- La red objetivo: la red aprende comparando lo que predijo contra lo que realmente pasó. Si esa comparación se hace contra ella misma mientras cambia, persigue su propia sombra. Por eso hay una copia congelada de la red que sirve de referencia y se actualiza cada 500 pasos: el blanco se mueve, pero despacio.
- El protocolo: como los dos aprenden al mismo tiempo, cada uno persigue a un oponente que cambia a cada rato. Para calmar eso alternamos: primero juegan y aprenden los dos, y después por rondas solo aprende uno contra el otro congelado, como entrenar contra una foto del rival. En total 1,200,000 pasos por semilla y diez semillas por condición, porque con una sola corrida cualquier conclusión sería anécdota.
- La evaluación: al final, cada agente juega 1,000 partidas sin explorar, eligiendo siempre lo que cree mejor, y todos parten de las mismas posiciones iniciales para que la comparación entre semillas sea justa.
- Los controles: para saber si lo aprendido vale algo, comparamos contra una princesa que se mueve al azar y contra un monstruo de barrido que recorre la cuadrícula en serpiente con una ruta fija, como quien busca las llaves cuarto por cuarto. En la versión ciega ese barrido no persigue a nadie, porque también es ciego; solo sigue su ruta. También lo probamos moviéndose 1.5 y 2 veces más rápido que la princesa.

El entrenamiento quedó registrado en TensorBoard (loss y average reward de ambos agentes, captura y espera en evaluación periódica), y los logs están en el repo para quien quiera explorarlos con `make tensorboard`.

## El resultado, a ciegas: una familia, pero no inatrapable

En la evaluación final con ceguera total, **la captura del monstruo tuvo mediana de 15.4%** en 10 semillas, con rango intercuartílico de 6.7% a 25.9% y rango total de 3.9% a 68.4%. Y la princesa **esperó una mediana del 25.2% de los turnos**, con rango de 0.2% a 95.8% y desviación de 36.6.

Las dos mitades de ese resultado importan. La familia sigue ahí: hay una princesa que espera el 95.8% de los turnos, casi la estrategia pura de Gal, otra que no espera prácticamente nunca (0.2%) y se la pasa moviéndose en patrones, y todo lo de en medio. La espera no es una constante universal; es la firma de cada estrategia. Pero ya no son inatrapables. La que más espera es capturada el 26.7% de las veces; la que menos espera, el 12.3%; la mejor semilla captura solo 3.9% esperando el 13.8%. Sin ver venir al monstruo, esperar quieta en un rincón también es quedarse a que te encuentren, y moverse a ciegas también es caminar hacia él sin saberlo. Ninguna forma de paciencia sale gratis cuando no puedes reaccionar.

Los controles lo confirman. Una princesa aleatoria contra el mismo monstruo ciego aprendido es capturada una mediana del 28.8% de las veces, así que la princesa aprendida sí juega mejor que el azar, pero no por tanto como quisiéramos. Y contra el barrido sistemático a igual velocidad, que no aprende nada y solo recorre el cuarto en serpiente, la captura sube a mediana de **47.5%**, con rango de 33.4% a 84.7%. A 1.5x velocidad el barrido captura una mediana de 79.6%, y a 2x, de 85.1%. Sin visión, la princesa no puede huir del barrido porque nunca sabe que viene: su única defensa es que su patrón y la ruta del barrido no se crucen, y eso es suerte de la semilla.

Así se ven las diez princesas totalmente ciegas, misma partida, distinta semilla de entrenamiento:

![Diez equilibrios totalmente ciegos](videos/equilibrios-ciegos.mp4)

*Video. Diez semillas, mismas posiciones iniciales, diez princesas distintas y ningún rombo de visión, porque nadie ve a nadie. En la partida mostrada caen cinco de diez. Unas esperan en un rincón, otras recorren patrones largos; el monstruo busca a ciegas en todas.*

Y así se ve el antes y el después de entrenar en esta capa totalmente ciega, tres semillas, misma partida. A la izquierda las redes recién inicializadas, jugando casi al azar; a la derecha, las mismas redes ya entrenadas y voraces. Nadie reacciona al otro en ningún panel, porque nadie lo ve.

![Antes y después de entrenar, totalmente ciegos](videos/antes-despues-ciegos.mp4)

*Video. Antes y después de entrenar, tres semillas, ceguera total y sin rombo de visión. Antes las tres princesas sobreviven esperando 27%, 18% y 23% de los turnos en la partida mostrada, ojo: el monstruo sin entrenar también es malo buscando, y una partida suelta no prueba nada. Después el comportamiento ya tiene firma: una no espera nunca y sobrevive, otra espera 73% y aun así cae en el turno 22, y la tercera espera 18% y sobrevive. Entrenar a ciegas no produce una princesa inatrapable; produce patrones.*

## La extensión: ¿y si ven de cerca?

Aquí viene la comparación que nos obligó a corregir la historia. En la extensión con visión local de radio 2, donde cada quien ve al otro solo si está cerca, **la captura fue 0.0% en las 10 semillas** y la espera mediana fue de 50.2%, con rango de 0.0% a 90.1%. La familia también aparece, y se ensancha respecto a la tabla de línea base, que dio captura mediana de 0.1% y espera de 33.9% a 74.6%. Con memoria del monstruo, un reloj interno y su acción anterior, la captura DQN siguió en 0.0% en las 10 semillas y la espera mediana bajó a 34.1%.

![Visión local contra ceguera total](figuras/ciegos-comparacion.png)

*Figura. Captura y espera por semilla, DQN con visión local radio 2 contra DQN totalmente ciegos. La espera es una nube en ambos casos; la captura solo vive pegada a cero cuando la princesa puede ver venir al monstruo.*

O sea: el cero de captura que celebrábamos era, en buena parte, un regalo de la extensión. Ver al monstruo a distancia 2 alcanza para correr a su misma velocidad y no dejarse atrapar nunca; sin esa vista, la misma familia de estrategias paga entre 3.9% y 68.4% de captura según la semilla. Y contra el barrido a igual velocidad la diferencia es brutal: con visión local captura 2.1%, a ciegas 47.5%. Lo que sí se sostiene en ambas capas es la velocidad: el barrido a 1.5x o 2x captura 100% contra la princesa con visión local, y 79.6% y 85.1% de mediana contra la ciega. La velocidad sigue siendo la palanca que mata.

Así se ve el antes y el después en la extensión con visión local y memoria, misma semilla y misma partida. A la izquierda las redes recién inicializadas, jugando casi al azar; a la derecha, las mismas redes ya entrenadas.

![Antes y después de entrenar](videos/antes-despues-dqn.mp4)

*Video. Antes y después de entrenar, tres semillas, extensión con visión local y monstruo con memoria. Antes ambos se mueven sin rumbo; después ya se asoma la familia: en la partida mostrada dos princesas esperan 93% y 88% de los turnos y la tercera no espera nunca. Las tres sobreviven también antes, ojo: una partida suelta no prueba nada, el monstruo sin entrenar también es malo buscando.*

El entrenamiento de esa extensión quedó registrado en TensorBoard, y la figura resume la semilla 1 con memoria:

![Loss, average reward y evaluación durante el entrenamiento DQN](figuras/dqn-loss-reward.png)

*Figura. Loss Huber, average reward por episodio y evaluación voraz, desde los logs de TensorBoard, extensión con visión local. El reward de la princesa sube de unos 14 a 69 por episodio, el máximo posible, y el del monstruo cae en espejo, porque el juego es de suma cero. Los dientes de sierra son las rondas alternadas: cuando a un agente le toca aprender explora y su reward cae, mientras el congelado aprovecha. La captura en evaluación se queda en cero todo el camino, que es justo lo que la ceguera total ya no permite.*

Intentamos apretar la varianza de la espera de varias maneras en la versión tabular con visión local: best-response alternado, fictitious play, selección de la política por desempeño contra controles fijos y hasta normalizar la ventaja de PPO por grupo de posiciones iniciales, al estilo GRPO. Ninguna la apretó. Con DQN y ceguera total la dispersión es todavía mayor, desviación de 36.6 en la espera. La varianza no parece ruido de entrenamiento que se pueda pulir: hay muchos equilibrios con niveles de espera muy distintos, y a ciegas además con niveles de captura muy distintos.

Dos honestidades sobre todo esto. Primera: captura baja no significa princesa óptima, y captura 15.4% tampoco significa que Gal esté mal. Significa que este monstruo, aprendiendo a la par en una cuadrícula de 10x10 con horizonte de 60 turnos, encuentra a esta princesa con esa frecuencia. El problema continuo de Isaacs no tiene horizonte ni celdas, y su valor exacto es otra historia. Segunda: nuestras princesas no eligen un lugar al azar cada vez, como manda Gal; en evaluación voraz juegan una política determinista según su posición, su reloj y su acción anterior. La aleatoriedad de Gal es parte de su estrategia, y una política determinista ciega es, en principio, predecible para un monstruo que la conozca. Que aun así la captura mediana sea 15.4% dice algo del juego, pero no es la estrategia óptima clásica emergiendo tal cual.

## ¿Y los demás algoritmos?

Vale la pena poner a DQN junto a lo que ya medimos en la extensión con visión local. La tabla dio captura de 0.1% y espera de 43.2% en la comparación original de tres semillas. PPO dio captura de 9.6% y espera de 35.8%. SAC discreto, captura de 8.2% y espera de 26.4%. DQN con memoria, captura de 0.0% y espera mediana de 34.1% en diez semillas. Ojo con la comparación: PPO y SAC entrenaron en simultáneo y su evaluación muestrea la política, mientras que DQN y la tabla usaron best-response alternado y evaluación voraz. No es una carrera perfectamente pareja; es el mapa de lo que cada método encontró en este juego.

![Tabla, DQN, PPO y SAC](figuras/dqn-algoritmos.png)

*Figura. Captura y espera por algoritmo, extensión con visión local. DQN se pega a la tabla en captura y queda entre PPO y SAC en espera, pero su dispersión entre semillas es la más ancha de todas.*

SAC merece un comentario aparte, porque su idea suena perfecta para este problema. SAC premia la entropía, es decir, le paga al agente por mantener sus opciones abiertas y no volverse predecible. ¿No es eso justo lo que hace la princesa de Gal, ser impredecible? Pues no: la princesa de SAC esperó solo el 26.4% de los turnos, menos que la de la tabla, la de PPO y la de DQN. La entropía expresa la incertidumbre moviéndose al azar, no quedándose quieta. Ser impredecible y ser paciente son cosas distintas, y el bono de entropía compra la primera, no la segunda.

## Conclusión

Eso es lo que nos gusta de este problema: lleva 60 años en los libros y todavía se deja jugar. Dos agentes que no saben nada de teoría de juegos, solo recompensas y castigos, redescubren que la princesa debe esperar, pero también nos enseñan el límite: a ciegas, como manda el problema original, esperar no basta para ser inatrapable, y la familia de princesas paga su paciencia con captura. La visión local que agregamos como extensión era la que sostenía el cero. Y en ambas capas, la velocidad es la palanca que decide. Gal encontró una princesa. El aprendizaje muestra que hay muchas, y que el azar de los primeros encuentros decide cuál aparece.

El código completo, con el entorno, el entrenamiento DQN a ciegas y con visión local, la tabla de línea base, los controles, los videos y las figuras, está en el repo del proyecto. Todo se corre con `make`.

¿Ustedes qué harían en el cuarto oscuro, correr o esperar?

**Referencias**

Isaacs, R. (1965). *Differential Games: A Mathematical Theory with Applications to Warfare and Pursuit, Control and Optimization*. John Wiley & Sons. — Aquí nace el problema de la princesa y el monstruo.

Gal, S. (1979). Search games with mobile and immobile hider. *SIAM Journal on Control and Optimization*, 17(1), 99–122. — La solución clásica: la princesa espera, el monstruo subdivide y barre.

Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533. — DQN: replay buffer y red objetivo, las dos piezas que usamos aquí.

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). The MIT Press. — La biblia de RL: Bellman, Q-learning y todo lo demás.
