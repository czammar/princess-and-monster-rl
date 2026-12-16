"""Registro de entrenamiento en TensorBoard.

Acumula, por agente, el error TD al cuadrado de cada actualización Q
(la "loss" de Bellman: (target - Q(s,a))^2) y el retorno de los episodios
que terminan, y los vuelca como escalares cada `log_every` pasos:

- loss/princesa, loss/monstruo          MSE del error TD en la ventana
- reward/princesa, reward/monstruo      retorno medio por episodio terminado
                                        en la ventana (average reward)
- eval/captura_%, eval/espera_%         evaluación voraz periódica
- hiper/epsilon, hiper/alpha            hiperparámetros vigentes

El retorno de un episodio suma las recompensas por turno del juego:
princesa +1 por turno, -10 si la capturan, +10 si sobrevive el horizonte;
monstruo -1 por turno, +10 si captura, -10 si ella sobrevive.
"""

import os


class Registro:
    def __init__(self, run_dir):
        from torch.utils.tensorboard import SummaryWriter
        os.makedirs(run_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=run_dir)
        self.run_dir = run_dir
        self._sse = {"princesa": 0.0, "monstruo": 0.0}
        self._n = {"princesa": 0, "monstruo": 0}
        self._ret = {"princesa": [], "monstruo": []}

    def td(self, agente, sse, n):
        """Acumula suma de errores TD al cuadrado y conteo de una actualización."""
        if n:
            self._sse[agente] += float(sse)
            self._n[agente] += int(n)

    def episodio(self, ret_p, ret_m):
        """Registra retornos de episodios terminados (arreglos o listas)."""
        self._ret["princesa"].extend(float(x) for x in ret_p)
        self._ret["monstruo"].extend(float(x) for x in ret_m)

    def volcar(self, paso, epsilon=None, alpha=None, lr=None):
        for agente in ("princesa", "monstruo"):
            if self._n[agente]:
                self.writer.add_scalar(
                    f"loss/{agente}",
                    self._sse[agente] / self._n[agente], paso)
            if self._ret[agente]:
                self.writer.add_scalar(
                    f"reward/{agente}",
                    sum(self._ret[agente]) / len(self._ret[agente]), paso)
            self._sse[agente], self._n[agente], self._ret[agente] = 0.0, 0, []
        if epsilon is not None:
            self.writer.add_scalar("hiper/epsilon", epsilon, paso)
        if alpha is not None:
            self.writer.add_scalar("hiper/alpha", alpha, paso)
        if lr is not None:
            self.writer.add_scalar("hiper/lr", lr, paso)
        self.writer.flush()

    def evaluacion(self, paso, ev):
        self.writer.add_scalar("eval/captura_%", ev["captura_%"], paso)
        self.writer.add_scalar("eval/espera_%", ev["espera_%"], paso)
        self.writer.flush()

    def cerrar(self):
        self.writer.close()
