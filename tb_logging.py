"""TensorBoard training logger.

Accumulates per-agent squared TD errors and finished-episode returns,
flushing scalars periodically: loss and average reward per agent,
periodic greedy evaluation (capture/waiting %), and hyperparameters."""

import os


class Registro:
    """Accumulates training metrics and writes them as TensorBoard scalars."""
    def __init__(self, run_dir):
        """Open the TensorBoard writer. Args: run directory."""
        from torch.utils.tensorboard import SummaryWriter
        os.makedirs(run_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=run_dir)
        self.run_dir = run_dir
        self._sse = {"princesa": 0.0, "monstruo": 0.0}
        self._n = {"princesa": 0, "monstruo": 0}
        self._ret = {"princesa": [], "monstruo": []}

    def td(self, agente, sse, n):
        """Accumulate squared TD error sum and count from one update.
        
        Args: agent name, squared-error sum, count."""
        if n:
            self._sse[agente] += float(sse)
            self._n[agente] += int(n)

    def episodio(self, ret_p, ret_m):
        """Record returns of finished episodes.
        
        Args: princess returns and monster returns (arrays or lists)."""
        self._ret["princesa"].extend(float(x) for x in ret_p)
        self._ret["monstruo"].extend(float(x) for x in ret_m)

    def volcar(self, paso, epsilon=None, alpha=None, lr=None):
        """Flush windowed loss/reward means and hyperparameters to TensorBoard.
        
        Args: step, and optional epsilon/alpha/learning-rate values."""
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
        """Log periodic greedy evaluation metrics.
        
        Args: step and eval dict with capture/waiting percentages."""
        self.writer.add_scalar("eval/captura_%", ev["captura_%"], paso)
        self.writer.add_scalar("eval/espera_%", ev["espera_%"], paso)
        self.writer.flush()

    def cerrar(self):
        """Close the TensorBoard writer."""
        self.writer.close()
