"""Entorno: la princesa y el monstruo en una cuadrícula (cuarto oscuro).

Versión clásica del problema de Isaacs (1965), discretizada: cuadrícula
``n x n``, ambos agentes ciegos más allá de un radio de visión (distancia
Manhattan), la princesa mueve primero y la captura ocurre cuando comparten
celda tras un movimiento. Si la princesa sobrevive el horizonte, gana el
episodio. Sin metas: como en el problema clásico, el pago es el tiempo de
captura.

El entorno es vectorizado (``B`` partidas en paralelo con NumPy) y
configurable para el barrido de palancas: velocidad del monstruo, radios de
visión, radio de captura, tamaño de la cuadrícula, dos monstruos o un
monstruo que siempre sabe la distancia Manhattan a la princesa.

Estado de cada agente: (mi celda, posición relativa del otro si está dentro
de mi radio de visión; si no, UNKNOWN). Con radio 2 en 10x10 son
100 x 14 = 1,400 estados. Acciones: quedarse + 4 direcciones (enmascaradas
en los bordes).

Recompensas: princesa +1 por turno vivo, -10 si la capturan, +10 si
sobrevive el horizonte. Monstruo: espejo (-1 por turno, +10 captura,
-10 si ella sobrevive).
"""

from dataclasses import dataclass

import numpy as np

ACTIONS = np.array([(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)])
NA = len(ACTIONS)
B = 256  # partidas en paralelo


def make_offsets(radius):
    """Offsets (dr, dc) con distancia Manhattan <= radius, y su índice."""
    offs = [(dr, dc) for dr in range(-radius, radius + 1)
            for dc in range(-radius, radius + 1)
            if abs(dr) + abs(dc) <= radius]
    return offs, {o: i for i, o in enumerate(offs)}


@dataclass
class Config:
    n: int = 10
    horizon: int = 60
    radius_p: int = 2
    radius_m: int = 2
    capture_radius: int = 0
    n_monsters: int = 1
    monster_speed: float = 1.0   # movimientos por turno (1, 1.5 o 2)
    monster_knows_distance: bool = False


class GridEnv:
    def __init__(self, config: Config, rng: np.random.Generator):
        self.cfg = config
        self.rng = rng
        _, self.off_idx_p = make_offsets(config.radius_p)
        _, self.off_idx_m = make_offsets(config.radius_m)
        self.nobs_p = len(self.off_idx_p) + 1      # + UNKNOWN
        self.nobs_m = len(self.off_idx_m) + 1
        self.max_dist = 2 * (config.n - 1)
        self.states_p = config.n ** 2 * self.nobs_p ** config.n_monsters
        self.states_m = config.n ** 2 * self.nobs_m * (
            self.max_dist + 1 if config.monster_knows_distance else 1)
        self.p = np.zeros((B, 2), int)
        self.m = np.zeros((B, config.n_monsters, 2), int)
        self.t = np.zeros(B, int)
        self.reset(np.arange(B))

    # ---------------------------------------------------------- utilidades
    def reset(self, idx):
        n = self.cfg.n
        min_d = max(4, n - 2)
        for i in idx:
            while True:
                p = self.rng.integers(n, size=2)
                ms = self.rng.integers(n, size=(self.cfg.n_monsters, 2))
                if all(abs(p[0] - m[0]) + abs(p[1] - m[1]) >= min_d for m in ms):
                    break
            self.p[i], self.m[i], self.t[i] = p, ms, 0

    def _obs_idx(self, me, other, radius, off_idx):
        """Índice de observación del otro desde `me` (arreglos (B,2))."""
        d = other - me
        out = np.full(B, len(off_idx), int)        # UNKNOWN
        for (dr, dc), k in off_idx.items():
            out[(d[:, 0] == dr) & (d[:, 1] == dc)] = k
        return out

    def observe_p(self):
        s = self.p[:, 0] * self.cfg.n + self.p[:, 1]
        for k in range(self.cfg.n_monsters):
            s = s * self.nobs_p + self._obs_idx(
                self.p, self.m[:, k], self.cfg.radius_p, self.off_idx_p)
        return s

    def observe_m(self, k=0):
        mk = self.m[:, k]
        s = (mk[:, 0] * self.cfg.n + mk[:, 1]) * self.nobs_m + self._obs_idx(
            mk, self.p, self.cfg.radius_m, self.off_idx_m)
        if self.cfg.monster_knows_distance:
            d = np.abs(self.p - mk).sum(1)
            s = s * (self.max_dist + 1) + d
        return s

    def mask(self, pos):
        """Acciones válidas (B, NA) para posiciones (B, 2)."""
        mk = np.ones((B, NA), bool)
        for a, (dr, dc) in enumerate(ACTIONS):
            mk[:, a] = ((0 <= pos[:, 0] + dr) & (pos[:, 0] + dr < self.cfg.n)
                        & (0 <= pos[:, 1] + dc) & (pos[:, 1] + dc < self.cfg.n))
        return mk

    def captured(self):
        d = np.abs(self.m - self.p[:, None, :]).sum(2)   # (B, n_monsters)
        return (d <= self.cfg.capture_radius).any(1)

    def monster_submoves(self, t):
        """Movimientos del monstruo en el turno t (1-indexado)."""
        speed = self.cfg.monster_speed
        if speed >= 2:
            return 2
        if speed > 1:            # 1.5x: un movimiento extra cada dos turnos
            return 2 if t % 2 == 0 else 1
        return 1

    # ------------------------------------------- paso simultáneo (PPO/SAC)
    def step_simultaneous(self, ap, am):
        """Ambos mueven a la vez (solo configuración base, un monstruo).

        Devuelve (recompensa princesa, recompensa monstruo, done, captura).
        """
        self.t += 1
        rp, rm = np.ones(B), -np.ones(B)
        done = np.zeros(B, bool)
        cap = np.zeros(B, bool)
        self.p = self.p + ACTIONS[ap]
        hit = self.captured()
        cap |= hit
        done |= hit
        alive = ~done
        self.m[:, 0] = np.where(alive[:, None], self.m[:, 0] + ACTIONS[am],
                                self.m[:, 0])
        hit2 = alive & self.captured()
        cap |= hit2
        done |= hit2
        surv = (self.t >= self.cfg.horizon) & ~done
        done |= surv
        rp = np.where(cap, -10.0, np.where(surv, 10.0, rp))
        rm = np.where(cap, 10.0, np.where(surv, -10.0, rm))
        return rp, rm, done, cap
