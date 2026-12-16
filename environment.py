"""Environment: princess and monster on a grid (dark room).

Discretized classic Isaacs (1965) problem: n x n grid, both agents blind
beyond a Manhattan vision radius, princess moves first, capture on
sharing a cell after a move, survival to the horizon wins the episode.
Vectorized over B parallel games; configurable monster speed, vision and
capture radii, grid size, monster count, and distance knowledge.
Rewards: princess +1/turn, -10 captured, +10 survival; monster mirrored."""

from dataclasses import dataclass

import numpy as np

ACTIONS = np.array([(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)])
NA = len(ACTIONS)
B = 256  # partidas en paralelo


def make_offsets(radius):
    """Offsets (dr, dc) within Manhattan radius, and their index.
    
    Args: radius. Returns: (offset list, offset-to-index dict)."""
    offs = [(dr, dc) for dr in range(-radius, radius + 1)
            for dc in range(-radius, radius + 1)
            if abs(dr) + abs(dc) <= radius]
    return offs, {o: i for i, o in enumerate(offs)}


@dataclass
class Config:
    """Game configuration: grid size, horizon, vision/capture radii, monsters, speed."""
    n: int = 10
    horizon: int = 60
    radius_p: int = 2
    radius_m: int = 2
    capture_radius: int = 0
    n_monsters: int = 1
    monster_speed: float = 1.0   # movimientos por turno (1, 1.5 o 2)
    monster_knows_distance: bool = False


class GridEnv:
    """Vectorized grid environment holding B parallel games."""
    def __init__(self, config: Config, rng: np.random.Generator):
        """Initialize state arrays and reset all games.
        
        Args: config and RNG."""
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
        """Reset the given games to random starts at minimum separation.
        
        Args: indices of games to reset."""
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
        """Observation index of the other agent seen from `me` (arrays (B, 2)).
        
        Args: own positions, other positions, radius, offset index dict.
        Returns: observation index per game (UNKNOWN when out of radius)."""
        d = other - me
        out = np.full(B, len(off_idx), int)        # UNKNOWN
        for (dr, dc), k in off_idx.items():
            out[(d[:, 0] == dr) & (d[:, 1] == dc)] = k
        return out

    def observe_p(self):
        """Encode princess states. Returns: state index per game."""
        s = self.p[:, 0] * self.cfg.n + self.p[:, 1]
        for k in range(self.cfg.n_monsters):
            s = s * self.nobs_p + self._obs_idx(
                self.p, self.m[:, k], self.cfg.radius_p, self.off_idx_p)
        return s

    def observe_m(self, k=0):
        """Encode monster states. Args: monster index. Returns: state index per game."""
        mk = self.m[:, k]
        s = (mk[:, 0] * self.cfg.n + mk[:, 1]) * self.nobs_m + self._obs_idx(
            mk, self.p, self.cfg.radius_m, self.off_idx_m)
        if self.cfg.monster_knows_distance:
            d = np.abs(self.p - mk).sum(1)
            s = s * (self.max_dist + 1) + d
        return s

    def mask(self, pos):
        """Valid actions (B, NA) for positions (B, 2).
        
        Args: positions. Returns: boolean mask, False where a move leaves the grid."""
        mk = np.ones((B, NA), bool)
        for a, (dr, dc) in enumerate(ACTIONS):
            mk[:, a] = ((0 <= pos[:, 0] + dr) & (pos[:, 0] + dr < self.cfg.n)
                        & (0 <= pos[:, 1] + dc) & (pos[:, 1] + dc < self.cfg.n))
        return mk

    def captured(self):
        """Check capture in every game. Returns: boolean array, True if captured."""
        d = np.abs(self.m - self.p[:, None, :]).sum(2)   # (B, n_monsters)
        return (d <= self.cfg.capture_radius).any(1)

    def monster_submoves(self, t):
        """Monster moves on turn t (1-indexed), from its speed.
        
        Args: turn number. Returns: 1 or 2 submoves."""
        speed = self.cfg.monster_speed
        if speed >= 2:
            return 2
        if speed > 1:            # 1.5x: un movimiento extra cada dos turnos
            return 2 if t % 2 == 0 else 1
        return 1

    # ------------------------------------------- simultaneous step
    def step_simultaneous(self, ap, am):
        """Both agents move at once (base config, one monster only).
        
        Args: princess and monster action arrays.
        Returns: (princess reward, monster reward, done, captured) arrays."""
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
