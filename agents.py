"""Tabular agents: independent Q-learning in self-play and greedy evaluation.

The princess moves first each turn and the monster responds. Batch Q
updates are averaged per unique (state, action) pair so repeated indices
do not silently drop updates."""

import numpy as np

from environment import ACTIONS, B, NA, Config, GridEnv

ALPHA = 0.2
GAMMA = 0.99


def _apply_update(Q, s, a, target, active):
    """Apply Q[s,a] += ALPHA * (target - Q[s,a]) for active rows, averaging duplicates.
    
    Args: Q table, state/action arrays, targets, and active mask.
    Returns: (sum of squared TD errors, count) for logging."""
    if not active.any():
        return 0.0, 0
    s, a, target = s[active], a[active], target[active]
    td = target - Q[s, a]
    sse, n = float((td ** 2).sum()), len(td)
    key = s * NA + a
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    delta = np.zeros(len(uk))
    np.add.at(delta, inv, target - Q[s, a])
    # paso efectivo de aplicar ALPHA cnt veces seguidas sobre el promedio
    alpha_eff = 1.0 - (1.0 - ALPHA) ** cnt
    Q[uk // NA, uk % NA] += alpha_eff * delta / cnt
    return sse, n


def _choose(Q, s, mask, eps, rng):
    """Pick epsilon-greedy actions for the batch.
    
    Args: Q table, states, valid-action mask, epsilon, and RNG.
    Returns: action index per parallel game."""
    q = np.where(mask, Q[s], -1e9)
    greedy = q.argmax(1)
    random_scores = np.where(mask, rng.random((B, NA)), -1e9)
    random_act = random_scores.argmax(1)
    return np.where(rng.random(B) < eps, random_act, greedy)


def _bootstrap(Q, pend, s_next, mask_next, active):
    """Bootstrap the pending transition from the next state's best Q value.
    
    Args: Q table, pending transition dict or None, next states/mask, active mask.
    Returns: (TD squared-error sum, count) from the update."""
    if pend is None:
        return 0.0, 0
    q_next = np.where(mask_next, Q[s_next], -1e9).max(1)
    target = pend["r"] + GAMMA * q_next
    return _apply_update(Q, pend["s"], pend["a"], target,
                         active & pend["active"])


def _finish(Q, pend, total_reward, active):
    """Close the pending transition with a terminal total reward.
    
    Args: Q table, pending transition dict or None, terminal reward, active mask.
    Returns: (TD squared-error sum, count) from the update."""
    if pend is None:
        return 0.0, 0
    return _apply_update(Q, pend["s"], pend["a"],
                         np.full(B, float(total_reward)),
                         active & pend["active"])


def train_q(config: Config, seed=1, total_steps=600_000, eval_every=None,
            registro=None, log_every=10_000):
    """Train princess and monster(s) by tabular self-play.
    
    Args: config, seed, total environment steps, optional eval/logging hooks.
    Returns: (princess Q table, monster Q table, evaluation history)."""
    rng = np.random.default_rng(seed)
    env = GridEnv(config, rng)
    Qp = np.zeros((env.states_p, NA))
    Qm = np.zeros((env.states_m, NA))
    pend_p = None
    pend_m = [None] * config.n_monsters
    history = []
    steps = 0
    next_eval = eval_every
    next_log = log_every
    ret_p, ret_m = np.zeros(B), np.zeros(B)

    def _td(agente, resultado):
        """Forward a TD-error summary to the TensorBoard logger, if present.
        
        Args: agent name and (squared-error sum, count) tuple or None."""
        if registro is not None and resultado is not None:
            registro.td(agente, *resultado)

    while steps < total_steps:
        eps = max(0.05, 1.0 - 0.95 * steps / total_steps)
        env.t += 1
        done = np.zeros(B, bool)

        # --- turno de la princesa ---
        sp, mask_p = env.observe_p(), env.mask(env.p)
        _td("princesa", _bootstrap(Qp, pend_p, sp, mask_p, np.ones(B, bool)))
        ap = _choose(Qp, sp, mask_p, eps, rng)
        env.p = env.p + ACTIONS[ap]
        cap = env.captured()
        if cap.any():
            _td("princesa", _apply_update(Qp, sp, ap, np.full(B, -10.0), cap))
            for pm in pend_m:
                _td("monstruo", _finish(Qm, pm, 10.0, cap))
            done |= cap
        pend_p = {"s": sp, "a": ap, "r": np.ones(B), "active": ~cap}
        alive = ~done

        # --- turno del monstruo (uno o más movimientos) ---
        if config.monster_speed >= 2:
            submoves = np.full(B, 2)
        elif config.monster_speed > 1:
            submoves = np.where(env.t % 2 == 0, 2, 1)
        else:
            submoves = np.ones(B, int)
        for k in range(config.n_monsters):
            for sub in range(2):
                active_sub = alive & (submoves > sub)
                if not active_sub.any():
                    continue
                sm, mask_m = env.observe_m(k), env.mask(env.m[:, k])
                _td("monstruo", _bootstrap(Qm, pend_m[k], sm, mask_m, active_sub))
                am = _choose(Qm, sm, mask_m, eps, rng)
                env.m[:, k] = np.where(active_sub[:, None],
                                       env.m[:, k] + ACTIONS[am], env.m[:, k])
                cap2 = active_sub & env.captured()
                if cap2.any():
                    _td("princesa", _finish(Qp, pend_p, -10.0, cap2))
                    _td("monstruo", _apply_update(Qm, sm, am,
                                                  np.full(B, 10.0), cap2))
                    for j, pm in enumerate(pend_m):
                        if j != k:
                            _td("monstruo", _finish(Qm, pm, 10.0, cap2))
                    done |= cap2
                    alive &= ~cap2
                    pend_p["active"] &= ~cap2
                r_m = np.where(submoves > sub + 1, 0.0, -1.0)
                new_pend = {"s": sm, "a": am, "r": r_m,
                            "active": active_sub & ~cap2}
                if pend_m[k] is None:
                    pend_m[k] = new_pend
                else:
                    keep = ~active_sub
                    for key in ("s", "a", "r", "active"):
                        pend_m[k][key] = np.where(keep, pend_m[k][key],
                                                  new_pend[key])

        # --- supervivencia ---
        surv = alive & (env.t >= config.horizon)
        if surv.any():
            _td("princesa", _finish(Qp, pend_p, 10.0, surv))
            for pm in pend_m:
                _td("monstruo", _finish(Qm, pm, -10.0, surv))
            done |= surv

        # retorno del episodio para el registro (ver tb_logging.py)
        ret_p += np.where(done, 0.0, 1.0)
        ret_m += np.where(done, 0.0, -1.0)
        cap_done = done & ~surv
        ret_p = np.where(cap_done, ret_p - 10.0, ret_p)
        ret_m = np.where(cap_done, ret_m + 10.0, ret_m)
        ret_p = np.where(surv, ret_p + 10.0, ret_p)
        ret_m = np.where(surv, ret_m - 10.0, ret_m)
        if done.any():
            if registro is not None:
                registro.episodio(ret_p[done], ret_m[done])
            ret_p[done] = 0.0
            ret_m[done] = 0.0
            pend_p["active"] &= ~done
            for pm in pend_m:
                if pm is not None:
                    pm["active"] &= ~done
            env.reset(np.where(done)[0])
        steps += B

        if registro is not None and steps >= next_log:
            registro.volcar(steps, epsilon=eps, alpha=ALPHA)
            next_log += log_every
        if eval_every and steps >= next_eval:
            ev = evaluate(config, Qp, Qm, n=500)
            history.append({"pasos": steps, **ev})
            if registro is not None:
                registro.evaluacion(steps, ev)
            next_eval += eval_every

    return Qp, Qm, history


def _snake_path(n):
    """Build the boustrophedon sweep path over an n x n grid.
    
    Args: grid size n. Returns: array of (row, col) cells in sweep order."""
    path = []
    for r in range(n):
        cols = range(n) if r % 2 == 0 else range(n - 1, -1, -1)
        path.extend((r, c) for c in cols)
    return np.array(path)


def evaluate(config: Config, Qp, Qm, n=1000, monster="aprendido",
             princess="aprendida", seed=999):
    """Greedy evaluation without exploration.
    
    Args: config, both Q tables, episode count, monster/princess policy names
    ('sweep' = Gal-style snake sweep that chases when it sees her;
    'aleatoria' = random princess control), and seed.
    Returns: dict with capture %, waiting %, and mean episode length."""
    rng = np.random.default_rng(seed)
    env = GridEnv(config, rng)
    path = _snake_path(config.n)
    path_idx = np.zeros(B, int)
    path_dir = np.ones(B, int)
    if monster == "sweep":
        env.m[:, 0] = path[0]
    caps = waits = moves = done_count = 0
    lens, ep_len = [], np.zeros(B, int)

    while done_count < n:
        env.t += 1
        done = np.zeros(B, bool)
        sp, mask_p = env.observe_p(), env.mask(env.p)
        if princess == "aleatoria":
            ap = _choose(np.zeros_like(Qp), sp, mask_p, 1.0, rng)
        else:
            ap = _choose(Qp, sp, mask_p, 0.0, rng)
        waits += int((ap == 0).sum())
        moves += B
        env.p = env.p + ACTIONS[ap]
        cap = env.captured()
        cap_total = cap.copy()
        done |= cap
        alive = ~done

        if config.monster_speed >= 2:
            submoves = np.full(B, 2)
        elif config.monster_speed > 1:
            submoves = np.where(env.t % 2 == 0, 2, 1)
        else:
            submoves = np.ones(B, int)
        for k in range(config.n_monsters):
            for sub in range(2):
                active_sub = alive & (submoves > sub)
                if not active_sub.any():
                    continue
                if monster == "sweep" and k == 0:
                    nxt = path_idx + path_dir
                    flip = (nxt < 0) | (nxt >= len(path))
                    path_dir = np.where(flip, -path_dir, path_dir)
                    nxt = path_idx + path_dir
                    # avanzar hacia el siguiente punto del barrido
                    cand = env.m[:, 0][:, None, :] + ACTIONS[None]
                    dist = np.abs(cand - path[nxt][:, None, :]).sum(2)
                    dist = np.where(env.mask(env.m[:, 0]), dist, 10 ** 9)
                    am = dist.argmin(1)
                    on_path = (env.m[:, 0] == path[path_idx]).all(1)
                    path_idx = np.where(active_sub & on_path, nxt, path_idx)
                    # si la ve (radio de visión), persigue reduciendo distancia
                    sees = (np.abs(env.p - env.m[:, 0]).sum(1)
                            <= config.radius_m)
                    if sees.any():
                        cand = env.m[:, 0][:, None, :] + ACTIONS[None]
                        dist = np.abs(cand - env.p[:, None, :]).sum(2)
                        dist = np.where(env.mask(env.m[:, 0]), dist, 10 ** 9)
                        am = np.where(sees, dist.argmin(1), am)
                else:
                    sm, mask_m = env.observe_m(k), env.mask(env.m[:, k])
                    am = _choose(Qm, sm, mask_m, 0.0, rng)
                env.m[:, k] = np.where(active_sub[:, None],
                                       env.m[:, k] + ACTIONS[am], env.m[:, k])
                cap2 = active_sub & env.captured()
                cap_total |= cap2
                done |= cap2
                alive &= ~cap2

        surv = alive & (env.t >= config.horizon)
        done |= surv
        caps += int(cap_total.sum())
        done_count += int(done.sum())
        ep_len += 1
        lens.extend(ep_len[done].tolist())
        ep_len[done] = 0
        idx = np.where(done)[0]
        env.reset(idx)
        if monster == "sweep":
            env.m[idx, 0] = path[0]
            path_idx[idx] = 0
            path_dir[idx] = 1

    return {"captura_%": round(100 * caps / done_count, 1),
            "espera_%": round(100 * waits / moves, 1),
            "turnos_media": round(float(np.mean(lens)), 1)}


# ------------------------------------------------- versión escalar (fiel)
def train_q_scalar(config: Config, seed=7, episodes=80_000):
    """Scalar episode-by-episode Q-learning, as in the original experiments.
    
    Args: config, seed, and episode count.
    Returns: (princess Q table, monster Q table) as arrays."""
    import random
    rng = random.Random(seed)
    n = config.n
    # transiciones y acciones válidas precalculadas por celda
    dest = [[None] * NA for _ in range(n * n)]
    valid = [None] * (n * n)
    for r in range(n):
        for c in range(n):
            va = []
            for a, (dr, dc) in enumerate(ACTIONS):
                nr, nc = r + dr, c + dc
                if 0 <= nr < n and 0 <= nc < n:
                    dest[r * n + c][a] = nr * n + nc
                    va.append(a)
            valid[r * n + c] = va

    def obs_table(radius):
        """Map relative offsets within radius to observation indices.
        
        Args: vision radius. Returns: (offset-to-index dict, observation count
        including UNKNOWN)."""
        offs = {}
        k = 0
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                if abs(dr) + abs(dc) <= radius:
                    offs[(dr, dc)] = k
                    k += 1
        return offs, k + 1  # + UNKNOWN

    off_p, nobs_p = obs_table(config.radius_p)
    off_m, nobs_m = obs_table(config.radius_m)
    max_dist = 2 * (n - 1)
    states_p = n * n * nobs_p ** config.n_monsters
    states_m = n * n * nobs_m * (max_dist + 1 if config.monster_knows_distance else 1)
    Qp = [[0.0] * NA for _ in range(states_p)]
    Qm = [[0.0] * NA for _ in range(states_m)]
    min_d = max(4, n - 2)

    def observe(me, other, offs, nobs):
        """Observation index of the other agent, or UNKNOWN if out of radius.
        
        Args: own cell, other cell, offset dict, observation count.
        Returns: observation index."""
        dr, dc = divmod(other, n)[0] - divmod(me, n)[0], other % n - me % n
        return offs.get((dr, dc), nobs - 1)

    def state_p(p, monsters):
        """Encode the princess state from her cell and monster observations.
        
        Args: princess cell and monster cells. Returns: state index."""
        s = p
        for m in monsters:
            s = s * nobs_p + observe(p, m, off_p, nobs_p)
        return s

    def state_m(m, p):
        """Encode the monster state from its cell and princess observation.
        
        Args: monster cell and princess cell. Returns: state index."""
        s = m * nobs_m + observe(m, p, off_m, nobs_m)
        if config.monster_knows_distance:
            s = s * (max_dist + 1) + abs(p // n - m // n) + abs(p % n - m % n)
        return s

    def captured(p, monsters):
        """Check whether any monster is within capture radius of the princess.
        
        Args: princess cell and monster cells. Returns: True if captured."""
        return any(abs(p // n - m // n) + abs(p % n - m % n)
                   <= config.capture_radius for m in monsters)

    def choose(Q, s, pos, eps):
        """Pick an epsilon-greedy valid action in the scalar trainer.
        
        Args: Q table (lists), state, own cell, epsilon. Returns: action index."""
        va = valid[pos]
        if rng.random() < eps:
            return va[rng.randrange(len(va))]
        row = Q[s]
        return max(va, key=lambda a: row[a])

    for ep in range(1, episodes + 1):
        eps = max(0.05, 1.0 - 0.95 * ep / episodes)
        while True:
            p = rng.randrange(n * n)
            monsters = [rng.randrange(n * n) for _ in range(config.n_monsters)]
            if all(abs(p // n - m // n) + abs(p % n - m % n) >= min_d
                   for m in monsters):
                break
        pend_p = None
        pend_m = [None] * config.n_monsters
        done = False
        for t in range(1, config.horizon + 1):
            sp = state_p(p, monsters)
            if pend_p is not None:
                s, a, r = pend_p
                Qp[s][a] += ALPHA * (r + GAMMA * max(Qp[sp]) - Qp[s][a])
                pend_p = None
            ap = choose(Qp, sp, p, eps)
            p = dest[p][ap]
            if captured(p, monsters):
                Qp[sp][ap] += ALPHA * (-10.0 - Qp[sp][ap])
                for pm in pend_m:
                    if pm is not None:
                        s, a, r = pm
                        Qm[s][a] += ALPHA * (r + 10.0 - Qm[s][a])
                done = True
                break
            pend_p = (sp, ap, 1.0)
            n_sub = (2 if config.monster_speed >= 2 else
                     2 if config.monster_speed > 1 and t % 2 == 0 else 1)
            for i in range(config.n_monsters):
                for sub in range(n_sub):
                    sm = state_m(monsters[i], p)
                    if pend_m[i] is not None:
                        s, a, r = pend_m[i]
                        Qm[s][a] += ALPHA * (r + GAMMA * max(Qm[sm]) - Qm[s][a])
                        pend_m[i] = None
                    am = choose(Qm, sm, monsters[i], eps)
                    monsters[i] = dest[monsters[i]][am]
                    if captured(p, monsters):
                        s, a, r = pend_p
                        Qp[s][a] += ALPHA * (r - 10.0 - Qp[s][a])
                        Qm[sm][am] += ALPHA * (10.0 - Qm[sm][am])
                        for j, pm in enumerate(pend_m):
                            if j != i and pm is not None:
                                s2, a2, r2 = pm
                                Qm[s2][a2] += ALPHA * (r2 + 10.0 - Qm[s2][a2])
                        done = True
                        break
                    pend_m[i] = (sm, am, -1.0 if sub == n_sub - 1 else 0.0)
                if done:
                    break
            if done:
                break
        if not done:
            s, a, r = pend_p
            Qp[s][a] += ALPHA * (r + 10.0 - Qp[s][a])
            for pm in pend_m:
                if pm is not None:
                    s, a, r = pm
                    Qm[s][a] += ALPHA * (r - 10.0 - Qm[s][a])
    return np.array(Qp), np.array(Qm)
