"""High-throughput lockstep vectorized Orbit Wars environment for GPU-batched RL.

Uses native C++17 ``OrbitBatchPool`` + cached ``H=20`` shared physics + rollout-time D4
feature extraction + parallel intercept decode-and-step when ``HAS_ORBIT_SIM_CPP`` is
True, and falls back to an exact Python ``FastOrbitSim`` implementation otherwise.

Supports mixed 2-player 1v1 and 4-player FFA environments in a single batched pass.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from orbit_wars_bot.fast_sim import FastOrbitSim
from orbit_wars_bot.fast_sim_cpp import (
    HAS_ORBIT_SIM_CPP,
    CppFastOrbitSim,
    OrbitBatchPool,
    _LIB,
)
from orbit_wars_bot.features import evaluate_state
from orbit_wars_bot.physics import (
    DEFAULT_COMET_SPEED,
    DEFAULT_EPISODE_STEPS,
    DEFAULT_SHIP_SPEED,
    solve_intercept,
)
from orbit_wars_bot.planet_transformer import (
    EDGE_FEAT_DIM,
    MAX_PLANETS,
    MAX_ROUTE_ETA,
    PLANET_FEAT_DIM,
    TIMELINE_FEAT_DIM,
    TIMELINE_FEAT_DIM_V2,
    TIMELINE_HORIZON,
    apply_d4_planet_feats,
    apply_d4_timeline_feats,
    build_shared_planet_physics,
    extract_planet_features,
)

# Zero-mean-ish 4P placement rewards strictly within [-1, +1] for tanh critic stability
FFA4P_RANK_REWARDS: Tuple[float, float, float, float] = (1.0, 0.25, -0.35, -1.0)


@dataclass
class OrbitEnvSpec:
    """Configuration for a single Orbit Wars episode inside ``OrbitVecEnv``."""

    seed: int
    num_agents: int = 2
    max_steps: int = 360
    ship_speed: float = DEFAULT_SHIP_SPEED
    comet_speed: float = DEFAULT_COMET_SPEED


class OrbitVecEnv:
    """Lockstep vectorized pool of ``n_envs`` Orbit Wars games (2P and/or 4P FFA).

    Key design properties:
    - Computes ``H=20`` orbital physics ONCE per unique active game per tick in C++
      and extracts all requested ``(env, player, k_rot, flip_x)`` views in parallel
      across ``OrbitBatchPool`` worker threads.
    - Dynamically trims planet stride to ``cur_max_n <= max_n`` per tick to avoid
      wasted ``O(N^2)`` attention FLOPs and reduce rollout RAM ~2x.
    - Pre-schedules all episode comet waves natively inside C++ at ``reset_env`` so
      stepping runs 100% in C++ with zero Python sync.
    """

    def __init__(
        self,
        n_envs: int,
        *,
        max_n: int = MAX_PLANETS,
        feature_version: int = 2,
        n_threads: int = 8,
        use_cpp: Optional[bool] = None,
    ) -> None:
        self.n_envs = max(1, int(n_envs))
        self.max_n = max(1, min(MAX_PLANETS, int(max_n)))
        self.feature_version = int(feature_version)
        self.tl_dim = TIMELINE_FEAT_DIM_V2 if self.feature_version >= 2 else TIMELINE_FEAT_DIM
        self.use_cpp = bool(HAS_ORBIT_SIM_CPP) if use_cpp is None else bool(use_cpp and HAS_ORBIT_SIM_CPP)

        self._pool: Optional[OrbitBatchPool] = OrbitBatchPool(n_threads) if self.use_cpp else None
        self._cpp_sims: List[Optional[CppFastOrbitSim]] = [None] * self.n_envs
        self._py_sims: List[Optional[FastOrbitSim]] = [None] * self.n_envs
        self._specs: List[Optional[OrbitEnvSpec]] = [None] * self.n_envs

        # Per-env live state tracking
        self.num_agents = np.full(self.n_envs, 2, dtype=np.int32)
        self.max_steps = np.full(self.n_envs, 360, dtype=np.int32)
        self.done = np.ones(self.n_envs, dtype=np.int32)
        self.winner = np.full(self.n_envs, -1, dtype=np.int32)
        self.step_count = np.zeros(self.n_envs, dtype=np.int32)
        self.scores = np.zeros((self.n_envs, 4), dtype=np.int32)
        self.pcounts = np.zeros((self.n_envs, 4), dtype=np.int32)
        self.last_alive = np.zeros((self.n_envs, 4), dtype=np.int32)
        self.phi = np.zeros((self.n_envs, 4), dtype=np.float64)

        # Reusable ctypes / contiguous batch scratch buffers (grown on demand)
        self._meta_buf = np.zeros(8, dtype=np.int32)
        self._c_sim_ptrs = (ctypes.c_void_p * self.n_envs)()
        self._c_step_ptrs = (ctypes.c_void_p * self.n_envs)()

        self._ext_cap = 0
        self._buf_pf = np.zeros((0,), dtype=np.float32)
        self._buf_tf = np.zeros((0,), dtype=np.float32)
        self._buf_ef = np.zeros((0,), dtype=np.float32)
        self._buf_pm = np.zeros((0,), dtype=np.uint8)
        self._buf_le = np.zeros((0,), dtype=np.uint8)
        self._buf_om = np.zeros((0,), dtype=np.uint8)
        self._buf_exp = np.zeros((0,), dtype=np.uint8)
        self._buf_n = np.zeros((0,), dtype=np.int32)

        # Pre-allocated step output buffers
        self._step_done = np.zeros(self.n_envs, dtype=np.int32)
        self._step_winner = np.full(self.n_envs, -1, dtype=np.int32)
        self._step_step = np.zeros(self.n_envs, dtype=np.int32)
        self._step_scores = np.zeros((self.n_envs, 4), dtype=np.int32)
        self._step_pcounts = np.zeros((self.n_envs, 4), dtype=np.int32)
        self._step_last_alive = np.zeros((self.n_envs, 4), dtype=np.int32)
        self._step_phi = np.zeros((self.n_envs, 4), dtype=np.float64)

    def _ensure_extract_buffers(self, m: int, cur_max_n: int) -> None:
        need_pf = m * cur_max_n * PLANET_FEAT_DIM
        if self._buf_pf.size < need_pf:
            self._buf_pf = np.empty(need_pf, dtype=np.float32)
        need_tf = m * cur_max_n * TIMELINE_HORIZON * self.tl_dim
        if self._buf_tf.size < need_tf:
            self._buf_tf = np.empty(need_tf, dtype=np.float32)
        need_ef = m * cur_max_n * cur_max_n * EDGE_FEAT_DIM
        if self._buf_ef.size < need_ef:
            self._buf_ef = np.empty(need_ef, dtype=np.float32)
        need_pm = m * cur_max_n
        if self._buf_pm.size < need_pm:
            self._buf_pm = np.empty(need_pm, dtype=np.uint8)
            self._buf_om = np.empty(need_pm, dtype=np.uint8)
            self._buf_exp = np.empty(need_pm, dtype=np.uint8)
        need_le = m * cur_max_n * cur_max_n
        if self._buf_le.size < need_le:
            self._buf_le = np.empty(need_le, dtype=np.uint8)
        if self._buf_n.size < m:
            self._buf_n = np.empty(m, dtype=np.int32)

    def close(self) -> None:
        for i in range(self.n_envs):
            s = self._cpp_sims[i]
            if s is not None:
                s.close()
                self._cpp_sims[i] = None
            self._py_sims[i] = None
            self._c_sim_ptrs[i] = 0
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    def __enter__(self) -> "OrbitVecEnv":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def reset_env(self, idx: int, spec: OrbitEnvSpec, *, zero_phi_on_done: bool = True) -> None:
        """Reset slot ``idx`` to a fresh Orbit Wars game configured by ``spec``."""
        i = int(idx)
        na = int(spec.num_agents)
        if na not in (2, 4):
            raise ValueError(f"OrbitVecEnv supports num_agents in (2, 4), got {na}")
        self._specs[i] = spec
        self.num_agents[i] = na
        self.max_steps[i] = int(spec.max_steps)
        self.done[i] = 0
        self.winner[i] = -1
        self.step_count[i] = 0
        self.scores[i, :] = 0
        self.pcounts[i, :] = 0
        self.last_alive[i, :] = 0
        self.phi[i, :] = 0.0

        old_cpp = self._cpp_sims[i]
        if old_cpp is not None:
            old_cpp.close()
            self._cpp_sims[i] = None

        if self.use_cpp and _LIB is not None:
            csim = CppFastOrbitSim.from_seed(
                seed=int(spec.seed),
                num_agents=na,
                max_steps=int(spec.max_steps),
                ship_speed=float(spec.ship_speed),
                comet_speed=float(spec.comet_speed),
            )
            csim.schedule_comets_from_seed()
            self._cpp_sims[i] = csim
            self._py_sims[i] = None
            h = int(csim._handle)
            self._c_sim_ptrs[i] = h
            sc_list = csim.scores()
            for p in range(na):
                self.scores[i, p] = int(sc_list[p])
                self.pcounts[i, p] = int(csim.planet_count(p))
                self.phi[i, p] = csim.eval_potential(p, zero_on_done=zero_phi_on_done)
        else:
            psim = FastOrbitSim.from_seed(
                seed=int(spec.seed),
                num_agents=na,
                max_steps=int(spec.max_steps),
                ship_speed=float(spec.ship_speed),
                comet_speed=float(spec.comet_speed),
                use_cpp=False,
            )
            self._py_sims[i] = psim
            self._c_sim_ptrs[i] = 0
            sc_list = psim.scores()
            for p in range(na):
                self.scores[i, p] = int(sc_list[p])
                self.pcounts[i, p] = sum(1 for pl in psim.planets if int(pl[1]) == p)
                self.phi[i, p] = 0.0 if (zero_phi_on_done and psim.done) else float(evaluate_state(psim, p))

    def reset_all(self, specs: Sequence[OrbitEnvSpec], *, zero_phi_on_done: bool = True) -> None:
        if len(specs) != self.n_envs:
            raise ValueError(f"Expected {self.n_envs} OrbitEnvSpecs, got {len(specs)}")
        for i, sp in enumerate(specs):
            self.reset_env(i, sp, zero_phi_on_done=zero_phi_on_done)

    def _current_n_planets(self, env_idx: int) -> int:
        if self.use_cpp and _LIB is not None:
            h = self._c_sim_ptrs[env_idx]
            if not h:
                return 0
            _LIB.orbit_sim_get_meta(h, self._meta_buf.ctypes.data)
            return min(self.max_n, int(self._meta_buf[5]))
        psim = self._py_sims[env_idx]
        return min(self.max_n, len(psim.planets)) if psim is not None else 0

    def extract_views(
        self,
        env_indices: Sequence[int] | np.ndarray,
        players: Sequence[int] | np.ndarray,
        k_rots: Optional[Sequence[int] | np.ndarray] = None,
        flip_xs: Optional[Sequence[int] | np.ndarray] = None,
        *,
        trim_n: bool = True,
    ) -> Dict[str, Any]:
        """Extract batched feature tensors for ``M`` arbitrary ``(env_idx, player, k_rot, flip_x)`` views.

        Computes orbital physics only ONCE per unique active env in ``env_indices``, then
        extracts all ``M`` perspective views in parallel across ``OrbitBatchPool``.
        """
        e_arr = np.asarray(env_indices, dtype=np.int32)
        p_arr = np.asarray(players, dtype=np.int32)
        m = int(len(e_arr))
        if m == 0:
            return {
                "planet_feats": np.zeros((0, 1, PLANET_FEAT_DIM), dtype=np.float32),
                "timeline_feats": np.zeros((0, 1, TIMELINE_HORIZON, self.tl_dim), dtype=np.float32),
                "edge_feats": np.zeros((0, 1, 1, EDGE_FEAT_DIM), dtype=np.float32),
                "pad_mask": np.zeros((0, 1), dtype=np.bool_),
                "legal_edges": np.zeros((0, 1, 1), dtype=np.bool_),
                "owned_mask": np.zeros((0, 1), dtype=np.bool_),
                "expiring_mask": np.zeros((0, 1), dtype=np.bool_),
                "p_cnts": np.zeros((0,), dtype=np.int32),
                "cur_max_n": 1,
            }
        kr_arr = np.zeros(m, dtype=np.int32) if k_rots is None else np.asarray(k_rots, dtype=np.int32)
        fx_arr = np.zeros(m, dtype=np.int32) if flip_xs is None else np.asarray(flip_xs, dtype=np.int32)

        # Deduplicate unique active envs so shared physics runs once per game
        uniq_envs: List[int] = []
        env_to_u: Dict[int, int] = {}
        item_sim_idx = np.empty(m, dtype=np.int32)
        max_seen_n = 1
        for pos in range(m):
            ei = int(e_arr[pos])
            u = env_to_u.get(ei)
            if u is None:
                u = len(uniq_envs)
                env_to_u[ei] = u
                uniq_envs.append(ei)
                if trim_n:
                    np_i = self._current_n_planets(ei)
                    if np_i > max_seen_n:
                        max_seen_n = np_i
            item_sim_idx[pos] = u

        cur_max_n = min(self.max_n, max_seen_n) if trim_n else self.max_n
        self._ensure_extract_buffers(m, cur_max_n)

        pf_v = self._buf_pf[: m * cur_max_n * PLANET_FEAT_DIM].reshape(m, cur_max_n, PLANET_FEAT_DIM)
        tf_v = self._buf_tf[: m * cur_max_n * TIMELINE_HORIZON * self.tl_dim].reshape(
            m, cur_max_n, TIMELINE_HORIZON, self.tl_dim
        )
        ef_v = self._buf_ef[: m * cur_max_n * cur_max_n * EDGE_FEAT_DIM].reshape(
            m, cur_max_n, cur_max_n, EDGE_FEAT_DIM
        )
        pm_v = self._buf_pm[: m * cur_max_n].reshape(m, cur_max_n)
        le_v = self._buf_le[: m * cur_max_n * cur_max_n].reshape(m, cur_max_n, cur_max_n)
        om_v = self._buf_om[: m * cur_max_n].reshape(m, cur_max_n)
        exp_v = self._buf_exp[: m * cur_max_n].reshape(m, cur_max_n)
        n_v = self._buf_n[:m]

        if self.use_cpp and _LIB is not None:
            n_uniq = len(uniq_envs)
            u_ptrs = (ctypes.c_void_p * n_uniq)()
            for u, ei in enumerate(uniq_envs):
                u_ptrs[u] = self._c_sim_ptrs[ei]
            _LIB.orbit_batch_extract_features(
                self._pool.handle if self._pool is not None else 0,
                ctypes.cast(u_ptrs, ctypes.c_void_p),
                n_uniq,
                m,
                item_sim_idx.ctypes.data,
                p_arr.ctypes.data,
                kr_arr.ctypes.data,
                fx_arr.ctypes.data,
                cur_max_n,
                self.feature_version,
                pf_v.ctypes.data,
                tf_v.ctypes.data,
                ef_v.ctypes.data,
                pm_v.ctypes.data,
                le_v.ctypes.data,
                om_v.ctypes.data,
                exp_v.ctypes.data,
                n_v.ctypes.data,
            )
            return {
                "planet_feats": pf_v,
                "timeline_feats": tf_v,
                "edge_feats": ef_v,
                "pad_mask": pm_v.astype(np.bool_, copy=False),
                "legal_edges": le_v.astype(np.bool_, copy=False),
                "owned_mask": om_v.astype(np.bool_, copy=False),
                "expiring_mask": exp_v.astype(np.bool_, copy=False),
                "p_cnts": n_v,
                "cur_max_n": cur_max_n,
            }

        # Exact Python fallback
        pf_v.fill(0.0)
        tf_v.fill(0.0)
        ef_v.fill(0.0)
        pm_v.fill(0)
        le_v.fill(0)
        om_v.fill(0)
        exp_v.fill(0)
        shared_by_u: List[Dict[str, Any]] = []
        obs_by_u: List[Dict[str, Any]] = []
        for ei in uniq_envs:
            psim = self._py_sims[ei]
            assert psim is not None
            obs0 = psim.to_observation(player=0)
            obs_by_u.append(obs0)
            shared_by_u.append(build_shared_planet_physics(obs0, max_speed=psim.ship_speed, include_py_tracks=False))

        for pos in range(m):
            u = int(item_sim_idx[pos])
            ei = uniq_envs[u]
            psim = self._py_sims[ei]
            assert psim is not None
            enc = extract_planet_features(
                obs_by_u[u],
                player=int(p_arr[pos]),
                max_speed=psim.ship_speed,
                feature_version=self.feature_version,
                shared_physics=shared_by_u[u],
            )
            n_i = min(len(enc.planet_ids), cur_max_n)
            n_v[pos] = n_i
            if n_i <= 0:
                continue
            kr = int(kr_arr[pos])
            fx = bool(fx_arr[pos])
            pf_i = apply_d4_planet_feats(enc.planet_feats[:n_i], k_rot=kr, flip_x=fx) if (kr or fx) else enc.planet_feats[:n_i]
            tf_raw = enc.timeline_feats[:n_i, :, : self.tl_dim]
            tf_i = apply_d4_timeline_feats(tf_raw, k_rot=kr, flip_x=fx) if (kr or fx) else tf_raw
            pf_v[pos, :n_i] = pf_i
            tf_v[pos, :n_i] = tf_i
            ef_v[pos, :n_i, :n_i] = enc.edge_feats[:n_i, :n_i]
            pm_v[pos, :n_i] = 1
            le_v[pos, :n_i, :n_i] = enc.legal_edges[:n_i, :n_i]
            om_v[pos, :n_i] = enc.owned_mask[:n_i]
            for ex_i in enc.expiring_comet_indices:
                if ex_i < n_i:
                    exp_v[pos, ex_i] = 1

        return {
            "planet_feats": pf_v,
            "timeline_feats": tf_v,
            "edge_feats": ef_v,
            "pad_mask": pm_v.astype(np.bool_, copy=False),
            "legal_edges": le_v.astype(np.bool_, copy=False),
            "owned_mask": om_v.astype(np.bool_, copy=False),
            "expiring_mask": exp_v.astype(np.bool_, copy=False),
            "p_cnts": n_v,
            "cur_max_n": cur_max_n,
        }

    def decode_and_step(
        self,
        active_envs: Sequence[int] | np.ndarray,
        actor_env_pos: Sequence[int] | np.ndarray,
        actor_players: Sequence[int] | np.ndarray,
        actor_cands: np.ndarray,
        *,
        actor_fracs: Optional[np.ndarray] = None,
        force_all_in: bool = True,
        zero_phi_on_done: bool = True,
    ) -> Dict[str, np.ndarray]:
        """Decode target planet indices into exact orbital launch angles and step ``active_envs``."""
        act = np.asarray(active_envs, dtype=np.int32)
        k_sims = int(len(act))
        if k_sims == 0:
            return {
                "done": np.zeros((0,), dtype=np.int32),
                "winner": np.zeros((0,), dtype=np.int32),
                "step": np.zeros((0,), dtype=np.int32),
                "scores": np.zeros((0, 4), dtype=np.int32),
                "pcounts": np.zeros((0, 4), dtype=np.int32),
                "last_alive": np.zeros((0, 4), dtype=np.int32),
                "phi": np.zeros((0, 4), dtype=np.float64),
            }

        a_pos = np.ascontiguousarray(actor_env_pos, dtype=np.int32)
        a_pl = np.ascontiguousarray(actor_players, dtype=np.int32)
        cands = np.ascontiguousarray(actor_cands, dtype=np.int32)
        if cands.ndim == 2:
            cands = cands[:, :, None]
        n_actors, max_n, max_cands = cands.shape
        fracs_c = (
            np.ascontiguousarray(actor_fracs, dtype=np.float32)
            if (actor_fracs is not None and not force_all_in)
            else None
        )

        if self.use_cpp and _LIB is not None:
            for pos in range(k_sims):
                self._c_step_ptrs[pos] = self._c_sim_ptrs[int(act[pos])]
            _LIB.orbit_batch_decode_and_step(
                self._pool.handle if self._pool is not None else 0,
                ctypes.cast(self._c_step_ptrs, ctypes.c_void_p),
                k_sims,
                max_n,
                max_cands,
                n_actors,
                a_pos.ctypes.data,
                a_pl.ctypes.data,
                cands.ctypes.data,
                fracs_c.ctypes.data if fracs_c is not None else 0,
                1 if force_all_in else 0,
                1 if zero_phi_on_done else 0,
                self._step_done.ctypes.data,
                self._step_winner.ctypes.data,
                self._step_step.ctypes.data,
                self._step_scores.ctypes.data,
                self._step_pcounts.ctypes.data,
                self._step_last_alive.ctypes.data,
                self._step_phi.ctypes.data,
            )
            self.done[act] = self._step_done[:k_sims]
            self.winner[act] = self._step_winner[:k_sims]
            self.step_count[act] = self._step_step[:k_sims]
            self.scores[act] = self._step_scores[:k_sims]
            self.pcounts[act] = self._step_pcounts[:k_sims]
            self.last_alive[act] = self._step_last_alive[:k_sims]
            self.phi[act] = self._step_phi[:k_sims]
            return {
                "done": self._step_done[:k_sims].copy(),
                "winner": self._step_winner[:k_sims].copy(),
                "step": self._step_step[:k_sims].copy(),
                "scores": self._step_scores[:k_sims].copy(),
                "pcounts": self._step_pcounts[:k_sims].copy(),
                "last_alive": self._step_last_alive[:k_sims].copy(),
                "phi": self._step_phi[:k_sims].copy(),
            }

        # Exact Python fallback
        sim_actor_map: Dict[Tuple[int, int], int] = {}
        for a_i in range(n_actors):
            sim_actor_map[(int(a_pos[a_i]), int(a_pl[a_i]))] = a_i

        for pos in range(k_sims):
            ei = int(act[pos])
            psim = self._py_sims[ei]
            assert psim is not None
            na = int(psim.num_agents)
            if not psim.done:
                obs0 = psim.to_observation(player=0)
                sh = build_shared_planet_physics(obs0, max_speed=psim.ship_speed, include_py_tracks=True)
                planets = sh["planets"]
                n_p = min(len(planets), max_n)
                acts: List[List[List[float]]] = [[] for _ in range(na)]
                for p in range(na):
                    a_i = sim_actor_map.get((pos, p), -1)
                    if a_i < 0:
                        continue
                    for i_p in range(n_p):
                        pl_row = planets[i_p]
                        if int(pl_row[1]) != p or int(pl_row[5]) <= 0:
                            continue
                        avail = int(pl_row[5])
                        if force_all_in or fracs_c is None:
                            send_ships = avail
                        else:
                            f = min(1.0, max(0.05, float(fracs_c[a_i, i_p])))
                            send_ships = max(1, min(avail, int(round(avail * f))))
                        for ci in range(max_cands):
                            dst = int(cands[a_i, i_p, ci])
                            if dst < 0 or dst >= n_p or dst == i_p:
                                break
                            sol = solve_intercept(
                                pl_row,
                                planets[dst],
                                send_ships,
                                planets,
                                sh["step"],
                                sh["ang_vel"],
                                sh["initial_by_id"],
                                comet_lookup=sh["comet_lookup"],
                                tracks=sh["tracks"],
                                max_eta=MAX_ROUTE_ETA,
                                max_speed=psim.ship_speed,
                            )
                            if sol is not None:
                                acts[p].append([int(pl_row[0]), float(sol.angle), int(send_ships)])
                                break
                psim.step(acts)

            self._step_done[pos] = 1 if psim.done else 0
            self._step_winner[pos] = int(psim.winner())
            self._step_step[pos] = int(psim.step_count)
            sc_list = psim.scores()
            for p in range(4):
                if p < na:
                    self._step_scores[pos, p] = int(sc_list[p])
                    self._step_pcounts[pos, p] = sum(1 for pl in psim.planets if int(pl[1]) == p)
                    alive_p = (self._step_scores[pos, p] > 0) or (self._step_pcounts[pos, p] > 0)
                    if alive_p:
                        self.last_alive[ei, p] = int(psim.step_count)
                    self._step_last_alive[pos, p] = int(self.last_alive[ei, p])
                    self._step_phi[pos, p] = 0.0 if (zero_phi_on_done and psim.done) else float(evaluate_state(psim, p))
                else:
                    self._step_scores[pos, p] = 0
                    self._step_pcounts[pos, p] = 0
                    self._step_last_alive[pos, p] = 0
                    self._step_phi[pos, p] = 0.0

        self.done[act] = self._step_done[:k_sims]
        self.winner[act] = self._step_winner[:k_sims]
        self.step_count[act] = self._step_step[:k_sims]
        self.scores[act] = self._step_scores[:k_sims]
        self.pcounts[act] = self._step_pcounts[:k_sims]
        self.last_alive[act] = self._step_last_alive[:k_sims]
        self.phi[act] = self._step_phi[:k_sims]
        return {
            "done": self._step_done[:k_sims].copy(),
            "winner": self._step_winner[:k_sims].copy(),
            "step": self._step_step[:k_sims].copy(),
            "scores": self._step_scores[:k_sims].copy(),
            "pcounts": self._step_pcounts[:k_sims].copy(),
            "last_alive": self._step_last_alive[:k_sims].copy(),
            "phi": self._step_phi[:k_sims].copy(),
        }

    def terminal_rewards(self, env_idx: int) -> np.ndarray:
        """Return exact terminal reward vector in ``[-1, +1]`` for all players in ``env_idx``."""
        i = int(env_idx)
        na = int(self.num_agents[i])
        out = np.zeros(na, dtype=np.float32)
        if na == 2:
            w = int(self.winner[i])
            if w == 0:
                out[0], out[1] = 1.0, -1.0
            elif w == 1:
                out[0], out[1] = -1.0, 1.0
            else:
                s0, s1 = int(self.scores[i, 0]), int(self.scores[i, 1])
                if s0 > s1:
                    out[0], out[1] = 1.0, -1.0
                elif s1 > s0:
                    out[0], out[1] = -1.0, 1.0
            return out

        # 4P FFA exact placement order: (score > 0, final_score, last_alive_step)
        keys = [
            (1 if int(self.scores[i, p]) > 0 else 0, int(self.scores[i, p]), int(self.last_alive[i, p]))
            for p in range(na)
        ]
        for p in range(na):
            kp = keys[p]
            better = sum(1 for q in range(na) if keys[q] > kp)
            tied = sum(1 for q in range(na) if keys[q] == kp)
            # Average reward across tied placement slots
            r_sum = sum(FFA4P_RANK_REWARDS[min(3, better + t)] for t in range(tied))
            out[p] = float(r_sum / max(1, tied))
        return out
