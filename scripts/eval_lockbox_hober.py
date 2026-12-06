#!/usr/bin/env python3
"""Fast multi-worker Lockbox200 (`#2 Hober Malloc`), mirror, and 4P FFA evaluator.

Uses C++ ``FastOrbitSim`` (100% tick-for-tick Kaggle Orbit Wars parity) and
``FastHoberSparringModel(rotation_tta=True, launch_threshold=0.53)`` across
``spawn`` CPU workers, with zero ``kaggle_environments`` runtime overhead.

Supports:
  - Single checkpoint (4x rotational decoupled-logit TTA)
  - Multi-checkpoint decoupled-logit pure ensembles (``--checkpoints a.pt,b.pt,c.pt``)
  - 2P Lockbox vs exact 4x-TTA ``#2 Hober Malloc`` (``--mode 2p_hober``)
  - 2P mirror vs a reference checkpoint (``--mode 2p_ckpt --opponent-ckpt ...``)
  - 4P FFA vs 3x ``subham_v14`` (``--mode 4p_subham``)
  - Solo 1-thread latency reporting (``--workers 1``) + JSON export (``--json-out``)
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from orbit_wars_bot.fast_sim import FastOrbitSim  # noqa: E402
from orbit_wars_bot.fast_sim_cpp import CppFastOrbitSim, HAS_ORBIT_SIM_CPP  # noqa: E402
from orbit_wars_bot.planet_transformer import (  # noqa: E402
    EDGE_FEAT_DIM,
    PLANET_FEAT_DIM,
    TIMELINE_HORIZON,
    EncodedPlanetState,
    EnsemblePlanetTransformerAgent,
    PlanetTransformerAgent,
    apply_d4_planet_feats,
    apply_d4_timeline_feats,
    build_shared_planet_physics,
    extract_planet_features,
)

HOBER_ANCHOR_ELO = 1800.1

_WORKER_CAND_CACHE: Dict[Tuple[Any, ...], Any] = {}
_WORKER_OPP_CACHE: Dict[Tuple[Any, ...], Any] = {}
_WORKER_HOBER: Any = None
_WORKER_SUBHAM: Any = None


def _configure_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
    os.environ["JAX_PLATFORM_NAME"] = "cpu"
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    torch.set_num_threads(1)


def _get_worker_hober(prefer_gpu: bool = False):
    global _WORKER_HOBER
    if _WORKER_HOBER is None:
        from orbit_wars_bot.hober_sparring import FastHoberSparringModel

        _WORKER_HOBER = FastHoberSparringModel(prefer_gpu=prefer_gpu)
    return _WORKER_HOBER


def _get_worker_subham():
    global _WORKER_SUBHAM
    if _WORKER_SUBHAM is None:
        import contextlib
        import io

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            from evaluate import resolve_agent

            _WORKER_SUBHAM = resolve_agent("subham_v14")
    return _WORKER_SUBHAM


def _build_pt_agent(
    ckpts: Tuple[str, ...],
    weights: Optional[Tuple[float, ...]],
    *,
    launch_threshold: float,
    force_all_in: bool,
    decoupled_logit: bool,
    use_d4_tta: bool = True,
    device: str = "cpu",
):
    if len(ckpts) == 1:
        return PlanetTransformerAgent(
            checkpoint_path=ckpts[0],
            launch_threshold=launch_threshold,
            use_rot_tta=not use_d4_tta,
            use_d4_tta=use_d4_tta,
            force_all_in=force_all_in,
            decoupled_logit_tta=decoupled_logit,
            device=device,
        )
    return EnsemblePlanetTransformerAgent(
        checkpoint_paths=ckpts,
        weights=weights,
        launch_threshold=launch_threshold,
        use_rot_tta=not use_d4_tta,
        use_d4_tta=use_d4_tta,
        force_all_in=force_all_in,
        decoupled_logit=decoupled_logit,
        device=device,
    )


def _get_candidate_agent(
    ckpts: Tuple[str, ...],
    weights: Optional[Tuple[float, ...]],
    launch_threshold: float,
    force_all_in: bool,
    decoupled_logit: bool,
    use_d4_tta: bool = True,
):
    key = (ckpts, weights, launch_threshold, force_all_in, decoupled_logit, use_d4_tta)
    ag = _WORKER_CAND_CACHE.get(key)
    if ag is None:
        ag = _build_pt_agent(
            ckpts,
            weights,
            launch_threshold=launch_threshold,
            force_all_in=force_all_in,
            decoupled_logit=decoupled_logit,
            use_d4_tta=use_d4_tta,
        )
        _WORKER_CAND_CACHE[key] = ag
    return ag


def _get_opponent_ckpt_agent(
    ckpts: Tuple[str, ...],
    launch_threshold: float,
    force_all_in: bool,
    decoupled_logit: bool,
    use_d4_tta: bool = True,
):
    key = (ckpts, launch_threshold, force_all_in, decoupled_logit, use_d4_tta)
    ag = _WORKER_OPP_CACHE.get(key)
    if ag is None:
        ag = _build_pt_agent(
            ckpts,
            None,
            launch_threshold=launch_threshold,
            force_all_in=force_all_in,
            decoupled_logit=decoupled_logit,
            use_d4_tta=use_d4_tta,
        )
        _WORKER_OPP_CACHE[key] = ag
    return ag


def _act_pt_with_shared(
    agent: Any,
    obs_player: Optional[Dict[str, Any]],
    shared_phys: Dict[str, Any],
    max_speed: float,
    player: Optional[int] = None,
) -> List[List[float]]:
    if isinstance(agent, EnsemblePlanetTransformerAgent):
        enc_by_fv = {}
        for fv in sorted({a.feature_version for a in agent.agents}):
            enc_by_fv[fv] = extract_planet_features(
                obs_player, player=player, max_speed=max_speed, feature_version=fv, shared_physics=shared_phys
            )
        base_enc = enc_by_fv[agent.agents[0].feature_version]
        if not base_enc.planet_ids or not np.any(base_enc.owned_mask):
            return []
        probs, fracs, _ = agent.predict_probs_and_value(base_enc, enc_by_fv=enc_by_fv)
        return agent.agents[0]._decode_plan(
            base_enc,
            probs,
            fracs,
            launch_threshold=agent.launch_threshold,
            force_all_in=agent.force_all_in,
            max_speed=max_speed,
        )

    enc = extract_planet_features(
        obs_player,
        player=player,
        max_speed=max_speed,
        feature_version=agent.feature_version,
        shared_physics=shared_phys,
    )
    if not enc.planet_ids or not np.any(enc.owned_mask):
        return []
    probs, fracs, _ = agent.predict_probs_and_value(enc)
    return agent._decode_plan(
        enc,
        probs,
        fracs,
        launch_threshold=agent.launch_threshold,
        force_all_in=agent.force_all_in,
        max_speed=max_speed,
    )


@torch.no_grad()
def _predict_single_agent_tta_batch(
    agent: PlanetTransformerAgent,
    encs: Sequence[EncodedPlanetState],
    *,
    amp_bf16: bool = False,
    max_views_per_chunk: int = 256,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Run batched (B x K_tta) forward pass matching PlanetTransformerAgent.predict_probs_and_value."""
    m = len(encs)
    if m == 0:
        return [], []
    ns = [len(e.planet_ids) for e in encs]
    max_n = max(ns)
    if max_n == 0:
        return (
            [np.zeros((0, 1), dtype=np.float32) for _ in range(m)],
            [np.zeros((0, 0), dtype=np.float32) for _ in range(m)],
        )

    syms = agent._tta_symmetries()
    k_views = len(syms)
    tl_dim = int(agent.timeline_dim)
    b_tot = m * k_views
    pf_np = np.zeros((b_tot, max_n, PLANET_FEAT_DIM), dtype=np.float32)
    tf_np = np.zeros((b_tot, max_n, TIMELINE_HORIZON, tl_dim), dtype=np.float32)
    ef_np = np.zeros((b_tot, max_n, max_n, EDGE_FEAT_DIM), dtype=np.float32)
    pm_np = np.zeros((b_tot, max_n), dtype=bool)
    le_np = np.zeros((b_tot, max_n, max_n), dtype=bool)

    for b_idx, (e, n_i) in enumerate(zip(encs, ns)):
        if n_i == 0:
            for v_idx in range(k_views):
                pm_np[b_idx * k_views + v_idx, 0] = True
            continue
        tf_base = e.timeline_feats[..., :tl_dim]
        for v_idx, (k_rot, flip_x) in enumerate(syms):
            row = b_idx * k_views + v_idx
            pf_np[row, :n_i] = (
                apply_d4_planet_feats(e.planet_feats, k_rot=k_rot, flip_x=flip_x)
                if (k_rot or flip_x)
                else e.planet_feats
            )
            tf_np[row, :n_i] = (
                apply_d4_timeline_feats(tf_base, k_rot=k_rot, flip_x=flip_x)
                if (k_rot or flip_x)
                else tf_base
            )
            ef_np[row, :n_i, :n_i] = e.edge_feats
            pm_np[row, :n_i] = True
            le_np[row, :n_i, :n_i] = e.legal_edges

    dev = agent.device
    use_bf16 = bool(amp_bf16 and dev.type == "cuda" and torch.cuda.is_bf16_supported())
    want_frac = not agent.force_all_in
    games_per_chunk = max(1, int(max_views_per_chunk) // max(1, k_views))

    probs_out: List[np.ndarray] = []
    fracs_out: List[np.ndarray] = []
    for g0 in range(0, m, games_per_chunk):
        g1 = min(m, g0 + games_per_chunk)
        r0 = g0 * k_views
        r1 = g1 * k_views
        c_games = g1 - g0
        pf_t = torch.from_numpy(pf_np[r0:r1]).to(dev, non_blocking=(dev.type == "cuda"))
        tf_t = torch.from_numpy(tf_np[r0:r1]).to(dev, non_blocking=(dev.type == "cuda"))
        ef_t = torch.from_numpy(ef_np[r0:r1]).to(dev, non_blocking=(dev.type == "cuda"))
        pm_t = torch.from_numpy(pm_np[r0:r1]).to(dev, non_blocking=(dev.type == "cuda"))
        le_t = torch.from_numpy(le_np[r0:r1]).to(dev, non_blocking=(dev.type == "cuda"))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits, fracs, _ = agent.model(
                pf_t,
                tf_t,
                ef_t,
                pm_t,
                legal_edges=le_t,
                compute_frac=want_frac,
            )
        logits = logits.float().view(c_games, k_views, max_n, max_n + 1)
        le_g = le_t.view(c_games, k_views, max_n, max_n)[:, 0]  # (c_games, max_n, max_n)
        hold_ones = torch.ones((c_games, max_n, 1), dtype=torch.bool, device=dev)
        mask_g = torch.cat([hold_ones, le_g], dim=-1)  # (c_games, max_n, max_n+1)
        logits = logits.masked_fill(~mask_g.unsqueeze(1), -1e9)
        if agent.decoupled_logit_tta and k_views > 1 and getattr(agent.model, "arch_version", 1) >= 2:
            lp_all = F.log_softmax(logits, dim=-1)
            lp_h = lp_all[..., 0]
            has_l = le_g.any(dim=-1)
            safe_l = le_g | (~has_l.unsqueeze(-1))
            lp_l = torch.logsumexp(lp_all[..., 1:].masked_fill(~safe_l.unsqueeze(1), -1e9), dim=-1)
            launch_z = (lp_l - lp_h).clamp(-15.0, 15.0)
            mean_p_l = torch.where(has_l, torch.sigmoid(launch_z.mean(dim=1)), torch.zeros_like(has_l, dtype=torch.float32))
            cond_tgt = (lp_all[..., 1:] - lp_l.unsqueeze(-1)).masked_fill(~safe_l.unsqueeze(1), -1e9)
            mean_p_t = F.softmax(cond_tgt.mean(dim=1).masked_fill(~safe_l, -1e9), dim=-1).masked_fill(~le_g, 0.0)
            probs_chunk = torch.cat([(1.0 - mean_p_l).unsqueeze(-1), mean_p_l.unsqueeze(-1) * mean_p_t], dim=-1).cpu().numpy()
        else:
            probs_chunk = F.softmax(logits, dim=-1).mean(dim=1).cpu().numpy()

        fracs_chunk = (
            fracs.float().view(c_games, k_views, max_n, max_n).mean(dim=1).cpu().numpy()
            if fracs is not None
            else None
        )
        for local_i in range(c_games):
            n_i = ns[g0 + local_i]
            if n_i == 0:
                probs_out.append(np.zeros((0, 1), dtype=np.float32))
                fracs_out.append(np.zeros((0, 0), dtype=np.float32))
            else:
                probs_out.append(probs_chunk[local_i, :n_i, : n_i + 1])
                fracs_out.append(
                    fracs_chunk[local_i, :n_i, :n_i]
                    if fracs_chunk is not None
                    else np.ones((n_i, n_i), dtype=np.float32)
                )
    return probs_out, fracs_out


def _act_pt_batch_with_shared(
    agent: Any,
    obs_list: Sequence[Optional[Dict[str, Any]]],
    shared_phys_list: Sequence[Dict[str, Any]],
    max_speeds: Sequence[float],
    *,
    players: Optional[Sequence[int]] = None,
    amp_bf16: bool = False,
) -> List[List[List[float]]]:
    """Batched TTA inference + C++ intercept decoding for single or ensemble PT agents."""
    m = len(obs_list)
    if m == 0:
        return []
    pl_list: Sequence[Optional[int]] = players if players is not None else [None] * m
    if isinstance(agent, EnsemblePlanetTransformerAgent):
        fvs = sorted({a.feature_version for a in agent.agents})
        encs_by_fv: Dict[int, List[EncodedPlanetState]] = {
            fv: [
                extract_planet_features(obs, player=pl, max_speed=spd, feature_version=fv, shared_physics=sh)
                for obs, pl, sh, spd in zip(obs_list, pl_list, shared_phys_list, max_speeds)
            ]
            for fv in fvs
        }
        base_encs = encs_by_fv[agent.agents[0].feature_version]
        active = [i for i, e in enumerate(base_encs) if e.planet_ids and np.any(e.owned_mask)]
        out_moves: List[List[List[float]]] = [[] for _ in range(m)]
        if not active:
            return out_moves

        per_agent_probs: List[List[np.ndarray]] = []
        per_agent_fracs: List[List[np.ndarray]] = []
        for sub_ag in agent.agents:
            sub_encs = [encs_by_fv[sub_ag.feature_version][i] for i in active]
            p_list, f_list = _predict_single_agent_tta_batch(sub_ag, sub_encs, amp_bf16=amp_bf16)
            per_agent_probs.append(p_list)
            per_agent_fracs.append(f_list)

        decoder = agent.agents[0]
        for pos, g_idx in enumerate(active):
            enc = base_encs[g_idx]
            n = len(enc.planet_ids)
            fracs_acc = np.zeros((n, n), dtype=np.float64)
            if agent.decoupled_logit:
                legal = enc.legal_edges
                has_legal = np.any(legal, axis=-1, keepdims=True)
                launch_logit_acc = np.zeros((n, 1), dtype=np.float64)
                log_tgt_acc = np.zeros((n, n), dtype=np.float64)
                for a_idx, w in enumerate(agent.weights):
                    p = per_agent_probs[a_idx][pos]
                    f = per_agent_fracs[a_idx][pos]
                    p_hold_k = np.clip(p[:, :1].astype(np.float64), 1e-6, 1.0 - 1e-6)
                    p_launch_k = 1.0 - p_hold_k
                    launch_logit_acc += w * (np.log(p_launch_k) - np.log(p_hold_k))
                    cond_k = np.where(
                        legal,
                        np.clip(p[:, 1:].astype(np.float64) / np.maximum(p_launch_k, 1e-7), 1e-8, 1.0),
                        1.0,
                    )
                    log_tgt_acc += w * np.log(cond_k)
                    fracs_acc += w * f
                p_launch = 1.0 / (1.0 + np.exp(-np.clip(launch_logit_acc, -20.0, 20.0)))
                p_hold = 1.0 - p_launch
                masked_tgt = np.where(legal, log_tgt_acc, -1e9)
                max_t = np.max(masked_tgt, axis=-1, keepdims=True)
                exp_t = np.where(legal, np.exp(masked_tgt - max_t), 0.0)
                sum_t = np.sum(exp_t, axis=-1, keepdims=True)
                p_tgt = np.where(has_legal & (sum_t > 0.0), exp_t / np.maximum(sum_t, 1e-12), 0.0)
                probs = np.concatenate([p_hold, p_launch * p_tgt], axis=-1).astype(np.float32)
            else:
                probs_acc = np.zeros((n, n + 1), dtype=np.float64)
                for a_idx, w in enumerate(agent.weights):
                    probs_acc += w * per_agent_probs[a_idx][pos]
                    fracs_acc += w * per_agent_fracs[a_idx][pos]
                probs = probs_acc.astype(np.float32)
            out_moves[g_idx] = decoder._decode_plan(
                enc,
                probs,
                fracs_acc.astype(np.float32),
                launch_threshold=agent.launch_threshold,
                force_all_in=agent.force_all_in,
                max_speed=max_speeds[g_idx],
            )
        return out_moves

    encs = [
        extract_planet_features(obs, player=pl, max_speed=spd, feature_version=agent.feature_version, shared_physics=sh)
        for obs, pl, sh, spd in zip(obs_list, pl_list, shared_phys_list, max_speeds)
    ]
    active = [i for i, e in enumerate(encs) if e.planet_ids and np.any(e.owned_mask)]
    out_moves = [[] for _ in range(m)]
    if not active:
        return out_moves
    p_list, f_list = _predict_single_agent_tta_batch(agent, [encs[i] for i in active], amp_bf16=amp_bf16)
    for pos, g_idx in enumerate(active):
        out_moves[g_idx] = agent._decode_plan(
            encs[g_idx],
            p_list[pos],
            f_list[pos],
            launch_threshold=agent.launch_threshold,
            force_all_in=agent.force_all_in,
            max_speed=max_speeds[g_idx],
        )
    return out_moves


def _run_batched_eval(
    tasks: Sequence[Tuple[Any, ...]],
    *,
    device_str: str,
    amp_bf16: bool,
    eval_batch: int,
) -> List[Dict[str, Any]]:
    """Run 2P Lockbox or Mirror tasks in lockstep batches on CUDA (or CPU) for ~10-20x speedup."""
    if not tasks:
        return []
    _, _, _, mode, ckpts, weights, opp_ckpts, launch_threshold, force_all_in, decoupled_logit, use_d4_tta, max_steps, hober_tta = tasks[0]
    assert mode in ("2p_hober", "2p_ckpt")
    cand = _build_pt_agent(
        ckpts,
        weights,
        launch_threshold=launch_threshold,
        force_all_in=force_all_in,
        decoupled_logit=decoupled_logit,
        use_d4_tta=use_d4_tta,
        device=device_str,
    )
    prefer_gpu = device_str.startswith("cuda")
    hober = _get_worker_hober(prefer_gpu=prefer_gpu) if mode == "2p_hober" else None
    hober_light_fn = None
    if hober is not None:
        from orbit_wars_bot.hober_sparring import build_hober_lightweight_state

        hober_light_fn = build_hober_lightweight_state
        hober.warmup_smoke()
    opp_pt = (
        _build_pt_agent(
            opp_ckpts,
            None,
            launch_threshold=launch_threshold,
            force_all_in=force_all_in,
            decoupled_logit=decoupled_logit,
            use_d4_tta=use_d4_tta,
            device=device_str,
        )
        if mode == "2p_ckpt"
        else None
    )

    rows: List[Dict[str, Any]] = []
    use_cpp = bool(HAS_ORBIT_SIM_CPP)
    batch_sz = max(1, int(eval_batch))
    for b0 in range(0, len(tasks), batch_sz):
        chunk = tasks[b0 : b0 + batch_sz]
        m = len(chunk)
        if use_cpp:
            sims: List[Any] = [CppFastOrbitSim.from_seed(seed=int(t[1]), num_agents=2, max_steps=int(t[11])) for t in chunk]
        else:
            sims = [FastOrbitSim.from_seed(seed=int(t[1]), num_agents=2, max_steps=int(t[11])) for t in chunk]
        cand_slots = [int(t[2]) for t in chunk]
        lats: List[List[float]] = [[] for _ in range(m)]
        done = [s.done for s in sims]

        while not all(done):
            active = [i for i in range(m) if not done[i]]
            cand_obs: List[Optional[Dict[str, Any]]] = []
            opp_obs: List[Optional[Dict[str, Any]]] = []
            cand_pls: List[int] = []
            opp_pls: List[int] = []
            sh_list: List[Dict[str, Any]] = []
            spds: List[float] = []
            for idx in active:
                sim = sims[idx]
                cs = cand_slots[idx]
                oslot = 1 - cs
                if use_cpp:
                    sh = sim.build_shared_physics(include_py_tracks=False, include_py_futures=False)
                    cand_obs.append(None)
                    opp_obs.append(None)
                else:
                    obs_p0 = sim.to_observation(player=0)
                    sh = build_shared_planet_physics(obs_p0, max_speed=sim.ship_speed, include_py_tracks=False)
                    cand_obs.append(obs_p0 if cs == 0 else {**obs_p0, "player": cs})
                    opp_obs.append(obs_p0 if oslot == 0 else {**obs_p0, "player": oslot})
                cand_pls.append(cs)
                opp_pls.append(oslot)
                sh_list.append(sh)
                spds.append(sim.ship_speed)

            t0 = time.perf_counter()
            cand_moves = _act_pt_batch_with_shared(
                cand, cand_obs, sh_list, spds, players=cand_pls, amp_bf16=amp_bf16
            )
            dt_per_game_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(active))

            if hober is not None:
                assert hober_light_fn is not None
                opp_encs = [
                    hober_light_fn(sh, 1 - cand_slots[idx])
                    for idx, sh in zip(active, sh_list)
                ]
                opp_moves = hober.act_batch(
                    opp_encs,
                    sh_list,
                    rotation_tta=hober_tta,
                    launch_threshold=0.53,
                    temperature=0.0,
                )
            else:
                assert opp_pt is not None
                opp_moves = _act_pt_batch_with_shared(
                    opp_pt, opp_obs, sh_list, spds, players=opp_pls, amp_bf16=amp_bf16
                )

            for pos, idx in enumerate(active):
                cs = cand_slots[idx]
                acts = [[], []]
                acts[cs] = cand_moves[pos]
                acts[1 - cs] = opp_moves[pos]
                sims[idx].step(acts)
                lats[idx].append(dt_per_game_ms)
                if sims[idx].done:
                    done[idx] = True

        for i, t in enumerate(chunk):
            sim = sims[i]
            cs = cand_slots[i]
            winner = sim.winner()
            if winner == cs:
                outcome, score, rank = "W", 1.0, 1.0
            elif winner < 0:
                outcome, score, rank = "D", 0.5, 1.5
            else:
                outcome, score, rank = "L", 0.0, 2.0
            rows.append(
                {
                    "game_idx": int(t[0]),
                    "seed": int(t[1]),
                    "slot": cs,
                    "outcome": outcome,
                    "score": score,
                    "rank": rank,
                    "steps": int(sim.step_count),
                    "latencies_ms": lats[i],
                }
            )
    return rows


def _run_one_game(task: Tuple[Any, ...]) -> Dict[str, Any]:
    _configure_worker()
    (
        game_idx,
        seed,
        cand_slot,
        mode,
        ckpts,
        weights,
        opp_ckpts,
        launch_threshold,
        force_all_in,
        decoupled_logit,
        use_d4_tta,
        max_steps,
        hober_tta,
    ) = task

    num_players = 4 if mode == "4p_subham" else 2
    cand = _get_candidate_agent(ckpts, weights, launch_threshold, force_all_in, decoupled_logit, use_d4_tta)
    hober = _get_worker_hober() if mode == "2p_hober" else None
    subham = _get_worker_subham() if mode == "4p_subham" else None
    opp_pt = (
        _get_opponent_ckpt_agent(opp_ckpts, launch_threshold, force_all_in, decoupled_logit, use_d4_tta)
        if mode == "2p_ckpt"
        else None
    )

    use_cpp = bool(HAS_ORBIT_SIM_CPP and mode != "4p_subham")
    if use_cpp:
        sim: Any = CppFastOrbitSim.from_seed(seed=seed, num_agents=num_players, max_steps=max_steps)
        cfg_dict = None
    else:
        sim = FastOrbitSim.from_seed(seed=seed, num_agents=num_players, max_steps=max_steps)
        cfg_dict = sim.to_config()
    last_alive = [0] * num_players
    latencies_ms: List[float] = []

    while not sim.done:
        if use_cpp:
            obs_p0 = None
            shared_phys = sim.build_shared_physics(include_py_tracks=False, include_py_futures=False)
        else:
            obs_p0 = sim.to_observation(player=0)
            shared_phys = build_shared_planet_physics(obs_p0, max_speed=sim.ship_speed, include_py_tracks=False)
        actions: List[List[List[float]]] = []
        for pid in range(num_players):
            obs_pid = None if obs_p0 is None else (obs_p0 if pid == 0 else {**obs_p0, "player": pid})
            if pid == cand_slot:
                t0 = time.perf_counter()
                mv = _act_pt_with_shared(cand, obs_pid, shared_phys, sim.ship_speed, player=pid)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            elif hober is not None:
                from orbit_wars_bot.hober_sparring import build_hober_lightweight_state

                enc_h = build_hober_lightweight_state(shared_phys, pid)
                mv = hober.act_batch(
                    [enc_h],
                    [shared_phys],
                    rotation_tta=hober_tta,
                    launch_threshold=0.53,
                    temperature=0.0,
                )[0]
            elif opp_pt is not None:
                mv = _act_pt_with_shared(opp_pt, obs_pid, shared_phys, sim.ship_speed, player=pid)
            else:
                assert subham is not None and obs_pid is not None
                mv = subham(obs_pid, cfg_dict) or []
            actions.append(mv)
        sim.step(actions)
        if num_players > 2:
            sc = sim.scores()
            for pid in range(num_players):
                if sc[pid] > 0:
                    last_alive[pid] = sim.step_count

    if num_players == 2:
        winner = sim.winner()
        if winner == cand_slot:
            outcome = "W"
            score = 1.0
            rank = 1.0
        elif winner < 0:
            outcome = "D"
            score = 0.5
            rank = 1.5
        else:
            outcome = "L"
            score = 0.0
            rank = 2.0
    else:
        sc = sim.scores()
        order = sorted(range(num_players), key=lambda i: (sc[i], last_alive[i]), reverse=True)
        rank = float(order.index(cand_slot) + 1)
        if rank == 1.0:
            outcome = "W"
            score = 1.0
        else:
            outcome = "L"
            score = 0.0

    return {
        "game_idx": game_idx,
        "seed": seed,
        "slot": cand_slot,
        "outcome": outcome,
        "score": score,
        "rank": rank,
        "steps": int(sim.step_count),
        "latencies_ms": latencies_ms,
    }


def anchored_elo(win_rate: float, anchor_elo: float = HOBER_ANCHOR_ELO) -> float:
    p = min(max(float(win_rate), 1e-4), 1.0 - 1e-4)
    return float(anchor_elo - 400.0 * math.log10((1.0 - p) / p))


def summarize_results(
    rows: Sequence[Dict[str, Any]],
    *,
    label: str,
    mode: str,
    seed_base: int,
    checkpoints: Sequence[str],
    weights: Optional[Sequence[float]],
    block_size: int = 50,
    elapsed_sec: float = 0.0,
) -> Dict[str, Any]:
    rows_sorted = sorted(rows, key=lambda r: int(r["game_idx"]))
    n = len(rows_sorted)
    wins = sum(1 for r in rows_sorted if r["outcome"] == "W")
    draws = sum(1 for r in rows_sorted if r["outcome"] == "D")
    losses = sum(1 for r in rows_sorted if r["outcome"] == "L")
    score_sum = sum(float(r["score"]) for r in rows_sorted)
    wr = score_sum / max(1, n)
    avg_rank = float(np.mean([r["rank"] for r in rows_sorted])) if n else 0.0
    avg_steps = float(np.mean([r["steps"] for r in rows_sorted])) if n else 0.0

    all_lats: List[float] = []
    for r in rows_sorted:
        all_lats.extend(r["latencies_ms"])
    lat_arr = np.asarray(all_lats, dtype=np.float64) if all_lats else np.zeros(1, dtype=np.float64)

    blocks = []
    if n >= block_size and block_size > 0:
        for b0 in range(0, n, block_size):
            chunk = rows_sorted[b0 : b0 + block_size]
            if not chunk:
                continue
            bw = sum(float(r["score"]) for r in chunk)
            blocks.append(
                {
                    "seed_start": int(chunk[0]["seed"]),
                    "seed_end": int(chunk[-1]["seed"]),
                    "score": bw,
                    "games": len(chunk),
                }
            )

    seat_stats: Dict[str, Dict[str, Any]] = {}
    for slot in sorted({int(r["slot"]) for r in rows_sorted}):
        sub = [r for r in rows_sorted if int(r["slot"]) == slot]
        seat_stats[f"P{slot}"] = {
            "score": sum(float(r["score"]) for r in sub),
            "games": len(sub),
        }

    return {
        "label": label,
        "mode": mode,
        "seed_base": int(seed_base),
        "games": n,
        "checkpoints": list(checkpoints),
        "weights": list(weights) if weights is not None else None,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score": score_sum,
        "win_rate": wr,
        "anchored_elo": anchored_elo(wr) if mode == "2p_hober" else None,
        "avg_rank": avg_rank,
        "avg_steps": avg_steps,
        "latency_ms": {
            "mean": float(lat_arr.mean()),
            "p50": float(np.percentile(lat_arr, 50)),
            "p95": float(np.percentile(lat_arr, 95)),
            "max": float(lat_arr.max()),
        },
        "blocks": blocks,
        "seats": seat_stats,
        "elapsed_sec": float(elapsed_sec),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Parallel Lockbox200 (#2 Hober), mirror, and 4P FFA evaluator.")
    parser.add_argument("--checkpoints", required=True, help="Comma-separated checkpoint path(s).")
    parser.add_argument("--weights", default="", help="Optional comma-separated ensemble weights.")
    parser.add_argument("--label", default="", help="Display label for reports.")
    parser.add_argument("--mode", choices=["2p_hober", "2p_ckpt", "4p_subham"], default="2p_hober")
    parser.add_argument("--opponent-ckpt", default="", help="Opponent checkpoint(s) for --mode 2p_ckpt.")
    parser.add_argument("--seed-base", type=int, default=1800)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 2))
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu", help="Inference device ('auto'/'cuda' enables batched GPU lockstep eval for 2P modes).")
    parser.add_argument("--amp-bf16", action="store_true", help="Use CUDA bfloat16 autocast during batched GPU eval.")
    parser.add_argument("--eval-batch", type=int, default=0, help="Lockstep batch size for batched eval (0=auto: 64 on CUDA, 1 on CPU).")
    parser.add_argument("--launch-threshold", type=float, default=0.53)
    parser.add_argument("--rot-tta-only", action="store_true", help="Use 4x rotational TTA instead of standard 8x D4 TTA (faster screening).")
    parser.add_argument("--no-all-in", action="store_true", help="Disable force_all_in.")
    parser.add_argument("--no-decoupled-logit", action="store_true", help="Use prob-space averaging instead of decoupled-logit.")
    parser.add_argument("--no-hober-tta", action="store_true", help="Disable 4x TTA on Hober (not recommended for Lockbox).")
    parser.add_argument("--json-out", default="", help="Optional JSON summary output path.")
    args = parser.parse_args(argv)

    ckpts = tuple(p.strip() for p in args.checkpoints.split(",") if p.strip())
    if not ckpts:
        raise ValueError("Provide at least one checkpoint in --checkpoints.")
    weights = (
        tuple(float(x.strip()) for x in args.weights.split(",") if x.strip())
        if args.weights.strip()
        else None
    )
    opp_ckpts = tuple(p.strip() for p in args.opponent_ckpt.split(",") if p.strip())
    if args.mode == "2p_ckpt" and not opp_ckpts:
        raise ValueError("--opponent-ckpt is required when --mode 2p_ckpt.")

    label = args.label or "+".join(Path(p).stem for p in ckpts)
    num_players = 4 if args.mode == "4p_subham" else 2
    force_all_in = not args.no_all_in
    decoupled_logit = not args.no_decoupled_logit
    use_d4_tta = not args.rot_tta_only
    hober_tta = not args.no_hober_tta

    if args.device == "auto":
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_str = args.device
    if device_str == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    eff_eval_batch = int(args.eval_batch) if int(args.eval_batch) > 0 else (64 if device_str == "cuda" else 1)
    use_batched = (args.mode in ("2p_hober", "2p_ckpt")) and (device_str == "cuda" or eff_eval_batch > 1)

    tasks = [
        (
            g,
            args.seed_base + g,
            g % num_players,
            args.mode,
            ckpts,
            weights,
            opp_ckpts,
            args.launch_threshold,
            force_all_in,
            decoupled_logit,
            use_d4_tta,
            args.max_steps,
            hober_tta,
        )
        for g in range(args.games)
    ]

    t0 = time.time()
    n_workers = max(1, min(int(args.workers), len(tasks)))
    if use_batched and device_str == "cuda" and args.mode == "2p_hober":
        # Verify JAX #2 Hober actually binds to CUDA GPU before running single-process batched eval;
        # if JAX fell back to CPU, switch to multi-CPU ProcessPoolExecutor instead of 1-thread CPU.
        try:
            hm_probe = _get_worker_hober(prefer_gpu=True)
            hm_probe.warmup_smoke()
            if hm_probe.backend_platform == "cpu" and n_workers > 1:
                print(
                    "[WARN] JAX #2 Hober initialized on CPU during --device cuda Lockbox eval; "
                    f"falling back to {n_workers} CPU workers.",
                    flush=True,
                )
                use_batched = False
                device_str = "cpu"
        except Exception as exc:
            if n_workers > 1:
                print(f"[WARN] GPU Hober probe failed ({exc}); falling back to {n_workers} CPU workers.", flush=True)
                use_batched = False
                device_str = "cpu"
            else:
                raise
    if use_batched:
        rows = _run_batched_eval(
            tasks,
            device_str=device_str,
            amp_bf16=bool(args.amp_bf16),
            eval_batch=eff_eval_batch,
        )
    elif n_workers == 1:
        rows = [_run_one_game(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as ex:
            rows = list(ex.map(_run_one_game, tasks))
    elapsed = time.time() - t0

    summary = summarize_results(
        rows,
        label=label,
        mode=args.mode,
        seed_base=args.seed_base,
        checkpoints=ckpts,
        weights=weights,
        elapsed_sec=elapsed,
    )
    summary["eval_config"] = {
        "device": device_str,
        "amp_bf16": bool(args.amp_bf16 and device_str == "cuda"),
        "eval_batch": eff_eval_batch if use_batched else 1,
        "launch_threshold": float(args.launch_threshold),
        "use_d4_tta": bool(use_d4_tta),
        "force_all_in": bool(force_all_in),
        "decoupled_logit": bool(decoupled_logit),
        "hober_tta": bool(hober_tta),
    }

    blk_str = " / ".join(f"{int(b['score']) if float(b['score']).is_integer() else b['score']}" for b in summary["blocks"])
    seat_str = " ".join(f"{k}={int(v['score']) if float(v['score']).is_integer() else v['score']}/{v['games']}" for k, v in summary["seats"].items())
    elo_str = f" | Elo={summary['anchored_elo']:.1f}" if summary["anchored_elo"] is not None else f" | AvgRank={summary['avg_rank']:.2f}"
    lat = summary["latency_ms"]
    print(
        f"[{summary['label']}] mode={summary['mode']} seeds={args.seed_base}..{args.seed_base + args.games - 1} | "
        f"{summary['wins']}-{summary['draws']}-{summary['losses']} ({100.0 * summary['win_rate']:.2f}%)"
        f"{elo_str} | blocks=[{blk_str}] | {seat_str} | avg_t={summary['avg_steps']:.1f} | "
        f"lat={lat['mean']:.1f}ms (p95={lat['p95']:.1f}ms, max={lat['max']:.1f}ms) | wall={elapsed:.1f}s",
        flush=True,
    )

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON summary -> {out_p}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
