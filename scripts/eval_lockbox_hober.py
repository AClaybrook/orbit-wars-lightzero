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
os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
)

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from orbit_wars_bot.fast_sim import FastOrbitSim  # noqa: E402
from orbit_wars_bot.planet_transformer import (  # noqa: E402
    EnsemblePlanetTransformerAgent,
    PlanetTransformerAgent,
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
    os.environ["JAX_PLATFORM_NAME"] = "cpu"
    os.environ["JAX_PLATFORMS"] = "cpu"
    torch.set_num_threads(1)


def _get_worker_hober():
    global _WORKER_HOBER
    if _WORKER_HOBER is None:
        from orbit_wars_bot.hober_sparring import FastHoberSparringModel

        _WORKER_HOBER = FastHoberSparringModel()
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
):
    if len(ckpts) == 1:
        return PlanetTransformerAgent(
            checkpoint_path=ckpts[0],
            launch_threshold=launch_threshold,
            use_rot_tta=not use_d4_tta,
            use_d4_tta=use_d4_tta,
            force_all_in=force_all_in,
            decoupled_logit_tta=decoupled_logit,
            device="cpu",
        )
    return EnsemblePlanetTransformerAgent(
        checkpoint_paths=ckpts,
        weights=weights,
        launch_threshold=launch_threshold,
        use_rot_tta=not use_d4_tta,
        use_d4_tta=use_d4_tta,
        force_all_in=force_all_in,
        decoupled_logit=decoupled_logit,
        device="cpu",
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


def _act_pt_with_shared(agent: Any, obs_player: Dict[str, Any], shared_phys: Dict[str, Any], max_speed: float) -> List[List[float]]:
    if isinstance(agent, EnsemblePlanetTransformerAgent):
        enc_by_fv = {}
        for fv in sorted({a.feature_version for a in agent.agents}):
            enc_by_fv[fv] = extract_planet_features(
                obs_player, max_speed=max_speed, feature_version=fv, shared_physics=shared_phys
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

    sim = FastOrbitSim.from_seed(seed=seed, num_agents=num_players, max_steps=max_steps)
    cfg_dict = sim.to_config()
    last_alive = [0] * num_players
    latencies_ms: List[float] = []

    while not sim.done:
        obs_p0 = sim.to_observation(player=0)
        shared_phys = build_shared_planet_physics(obs_p0, max_speed=sim.ship_speed)
        actions: List[List[List[float]]] = []
        for pid in range(num_players):
            obs_pid = obs_p0 if pid == 0 else {**obs_p0, "player": pid}
            if pid == cand_slot:
                t0 = time.perf_counter()
                mv = _act_pt_with_shared(cand, obs_pid, shared_phys, sim.ship_speed)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            elif hober is not None:
                enc_h = extract_planet_features(
                    obs_pid,
                    player=pid,
                    max_speed=sim.ship_speed,
                    feature_version=2,
                    shared_physics=shared_phys,
                )
                mv = hober.act_batch(
                    [enc_h],
                    [shared_phys],
                    rotation_tta=hober_tta,
                    launch_threshold=0.53,
                    temperature=0.0,
                )[0]
            elif opp_pt is not None:
                mv = _act_pt_with_shared(opp_pt, obs_pid, shared_phys, sim.ship_speed)
            else:
                assert subham is not None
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
    parser.add_argument("--launch-threshold", type=float, default=0.53)
    parser.add_argument("--rot-tta-only", action="store_true", help="Use 4x rotational TTA instead of standard 8x D4 TTA (faster screening).")
    parser.add_argument("--no-all-in", action="store_true", help="Disable force_all_in (auto-disabled for 4p_subham).")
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
    force_all_in = (not args.no_all_in) and (args.mode != "4p_subham")
    decoupled_logit = not args.no_decoupled_logit
    use_d4_tta = not args.rot_tta_only
    hober_tta = not args.no_hober_tta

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
    if n_workers == 1:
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

    blk_str = " / ".join(f"{int(b['score']) if float(b['score']).is_integer() else b['score']:.0f}" for b in summary["blocks"])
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
