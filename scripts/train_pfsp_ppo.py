"""Wave 30 High-Throughput GPU-Batched PFSP Self-Play PPO Trainer for Orbit Wars.

Combines:
- Native C++17 ``OrbitVecEnv`` (``OrbitBatchPool`` + cached ``H=20`` physics + native C++
  comets + rollout-time D4 views + parallel intercept decode-and-step) at ~50-80 games/s.
- Pure-PyTorch GPU-batched **Prioritized Fictitious Self-Play (PFSP)** league mixing
  2P live self-play (both seats training), sharp PFSP league snapshots (pinned ``Gen 25``,
  ``Gen 28``, ``Gen 24``), and 4P FFA (~10% transitions to preserve 8-0-0 4P FFA).
- Un-leashed **per-board normalized factorized PPO** centered at ``launch_threshold=0.53``
  with expiring-comet HOLD masking, moving EMA teacher KL + gentle decaying init anchor KL,
  and un-tempered ``p_theta`` approx-KL early stopping.
- **Detached live GAE critic** (``value_only=True`` warmup -> permanent ``detach_value=True``
  with separate ``val_opt`` and Huber loss) + exact Ng et al. policy-invariant PBRS
  (``phi_terminal=0.0``, returns clamped ``[-0.98, +0.98]``).
- Isolated subprocess FP32 ``8x D4`` ``#2 Hober Malloc`` anti-drift gate (zero JAX/PyTorch
  VRAM fragmentation during training) + full ``trainer_state.pt`` multi-session resume.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from orbit_wars_bot.orbit_vec_env import OrbitEnvSpec, OrbitVecEnv
from orbit_wars_bot.planet_transformer import (
    EDGE_FEAT_DIM,
    MAX_PLANETS,
    PLANET_FEAT_DIM,
    TIMELINE_HORIZON,
    PlanetTimelineTransformer,
)

D4_SYMMETRIES: Tuple[Tuple[int, int], ...] = (
    (0, 0),
    (1, 0),
    (2, 0),
    (3, 0),
    (0, 1),
    (1, 1),
    (2, 1),
    (3, 1),
)


# ---------------------------------------------------------------------------
# Checkpoint Save/Load & Device Helpers
# ---------------------------------------------------------------------------


def _resolve_device(device_str: str) -> torch.device:
    s = str(device_str).strip().lower()
    if s == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(s)


def load_pt_model(path: str | Path, device: torch.device) -> Tuple[PlanetTimelineTransformer, Dict[str, Any]]:
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    cfg = dict(ck["model_config"])
    model = PlanetTimelineTransformer(**cfg)
    sd = {k: v.float() if torch.is_floating_point(v) else v for k, v in ck["model_state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model, ck


def save_pt_checkpoint(
    path: str | Path,
    model: PlanetTimelineTransformer,
    *,
    meta: Optional[Dict[str, Any]] = None,
    fp16: bool = False,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    sd = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu()
        if fp16 and torch.is_floating_point(t):
            t = t.half()
        sd[k] = t
    payload: Dict[str, Any] = {
        "model_config": dict(model.config),
        "model_state_dict": sd,
    }
    if meta:
        payload.update(meta)
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(payload, str(tmp))
    tmp.replace(p)


def _cosine_anneal(start: float, end: float, frac: float) -> float:
    f = min(1.0, max(0.0, float(frac)))
    return float(end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * f)))


def _linear_anneal(start: float, end: float, frac: float) -> float:
    f = min(1.0, max(0.0, float(frac)))
    return float(start + (end - start) * f)


# ---------------------------------------------------------------------------
# Factorized Multi-Planet Policy Distribution & KL (Exact On-Policy)
# ---------------------------------------------------------------------------


def factorized_log_probs_masked(
    logits: torch.Tensor,
    legal_edges: torch.Tensor,
    expiring_mask: Optional[torch.Tensor],
    *,
    t_l: float,
    t_t: float,
    thr_logit: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(log_q, logp_untempered)`` both of shape ``(B, N, N + 1)`` in float32.

    Masks ``HOLD`` out on expiring comets (``expiring_mask & has_legal``) identically in both
    rollout sampling and PPO updates so forced comet evacuations never create off-policy spikes.
    """
    lg = logits.float()
    neg_inf = -1e9
    has_t = legal_edges.any(dim=-1)  # (B, N)
    hold_allowed = torch.ones_like(has_t)
    if expiring_mask is not None:
        hold_allowed = ~(expiring_mask & has_t)
    act_mask = torch.cat([hold_allowed.unsqueeze(-1), legal_edges], dim=-1)  # (B, N, N+1)

    # Un-tempered base distribution p_theta (for KL & entropy on natural model scale)
    base_hold_mask = torch.ones_like(has_t).unsqueeze(-1)
    base_mask = torch.cat([base_hold_mask, legal_edges], dim=-1)
    logp_base = F.log_softmax(lg.masked_fill(~base_mask, neg_inf), dim=-1)

    safe_t = legal_edges | (~has_t.unsqueeze(-1))
    log_p_h = logp_base[..., 0]
    log_p_l = torch.logsumexp(logp_base[..., 1:].masked_fill(~safe_t, neg_inf), dim=-1)
    l_z = (log_p_l - log_p_h).clamp(-15.0, 15.0)
    z_s = ((l_z - float(thr_logit)) / max(1e-3, float(t_l))).clamp(-15.0, 15.0)
    lp2 = F.log_softmax(torch.stack([torch.zeros_like(z_s), z_s], dim=-1), dim=-1)
    log_q_h = lp2[..., 0]
    log_q_l = lp2[..., 1]

    raw_t = logp_base[..., 1:].masked_fill(~safe_t, neg_inf) / max(1e-3, float(t_t))
    log_q_t = F.log_softmax(raw_t, dim=-1).masked_fill(~legal_edges, neg_inf)

    # No legal targets -> forced HOLD; expiring comet with legal targets -> forced LAUNCH
    log_q_h = torch.where(has_t, log_q_h, torch.zeros_like(log_q_h))
    log_q_l = torch.where(has_t, log_q_l, torch.full_like(log_q_l, neg_inf))
    if expiring_mask is not None:
        forced = expiring_mask & has_t
        log_q_h = torch.where(forced, torch.full_like(log_q_h, neg_inf), log_q_h)
        log_q_l = torch.where(forced, torch.zeros_like(log_q_l), log_q_l)

    log_q = torch.cat([log_q_h.unsqueeze(-1), log_q_l.unsqueeze(-1) + log_q_t], dim=-1)
    log_q = log_q.masked_fill(~act_mask, neg_inf)
    return log_q, logp_base


def decoupled_policy_kl(
    logp_cur: torch.Tensor,
    logp_ref: torch.Tensor,
    legal_edges: torch.Tensor,
    target_kl_weight: float = 1.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-planet decoupled binary launch KL + conditional target KL on un-tempered ``p_theta``."""
    neg_inf = -1e9
    has_t = legal_edges.any(dim=-1, keepdim=True)
    safe_t = legal_edges | (~has_t)
    t_f = legal_edges.float()

    lp_l_raw = torch.logsumexp(logp_cur[..., 1:].masked_fill(~safe_t, neg_inf), dim=-1)
    lq_l_raw = torch.logsumexp(logp_ref[..., 1:].masked_fill(~safe_t, neg_inf), dim=-1)
    lp2 = F.log_softmax(torch.stack([logp_cur[..., 0], lp_l_raw], dim=-1), dim=-1)
    lq2 = F.log_softmax(torch.stack([logp_ref[..., 0], lq_l_raw], dim=-1), dim=-1)
    p2 = lp2.exp()
    launch_kl = (p2 * (lp2 - lq2)).sum(dim=-1).clamp_min(0.0)

    log_pt = F.log_softmax(logp_cur[..., 1:].masked_fill(~safe_t, neg_inf), dim=-1)
    log_qt = F.log_softmax(logp_ref[..., 1:].masked_fill(~safe_t, neg_inf), dim=-1)
    pt = log_pt.exp() * t_f
    tgt_kl = (pt * (log_pt - log_qt) * t_f).sum(dim=-1).clamp_min(0.0)
    tgt_w = torch.maximum(p2[..., 1].detach(), lq2[..., 1].exp().detach()).clamp_min(0.20)
    total_kl = launch_kl + float(target_kl_weight) * tgt_w * tgt_kl
    return total_kl, launch_kl, tgt_kl


# ---------------------------------------------------------------------------
# Persistent PFSP League Pool
# ---------------------------------------------------------------------------


class OrbitPFSPPool:
    """Rolling Prioritized Fictitious Self-Play league persisted across sessions."""

    def __init__(
        self,
        league_dir: str | Path,
        *,
        max_pool_size: int = 24,
        pfsp_power: float = 2.0,
        min_weight: float = 0.08,
        cache_size: int = 6,
    ) -> None:
        self.league_dir = Path(league_dir)
        self.snaps_dir = self.league_dir / "snaps"
        self.state_path = self.league_dir / "league_state.json"
        self.max_pool_size = max(2, int(max_pool_size))
        self.pfsp_power = float(pfsp_power)
        self.min_weight = float(min_weight)
        self.cache_size = max(1, int(cache_size))
        self.snaps_dir.mkdir(parents=True, exist_ok=True)
        self.entries: List[Dict[str, Any]] = []
        self.next_snap_id: int = 1
        self._model_cache: "OrderedDict[str, PlanetTimelineTransformer]" = OrderedDict()
        self.load()

    def load(self) -> None:
        if not self.state_path.is_file():
            return
        try:
            blob = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.next_snap_id = int(blob.get("next_snap_id", 1))
            kept: List[Dict[str, Any]] = []
            for e in blob.get("entries", []):
                p = Path(e["path"])
                if not p.is_file():
                    p_rel = self.snaps_dir / p.name
                    if p_rel.is_file():
                        e = dict(e)
                        e["path"] = str(p_rel)
                        kept.append(e)
                else:
                    kept.append(dict(e))
            self.entries = kept
        except Exception:
            self.entries = []

    def save(self) -> None:
        self.league_dir.mkdir(parents=True, exist_ok=True)
        payload = {"next_snap_id": self.next_snap_id, "entries": self.entries}
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.state_path)

    def __len__(self) -> int:
        return len(self.entries)

    def seed_pinned_anchors(self, paths: Sequence[str | Path]) -> int:
        """Copy external pinned checkpoints into ``snaps/`` if not already present in the pool."""
        existing_tags = {str(e.get("tag", "")) for e in self.entries}
        added = 0
        for raw_p in paths:
            p = Path(raw_p)
            if not p.is_file():
                continue
            tag = f"anchor:{p.stem}"
            if tag in existing_tags:
                continue
            sid = self.next_snap_id
            self.next_snap_id += 1
            dst = self.snaps_dir / f"snap_{sid:05d}_{p.stem}.pt"
            model, _ = load_pt_model(p, torch.device("cpu"))
            save_pt_checkpoint(dst, model, meta={"snap_id": sid, "tag": tag}, fp16=True)
            self.entries.append(
                {
                    "id": sid,
                    "path": str(dst),
                    "iter": 0,
                    "total_games": 0,
                    "wr_ema": 0.50,
                    "games": 0,
                    "pinned": True,
                    "tag": tag,
                }
            )
            existing_tags.add(tag)
            added += 1
        if added:
            self.save()
        return added

    def add_snapshot(
        self,
        model: PlanetTimelineTransformer,
        *,
        iter_idx: int = 0,
        total_games: int = 0,
        pinned: bool = False,
        tag: str = "",
    ) -> Dict[str, Any]:
        sid = self.next_snap_id
        self.next_snap_id += 1
        p = self.snaps_dir / f"snap_{sid:05d}.pt"
        save_pt_checkpoint(
            p,
            model,
            meta={"snap_id": sid, "iter": int(iter_idx), "total_games": int(total_games), "tag": tag},
            fp16=True,
        )
        entry = {
            "id": sid,
            "path": str(p),
            "iter": int(iter_idx),
            "total_games": int(total_games),
            "wr_ema": 0.50,
            "games": 0,
            "pinned": bool(pinned),
            "tag": tag,
        }
        self.entries.append(entry)
        self._prune_if_needed()
        self.save()
        return entry

    def _prune_if_needed(self) -> None:
        while len(self.entries) > self.max_pool_size:
            unpinned = [i for i, e in enumerate(self.entries) if not e.get("pinned", False)]
            if not unpinned:
                break
            half = max(1, len(unpinned) // 2)
            cand_idxs = unpinned[:half]
            drop_i = max(
                cand_idxs,
                key=lambda idx: (float(self.entries[idx].get("wr_ema", 0.5)), -int(self.entries[idx]["id"])),
            )
            dropped = self.entries.pop(drop_i)
            dp = str(dropped["path"])
            self._model_cache.pop(dp, None)
            try:
                Path(dp).unlink(missing_ok=True)
            except OSError:
                pass

    def sample_opponents(self, k: int, rng: random.Random) -> List[Dict[str, Any]]:
        if not self.entries or k <= 0:
            return []
        pool = list(self.entries)
        chosen: List[Dict[str, Any]] = []
        n_pick = min(int(k), len(pool))
        for _ in range(n_pick):
            weights = [
                max(0.0, 1.0 - float(e.get("wr_ema", 0.5))) ** self.pfsp_power + self.min_weight
                for e in pool
            ]
            tot = sum(weights)
            r = rng.random() * tot
            acc = 0.0
            pick_idx = len(pool) - 1
            for idx, w in enumerate(weights):
                acc += w
                if r <= acc:
                    pick_idx = idx
                    break
            chosen.append(pool.pop(pick_idx))
        return chosen

    def update_wr(self, snap_id: int, wins: int, draws: int, losses: int, *, ema_alpha: float = 0.25) -> None:
        tot = wins + draws + losses
        if tot <= 0:
            return
        batch_wr = (float(wins) + 0.5 * float(draws)) / float(tot)
        for e in self.entries:
            if int(e["id"]) == int(snap_id):
                prev_g = int(e.get("games", 0))
                if prev_g == 0:
                    e["wr_ema"] = round(batch_wr, 4)
                else:
                    e["wr_ema"] = round((1.0 - ema_alpha) * float(e["wr_ema"]) + ema_alpha * batch_wr, 4)
                e["games"] = prev_g + tot
                break

    def get_model(self, path: str, device: torch.device) -> PlanetTimelineTransformer:
        key = str(path)
        m = self._model_cache.get(key)
        if m is not None:
            self._model_cache.move_to_end(key)
            return m
        m, _ = load_pt_model(key, device)
        self._model_cache[key] = m
        while len(self._model_cache) > self.cache_size:
            _, evicted = self._model_cache.popitem(last=False)
            del evicted
        return m

    def summary_str(self) -> str:
        if not self.entries:
            return "pool=0"
        wrs = [float(e["wr_ema"]) for e in self.entries]
        return f"pool={len(self.entries)} wr=[{min(wrs) * 100:.0f}%..{max(wrs) * 100:.0f}%]"


# ---------------------------------------------------------------------------
# Batched GPU Action Selection (Learner Stochastic & Opponent Greedy/Low-T)
# ---------------------------------------------------------------------------


@torch.inference_mode()
def _gpu_sample_learner(
    model: PlanetTimelineTransformer,
    pf_f16: np.ndarray,
    tf_f16: np.ndarray,
    ef_f16: np.ndarray,
    pm_b: np.ndarray,
    le_b: np.ndarray,
    om_b: np.ndarray,
    exp_b: np.ndarray,
    *,
    device: torch.device,
    amp_bf16: bool,
    t_l: float,
    t_t: float,
    thr_logit: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run one batched GPU/CPU forward pass on exact ``fp16``-quantized inputs and sample actions.

    Returns ``(act_cls (M, N) int32, old_logp (M, N) float32, values (M,) float32)``.
    """
    m, cur_n = pm_b.shape
    if m == 0:
        return (
            np.zeros((0, cur_n), dtype=np.int32),
            np.zeros((0, cur_n), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    nb = device.type == "cuda"
    use_bf16 = bool(amp_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    pf_t = torch.from_numpy(pf_f16).to(device, dtype=torch.float32, non_blocking=nb)
    tf_t = torch.from_numpy(tf_f16).to(device, dtype=torch.float32, non_blocking=nb)
    ef_t = torch.from_numpy(ef_f16).to(device, dtype=torch.float32, non_blocking=nb)
    pm_t = torch.from_numpy(pm_b).to(device, non_blocking=nb)
    le_t = torch.from_numpy(le_b).to(device, non_blocking=nb)
    om_t = torch.from_numpy(om_b).to(device, non_blocking=nb)
    exp_t = torch.from_numpy(exp_b).to(device, non_blocking=nb)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        logits, _, vals = model(pf_t, tf_t, ef_t, pm_t, legal_edges=le_t, compute_frac=False)

    log_q, _ = factorized_log_probs_masked(
        logits, le_t, exp_t, t_l=t_l, t_t=t_t, thr_logit=thr_logit
    )
    probs = log_q.exp()
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    act_cls = torch.multinomial(probs.reshape(m * cur_n, cur_n + 1), 1).reshape(m, cur_n)
    valid_dec = om_t & le_t.any(dim=-1)
    act_cls = torch.where(valid_dec, act_cls, torch.zeros_like(act_cls))
    old_lp = log_q.gather(-1, act_cls.unsqueeze(-1)).squeeze(-1)
    old_lp = torch.where(valid_dec, old_lp, torch.zeros_like(old_lp))
    return (
        act_cls.to(torch.int32).cpu().numpy(),
        old_lp.float().cpu().numpy(),
        vals.float().cpu().numpy(),
    )


@torch.inference_mode()
def _gpu_act_opponent(
    model: PlanetTimelineTransformer,
    pf_f16: np.ndarray,
    tf_f16: np.ndarray,
    ef_f16: np.ndarray,
    pm_b: np.ndarray,
    le_b: np.ndarray,
    om_b: np.ndarray,
    exp_b: np.ndarray,
    greedy_mask: np.ndarray,
    *,
    device: torch.device,
    amp_bf16: bool,
    launch_threshold: float,
    opp_t_l: float,
    opp_t_t: float,
    thr_logit: float,
) -> np.ndarray:
    """Run one batched opponent forward pass returning ``cands (M, N, 3) int32``."""
    m, cur_n = pm_b.shape
    cands_out = np.full((m, cur_n, 3), -1, dtype=np.int32)
    if m == 0:
        return cands_out
    nb = device.type == "cuda"
    use_bf16 = bool(amp_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    pf_t = torch.from_numpy(pf_f16).to(device, dtype=torch.float32, non_blocking=nb)
    tf_t = torch.from_numpy(tf_f16).to(device, dtype=torch.float32, non_blocking=nb)
    ef_t = torch.from_numpy(ef_f16).to(device, dtype=torch.float32, non_blocking=nb)
    pm_t = torch.from_numpy(pm_b).to(device, non_blocking=nb)
    le_t = torch.from_numpy(le_b).to(device, non_blocking=nb)
    om_t = torch.from_numpy(om_b).to(device, non_blocking=nb)
    exp_t = torch.from_numpy(exp_b).to(device, non_blocking=nb)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        logits, _, _ = model(pf_t, tf_t, ef_t, pm_t, legal_edges=le_t, compute_frac=False)

    valid_dec = om_t & le_t.any(dim=-1)

    # Greedy rows: exact _decode_plan semantics with top-3 blocked-shot fallback
    g_idx = np.flatnonzero(greedy_mask)
    if len(g_idx) > 0:
        g_t = torch.as_tensor(g_idx, device=device, dtype=torch.long)
        lg_g = logits.index_select(0, g_t).float()
        le_g = le_t.index_select(0, g_t)
        vd_g = valid_dec.index_select(0, g_t)
        ex_g = exp_t.index_select(0, g_t)
        base_mask = torch.cat([torch.ones((len(g_idx), cur_n, 1), dtype=torch.bool, device=device), le_g], dim=-1)
        pr_g = F.softmax(lg_g.masked_fill(~base_mask, -1e9), dim=-1)
        p_launch = 1.0 - pr_g[..., 0]
        want_launch = vd_g & ((p_launch >= float(launch_threshold)) | ex_g)
        t_scores = pr_g[..., 1:].masked_fill(~le_g, -1.0)
        k_top = min(3, cur_n)
        top_v, top_i = torch.topk(t_scores, k=k_top, dim=-1)
        top_i = torch.where(top_v >= 0.0, top_i, torch.full_like(top_i, -1))
        if k_top > 1:
            # Keep fallback targets only if prob >= 0.05 or forced expiring comet
            keep_fb = (top_v[..., 1:] >= 0.05) | ex_g.unsqueeze(-1)
            top_i[..., 1:] = torch.where(keep_fb, top_i[..., 1:], torch.full_like(top_i[..., 1:], -1))
        top_i = torch.where(want_launch.unsqueeze(-1), top_i, torch.full_like(top_i, -1))
        cands_out[g_idx, :, :k_top] = top_i.to(torch.int32).cpu().numpy()

    # Stochastic low-T opponent rows
    s_idx = np.flatnonzero(~greedy_mask)
    if len(s_idx) > 0:
        s_t = torch.as_tensor(s_idx, device=device, dtype=torch.long)
        lg_s = logits.index_select(0, s_t)
        le_s = le_t.index_select(0, s_t)
        vd_s = valid_dec.index_select(0, s_t)
        ex_s = exp_t.index_select(0, s_t)
        log_q, _ = factorized_log_probs_masked(
            lg_s, le_s, ex_s, t_l=opp_t_l, t_t=opp_t_t, thr_logit=thr_logit
        )
        pr_s = log_q.exp()
        pr_s = pr_s / pr_s.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        act_s = torch.multinomial(pr_s.reshape(len(s_idx) * cur_n, cur_n + 1), 1).reshape(len(s_idx), cur_n)
        act_s = torch.where(vd_s, act_s, torch.zeros_like(act_s))
        cands_out[s_idx, :, 0] = (act_s - 1).to(torch.int32).cpu().numpy()

    return cands_out


# ---------------------------------------------------------------------------
# GPU-Batched Rollout Collector (Mixed 2P SP + 2P PFSP + 4P FFA)
# ---------------------------------------------------------------------------


def collect_pfsp_rollout(
    vec: OrbitVecEnv,
    policy: PlanetTimelineTransformer,
    pfsp: OrbitPFSPPool,
    *,
    n_sp_2p: int,
    n_pfsp_2p: int,
    n_4p_sp: int,
    n_4p_pfsp: int,
    max_steps: int,
    seed_start: int,
    device: torch.device,
    amp_bf16: bool,
    t_l: float,
    t_t: float,
    opp_t_l: float,
    opp_t_t: float,
    launch_threshold: float,
    gamma: float,
    gae_lambda: float,
    pbrs_coef: float,
    rng: random.Random,
    k_pfsp_opps: int = 4,
    rollout_d4: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Collect one full lockstep vectorized batch of mixed 2P SP, 2P PFSP, and 4P FFA episodes.

    Returns variable-``n`` packed ``fp16`` transitions ready for ``ppo_update_pfsp`` plus rich
    rollout telemetry.
    """
    n_total = n_sp_2p + n_pfsp_2p + n_4p_sp + n_4p_pfsp
    assert n_total == vec.n_envs, f"Env count mismatch: {n_total} != {vec.n_envs}"

    thr_logit = math.log(max(1e-4, float(launch_threshold)) / max(1e-4, 1.0 - float(launch_threshold)))
    policy.eval()

    # Sample PFSP opponents for this batch
    sampled_opps = pfsp.sample_opponents(k_pfsp_opps, rng)
    opp_models: Dict[int, PlanetTimelineTransformer] = {}
    for entry in sampled_opps:
        opp_models[int(entry["id"])] = pfsp.get_model(str(entry["path"]), device)

    # Configure per-env specs and seat roles
    specs: List[OrbitEnvSpec] = []
    # seat_role[(env_idx, player)] -> ("learner", stream_group) or ("opp", opp_id, greedy_flag)
    seat_is_learner: Dict[Tuple[int, int], bool] = {}
    seat_stream_group: Dict[Tuple[int, int], str] = {}
    seat_opp_id: Dict[Tuple[int, int], int] = {}
    seat_opp_greedy: Dict[Tuple[int, int], bool] = {}
    env_kind: List[str] = []
    env_opp_id: List[int] = []
    env_learner_seat: List[int] = []

    seed_cur = int(seed_start)

    # 1. 2P live symmetric self-play (both seats learn)
    for e in range(n_sp_2p):
        specs.append(OrbitEnvSpec(seed=seed_cur, num_agents=2, max_steps=max_steps))
        seed_cur += 1
        env_kind.append("sp_2p")
        env_opp_id.append(-1)
        env_learner_seat.append(-1)
        for p in (0, 1):
            seat_is_learner[(e, p)] = True
            seat_stream_group[(e, p)] = "sp_2p"

    # 2. 2P PFSP (seat-swapped pairs on identical seeds for low-variance win-rate tracking)
    base_e = n_sp_2p
    n_pairs = n_pfsp_2p // 2
    for pair_i in range(n_pairs):
        pair_seed = seed_cur
        seed_cur += 1
        if sampled_opps:
            opp_entry = sampled_opps[pair_i % len(sampled_opps)]
            oid = int(opp_entry["id"])
        else:
            oid = -1
        is_greedy_pair = (pair_i % 2 == 0)
        for slot in (0, 1):
            e = base_e + pair_i * 2 + slot
            specs.append(OrbitEnvSpec(seed=pair_seed, num_agents=2, max_steps=max_steps))
            if oid < 0:
                env_kind.append("sp_2p")
                env_opp_id.append(-1)
                env_learner_seat.append(-1)
                for p in (0, 1):
                    seat_is_learner[(e, p)] = True
                    seat_stream_group[(e, p)] = "sp_2p"
            else:
                env_kind.append("pfsp_2p")
                env_opp_id.append(oid)
                env_learner_seat.append(slot)
                seat_is_learner[(e, slot)] = True
                seat_stream_group[(e, slot)] = f"pfsp:{oid}"
                opp_p = 1 - slot
                seat_is_learner[(e, opp_p)] = False
                seat_opp_id[(e, opp_p)] = oid
                seat_opp_greedy[(e, opp_p)] = is_greedy_pair
    if n_pfsp_2p % 2 == 1:
        e = base_e + n_pfsp_2p - 1
        specs.append(OrbitEnvSpec(seed=seed_cur, num_agents=2, max_steps=max_steps))
        seed_cur += 1
        env_kind.append("sp_2p")
        env_opp_id.append(-1)
        env_learner_seat.append(-1)
        for p in (0, 1):
            seat_is_learner[(e, p)] = True
            seat_stream_group[(e, p)] = "sp_2p"

    # 3. 4P FFA live self-play (all 4 seats learn)
    base_4p = n_sp_2p + n_pfsp_2p
    for i4 in range(n_4p_sp):
        e = base_4p + i4
        specs.append(OrbitEnvSpec(seed=seed_cur, num_agents=4, max_steps=max_steps))
        seed_cur += 1
        env_kind.append("4p_sp")
        env_opp_id.append(-1)
        env_learner_seat.append(-1)
        for p in range(4):
            seat_is_learner[(e, p)] = True
            seat_stream_group[(e, p)] = "4p_ffa"

    # 4. 4P FFA 1v3 vs PFSP snapshot (rotates learner seat 0..3)
    base_4p_pf = base_4p + n_4p_sp
    for i4 in range(n_4p_pfsp):
        e = base_4p_pf + i4
        specs.append(OrbitEnvSpec(seed=seed_cur, num_agents=4, max_steps=max_steps))
        seed_cur += 1
        if sampled_opps:
            opp_entry = sampled_opps[i4 % len(sampled_opps)]
            oid = int(opp_entry["id"])
            l_seat = i4 % 4
            env_kind.append("4p_pfsp")
            env_opp_id.append(oid)
            env_learner_seat.append(l_seat)
            for p in range(4):
                if p == l_seat:
                    seat_is_learner[(e, p)] = True
                    seat_stream_group[(e, p)] = "4p_ffa"
                else:
                    seat_is_learner[(e, p)] = False
                    seat_opp_id[(e, p)] = oid
                    seat_opp_greedy[(e, p)] = (i4 % 2 == 0)
        else:
            env_kind.append("4p_sp")
            env_opp_id.append(-1)
            env_learner_seat.append(-1)
            for p in range(4):
                seat_is_learner[(e, p)] = True
                seat_stream_group[(e, p)] = "4p_ffa"

    vec.reset_all(specs, zero_phi_on_done=True)

    # Per-(env, seat) trajectory storage for learner seats (packed variable-n fp16)
    trajs: Dict[Tuple[int, int], List[Dict[str, Any]]] = {
        k: [] for k, is_l in seat_is_learner.items() if is_l
    }
    prev_phi = vec.phi.copy()

    # Rollout loop with active-env compaction
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    launch_cnt = 0
    dec_cnt = 0
    exp_cnt = 0

    while True:
        active_envs = [e for e in range(n_total) if vec.done[e] == 0]
        if not active_envs:
            break

        # Build flat list of all active (env, player) views
        v_envs: List[int] = []
        v_players: List[int] = []
        v_env_pos: List[int] = []
        for pos, e in enumerate(active_envs):
            na = int(vec.num_agents[e])
            for p in range(na):
                # Skip eliminated seats in 4P (zero planets & zero ships) to save GPU FLOPs
                if na == 4 and vec.pcounts[e, p] == 0 and vec.scores[e, p] == 0 and vec.step_count[e] > 0:
                    continue
                v_envs.append(e)
                v_players.append(p)
                v_env_pos.append(pos)

        m_views = len(v_envs)
        if rollout_d4:
            k_rots = np_rng.integers(0, 4, size=m_views, dtype=np.int32)
            flip_xs = np_rng.integers(0, 2, size=m_views, dtype=np.int32)
        else:
            k_rots = np.zeros(m_views, dtype=np.int32)
            flip_xs = np.zeros(m_views, dtype=np.int32)

        obs = vec.extract_views(v_envs, v_players, k_rots, flip_xs, trim_n=True)
        cur_n = int(obs["cur_max_n"])

        # Quantize once to fp16 BEFORE forward pass so rollout and PPO see bit-identical inputs
        pf_f16 = obs["planet_feats"].astype(np.float16, copy=True)
        tf_f16 = obs["timeline_feats"].astype(np.float16, copy=True)
        ef_f16 = obs["edge_feats"].astype(np.float16, copy=True)
        pm_b = obs["pad_mask"].copy()
        le_b = obs["legal_edges"].copy()
        om_b = obs["owned_mask"].copy()
        exp_b = obs["expiring_mask"].copy()
        p_cnts = obs["p_cnts"].copy()

        # Partition views into learner rows vs grouped PFSP opponent rows
        learner_rows: List[int] = []
        opp_rows_by_id: Dict[int, List[int]] = {}
        for r in range(m_views):
            key = (v_envs[r], v_players[r])
            if seat_is_learner[key]:
                learner_rows.append(r)
            else:
                oid = seat_opp_id[key]
                opp_rows_by_id.setdefault(oid, []).append(r)

        cands_all = np.full((m_views, cur_n, 3), -1, dtype=np.int32)

        # 1. Batched learner inference + sampling (single candidate -> exact on-policy ratio)
        if learner_rows:
            l_idx = np.asarray(learner_rows, dtype=np.int64)
            act_cls, old_lp, vals = _gpu_sample_learner(
                policy,
                pf_f16[l_idx],
                tf_f16[l_idx],
                ef_f16[l_idx],
                pm_b[l_idx],
                le_b[l_idx],
                om_b[l_idx],
                exp_b[l_idx],
                device=device,
                amp_bf16=amp_bf16,
                t_l=t_l,
                t_t=t_t,
                thr_logit=thr_logit,
            )
            cands_all[l_idx, :, 0] = act_cls - 1

            # Store variable-n packed fp16 transitions for steps that have >= 1 owned legal decision
            for loc_i, r in enumerate(learner_rows):
                e = v_envs[r]
                p = v_players[r]
                n_i = int(p_cnts[r])
                if n_i <= 0:
                    continue
                vd = om_b[r, :n_i] & le_b[r, :n_i, :n_i].any(axis=-1)
                n_dec = int(vd.sum())
                if n_dec <= 0:
                    continue
                dec_cnt += n_dec
                launch_cnt += int((act_cls[loc_i, :n_i][vd] > 0).sum())
                exp_cnt += int((exp_b[r, :n_i] & vd).sum())
                trajs[(e, p)].append(
                    {
                        "n": n_i,
                        "pf": pf_f16[r, :n_i].copy(),
                        "tf": tf_f16[r, :n_i].copy(),
                        "ef": ef_f16[r, :n_i, :n_i].copy(),
                        "le": le_b[r, :n_i, :n_i].copy(),
                        "om": om_b[r, :n_i].copy(),
                        "exp": exp_b[r, :n_i].copy(),
                        "act": act_cls[loc_i, :n_i].astype(np.int16, copy=True),
                        "old_lp": old_lp[loc_i, :n_i].copy(),
                        "val": float(vals[loc_i]),
                        "rew": 0.0,
                        "step": int(vec.step_count[e]),
                        "stream_group": seat_stream_group[(e, p)],
                    }
                )

        # 2. Batched PFSP opponent inference (grouped by opponent model)
        for oid, o_rows in opp_rows_by_id.items():
            o_idx = np.asarray(o_rows, dtype=np.int64)
            g_mask = np.asarray([seat_opp_greedy[(v_envs[r], v_players[r])] for r in o_rows], dtype=np.bool_)
            opp_cands = _gpu_act_opponent(
                opp_models[oid],
                pf_f16[o_idx],
                tf_f16[o_idx],
                ef_f16[o_idx],
                pm_b[o_idx],
                le_b[o_idx],
                om_b[o_idx],
                exp_b[o_idx],
                g_mask,
                device=device,
                amp_bf16=amp_bf16,
                launch_threshold=launch_threshold,
                opp_t_l=opp_t_l,
                opp_t_t=opp_t_t,
                thr_logit=thr_logit,
            )
            cands_all[o_idx] = opp_cands

        # 3. Parallel C++ decode + step across all active envs
        step_res = vec.decode_and_step(
            active_envs,
            v_env_pos,
            v_players,
            cands_all,
            force_all_in=True,
            zero_phi_on_done=True,
        )

        # 4. Exact Ng et al. policy-invariant PBRS shaping (phi_terminal == 0.0)
        if pbrs_coef > 0.0:
            for pos, e in enumerate(active_envs):
                na = int(vec.num_agents[e])
                for p in range(na):
                    key = (e, p)
                    if not seat_is_learner.get(key, False):
                        continue
                    tr = trajs[key]
                    if tr and tr[-1]["step"] == int(step_res["step"][pos]) - 1:
                        phi_next = float(step_res["phi"][pos, p])
                        phi_old = float(prev_phi[e, p])
                        tr[-1]["rew"] += float(pbrs_coef) * (float(gamma) * phi_next - phi_old)
                prev_phi[e, :na] = step_res["phi"][pos, :na]

    # Finalize terminal rewards, GAE advantages, returns, and PFSP win-rate updates
    samples: List[Dict[str, Any]] = []
    pfsp_wdl: Dict[int, List[int]] = {}
    pfsp_tot_w = pfsp_tot_d = pfsp_tot_l = 0
    ffa4p_w = ffa4p_n = 0
    steps_sum = 0.0

    for e in range(n_total):
        steps_sum += float(vec.step_count[e])
        term_r = vec.terminal_rewards(e)
        ek = env_kind[e]
        if ek == "pfsp_2p":
            oid = env_opp_id[e]
            ls = env_learner_seat[e]
            rec = pfsp_wdl.setdefault(oid, [0, 0, 0])
            if term_r[ls] > 0.5:
                rec[0] += 1
                pfsp_tot_w += 1
            elif term_r[ls] < -0.5:
                rec[2] += 1
                pfsp_tot_l += 1
            else:
                rec[1] += 1
                pfsp_tot_d += 1
        elif ek == "4p_pfsp":
            ls = env_learner_seat[e]
            ffa4p_n += 1
            if term_r[ls] > 0.5:
                ffa4p_w += 1

        na = int(vec.num_agents[e])
        for p in range(na):
            key = (e, p)
            if not seat_is_learner.get(key, False):
                continue
            tr = trajs[key]
            if not tr:
                continue
            tr[-1]["rew"] += float(term_r[p])

            # GAE(gamma, lambda) with returns strictly clamped [-0.98, +0.98] for tanh critic
            last_gae = 0.0
            t_len = len(tr)
            for t in reversed(range(t_len)):
                next_v = 0.0 if (t == t_len - 1) else float(tr[t + 1]["val"])
                delta = float(tr[t]["rew"]) + float(gamma) * next_v - float(tr[t]["val"])
                last_gae = delta + float(gamma) * float(gae_lambda) * last_gae
                tr[t]["adv"] = float(last_gae)
                tr[t]["ret"] = float(max(-0.98, min(0.98, last_gae + float(tr[t]["val"]))))
            samples.extend(tr)

    for oid, (w, d, l) in pfsp_wdl.items():
        pfsp.update_wr(oid, w, d, l)
    if pfsp_wdl:
        pfsp.save()

    pfsp_g = pfsp_tot_w + pfsp_tot_d + pfsp_tot_l
    stats = {
        "games": n_total,
        "trajs": len(trajs),
        "states": len(samples),
        "avg_steps": round(steps_sum / max(1, n_total), 1),
        "launch_rate": round(launch_cnt / max(1, dec_cnt), 4),
        "exp_decisions": exp_cnt,
        "pfsp_wr": round((pfsp_tot_w + 0.5 * pfsp_tot_d) / max(1, pfsp_g), 4) if pfsp_g > 0 else 0.5,
        "pfsp_games": pfsp_g,
        "ffa4p_pfsp_wr": round(ffa4p_w / max(1, ffa4p_n), 4) if ffa4p_n > 0 else 0.0,
    }
    return samples, stats


# ---------------------------------------------------------------------------
# Dynamic Minibatch Collation & Detached-Critic Per-Board PPO Update
# ---------------------------------------------------------------------------


def _collate_packed_batch(
    chunk: Sequence[Dict[str, Any]],
) -> Dict[str, torch.Tensor]:
    b = len(chunk)
    max_n = max(int(s["n"]) for s in chunk)
    tl_dim = int(chunk[0]["tf"].shape[-1])
    pf = np.zeros((b, max_n, PLANET_FEAT_DIM), dtype=np.float16)
    tf = np.zeros((b, max_n, TIMELINE_HORIZON, tl_dim), dtype=np.float16)
    ef = np.zeros((b, max_n, max_n, EDGE_FEAT_DIM), dtype=np.float16)
    pm = np.zeros((b, max_n), dtype=np.bool_)
    le = np.zeros((b, max_n, max_n), dtype=np.bool_)
    om = np.zeros((b, max_n), dtype=np.bool_)
    exp = np.zeros((b, max_n), dtype=np.bool_)
    act = np.zeros((b, max_n), dtype=np.int64)
    old_lp = np.zeros((b, max_n), dtype=np.float32)
    adv = np.zeros((b,), dtype=np.float32)
    ret = np.zeros((b,), dtype=np.float32)

    for i, s in enumerate(chunk):
        n_i = int(s["n"])
        pf[i, :n_i] = s["pf"]
        tf[i, :n_i] = s["tf"]
        ef[i, :n_i, :n_i] = s["ef"]
        pm[i, :n_i] = True
        le[i, :n_i, :n_i] = s["le"]
        om[i, :n_i] = s["om"]
        exp[i, :n_i] = s["exp"]
        act[i, :n_i] = s["act"]
        old_lp[i, :n_i] = s["old_lp"]
        adv[i] = float(s["adv"])
        ret[i] = float(s["ret"])

    return {
        "pf": torch.from_numpy(pf),
        "tf": torch.from_numpy(tf),
        "ef": torch.from_numpy(ef),
        "pm": torch.from_numpy(pm),
        "le": torch.from_numpy(le),
        "om": torch.from_numpy(om),
        "exp": torch.from_numpy(exp),
        "act": torch.from_numpy(act),
        "old_lp": torch.from_numpy(old_lp),
        "adv": torch.from_numpy(adv),
        "ret": torch.from_numpy(ret),
    }


def ppo_update_pfsp(
    policy: PlanetTimelineTransformer,
    ema_teacher: Optional[PlanetTimelineTransformer],
    fixed_anchor: Optional[PlanetTimelineTransformer],
    pol_opt: torch.optim.Optimizer,
    val_opt: torch.optim.Optimizer,
    samples: List[Dict[str, Any]],
    *,
    ppo_epochs: int = 2,
    batch_size: int = 512,
    clip_eps: float = 0.15,
    t_l: float = 0.45,
    t_t: float = 0.30,
    launch_threshold: float = 0.53,
    kl_coef: float = 0.02,
    anchor_kl_coef: float = 0.008,
    target_kl_weight: float = 1.5,
    ent_coef: float = 0.001,
    target_kl: float = 0.015,
    max_grad_norm: float = 0.5,
    value_only: bool = False,
    device: torch.device,
    amp_bf16: bool = True,
    seed: int = 0,
) -> Dict[str, float]:
    """Run per-board normalized factorized PPO + detached live critic update.

    Always keeps ``detach_value=True`` so value gradients update ONLY ``val_attn`` + ``val_head``
    via ``val_opt`` with zero shock to the policy trunk.
    """
    n_tot = len(samples)
    if n_tot < 16:
        return {
            "pol_loss": 0.0,
            "val_loss": 0.0,
            "ema_kl": 0.0,
            "anchor_kl": 0.0,
            "approx_kl": 0.0,
            "ent": 0.0,
            "clip_frac": 0.0,
            "step0_ratio_err": 0.0,
            "step0_approx_kl": 0.0,
            "early_stop": 0.0,
        }

    # Stream-group stratified advantage centering (sp_2p vs each pfsp:<id> vs 4p_ffa)
    raw_adv = np.asarray([float(s["adv"]) for s in samples], dtype=np.float64)
    by_grp: Dict[str, List[int]] = {}
    for idx, s in enumerate(samples):
        by_grp.setdefault(str(s.get("stream_group", "sp_2p")), []).append(idx)
    centered = raw_adv.copy()
    g_mean = float(raw_adv.mean())
    for idxs in by_grp.values():
        arr_i = np.asarray(idxs, dtype=np.int64)
        if len(idxs) >= 32:
            centered[arr_i] = raw_adv[arr_i] - float(raw_adv[arr_i].mean())
        else:
            centered[arr_i] = raw_adv[arr_i] - g_mean
    std_a = float(centered.std()) + 1e-6
    norm_adv = np.clip(centered / std_a, -3.0, 3.0).astype(np.float32)
    for idx, s in enumerate(samples):
        s["adv"] = float(norm_adv[idx])

    thr_logit = math.log(max(1e-4, float(launch_threshold)) / max(1e-4, 1.0 - float(launch_threshold)))
    tl_dim = int(getattr(policy, "timeline_dim", 14))
    nb = device.type == "cuda"
    use_bf16 = bool(amp_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())

    policy.eval()  # LayerNorm-only; keep deterministic eval semantics matching rollouts
    if ema_teacher is not None:
        ema_teacher.eval()
    if fixed_anchor is not None:
        fixed_anchor.eval()

    pol_params = [p for g in pol_opt.param_groups for p in g["params"]]
    val_params = [p for g in val_opt.param_groups for p in g["params"]]

    # Temperature-scaled KL rescaling factor (maps tempered sampling KL back to natural p_theta)
    t_scale = max(1e-3, float(t_l)) * max(1e-3, float(t_t))

    eff_bs = min(int(batch_size), max(16, n_tot // 2))
    rng = random.Random(int(seed) + n_tot * 17)
    all_idx = list(range(n_tot))

    pol_sum = val_sum = ekl_sum = akl_sum = apkl_sum = ent_sum = clip_sum = 0.0
    step0_ratio_err = -1.0
    step0_approx_kl = -1.0
    n_b = 0
    stopped_early = False

    for ep in range(max(1, int(ppo_epochs))):
        ep_kl_sum = 0.0
        ep_b = 0
        idxs = list(all_idx)
        rng.shuffle(idxs)
        for b0 in range(0, n_tot, eff_bs):
            b_idxs = idxs[b0 : b0 + eff_bs]
            if len(b_idxs) < 4:
                continue
            chunk = [samples[i] for i in b_idxs]
            batch = _collate_packed_batch(chunk)
            pf_t = batch["pf"].to(device, dtype=torch.float32, non_blocking=nb)
            tf_t = batch["tf"].to(device, dtype=torch.float32, non_blocking=nb)
            ef_t = batch["ef"].to(device, dtype=torch.float32, non_blocking=nb)
            pm_t = batch["pm"].to(device, non_blocking=nb)
            le_t = batch["le"].to(device, non_blocking=nb)
            om_t = batch["om"].to(device, non_blocking=nb)
            exp_t = batch["exp"].to(device, non_blocking=nb)
            act_t = batch["act"].to(device, non_blocking=nb)
            old_lp_t = batch["old_lp"].to(device, non_blocking=nb)
            adv_t = batch["adv"].to(device, non_blocking=nb)
            ret_t = batch["ret"].to(device, non_blocking=nb)

            if value_only:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    _, _, vals = policy(
                        pf_t, tf_t, ef_t, pm_t, legal_edges=le_t, compute_frac=False, value_only=True, detach_value=True
                    )
                loss_val = F.smooth_l1_loss(vals.float(), ret_t, beta=0.5)
                val_opt.zero_grad(set_to_none=True)
                loss_val.backward()
                nn.utils.clip_grad_norm_(val_params, float(max_grad_norm))
                val_opt.step()
                val_sum += float(loss_val.item())
                n_b += 1
                continue

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits, _, vals = policy(
                    pf_t, tf_t, ef_t, pm_t, legal_edges=le_t, compute_frac=False, detach_value=True
                )

            valid_dec = om_t & le_t.any(dim=-1)  # (B, N)
            valid_f = valid_dec.float()
            valid_cnt = valid_f.sum(dim=-1).clamp_min(1.0)  # (B,)
            has_board = (valid_f.sum(dim=-1) > 0.5).float()
            board_denom = has_board.sum().clamp_min(1.0)

            log_q, logp_base = factorized_log_probs_masked(
                logits, le_t, exp_t, t_l=t_l, t_t=t_t, thr_logit=thr_logit
            )
            new_lp = log_q.gather(-1, act_t.unsqueeze(-1)).squeeze(-1)
            log_ratio = ((new_lp - old_lp_t) * valid_f).clamp(-10.0, 10.0)
            ratio = torch.exp(log_ratio)

            if step0_ratio_err < 0.0:
                with torch.no_grad():
                    v_m = valid_dec
                    if bool(v_m.any()):
                        step0_ratio_err = float((ratio[v_m] - 1.0).abs().mean().item())
                        step0_approx_kl = float((((ratio[v_m] - 1.0) - log_ratio[v_m]).mean()).item())
                    else:
                        step0_ratio_err = 0.0
                        step0_approx_kl = 0.0

            # Per-board normalized per-planet clipped PPO (eliminates late-game planet-count bias)
            adv_b = adv_t.unsqueeze(-1)
            surr1 = ratio * adv_b
            surr2 = torch.clamp(ratio, 1.0 - float(clip_eps), 1.0 + float(clip_eps)) * adv_b
            per_board_pol = -(torch.min(surr1, surr2) * valid_f).sum(dim=-1) / valid_cnt
            loss_pol = (per_board_pol * has_board).sum() / board_denom

            # Approx KL rescaled to natural un-tempered scale for accurate early-stop guard
            per_board_apkl = (((ratio - 1.0) - log_ratio) * valid_f).sum(dim=-1) / valid_cnt
            approx_kl_raw = float(((per_board_apkl * has_board).sum() / board_denom).item())
            approx_kl_eff = approx_kl_raw * math.sqrt(t_scale)

            # Natural p_theta per-planet entropy (per-board normalized)
            p_base = logp_base.exp()
            ent_planet = -(p_base * logp_base.clamp_min(-30.0)).sum(dim=-1)
            ent_board = (ent_planet * valid_f).sum(dim=-1) / valid_cnt
            loss_ent = (ent_board * has_board).sum() / board_denom

            # Moving EMA teacher KL + gentle decaying fixed anchor KL (FP32 un-tempered)
            loss_ekl = torch.zeros((), device=device)
            if ema_teacher is not None and kl_coef > 0.0:
                with torch.no_grad():
                    ref_lg, _, _ = ema_teacher(pf_t, tf_t, ef_t, pm_t, legal_edges=le_t, compute_frac=False)
                _, ref_logp = factorized_log_probs_masked(
                    ref_lg, le_t, None, t_l=1.0, t_t=1.0, thr_logit=0.0
                )
                ekl_pl, _, _ = decoupled_policy_kl(logp_base, ref_logp, le_t, target_kl_weight=target_kl_weight)
                loss_ekl = ((ekl_pl * valid_f).sum(dim=-1) / valid_cnt * has_board).sum() / board_denom

            loss_akl = torch.zeros((), device=device)
            if fixed_anchor is not None and anchor_kl_coef > 0.0:
                with torch.no_grad():
                    anc_lg, _, _ = fixed_anchor(pf_t, tf_t, ef_t, pm_t, legal_edges=le_t, compute_frac=False)
                _, anc_logp = factorized_log_probs_masked(
                    anc_lg, le_t, None, t_l=1.0, t_t=1.0, thr_logit=0.0
                )
                akl_pl, _, _ = decoupled_policy_kl(logp_base, anc_logp, le_t, target_kl_weight=target_kl_weight)
                loss_akl = ((akl_pl * valid_f).sum(dim=-1) / valid_cnt * has_board).sum() / board_denom

            # Detached critic Huber loss (updates ONLY val_attn + val_head via val_opt)
            loss_val = F.smooth_l1_loss(vals.float(), ret_t, beta=0.5)

            total_pol_loss = (
                loss_pol
                + float(kl_coef) * loss_ekl
                + float(anchor_kl_coef) * loss_akl
                - float(ent_coef) * loss_ent
            )

            pol_opt.zero_grad(set_to_none=True)
            val_opt.zero_grad(set_to_none=True)
            (total_pol_loss + loss_val).backward()
            nn.utils.clip_grad_norm_(pol_params, float(max_grad_norm))
            nn.utils.clip_grad_norm_(val_params, float(max_grad_norm))
            pol_opt.step()
            val_opt.step()

            with torch.no_grad():
                cf_board = (((ratio - 1.0).abs() > float(clip_eps)).float() * valid_f).sum(dim=-1) / valid_cnt
                cf_v = float(((cf_board * has_board).sum() / board_denom).item())

            pol_sum += float(loss_pol.item())
            val_sum += float(loss_val.item())
            ekl_sum += float(loss_ekl.item())
            akl_sum += float(loss_akl.item())
            apkl_sum += approx_kl_eff
            ent_sum += float(loss_ent.item())
            clip_sum += cf_v
            ep_kl_sum += approx_kl_eff
            n_b += 1
            ep_b += 1

            if float(target_kl) > 0.0 and ep_b >= 4 and (ep_kl_sum / ep_b) > 1.5 * float(target_kl):
                stopped_early = True
                break

        if (not value_only) and (
            stopped_early or (float(target_kl) > 0.0 and ep_b > 0 and (ep_kl_sum / ep_b) > 1.5 * float(target_kl))
        ):
            stopped_early = True
            break

    return {
        "pol_loss": round(pol_sum / max(1, n_b), 5),
        "val_loss": round(val_sum / max(1, n_b), 5),
        "ema_kl": round(ekl_sum / max(1, n_b), 5),
        "anchor_kl": round(akl_sum / max(1, n_b), 5),
        "approx_kl": round(apkl_sum / max(1, n_b), 5),
        "ent": round(ent_sum / max(1, n_b), 4),
        "clip_frac": round(clip_sum / max(1, n_b), 4),
        "step0_ratio_err": round(max(0.0, step0_ratio_err), 6),
        "step0_approx_kl": round(max(0.0, step0_approx_kl), 6),
        "early_stop": 1.0 if stopped_early else 0.0,
    }


# ---------------------------------------------------------------------------
# Fast FP32 8x D4 Anchor Eval (Pure PyTorch + OrbitVecEnv) & Subprocess Hober Gate
# ---------------------------------------------------------------------------


@torch.inference_mode()
def _fp32_d4_tta_cands(
    model: PlanetTimelineTransformer,
    vec: OrbitVecEnv,
    active_envs: Sequence[int],
    players: Sequence[int],
    *,
    device: torch.device,
    launch_threshold: float,
    max_views_chunk: int = 256,
) -> np.ndarray:
    """Exact FP32 decoupled-logit 8x D4 TTA decoding via ``OrbitVecEnv`` (top-3 fallback)."""
    m = len(active_envs)
    if m == 0:
        return np.zeros((0, 1, 3), dtype=np.int32)
    e_rep: List[int] = []
    p_rep: List[int] = []
    kr_rep: List[int] = []
    fx_rep: List[int] = []
    for e, p in zip(active_envs, players):
        for kr, fx in D4_SYMMETRIES:
            e_rep.append(int(e))
            p_rep.append(int(p))
            kr_rep.append(kr)
            fx_rep.append(fx)
    obs = vec.extract_views(e_rep, p_rep, kr_rep, fx_rep, trim_n=True)
    cur_n = int(obs["cur_max_n"])
    pf = obs["planet_feats"]
    tf = obs["timeline_feats"]
    ef = obs["edge_feats"]
    pm = obs["pad_mask"]
    le = obs["legal_edges"]
    om = obs["owned_mask"]
    ex = obs["expiring_mask"]

    cands = np.full((m, cur_n, 3), -1, dtype=np.int32)
    nb = device.type == "cuda"
    games_per_chunk = max(1, int(max_views_chunk) // 8)
    for g0 in range(0, m, games_per_chunk):
        g1 = min(m, g0 + games_per_chunk)
        r0, r1 = g0 * 8, g1 * 8
        cg = g1 - g0
        pf_t = torch.from_numpy(pf[r0:r1]).to(device, non_blocking=nb)
        tf_t = torch.from_numpy(tf[r0:r1]).to(device, non_blocking=nb)
        ef_t = torch.from_numpy(ef[r0:r1]).to(device, non_blocking=nb)
        pm_t = torch.from_numpy(pm[r0:r1]).to(device, non_blocking=nb)
        le_t = torch.from_numpy(le[r0:r1]).to(device, non_blocking=nb)
        lg, _, _ = model(pf_t, tf_t, ef_t, pm_t, legal_edges=le_t, compute_frac=False)
        lg = lg.float().view(cg, 8, cur_n, cur_n + 1)
        le_g = le_t.view(cg, 8, cur_n, cur_n)[:, 0]
        om_g = torch.from_numpy(om[r0:r1:8]).to(device, non_blocking=nb)
        ex_g = torch.from_numpy(ex[r0:r1:8]).to(device, non_blocking=nb)
        mk_g = torch.cat([torch.ones((cg, cur_n, 1), dtype=torch.bool, device=device), le_g], dim=-1)
        lg = lg.masked_fill(~mk_g.unsqueeze(1), -1e9)

        lp_all = F.log_softmax(lg, dim=-1)
        lp_h = lp_all[..., 0]
        has_l = le_g.any(dim=-1)
        safe_l = le_g | (~has_l.unsqueeze(-1))
        lp_l = torch.logsumexp(lp_all[..., 1:].masked_fill(~safe_l.unsqueeze(1), -1e9), dim=-1)
        mean_p_l = torch.where(has_l, torch.sigmoid((lp_l - lp_h).clamp(-15.0, 15.0).mean(dim=1)), torch.zeros_like(has_l, dtype=torch.float32))
        cond_tgt = (lp_all[..., 1:] - lp_l.unsqueeze(-1)).masked_fill(~safe_l.unsqueeze(1), -1e9)
        mean_p_t = F.softmax(cond_tgt.mean(dim=1).masked_fill(~safe_l, -1e9), dim=-1).masked_fill(~le_g, 0.0)
        pr_t = mean_p_l.unsqueeze(-1) * mean_p_t

        want_launch = om_g & has_l & ((mean_p_l >= float(launch_threshold)) | ex_g)
        t_scores = pr_t.masked_fill(~le_g, -1.0)
        k_top = min(3, cur_n)
        top_v, top_i = torch.topk(t_scores, k=k_top, dim=-1)
        top_i = torch.where(top_v >= 0.0, top_i, torch.full_like(top_i, -1))
        if k_top > 1:
            keep_fb = (top_v[..., 1:] >= 0.05) | ex_g.unsqueeze(-1)
            top_i[..., 1:] = torch.where(keep_fb, top_i[..., 1:], torch.full_like(top_i[..., 1:], -1))
        top_i = torch.where(want_launch.unsqueeze(-1), top_i, torch.full_like(top_i, -1))
        cands[g0:g1, :, :k_top] = top_i.to(torch.int32).cpu().numpy()
    return cands


@torch.inference_mode()
def eval_mirror_fp32_d4(
    policy: PlanetTimelineTransformer,
    opp_model: PlanetTimelineTransformer,
    *,
    games: int,
    seed_base: int,
    max_steps: int,
    launch_threshold: float,
    device: torch.device,
    cpp_threads: int = 8,
) -> Dict[str, Any]:
    """Run exact FP32 8x D4 2P mirror evaluation against an anchor checkpoint."""
    policy.eval()
    opp_model.eval()
    bs = min(max(1, int(games)), 64)
    fv = int(getattr(policy, "feature_version", 2))
    wins = draws = losses = 0
    t0 = time.time()
    with OrbitVecEnv(bs, feature_version=fv, n_threads=cpp_threads) as evec:
        for g0 in range(0, games, bs):
            chunk_n = min(bs, games - g0)
            specs = [
                OrbitEnvSpec(seed=int(seed_base) + g0 + i, num_agents=2, max_steps=max_steps)
                for i in range(chunk_n)
            ]
            # Pad unused slots if final chunk < bs
            while len(specs) < bs:
                specs.append(OrbitEnvSpec(seed=int(seed_base), num_agents=2, max_steps=max_steps))
            evec.reset_all(specs)
            for i in range(chunk_n, bs):
                evec.done[i] = 1
            hero_slots = [(g0 + i) % 2 for i in range(chunk_n)]

            while True:
                act = [i for i in range(chunk_n) if evec.done[i] == 0]
                if not act:
                    break
                h_pl = [hero_slots[i] for i in act]
                o_pl = [1 - hero_slots[i] for i in act]
                h_cands = _fp32_d4_tta_cands(policy, evec, act, h_pl, device=device, launch_threshold=launch_threshold)
                o_cands = _fp32_d4_tta_cands(opp_model, evec, act, o_pl, device=device, launch_threshold=launch_threshold)
                cur_n = max(h_cands.shape[1], o_cands.shape[1])
                if h_cands.shape[1] < cur_n:
                    pad = np.full((len(act), cur_n, 3), -1, dtype=np.int32)
                    pad[:, : h_cands.shape[1], :] = h_cands
                    h_cands = pad
                if o_cands.shape[1] < cur_n:
                    pad = np.full((len(act), cur_n, 3), -1, dtype=np.int32)
                    pad[:, : o_cands.shape[1], :] = o_cands
                    o_cands = pad
                all_cands = np.concatenate([h_cands, o_cands], axis=0)
                a_pos = list(range(len(act))) + list(range(len(act)))
                a_pl = h_pl + o_pl
                evec.decode_and_step(act, a_pos, a_pl, all_cands, force_all_in=True, zero_phi_on_done=True)

            for i in range(chunk_n):
                tr = evec.terminal_rewards(i)
                hs = hero_slots[i]
                if tr[hs] > 0.5:
                    wins += 1
                elif tr[hs] < -0.5:
                    losses += 1
                else:
                    draws += 1
    tot = wins + draws + losses
    return {
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": round((wins + 0.5 * draws) / max(1, tot), 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }


def run_subprocess_hober_gate(
    ckpt_path: Path,
    json_out: Path,
    *,
    games: int,
    seed_base: int,
    launch_threshold: float,
    device_str: str,
    eval_batch: int,
    workers: int,
    label: str,
) -> Optional[Dict[str, Any]]:
    """Run ``scripts/eval_lockbox_hober.py`` in an isolated subprocess (clean JAX/PyTorch separation)."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "eval_lockbox_hober.py"),
        "--checkpoints",
        str(ckpt_path),
        "--label",
        label,
        "--launch-threshold",
        str(float(launch_threshold)),
        "--mode",
        "2p_hober",
        "--seed-base",
        str(int(seed_base)),
        "--games",
        str(int(games)),
        "--json-out",
        str(json_out),
    ]
    if device_str == "cpu":
        cmd.extend(["--device", "cpu", "--workers", str(int(workers))])
    else:
        cmd.extend(["--device", "auto", "--eval-batch", str(int(eval_batch)), "--workers", str(int(workers))])

    env = os.environ.copy()
    env.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
    if device_str == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["JAX_PLATFORM_NAME"] = "cpu"
        env["JAX_PLATFORMS"] = "cpu"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    else:
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        env["XLA_CLIENT_MEM_FRACTION"] = "0.25"
    r = subprocess.run(cmd, env=env, check=False)
    if r.returncode != 0 or not json_out.is_file():
        print(f"[hober-gate] WARN: subprocess exited rc={r.returncode}", flush=True)
        return None
    return json.loads(json_out.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Optimizer Setup & Resumable Trainer State
# ---------------------------------------------------------------------------


def build_optimizers(
    model: PlanetTimelineTransformer,
    *,
    lr: float,
    early_lr_mult: float,
    late_layers: int,
    val_lr: float,
    weight_decay: float = 1e-4,
) -> Tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
    n_layers = len(model.layers)
    late_start = max(0, n_layers - int(late_layers))

    val_params: List[nn.Parameter] = []
    pol_early: List[nn.Parameter] = []
    pol_late: List[nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("val_attn.") or name.startswith("val_head."):
            val_params.append(p)
        elif name.startswith("layers."):
            try:
                l_idx = int(name.split(".")[1])
            except Exception:
                l_idx = 0
            if l_idx >= late_start:
                pol_late.append(p)
            else:
                pol_early.append(p)
        elif name.startswith("timeline_") or name.startswith("node_in."):
            pol_early.append(p)
        else:
            # final_norm, tgt_*, launch_*, edge_target_head, frac_head, aux_*
            pol_late.append(p)

    pol_groups: List[Dict[str, Any]] = []
    if pol_early:
        pol_groups.append({"params": pol_early, "lr": float(lr) * float(early_lr_mult), "lr_mult": float(early_lr_mult)})
    if pol_late:
        pol_groups.append({"params": pol_late, "lr": float(lr), "lr_mult": 1.0})

    pol_opt = torch.optim.AdamW(pol_groups, lr=float(lr), weight_decay=float(weight_decay))
    val_opt = torch.optim.AdamW(val_params, lr=float(val_lr), weight_decay=float(weight_decay))
    return pol_opt, val_opt


def _update_ema(ema_model: PlanetTimelineTransformer, live_model: PlanetTimelineTransformer, tau: float) -> None:
    t = min(1.0, max(0.0, float(tau)))
    if t <= 0.0:
        return
    with torch.no_grad():
        for pe, pl in zip(ema_model.parameters(), live_model.parameters()):
            pe.data.mul_(1.0 - t).add_(pl.data, alpha=t)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Wave 30 GPU-Batched C++ PFSP Self-Play PPO Trainer.")
    parser.add_argument("--init", required=True, help="Starting checkpoint (e.g. checkpoints/planet_transformer_gen25_kd.pt).")
    parser.add_argument("--out", required=True, help="Output path for best/promoted checkpoint.")
    parser.add_argument("--league-dir", default="outputs/wave30_league", help="Persistent PFSP league & trainer_state directory.")
    parser.add_argument("--pinned-anchors", nargs="*", default=[], help="Pinned anchor checkpoints seeded into PFSP pool.")
    parser.add_argument("--resume", action="store_true", help="Resume from <league-dir>/trainer_state.pt if present.")

    # Batch & rollout composition (default B=128: 56 2P SP + 64 2P PFSP + 4 4P SP + 4 4P PFSP)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--n-sp-2p", type=int, default=56)
    parser.add_argument("--n-pfsp-2p", type=int, default=64)
    parser.add_argument("--n-4p-sp", type=int, default=4)
    parser.add_argument("--n-4p-pfsp", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=360)
    parser.add_argument("--cpp-threads", type=int, default=min(16, max(2, os.cpu_count() or 4)))
    parser.add_argument("--no-rollout-d4", action="store_true")

    # PFSP league
    parser.add_argument("--max-pool-size", type=int, default=24)
    parser.add_argument("--pfsp-power", type=float, default=2.0)
    parser.add_argument("--pfsp-min-weight", type=float, default=0.08)
    parser.add_argument("--pfsp-k-opps", type=int, default=4)
    parser.add_argument("--snap-every", type=int, default=20)
    parser.add_argument("--pin-every", type=int, default=100)
    parser.add_argument("--opp-t-l", type=float, default=0.25)
    parser.add_argument("--opp-t-t", type=float, default=0.15)

    # PPO, critic warmup, PBRS, KL, schedules
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp-bf16", action="store_true")
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--clip-eps", type=float, default=0.15)
    parser.add_argument("--lr", type=float, default=2.0e-5)
    parser.add_argument("--min-lr", type=float, default=5.0e-6)
    parser.add_argument("--early-lr-mult", type=float, default=0.25)
    parser.add_argument("--late-layers", type=int, default=3)
    parser.add_argument("--val-warmup-iters", type=int, default=5)
    parser.add_argument("--val-warmup-lr", type=float, default=4.0e-4)
    parser.add_argument("--val-warmup-epochs", type=int, default=4)
    parser.add_argument("--val-lr", type=float, default=1.5e-4)
    parser.add_argument("--val-min-lr", type=float, default=5.0e-5)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--pbrs-start", type=float, default=0.10)
    parser.add_argument("--pbrs-end", type=float, default=0.03)
    parser.add_argument("--t-l-start", type=float, default=0.50)
    parser.add_argument("--t-l-end", type=float, default=0.30)
    parser.add_argument("--t-t-start", type=float, default=0.35)
    parser.add_argument("--t-t-end", type=float, default=0.20)
    parser.add_argument("--launch-threshold", type=float, default=0.53)
    parser.add_argument("--kl-coef", type=float, default=0.02)
    parser.add_argument("--ema-tau", type=float, default=0.04)
    parser.add_argument("--anchor-kl-start", type=float, default=0.008)
    parser.add_argument("--anchor-kl-end", type=float, default=0.002)
    parser.add_argument("--target-kl-weight", type=float, default=1.5)
    parser.add_argument("--ent-start", type=float, default=0.001)
    parser.add_argument("--ent-end", type=float, default=0.0002)
    parser.add_argument("--target-kl", type=float, default=0.015)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--schedule-total-iters", type=int, default=1000, help="Total horizon for cosine/linear schedules across multi-session runs.")

    # Gating & persistence
    parser.add_argument("--eval-anchor-every", type=int, default=25)
    parser.add_argument("--eval-anchor-games", type=int, default=100)
    parser.add_argument("--eval-hober-every", type=int, default=50)
    parser.add_argument("--eval-hober-games", type=int, default=100)
    parser.add_argument("--eval-hober-seed-base", type=int, default=32000)
    parser.add_argument("--eval-hober-device", default="auto")
    parser.add_argument("--eval-hober-batch", type=int, default=64)
    parser.add_argument("--eval-hober-workers", type=int, default=8)
    parser.add_argument("--eval-hober-baseline", action="store_true", help="Evaluate init checkpoint on Hober gate at iter 0 when starting fresh.")
    parser.add_argument("--save-every", type=int, default=40)
    parser.add_argument("--max-minutes", type=float, default=0.0, help="Optional soft wall-clock cap per invocation.")
    parser.add_argument("--seed", type=int, default=3000000)
    args = parser.parse_args(argv)

    device = _resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    league_dir = Path(args.league_dir)
    league_dir.mkdir(parents=True, exist_ok=True)
    trainer_meta_path = league_dir / "trainer_meta.pt"
    trainer_opt_path = league_dir / "trainer_opt.pt"
    history_path = league_dir / "history.json"
    out_path = Path(args.out)

    # Load base model & frozen init anchor
    policy, _ = load_pt_model(args.init, device)
    fixed_anchor, _ = load_pt_model(args.init, device)
    ema_teacher = copy.deepcopy(policy).to(device).eval()

    pol_opt, val_opt = build_optimizers(
        policy,
        lr=args.lr,
        early_lr_mult=args.early_lr_mult,
        late_layers=args.late_layers,
        val_lr=args.val_lr,
    )

    pfsp = OrbitPFSPPool(
        league_dir,
        max_pool_size=args.max_pool_size,
        pfsp_power=args.pfsp_power,
        min_weight=args.pfsp_min_weight,
    )
    anchors_to_seed = list(args.pinned_anchors) if args.pinned_anchors else [args.init]
    if str(args.init) not in anchors_to_seed:
        anchors_to_seed.insert(0, str(args.init))
    pfsp.seed_pinned_anchors(anchors_to_seed)

    # Resume state if requested and present (split into <40MB files for clean GitHub persistence)
    start_iter = 0
    total_games = 0
    best_hober_wr = -1.0
    history: List[Dict[str, Any]] = []
    if args.resume and trainer_meta_path.is_file():
        st = torch.load(str(trainer_meta_path), map_location="cpu", weights_only=False)
        policy.load_state_dict({k: v.float() if torch.is_floating_point(v) else v for k, v in st["policy_state_dict"].items()})
        if "ema_state_dict" in st:
            ema_teacher.load_state_dict({k: v.float() if torch.is_floating_point(v) else v for k, v in st["ema_state_dict"].items()})
        else:
            ema_teacher.load_state_dict(policy.state_dict())
        if trainer_opt_path.is_file():
            st_opt = torch.load(str(trainer_opt_path), map_location="cpu", weights_only=False)
            if "pol_opt" in st_opt:
                pol_opt.load_state_dict(st_opt["pol_opt"])
            if "val_opt" in st_opt:
                val_opt.load_state_dict(st_opt["val_opt"])
        start_iter = int(st.get("iter_idx", 0))
        total_games = int(st.get("total_games", 0))
        best_hober_wr = float(st.get("best_hober_wr", -1.0))
        history = list(st.get("history", []))
        print(
            f"[Wave30-PFSP] Resumed from {trainer_meta_path}: iter={start_iter}, "
            f"total_games={total_games:,}, best_hober={100.0 * max(0.0, best_hober_wr):.1f}%, {pfsp.summary_str()}",
            flush=True,
        )

    n_envs = args.n_sp_2p + args.n_pfsp_2p + args.n_4p_sp + args.n_4p_pfsp
    fv = int(getattr(policy, "feature_version", 2))
    print(
        f"[Wave30-PFSP] init={Path(args.init).name} | dev={device} bf16={args.amp_bf16} | "
        f"B={n_envs} (sp2p={args.n_sp_2p}, pfsp2p={args.n_pfsp_2p}, 4p={args.n_4p_sp}+{args.n_4p_pfsp}) | "
        f"cpp_threads={args.cpp_threads} | iters={start_iter + 1}..{start_iter + args.iterations} | "
        f"warmup={args.val_warmup_iters} | {pfsp.summary_str()}",
        flush=True,
    )

    def _save_trainer_state(cur_iter: int) -> None:
        meta_payload = {
            "model_config": dict(policy.config),
            "policy_state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
            "ema_state_dict": {
                k: (v.detach().cpu().half() if torch.is_floating_point(v) else v.detach().cpu())
                for k, v in ema_teacher.state_dict().items()
            },
            "iter_idx": int(cur_iter),
            "total_games": int(total_games),
            "best_hober_wr": float(best_hober_wr),
            "history": history[-300:],
        }
        tmp_m = trainer_meta_path.with_suffix(".tmp")
        torch.save(meta_payload, str(tmp_m))
        tmp_m.replace(trainer_meta_path)

        opt_payload = {
            "pol_opt": pol_opt.state_dict(),
            "val_opt": val_opt.state_dict(),
        }
        tmp_o = trainer_opt_path.with_suffix(".tmp")
        torch.save(opt_payload, str(tmp_o))
        tmp_o.replace(trainer_opt_path)

        history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    # Optional baseline Hober gate on iter 0 (fresh run)
    if args.eval_hober_baseline and start_iter == 0 and best_hober_wr < 0.0 and args.eval_hober_games > 0:
        j_base = league_dir / "hober_gate_iter_00000.json"
        h_base = run_subprocess_hober_gate(
            Path(args.init),
            j_base,
            games=args.eval_hober_games,
            seed_base=args.eval_hober_seed_base,
            launch_threshold=args.launch_threshold,
            device_str=args.eval_hober_device,
            eval_batch=args.eval_hober_batch,
            workers=args.eval_hober_workers,
            label="w30_iter0_baseline_hober",
        )
        if h_base is not None:
            best_hober_wr = float(h_base["win_rate"])
            print(
                f"  [Baseline HOBER({args.eval_hober_games}g)] {100.0 * best_hober_wr:.1f}% "
                f"(Elo={float(h_base.get('anchored_elo', 0.0)):.1f})",
                flush=True,
            )
            save_pt_checkpoint(
                out_path,
                policy,
                meta={"wave30_iter": 0, "total_games": 0, "best_hober_wr": best_hober_wr, "promoted": False},
                fp16=False,
            )
    t_run0 = time.time()
    rng = random.Random(int(args.seed) + start_iter * 1009)
    end_iter = start_iter + int(args.iterations)
    sched_denom = max(1, int(args.schedule_total_iters))

    with OrbitVecEnv(n_envs, feature_version=fv, n_threads=args.cpp_threads) as vec:
        for it in range(start_iter + 1, end_iter + 1):
            if args.max_minutes > 0.0 and (time.time() - t_run0) >= args.max_minutes * 60.0:
                print(f"[Wave30-PFSP] Reached soft wall-clock limit ({args.max_minutes:.1f}m) before iter {it}.", flush=True)
                break

            it_t0 = time.time()
            is_warmup = it <= int(args.val_warmup_iters)
            prog = min(1.0, max(0.0, (it - int(args.val_warmup_iters) - 1) / float(sched_denom)))

            cur_lr = _cosine_anneal(args.lr, args.min_lr, prog)
            cur_val_lr = args.val_warmup_lr if is_warmup else _cosine_anneal(args.val_lr, args.val_min_lr, prog)
            cur_t_l = _linear_anneal(args.t_l_start, args.t_l_end, prog)
            cur_t_t = _linear_anneal(args.t_t_start, args.t_t_end, prog)
            cur_pbrs = _linear_anneal(args.pbrs_start, args.pbrs_end, prog)
            cur_akl = _linear_anneal(args.anchor_kl_start, args.anchor_kl_end, prog)
            cur_ent = _linear_anneal(args.ent_start, args.ent_end, prog)

            for pg in pol_opt.param_groups:
                pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0))
            for vg in val_opt.param_groups:
                vg["lr"] = cur_val_lr

            seed_it = int(args.seed) + it * 1000
            t_r0 = time.time()
            samples, r_stats = collect_pfsp_rollout(
                vec,
                policy,
                pfsp,
                n_sp_2p=args.n_sp_2p,
                n_pfsp_2p=args.n_pfsp_2p,
                n_4p_sp=args.n_4p_sp,
                n_4p_pfsp=args.n_4p_pfsp,
                max_steps=args.max_steps,
                seed_start=seed_it,
                device=device,
                amp_bf16=args.amp_bf16,
                t_l=cur_t_l,
                t_t=cur_t_t,
                opp_t_l=args.opp_t_l,
                opp_t_t=args.opp_t_t,
                launch_threshold=args.launch_threshold,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
                pbrs_coef=cur_pbrs,
                rng=rng,
                k_pfsp_opps=args.pfsp_k_opps,
                rollout_d4=(not args.no_rollout_d4),
            )
            dt_roll = time.time() - t_r0
            total_games += int(r_stats["games"])

            t_u0 = time.time()
            u_stats = ppo_update_pfsp(
                policy,
                ema_teacher,
                fixed_anchor,
                pol_opt,
                val_opt,
                samples,
                ppo_epochs=args.val_warmup_epochs if is_warmup else args.ppo_epochs,
                batch_size=args.batch_size,
                clip_eps=args.clip_eps,
                t_l=cur_t_l,
                t_t=cur_t_t,
                launch_threshold=args.launch_threshold,
                kl_coef=args.kl_coef,
                anchor_kl_coef=cur_akl,
                target_kl_weight=args.target_kl_weight,
                ent_coef=cur_ent,
                target_kl=args.target_kl,
                max_grad_norm=args.max_grad_norm,
                value_only=is_warmup,
                device=device,
                amp_bf16=args.amp_bf16,
                seed=seed_it + 77,
            )
            dt_upd = time.time() - t_u0
            if not is_warmup:
                _update_ema(ema_teacher, policy, args.ema_tau)

            # Snapshot cadence into PFSP league
            if (not is_warmup) and args.snap_every > 0 and (it % args.snap_every == 0):
                pin_now = args.pin_every > 0 and (it % args.pin_every == 0)
                pfsp.add_snapshot(
                    policy,
                    iter_idx=it,
                    total_games=total_games,
                    pinned=pin_now,
                    tag=f"iter_{it}",
                )

            dt_it = time.time() - it_t0
            gps = r_stats["games"] / max(1e-3, dt_roll)
            mode_tag = "VAL_WARMUP" if is_warmup else "PFSP_PPO  "
            rec: Dict[str, Any] = {
                "iter": it,
                "total_games": total_games,
                "mode": mode_tag.strip(),
                "dt_roll": round(dt_roll, 2),
                "dt_upd": round(dt_upd, 2),
                "games_per_s": round(gps, 1),
                **r_stats,
                **u_stats,
                "lr": cur_lr,
                "t_l": round(cur_t_l, 3),
                "t_t": round(cur_t_t, 3),
                "pbrs": round(cur_pbrs, 4),
                "akl_coef": round(cur_akl, 4),
            }

            eval_parts: List[str] = []
            # Fast FP32 8x D4 anchor mirror check
            if (not is_warmup) and args.eval_anchor_every > 0 and (it % args.eval_anchor_every == 0):
                anc_res = eval_mirror_fp32_d4(
                    policy,
                    fixed_anchor,
                    games=args.eval_anchor_games,
                    seed_base=40000 + (it // args.eval_anchor_every) * 100,
                    max_steps=args.max_steps,
                    launch_threshold=args.launch_threshold,
                    device=device,
                    cpp_threads=args.cpp_threads,
                )
                rec["vs_init_wr"] = anc_res["win_rate"]
                eval_parts.append(
                    f"vs_init={100.0 * anc_res['win_rate']:.1f}% ({anc_res['wins']}-{anc_res['losses']}, {anc_res['elapsed_sec']:.0f}s)"
                )

            # Isolated subprocess FP32 8x D4 #2 Hober anti-drift gate
            if (not is_warmup) and args.eval_hober_every > 0 and (it % args.eval_hober_every == 0):
                tmp_ck = league_dir / f"eval_iter_{it:05d}.pt"
                save_pt_checkpoint(
                    tmp_ck,
                    policy,
                    meta={"wave30_iter": it, "total_games": total_games, "best_hober_wr": best_hober_wr},
                    fp16=False,
                )
                j_hober = league_dir / f"hober_gate_iter_{it:05d}.json"
                h_res = run_subprocess_hober_gate(
                    tmp_ck,
                    j_hober,
                    games=args.eval_hober_games,
                    seed_base=args.eval_hober_seed_base,
                    launch_threshold=args.launch_threshold,
                    device_str=args.eval_hober_device,
                    eval_batch=args.eval_hober_batch,
                    workers=args.eval_hober_workers,
                    label=f"w30_iter{it}_hober",
                )
                if h_res is not None:
                    h_wr = float(h_res["win_rate"])
                    h_elo = float(h_res.get("anchored_elo", 0.0))
                    rec["hober_wr"] = h_wr
                    rec["hober_elo"] = h_elo
                    star = ""
                    if h_wr > best_hober_wr + 1e-6:
                        best_hober_wr = h_wr
                        save_pt_checkpoint(
                            out_path,
                            policy,
                            meta={
                                "wave30_iter": it,
                                "total_games": total_games,
                                "best_hober_wr": best_hober_wr,
                                "best_hober_elo": h_elo,
                                "promoted": True,
                            },
                            fp16=False,
                        )
                        star = " *BEST*"
                    eval_parts.append(f"HOBER({args.eval_hober_games}g)={100.0 * h_wr:.1f}% (Elo={h_elo:.1f}){star}")
                try:
                    tmp_ck.unlink(missing_ok=True)
                except OSError:
                    pass

            history.append(rec)
            ev_str = (" | " + " | ".join(eval_parts)) if eval_parts else ""
            print(
                f"  iter {it:4d} [{mode_tag}] ({dt_it:5.1f}s [roll={dt_roll:4.1f}s ({gps:4.1f}g/s) upd={dt_upd:4.1f}s]) | "
                f"g={total_games:7,d} st={r_stats['states']:5d} lr%={100.0 * r_stats['launch_rate']:4.1f}% "
                f"pfsp={100.0 * r_stats['pfsp_wr']:4.1f}% | "
                f"vl={u_stats['val_loss']:.4f} ekl={u_stats['ema_kl']:.4f} akl={u_stats['anchor_kl']:.4f} "
                f"apkl={u_stats['approx_kl']:.4f} cf={100.0 * u_stats['clip_frac']:4.1f}% ent={u_stats['ent']:.3f}"
                f"{' [KL_STOP]' if u_stats['early_stop'] else ''}{ev_str}",
                flush=True,
            )

            if args.save_every > 0 and (it % args.save_every == 0):
                _save_trainer_state(it)

        # Always persist latest trainer_state and latest checkpoint on exit
        final_iter = history[-1]["iter"] if history else start_iter
        _save_trainer_state(final_iter)
        latest_path = league_dir / "latest.pt"
        save_pt_checkpoint(
            latest_path,
            policy,
            meta={"wave30_iter": final_iter, "total_games": total_games, "best_hober_wr": best_hober_wr},
            fp16=False,
        )
        if not out_path.is_file():
            save_pt_checkpoint(
                out_path,
                policy,
                meta={"wave30_iter": final_iter, "total_games": total_games, "best_hober_wr": best_hober_wr, "promoted": False},
                fp16=False,
            )

    print(
        f"[Wave30-PFSP] Done | total_games={total_games:,} | best_hober={100.0 * max(0.0, best_hober_wr):.1f}% | "
        f"saved={out_path} | state={trainer_meta_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
