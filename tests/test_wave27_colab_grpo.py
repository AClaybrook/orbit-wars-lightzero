"""Unit and smoke tests for Wave 27 Colab GRPO flags, Lockbox evaluator, and notebook."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import eval_lockbox_hober as elh
from orbit_wars_bot.planet_transformer import (
    PlanetTimelineTransformer,
    create_ensemble_planet_transformer_agent,
)


def test_colab_notebook_json_and_python_ast():
    nb_path = REPO_ROOT / "notebooks" / "train_orbit_wars_grpo_colab.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"cell_{idx}")
        assert src.strip()


def test_eval_lockbox_summary_and_elo_math():
    assert abs(elh.anchored_elo(0.5) - 1800.1) < 1e-6
    assert elh.anchored_elo(0.55) > 1830.0
    assert elh.anchored_elo(0.45) < 1770.0

    rows = [
        {
            "game_idx": i,
            "seed": 1800 + i,
            "slot": i % 2,
            "outcome": "W" if i % 2 == 0 else "L",
            "score": 1.0 if i % 2 == 0 else 0.0,
            "rank": 1.0 if i % 2 == 0 else 2.0,
            "steps": 180,
            "latencies_ms": [10.0, 20.0],
        }
        for i in range(100)
    ]
    summary = elh.summarize_results(
        rows,
        label="test_run",
        mode="2p_hober",
        seed_base=1800,
        checkpoints=["a.pt"],
        weights=None,
        block_size=50,
        elapsed_sec=12.5,
    )
    assert summary["wins"] == 50
    assert summary["losses"] == 50
    assert abs(summary["win_rate"] - 0.5) < 1e-9
    assert abs(summary["anchored_elo"] - 1800.1) < 1e-6
    assert len(summary["blocks"]) == 2
    assert summary["blocks"][0]["score"] == 25.0
    assert summary["seats"]["P0"]["score"] == 50.0
    assert summary["seats"]["P1"]["score"] == 0.0


def test_eval_lockbox_2p_ckpt_and_decoupled_ensemble_smoke(tmp_path):
    cfg = {
        "d_model": 32,
        "n_heads": 2,
        "n_layers": 1,
        "dim_ff": 64,
        "feature_version": 2,
        "arch_version": 3,
        "target_cond_launch": True,
        "tl_channels": 16,
        "tl_blocks": 1,
        "tl_kernel": 3,
    }
    m1 = PlanetTimelineTransformer(**cfg)
    m2 = PlanetTimelineTransformer(**cfg)
    p1 = tmp_path / "m1.pt"
    p2 = tmp_path / "m2.pt"
    torch.save({"model_config": m1.config, "model_state_dict": m1.state_dict()}, p1)
    torch.save({"model_config": m2.config, "model_state_dict": m2.state_dict()}, p2)

    # Factory forwards decoupled_logit cleanly
    ag_fn = create_ensemble_planet_transformer_agent(
        [p1, p2], weights=[0.5, 0.5], decoupled_logit=True, force_all_in=True
    )
    assert callable(ag_fn)

    json_out = tmp_path / "lockbox_smoke.json"
    rc = elh.main(
        [
            "--checkpoints",
            f"{p1},{p2}",
            "--weights",
            "0.5,0.5",
            "--mode",
            "2p_ckpt",
            "--opponent-ckpt",
            str(p1),
            "--seed-base",
            "25000",
            "--games",
            "2",
            "--max-steps",
            "25",
            "--workers",
            "1",
            "--json-out",
            str(json_out),
        ]
    )
    assert rc == 0
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["games"] == 2
    assert data["wins"] + data["draws"] + data["losses"] == 2
    assert data["latency_ms"]["mean"] > 0.0


def test_rl_finetune_passes_hober_eval_seed_base_everywhere():
    src = (REPO_ROOT / "scripts" / "rl_finetune_transformer.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    eval_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_eval_vs_anchors_parallel"
    ]
    assert len(eval_calls) == 2
    for call in eval_calls:
        kw_names = {kw.arg for kw in call.keywords}
        assert "hober_eval_seed_base" in kw_names, "Missing hober_eval_seed_base on _eval_vs_anchors_parallel call"


def test_wave27_dials_and_keep_init_on_no_improve(tmp_path, monkeypatch):
    dials_path = REPO_ROOT / "configs" / "colab_wave27_dials.json"
    dials = json.loads(dials_path.read_text(encoding="utf-8"))
    assert dials["launch_threshold"] == 0.53
    assert dials["temperature"] <= 0.30
    assert dials["target_temperature"] <= 0.20
    assert dials["target_kl_weight"] >= 2.0
    assert dials["patience"] >= 1

    import rl_finetune_transformer as rft

    cfg = {
        "d_model": 32,
        "n_heads": 2,
        "n_layers": 1,
        "dim_ff": 64,
        "feature_version": 2,
        "arch_version": 3,
        "target_cond_launch": True,
        "tl_channels": 16,
        "tl_blocks": 1,
        "tl_kernel": 3,
    }
    m0 = PlanetTimelineTransformer(**cfg)
    init_p = tmp_path / "init.pt"
    out_p = tmp_path / "out.pt"
    torch.save({"model_config": m0.config, "model_state_dict": m0.state_dict()}, init_p)

    scores = iter([0.90, 0.40])
    seen_seed_bases = []

    def _fake_eval(**kwargs):
        seen_seed_bases.append(kwargs.get("hober_eval_seed_base"))
        s = next(scores)
        return {
            "per_tag_2p": {"hober": s},
            "avg_2p": s,
            "eval_4p_wr": 1.0,
            "eval_4p_rank": 1.0,
            "eval_score": s,
            "total_games": 4,
        }

    monkeypatch.setattr(rft, "_eval_vs_anchors_parallel", _fake_eval)

    rc = rft.main(
        [
            "--init",
            str(init_p),
            "--out",
            str(out_p),
            "--iterations",
            "1",
            "--episodes-per-iter",
            "2",
            "--workers",
            "1",
            "--device",
            "cpu",
            "--ppo-epochs",
            "1",
            "--batch-size",
            "8",
            "--lr",
            "1e-3",
            "--two-player-only",
            "--no-weak-opps",
            "--eval-every",
            "1",
            "--eval-pairs",
            "1",
            "--hober-eval-seed-base",
            "25000",
            "--keep-init-on-no-improve",
            "--max-steps",
            "15",
        ]
    )
    assert rc == 0
    assert seen_seed_bases == [25000, 25000]
    saved = torch.load(out_p, map_location="cpu", weights_only=False)
    assert saved["promoted"] is False
    for k, v in m0.state_dict().items():
        assert torch.equal(saved["model_state_dict"][k], v)
