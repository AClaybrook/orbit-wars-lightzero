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
    import builtins
    import symtable

    nb_path = REPO_ROOT / "notebooks" / "train_orbit_wars_grpo_colab.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6

    defined_globals: set[str] = set(dir(builtins)) | {"__name__", "__file__"}

    def _collect_targets(node: ast.AST) -> set[str]:
        out: set[str] = set()
        if isinstance(node, ast.Name):
            out.add(node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            for elt in node.elts:
                out |= _collect_targets(elt)
        elif isinstance(node, ast.Starred):
            out |= _collect_targets(node.value)
        return out

    def _check_expr_loads(node: ast.AST, scope: set[str], cell_idx: int) -> None:
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load) and node.id not in scope:
                raise AssertionError(f"Cell {cell_idx + 1} references undefined symbol {node.id!r}")
            return
        if isinstance(node, ast.Lambda):
            l_scope = set(scope) | {a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs}
            if node.args.vararg:
                l_scope.add(node.args.vararg.arg)
            if node.args.kwarg:
                l_scope.add(node.args.kwarg.arg)
            for d in node.args.defaults + [x for x in node.args.kw_defaults if x is not None]:
                _check_expr_loads(d, scope, cell_idx)
            _check_expr_loads(node.body, l_scope, cell_idx)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            c_scope = set(scope)
            for gen in node.generators:
                _check_expr_loads(gen.iter, c_scope, cell_idx)
                c_scope |= _collect_targets(gen.target)
                for cond in gen.ifs:
                    _check_expr_loads(cond, c_scope, cell_idx)
            if isinstance(node, ast.DictComp):
                _check_expr_loads(node.key, c_scope, cell_idx)
                _check_expr_loads(node.value, c_scope, cell_idx)
            else:
                _check_expr_loads(node.elt, c_scope, cell_idx)
            return
        for child in ast.iter_child_nodes(node):
            _check_expr_loads(child, scope, cell_idx)

    def _walk_stmts(stmts: list[ast.stmt], scope: set[str], cell_idx: int, deferred_fns: list[ast.FunctionDef]) -> None:
        for st in stmts:
            if isinstance(st, (ast.Import, ast.ImportFrom)):
                for alias in st.names:
                    scope.add((alias.asname or alias.name).split(".")[0])
            elif isinstance(st, ast.Assign):
                _check_expr_loads(st.value, scope, cell_idx)
                for tgt in st.targets:
                    if isinstance(tgt, (ast.Attribute, ast.Subscript)):
                        _check_expr_loads(tgt, scope, cell_idx)
                    else:
                        scope |= _collect_targets(tgt)
            elif isinstance(st, ast.AugAssign):
                _check_expr_loads(st.target, scope, cell_idx)
                _check_expr_loads(st.value, scope, cell_idx)
                scope |= _collect_targets(st.target)
            elif isinstance(st, ast.AnnAssign):
                if st.value is not None:
                    _check_expr_loads(st.value, scope, cell_idx)
                scope |= _collect_targets(st.target)
            elif isinstance(st, ast.FunctionDef):
                for dec in st.decorator_list:
                    _check_expr_loads(dec, scope, cell_idx)
                for d in st.args.defaults + [x for x in st.args.kw_defaults if x is not None]:
                    _check_expr_loads(d, scope, cell_idx)
                scope.add(st.name)
                deferred_fns.append(st)
            elif isinstance(st, ast.For):
                _check_expr_loads(st.iter, scope, cell_idx)
                scope |= _collect_targets(st.target)
                _walk_stmts(st.body, scope, cell_idx, deferred_fns)
                _walk_stmts(st.orelse, scope, cell_idx, deferred_fns)
            elif isinstance(st, ast.If):
                _check_expr_loads(st.test, scope, cell_idx)
                _walk_stmts(st.body, scope, cell_idx, deferred_fns)
                _walk_stmts(st.orelse, scope, cell_idx, deferred_fns)
            elif isinstance(st, ast.With):
                for item in st.items:
                    _check_expr_loads(item.context_expr, scope, cell_idx)
                    if item.optional_vars is not None:
                        scope |= _collect_targets(item.optional_vars)
                _walk_stmts(st.body, scope, cell_idx, deferred_fns)
            elif isinstance(st, ast.Try):
                _walk_stmts(st.body, scope, cell_idx, deferred_fns)
                for h in st.handlers:
                    if h.type is not None:
                        _check_expr_loads(h.type, scope, cell_idx)
                    h_scope = set(scope) | ({h.name} if h.name else set())
                    _walk_stmts(h.body, h_scope, cell_idx, deferred_fns)
                _walk_stmts(st.orelse, scope, cell_idx, deferred_fns)
                _walk_stmts(st.finalbody, scope, cell_idx, deferred_fns)
            else:
                _check_expr_loads(st, scope, cell_idx)

    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        tree = ast.parse(src, filename=f"cell_{idx}")
        assert src.strip()
        deferred_fns: list[ast.FunctionDef] = []
        _walk_stmts(tree.body, defined_globals, idx, deferred_fns)
        # Validate every function defined in this cell only references globals already defined by end of cell
        st_mod = symtable.symtable(src, f"cell_{idx}", "exec")
        fn_tables = {c.get_name(): c for c in st_mod.get_children() if c.get_type() == "function"}
        for fn in deferred_fns:
            ft = fn_tables.get(fn.name)
            if ft is None:
                continue
            for sym in ft.get_symbols():
                if sym.is_global() and sym.is_referenced() and sym.get_name() not in defined_globals:
                    raise AssertionError(
                        f"Cell {idx + 1} function {fn.name!r} references undefined global {sym.get_name()!r}"
                    )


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


def test_eval_lockbox_batched_parity_and_4p_allin_default(tmp_path):
    # Ensure 4p_subham no longer silently disables force_all_in (which triggered untrained frac_head)
    src = (REPO_ROOT / "scripts" / "eval_lockbox_hober.py").read_text(encoding="utf-8")
    assert 'args.mode != "4p_subham"' not in src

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
    torch.manual_seed(123)
    m1 = PlanetTimelineTransformer(**cfg)
    m2 = PlanetTimelineTransformer(**cfg)
    p1 = tmp_path / "m1.pt"
    p2 = tmp_path / "m2.pt"
    torch.save({"model_config": m1.config, "model_state_dict": m1.state_dict()}, p1)
    torch.save({"model_config": m2.config, "model_state_dict": m2.state_dict()}, p2)

    j_ser = tmp_path / "ser.json"
    j_bat = tmp_path / "bat.json"
    common = [
        "--checkpoints",
        f"{p1},{p2}",
        "--weights",
        "0.5,0.5",
        "--mode",
        "2p_ckpt",
        "--opponent-ckpt",
        str(p1),
        "--seed-base",
        "25100",
        "--games",
        "4",
        "--max-steps",
        "20",
        "--workers",
        "1",
        "--device",
        "cpu",
    ]
    assert elh.main(common + ["--eval-batch", "1", "--json-out", str(j_ser)]) == 0
    assert elh.main(common + ["--eval-batch", "4", "--json-out", str(j_bat)]) == 0

    d_ser = json.loads(j_ser.read_text(encoding="utf-8"))
    d_bat = json.loads(j_bat.read_text(encoding="utf-8"))
    assert d_ser["wins"] == d_bat["wins"]
    assert d_ser["draws"] == d_bat["draws"]
    assert d_ser["losses"] == d_bat["losses"]
    assert abs(d_ser["avg_steps"] - d_bat["avg_steps"]) < 1e-6


def test_grpo_v3_credit_assignment_episode_balance_prefix_mask_and_value_focus():
    import rl_finetune_transformer as rft

    # Construct 2 episodes in the same counterfactual group:
    # - Episode 101 (WIN, +1): 5 ticks (ticks 0, 1, 20, 40, 80), 10 owned planets each
    # - Episode 102 (LOSS, -1): 3 ticks (ticks 0, 1, 20), 4 owned planets each
    # Ticks 0 & 1 have IDENTICAL action_cls across both episodes; they diverge at tick 20.
    n = 8
    max_p = 12
    act = np.zeros((n, max_p), dtype=np.int64)
    act[0, 0] = 2  # ep101 t=0 (same)
    act[1, 1] = 3  # ep101 t=1 (same)
    act[2, 2] = 4  # ep101 t=20 (diverges, t < 35 -> value_focus gated off)
    act[3, 2] = 5  # ep101 t=40 (t >= 35, V=0.10 contested)
    act[4, 2] = 6  # ep101 t=80 (t >= 35, V=0.96 garbage time)

    act[5, 0] = 2  # ep102 t=0 (same)
    act[6, 1] = 3  # ep102 t=1 (same)
    act[7, 2] = 0  # ep102 t=20 (diverges!)

    rollout = {
        "returns": np.zeros((n,), dtype=np.float32),
        "group_id": np.full((n,), 7, dtype=np.int64),
        "term_rew": np.array([1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0], dtype=np.float32),
        "ep_id": np.array([101, 101, 101, 101, 101, 102, 102, 102], dtype=np.int64),
        "step_ticks": np.array([0, 1, 20, 40, 80, 0, 1, 20], dtype=np.int32),
        "action_cls": act,
        # Even if V=0.95 at early t=20, t<35 gating keeps w_val=1.0; at t=80 (|V|=0.96), w_val drops
        "ref_vals": np.array([0.0, 0.0, 0.95, 0.10, 0.96, 0.0, 0.0, -0.05], dtype=np.float32),
    }
    valid_cnts = np.array([10, 10, 10, 10, 10, 4, 4, 4], dtype=np.float64)

    adv = rft.compute_grpo_advantages(
        rollout,
        valid_cnts,
        grpo_episode_balance=True,
        grpo_mask_common_prefix=True,
        value_focus_alpha=0.85,
        midgame_adv_weight=1.4,
    )
    # Common prefix ticks 0 & 1 must be zeroed in BOTH episodes
    assert adv[0] == 0.0 and adv[1] == 0.0
    assert adv[5] == 0.0 and adv[6] == 0.0
    # Divergence tick 20 must stay active with opposite signs
    assert adv[2] > 0.0
    assert adv[7] < 0.0
    # Episode balance must give shorter episode 102 stronger per-state magnitude at tick 20
    assert abs(adv[7]) > abs(adv[2])
    # Exact zero planet-weighted mean across active post-fork states (prevents HOLD/LAUNCH drift)
    assert abs(float((adv.astype(np.float64) * valid_cnts).sum())) < 1e-4
    # t>=35 value-focusing must strictly downweight garbage-time tick 80 (|V|=0.96) vs contested midgame tick 40 (|V|=0.10)
    assert adv[3] > adv[2] > adv[4] > 0.0


def test_rl_finetune_strict_gt_and_hober_guard_reject_ties_and_anchor_gaming(tmp_path, monkeypatch):
    import rl_finetune_transformer as rft

    cfg = {
        "d_model": 32,
        "n_heads": 2,
        "n_layers": 2,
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
    out_p = tmp_path / "out_guard.pt"
    torch.save({"model_config": m0.config, "model_state_dict": m0.state_dict()}, init_p)

    # Iter 0 baseline: hober=0.50, init=0.50 -> score=0.50
    # Iter 1: exact tie (0.50) -> MUST NOT promote
    # Iter 2: games init (0.95) while hober drops (0.45) -> even if score higher, MUST NOT promote
    eval_seq = iter(
        [
            {"per_tag_2p": {"init": 0.50, "hober": 0.50}, "avg_2p": 0.50, "eval_4p_wr": 1.0, "eval_4p_rank": 1.0, "eval_score": 0.50, "total_games": 8},
            {"per_tag_2p": {"init": 0.50, "hober": 0.50}, "avg_2p": 0.50, "eval_4p_wr": 1.0, "eval_4p_rank": 1.0, "eval_score": 0.50, "total_games": 8},
            {"per_tag_2p": {"init": 0.95, "hober": 0.45}, "avg_2p": 0.525, "eval_4p_wr": 1.0, "eval_4p_rank": 1.0, "eval_score": 0.525, "total_games": 8},
        ]
    )
    monkeypatch.setattr(rft, "_eval_vs_anchors_parallel", lambda **kwargs: next(eval_seq))

    rc = rft.main(
        [
            "--init", str(init_p), "--out", str(out_p),
            "--iterations", "2", "--episodes-per-iter", "2", "--workers", "1",
            "--device", "cpu", "--ppo-epochs", "1", "--batch-size", "8", "--lr", "1e-4",
            "--two-player-only", "--no-weak-opps", "--eval-every", "1", "--eval-pairs", "1",
            "--hober-eval-seed-base", "25000", "--keep-init-on-no-improve", "--max-steps", "12",
        ]
    )
    assert rc == 0
    saved = torch.load(out_p, map_location="cpu", weights_only=False)
    assert saved["promoted"] is False


def test_hober_lightweight_state_parity_and_factorized_sampling():
    from orbit_wars_bot.fast_sim import FastOrbitSim
    from orbit_wars_bot.hober_sparring import build_hober_inputs_fast, build_hober_lightweight_state
    from orbit_wars_bot.planet_transformer import build_shared_planet_physics, extract_planet_features

    sim = FastOrbitSim.from_seed(seed=25005, num_agents=2, max_steps=120)
    obs = sim.to_observation(player=0)
    sh = build_shared_planet_physics(obs, max_speed=sim.ship_speed)
    for pid in (0, 1):
        full_enc = extract_planet_features(obs, player=pid, max_speed=sim.ship_speed, feature_version=2, shared_physics=sh)
        lite_enc = build_hober_lightweight_state(sh, pid)
        assert full_enc.planet_ids == lite_enc.planet_ids
        assert full_enc.expiring_comet_indices == lite_enc.expiring_comet_indices
        assert np.array_equal(full_enc.owned_mask, lite_enc.owned_mask)
        assert np.array_equal(full_enc.legal_edges, lite_enc.legal_edges)
        x1, tm1, bm1, lm1, tgm1 = build_hober_inputs_fast(full_enc, sh)
        x2, tm2, bm2, lm2, tgm2 = build_hober_inputs_fast(lite_enc, sh)
        assert np.array_equal(x1, x2)
        assert np.array_equal(tm1, tm2) and np.array_equal(bm1, bm2)
        assert np.array_equal(lm1, lm2) and np.array_equal(tgm1, tgm2)


def test_rl_finetune_gpu_rollouts_and_grpo_v3_smoke(tmp_path):
    import rl_finetune_transformer as rft

    dials = json.loads((REPO_ROOT / "configs" / "colab_wave27_dials.json").read_text(encoding="utf-8"))
    assert dials["schema_version"] >= 5
    assert dials["gpu_rollouts"] is None
    assert dials["gpu_rollouts_g4"] is False
    assert dials["gpu_rollouts_l4"] is True
    assert dials["async_rollout"] is False
    assert dials["grpo_k"] >= 6
    assert dials["aux_coef"] == 0.0
    assert dials["teacher_ema"] == 0.0
    assert dials["midgame_start"] == 30 and dials["midgame_end"] == 95
    assert dials["save_top_k"] >= 2
    assert dials["reanchor_on_promote"] is True
    assert dials["grpo_episode_balance"] is True
    assert dials["grpo_mask_common_prefix"] is True
    assert dials["value_focus_alpha"] >= 0.75
    assert dials["hober_tta"] is True
    assert dials["hober_temperature"] == 0.0
    assert dials["max_steps"] >= 340
    assert dials["base_lr"] <= 6e-6
    assert 0.0 < dials["early_lr_mult"] < 1.0
    assert dials["cross_round_eval_games"] >= 200

    cfg = {
        "d_model": 32,
        "n_heads": 2,
        "n_layers": 4,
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
    out_p = tmp_path / "out_gpu_roll.pt"
    torch.save({"model_config": m0.config, "model_state_dict": m0.state_dict()}, init_p)

    rc = rft.main(
        [
            "--init",
            str(init_p),
            "--out",
            str(out_p),
            "--iterations",
            "1",
            "--mirror-pairs",
            "2",
            "--grpo-k",
            "2",
            "--paired-seeds",
            "--rollout-batch",
            "4",
            "--eval-batch",
            "4",
            "--gpu-rollouts",
            "--grpo-episode-balance",
            "--grpo-mask-common-prefix",
            "--value-focus-alpha",
            "0.85",
            "--early-lr-mult",
            "0.20",
            "--late-layers",
            "2",
            "--aux-coef",
            "0.0",
            "--teacher-ema",
            "0.0",
            "--midgame-adv-weight",
            "1.4",
            "--midgame-start",
            "30",
            "--midgame-end",
            "95",
            "--save-top-k",
            "2",
            "--workers",
            "1",
            "--device",
            "cpu",
            "--ppo-epochs",
            "1",
            "--batch-size",
            "16",
            "--lr",
            "4.5e-6",
            "--factorized-sample",
            "--exact-factorized-ppo",
            "--decoupled-logit-tta",
            "--freeze-value-head",
            "--force-all-in",
            "--two-player-only",
            "--no-weak-opps",
            "--hober-share",
            "0.0",
            "--hober-eval-pairs",
            "0",
            "--eval-every",
            "1",
            "--eval-pairs",
            "1",
            "--hober-eval-seed-base",
            "31000",
            "--keep-init-on-no-improve",
            "--max-steps",
            "15",
        ]
    )
    assert rc == 0
    assert out_p.is_file()
    saved = torch.load(out_p, map_location="cpu", weights_only=False)
    assert "promoted" in saved and "model_state_dict" in saved


def test_jax_cuda13_xla_mem_fraction_env_no_conflict(monkeypatch):
    """Ensure neither the notebook nor FastHoberSparringModel sets both XLA_CLIENT_MEM_FRACTION
    and deprecated XLA_PYTHON_CLIENT_MEM_FRACTION (which raises ValueError in jax_plugins.xla_cuda13)."""
    import jaxlib.xla_client as xc

    nb = json.loads((REPO_ROOT / "notebooks" / "train_orbit_wars_grpo_colab.ipynb").read_text(encoding="utf-8"))
    nb_src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert 'env["XLA_CLIENT_MEM_FRACTION"] = "0.25"' in nb_src
    assert 'env["XLA_PYTHON_CLIENT_MEM_FRACTION"]' not in nb_src
    assert 'env.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)' in nb_src

    hs_src = (REPO_ROOT / "orbit_wars_bot" / "hober_sparring.py").read_text(encoding="utf-8")
    assert 'setdefault("XLA_CLIENT_MEM_FRACTION"' in hs_src
    assert 'setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION"' not in hs_src
    assert 'pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)' in hs_src

    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    monkeypatch.setenv("XLA_CLIENT_MEM_FRACTION", "0.25")
    monkeypatch.delenv("XLA_PYTHON_CLIENT_MEM_FRACTION", raising=False)
    opts = xc.generate_pjrt_gpu_plugin_options()
    assert abs(float(opts["memory_fraction"]) - 0.25) < 1e-6
    assert opts["preallocate"] is False


def test_unique_eval_seeds_no_duplicate_maps(monkeypatch):
    """Verify _eval_vs_anchors_parallel uses strictly distinct seeds with balanced P0/P1 seats."""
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
    m0 = PlanetTimelineTransformer(**cfg).eval()
    seen_anchor = []
    seen_hober = []

    def _fake_play(policy, opp_model, **kwargs):
        rec = (int(kwargs["seed"]), int(kwargs["hero_slot"]))
        if kwargs.get("hober_opp") is not None:
            seen_hober.append(rec)
        else:
            seen_anchor.append(rec)
        return 1.0, 1.0

    monkeypatch.setattr(rft, "_play_deterministic_eval_game", _fake_play)
    monkeypatch.setattr(rft, "_get_worker_hober", lambda prefer_gpu=False: object())

    res = rft._eval_vs_anchors_parallel(
        cpu_policy=m0,
        policy_path=None,
        policy_version=0,
        eval_anchors=[("init", "", m0)],
        pool_exec=None,
        seed_base=50000,
        eval_pairs=3,
        two_player_only=True,
        max_steps=40,
        force_all_in=True,
        launch_threshold=0.53,
        hober_eval_pairs=4,
        hober_eval_seed_base=31000,
        decoupled_logit_tta=True,
    )
    assert res["total_games"] == 14
    assert len(seen_anchor) == 6
    assert len({s for s, _ in seen_anchor}) == 6
    assert sum(sl == 0 for _, sl in seen_anchor) == 3
    assert len(seen_hober) == 8
    assert len({s for s, _ in seen_hober}) == 8
    assert sum(sl == 0 for _, sl in seen_hober) == 4


def test_cpp_sim_fast_path_and_save_top_k_2(tmp_path, monkeypatch):
    """Verify CppFastOrbitSim fast path (no py tracks/futures, planet_count) and --save-top-k 2 retention."""
    import rl_finetune_transformer as rft
    from orbit_wars_bot.fast_sim_cpp import CppFastOrbitSim, HAS_ORBIT_SIM_CPP

    if HAS_ORBIT_SIM_CPP:
        s_cpp = CppFastOrbitSim.from_seed(seed=1800, num_agents=2, max_steps=60)
        assert s_cpp.planet_count(0) == 1
        assert s_cpp.planet_count(1) == 1
        sh_lite = s_cpp.build_shared_physics(include_py_tracks=False, include_py_futures=False)
        sh_full = s_cpp.build_shared_physics(include_py_tracks=True, include_py_futures=True)
        assert len(sh_lite["tracks"]) == 0 and len(sh_lite["futures"]) == 0
        assert len(sh_full["tracks"]) > 0 and len(sh_full["futures"]) > 0
        assert np.array_equal(sh_lite["fut_owner"], sh_full["fut_owner"])
        assert np.array_equal(sh_lite["fut_ships"], sh_full["fut_ships"])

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
    out_p = tmp_path / "out_topk.pt"
    top2_p = tmp_path / "out_topk_top2.pt"
    torch.save({"model_config": m0.config, "model_state_dict": m0.state_dict()}, init_p)

    # Iter 0 baseline=0.40, Iter 1=0.50 (*BEST*), Iter 2=0.60 (*BEST* -> demotes Iter 1 to _top2.pt)
    eval_seq = iter(
        [
            {"per_tag_2p": {"init": 0.50, "hober": 0.40}, "avg_2p": 0.40, "eval_4p_wr": 1.0, "eval_4p_rank": 1.0, "eval_score": 0.40, "total_games": 8},
            {"per_tag_2p": {"init": 0.50, "hober": 0.50}, "avg_2p": 0.50, "eval_4p_wr": 1.0, "eval_4p_rank": 1.0, "eval_score": 0.50, "total_games": 8},
            {"per_tag_2p": {"init": 0.50, "hober": 0.60}, "avg_2p": 0.60, "eval_4p_wr": 1.0, "eval_4p_rank": 1.0, "eval_score": 0.60, "total_games": 8},
        ]
    )
    monkeypatch.setattr(rft, "_eval_vs_anchors_parallel", lambda **kwargs: next(eval_seq))

    rc = rft.main(
        [
            "--init", str(init_p), "--out", str(out_p),
            "--iterations", "2", "--episodes-per-iter", "2", "--workers", "1",
            "--device", "cpu", "--ppo-epochs", "1", "--batch-size", "8", "--lr", "1e-4",
            "--aux-coef", "0.0", "--teacher-ema", "0.0", "--save-top-k", "2",
            "--two-player-only", "--no-weak-opps", "--eval-every", "1", "--eval-pairs", "1",
            "--hober-eval-seed-base", "31000", "--keep-init-on-no-improve", "--max-steps", "12",
        ]
    )
    assert rc == 0
    assert out_p.is_file() and top2_p.is_file()
    s1 = torch.load(out_p, map_location="cpu", weights_only=False)
    s2 = torch.load(top2_p, map_location="cpu", weights_only=False)
    assert s1["rl_iteration"] == 2 and abs(s1["best_eval_score"] - 0.60) < 1e-6
    assert s2["rl_iteration"] == 1 and abs(s2["best_eval_score"] - 0.50) < 1e-6


def test_wave29_tier_aware_gpu_rollouts_dials_and_notebook():
    """Ensure L4 (12-CPU) resolves gpu_rollouts=True with rbatch=64 while G4 (48-CPU) uses CPU workers."""
    dials = json.loads((REPO_ROOT / "configs" / "colab_wave27_dials.json").read_text(encoding="utf-8"))
    assert dials["schema_version"] == 5
    assert dials["gpu_rollouts"] is None
    assert dials["gpu_rollouts_g4"] is False
    assert dials["gpu_rollouts_l4"] is True
    assert dials["rollout_batch_gpu"] == 64
    assert dials["rollout_batch_cpu"] == 6
    assert "rollout_batch" not in dials

    nb = json.loads((REPO_ROOT / "notebooks" / "train_orbit_wars_grpo_colab.ipynb").read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    cell4_src = "".join(code_cells[3]["source"])
    cell5_src = "".join(code_cells[4]["source"])
    assert "def resolve_gpu_rollouts(" in cell4_src
    assert "s2_lockbox_flags" in cell5_src

    tree = ast.parse(cell4_src)
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "resolve_gpu_rollouts")
    ns = {"HAS_CUDA": True, "HOBER_GPU_OK": True, "GPU_ROLLOUTS": True}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "<cell4>", "exec"), ns)
    resolve = ns["resolve_gpu_rollouts"]
    assert resolve(dials, "g4") is False
    assert resolve(dials, "l4") is True
    assert resolve({**dials, "gpu_rollouts": True}, "g4") is True
    assert resolve({**dials, "gpu_rollouts": False}, "l4") is False


def test_wave29_github_state_branch_persistence_roundtrip(tmp_path):
    """End-to-end test of orphan colab/wave29-state sync + restore against a local bare git remote."""
    import contextlib
    import os
    import shutil
    import stat
    import subprocess
    import tempfile

    dials = json.loads((REPO_ROOT / "configs" / "colab_wave27_dials.json").read_text(encoding="utf-8"))
    assert dials["persist_state_branch"] is True
    assert dials["state_branch"] == "colab/wave29-state"
    assert dials["track_a_rounds"] == 3

    nb = json.loads((REPO_ROOT / "notebooks" / "train_orbit_wars_grpo_colab.ipynb").read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    cell3_src = "".join(code_cells[2]["source"])
    cell4_src = "".join(code_cells[3]["source"])
    assert "eval_seed_start=31000" in cell4_src and "eval_seed_start=36000" in cell4_src

    tree = ast.parse(cell3_src)
    wanted = {
        "_resolve_github_token",
        "_git_auth_env",
        "restore_wave29_state_from_github",
        "sync_wave29_state_to_github",
    }
    fn_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    assert len(fn_nodes) == 4
    ns = {
        "os": os,
        "stat": stat,
        "shutil": shutil,
        "subprocess": subprocess,
        "tempfile": tempfile,
        "contextlib": contextlib,
        "Path": Path,
        "REPO_URL": "",
        "STATE_PERSIST_CKPTS": ("gen29a_grpo_best.pt", "gen29b_grpo_best.pt"),
    }
    exec(compile(ast.Module(body=fn_nodes, type_ignores=[]), "<cell3>", "exec"), ns)

    bare_remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(bare_remote)], check=True)

    drive_vm1 = tmp_path / "vm1_drive"
    (drive_vm1 / "outputs").mkdir(parents=True)
    (drive_vm1 / "checkpoints").mkdir(parents=True)
    (drive_vm1 / "outputs" / "wave29_state.json").write_text(json.dumps({"tracks": {"track_a_gen25": {"last_completed_round": 2, "any_promoted": True}}}), encoding="utf-8")
    (drive_vm1 / "outputs" / "lockbox_v6_gen25_pure.json").write_text('{"wins": 87, "games": 200}\n', encoding="utf-8")
    (drive_vm1 / "checkpoints" / "gen29a_grpo_best.pt").write_bytes(b"BEST_A_V1")
    (drive_vm1 / "checkpoints" / "gen29a_grpo_r1_winner.pt").write_bytes(b"TEMP_SHOULD_NOT_PUSH")

    ok1 = ns["sync_wave29_state_to_github"](
        "colab/wave29-state", drive_vm1, "track_a_r2", enabled=True, repo_url=str(bare_remote), require_token=False
    )
    assert ok1 is True

    # Overwrite with second snapshot and confirm orphan single-commit history (count == 1)
    (drive_vm1 / "checkpoints" / "gen29a_grpo_best.pt").write_bytes(b"BEST_A_V2")
    ok2 = ns["sync_wave29_state_to_github"](
        "colab/wave29-state", drive_vm1, "track_a_r3", enabled=True, repo_url=str(bare_remote), require_token=False
    )
    assert ok2 is True
    n_commits = int(
        subprocess.check_output(
            ["git", "--git-dir", str(bare_remote), "rev-list", "--count", "refs/heads/colab/wave29-state"],
            text=True,
        ).strip()
    )
    assert n_commits == 1

    # Simulate fresh post-disconnect VM restoring into an empty DRIVE_DIR
    drive_vm2 = tmp_path / "vm2_drive"
    restored = ns["restore_wave29_state_from_github"]("colab/wave29-state", drive_vm2, repo_url=str(bare_remote))
    assert restored is True
    assert (drive_vm2 / "checkpoints" / "gen29a_grpo_best.pt").read_bytes() == b"BEST_A_V2"
    assert not (drive_vm2 / "checkpoints" / "gen29a_grpo_r1_winner.pt").exists()
    st_restored = json.loads((drive_vm2 / "outputs" / "wave29_state.json").read_text(encoding="utf-8"))
    assert st_restored["tracks"]["track_a_gen25"]["last_completed_round"] == 2
    assert json.loads((drive_vm2 / "outputs" / "lockbox_v6_gen25_pure.json").read_text(encoding="utf-8"))["wins"] == 87


