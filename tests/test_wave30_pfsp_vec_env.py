"""Unit, parity, on-policy, and notebook tests for Wave 30A C++ VecEnv & PFSP PPO."""

from __future__ import annotations

import ast
import builtins
import contextlib
import json
import os
import shutil
import stat
import subprocess
import symtable
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from orbit_wars_bot.fast_sim_cpp import HAS_ORBIT_SIM_CPP
from orbit_wars_bot.orbit_vec_env import OrbitEnvSpec, OrbitVecEnv
from orbit_wars_bot.planet_transformer import PlanetTimelineTransformer
import train_pfsp_ppo as tp


@pytest.mark.parametrize("feature_version", [2, 3])
def test_orbit_vec_env_cpp_vs_python_bit_exact_2p_4p_comets_d4(feature_version: int):
    """Verify C++17 OrbitBatchPool extraction, native comets, D4 views, decode-step, and potential match Python."""
    if not HAS_ORBIT_SIM_CPP:
        pytest.skip("C++ orbit_sim_core unavailable on this platform")

    specs = [OrbitEnvSpec(seed=1800 + i, num_agents=2 if i < 2 else 4, max_steps=160) for i in range(4)]
    rng = np.random.default_rng(100 + feature_version)
    comet_seen = False

    with (
        OrbitVecEnv(4, feature_version=feature_version, n_threads=4, use_cpp=True) as ec,
        OrbitVecEnv(4, feature_version=feature_version, n_threads=1, use_cpp=False) as ep,
    ):
        ec.reset_all(specs)
        ep.reset_all(specs)
        for step in range(95):
            act = [i for i in range(4) if ec.done[i] == 0]
            if not act:
                break
            env_idx, pls, krs, fxs = [], [], [], []
            for ei in act:
                for p in range(int(ec.num_agents[ei])):
                    env_idx.append(ei)
                    pls.append(p)
                    krs.append(int((step + ei + p) % 4))
                    fxs.append(int((step + p) % 2))
            oc = ec.extract_views(env_idx, pls, krs, fxs, trim_n=True)
            op = ep.extract_views(env_idx, pls, krs, fxs, trim_n=True)
            assert oc["cur_max_n"] == op["cur_max_n"]
            assert np.array_equal(oc["p_cnts"], op["p_cnts"])
            assert np.array_equal(oc["pad_mask"], op["pad_mask"])
            assert np.array_equal(oc["owned_mask"], op["owned_mask"])
            assert np.array_equal(oc["legal_edges"], op["legal_edges"])
            assert np.array_equal(oc["expiring_mask"], op["expiring_mask"])
            if np.any(oc["planet_feats"][..., 6] > 0.5):
                comet_seen = True
            assert np.allclose(oc["planet_feats"], op["planet_feats"], atol=1e-5)
            assert np.allclose(oc["timeline_feats"], op["timeline_feats"], atol=1e-5)
            assert np.allclose(oc["edge_feats"], op["edge_feats"], atol=1e-5)

            m_act = len(env_idx)
            cur_n = int(oc["cur_max_n"])
            cands = np.full((m_act, cur_n, 1), -1, dtype=np.int32)
            for a_i in range(m_act):
                for pi in range(cur_n):
                    if oc["owned_mask"][a_i, pi] and rng.random() < 0.35:
                        leg = np.flatnonzero(oc["legal_edges"][a_i, pi])
                        if len(leg) > 0:
                            cands[a_i, pi, 0] = int(rng.choice(leg))
            actor_pos = [act.index(ei) for ei in env_idx]
            rc = ec.decode_and_step(act, actor_pos, pls, cands, force_all_in=True, zero_phi_on_done=True)
            rp = ep.decode_and_step(act, actor_pos, pls, cands, force_all_in=True, zero_phi_on_done=True)
            assert np.array_equal(rc["done"], rp["done"])
            assert np.array_equal(rc["scores"], rp["scores"])
            assert np.array_equal(rc["last_alive"], rp["last_alive"])
            assert np.allclose(rc["phi"], rp["phi"], atol=1e-6)
    assert comet_seen, "Expected native C++ scheduled comets to spawn at step 50"


def test_factorized_log_probs_expiring_comet_hold_masking():
    """Expiring comets with legal targets must force q(HOLD)=0 and q(LAUNCH)=1 consistently."""
    torch.manual_seed(7)
    b, n = 2, 4
    logits = torch.randn(b, n, n + 1)
    # Strongly prefer HOLD before masking
    logits[..., 0] = 6.0
    legal = torch.ones(b, n, n, dtype=torch.bool)
    legal[:, torch.arange(n), torch.arange(n)] = False
    expiring = torch.zeros(b, n, dtype=torch.bool)
    expiring[0, 1] = True

    log_q, _ = tp.factorized_log_probs_masked(logits, legal, expiring, t_l=0.45, t_t=0.30, thr_logit=0.12)
    probs = log_q.exp()
    assert float(probs[0, 1, 0].item()) < 1e-6
    assert abs(float(probs[0, 1, 1:].sum().item()) - 1.0) < 1e-5
    # Non-expiring planet still favors HOLD
    assert float(probs[0, 0, 0].item()) > 0.90


def test_wave30_detached_critic_warmup_and_step0_on_policy_ratio(tmp_path: Path):
    """Verify critic warmup leaves policy trunk bit-identical, PPO step-0 ratio error <1e-5, and resume works."""
    cfg = {
        "d_model": 32,
        "n_heads": 2,
        "n_layers": 2,
        "dim_ff": 64,
        "timeline_dim": 14,
        "feature_version": 2,
        "arch_version": 3,
        "target_cond_launch": True,
        "tl_channels": 16,
        "tl_blocks": 1,
        "tl_kernel": 3,
    }
    torch.manual_seed(42)
    m0 = PlanetTimelineTransformer(**cfg)
    init_p = tmp_path / "init.pt"
    out_p = tmp_path / "best.pt"
    ldir = tmp_path / "league"
    tp.save_pt_checkpoint(init_p, m0)
    orig_sd = {k: v.clone() for k, v in m0.state_dict().items()}

    # 1. Run 1 iter of value_only critic warmup and verify policy weights stay bit-exact
    rc1 = tp.main(
        [
            "--init", str(init_p), "--out", str(out_p), "--league-dir", str(ldir),
            "--iterations", "1", "--val-warmup-iters", "1", "--val-warmup-epochs", "2",
            "--n-sp-2p", "2", "--n-pfsp-2p", "2", "--n-4p-sp", "1", "--n-4p-pfsp", "1",
            "--max-steps", "25", "--cpp-threads", "2", "--device", "cpu",
            "--ppo-epochs", "1", "--batch-size", "16", "--eval-anchor-every", "0", "--eval-hober-every", "0",
            "--save-every", "1", "--seed", "1234",
        ]
    )
    assert rc1 == 0
    st1 = torch.load(str(ldir / "trainer_meta.pt"), map_location="cpu", weights_only=False)
    val_changed = False
    for k, v0 in orig_sd.items():
        v1 = st1["policy_state_dict"][k]
        if k.startswith("val_attn.") or k.startswith("val_head."):
            if not torch.equal(v0, v1):
                val_changed = True
        else:
            assert torch.equal(v0, v1), f"Policy weight {k} mutated during detached value warmup!"
    assert val_changed, "Expected val_attn/val_head weights to update during critic warmup"

    # 2. Resume for 2 PPO iters and check step-0 on-policy ratio & anchor mirror eval
    rc2 = tp.main(
        [
            "--init", str(init_p), "--out", str(out_p), "--league-dir", str(ldir), "--resume",
            "--iterations", "2", "--val-warmup-iters", "1",
            "--n-sp-2p", "2", "--n-pfsp-2p", "2", "--n-4p-sp", "1", "--n-4p-pfsp", "1",
            "--max-steps", "25", "--cpp-threads", "2", "--device", "cpu",
            "--ppo-epochs", "1", "--batch-size", "16", "--snap-every", "2",
            "--eval-anchor-every", "2", "--eval-anchor-games", "2", "--eval-hober-every", "0",
            "--save-every", "1", "--seed", "1234",
        ]
    )
    assert rc2 == 0
    hist = json.loads((ldir / "history.json").read_text(encoding="utf-8"))
    assert [h["iter"] for h in hist] == [1, 2, 3]
    assert hist[1]["step0_ratio_err"] < 1e-5
    assert hist[1]["step0_approx_kl"] < 1e-6
    assert "vs_init_wr" in hist[1]
    assert (ldir / "trainer_meta.pt").is_file() and (ldir / "trainer_opt.pt").is_file()


def _validate_notebook_sequential_scope(nb_path: Path) -> list[dict]:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6
    defined_globals: set[str] = set(dir(builtins)) | {"__name__", "__file__"}

    def _targets(node: ast.AST) -> set[str]:
        out: set[str] = set()
        if isinstance(node, ast.Name):
            out.add(node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            for elt in node.elts:
                out |= _targets(elt)
        elif isinstance(node, ast.Starred):
            out |= _targets(node.value)
        return out

    def _check_expr(node: ast.AST, scope: set[str], cidx: int) -> None:
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load) and node.id not in scope:
                raise AssertionError(f"{nb_path.name} Cell {cidx + 1} references undefined symbol {node.id!r}")
            return
        if isinstance(node, ast.Lambda):
            ls = set(scope) | {a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs}
            for d in node.args.defaults + [x for x in node.args.kw_defaults if x is not None]:
                _check_expr(d, scope, cidx)
            _check_expr(node.body, ls, cidx)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            cs = set(scope)
            for gen in node.generators:
                _check_expr(gen.iter, cs, cidx)
                cs |= _targets(gen.target)
                for cond in gen.ifs:
                    _check_expr(cond, cs, cidx)
            if isinstance(node, ast.DictComp):
                _check_expr(node.key, cs, cidx)
                _check_expr(node.value, cs, cidx)
            else:
                _check_expr(node.elt, cs, cidx)
            return
        for child in ast.iter_child_nodes(node):
            _check_expr(child, scope, cidx)

    def _walk(stmts: list[ast.stmt], scope: set[str], cidx: int, fns: list[ast.FunctionDef]) -> None:
        for st in stmts:
            if isinstance(st, (ast.Import, ast.ImportFrom)):
                for alias in st.names:
                    scope.add((alias.asname or alias.name).split(".")[0])
            elif isinstance(st, ast.Assign):
                _check_expr(st.value, scope, cidx)
                for tgt in st.targets:
                    if isinstance(tgt, (ast.Attribute, ast.Subscript)):
                        _check_expr(tgt, scope, cidx)
                    else:
                        scope |= _targets(tgt)
            elif isinstance(st, ast.AugAssign):
                _check_expr(st.target, scope, cidx)
                _check_expr(st.value, scope, cidx)
                scope |= _targets(st.target)
            elif isinstance(st, ast.AnnAssign):
                if st.value is not None:
                    _check_expr(st.value, scope, cidx)
                scope |= _targets(st.target)
            elif isinstance(st, ast.FunctionDef):
                for dec in st.decorator_list:
                    _check_expr(dec, scope, cidx)
                for d in st.args.defaults + [x for x in st.args.kw_defaults if x is not None]:
                    _check_expr(d, scope, cidx)
                scope.add(st.name)
                fns.append(st)
            elif isinstance(st, ast.For):
                _check_expr(st.iter, scope, cidx)
                scope |= _targets(st.target)
                _walk(st.body, scope, cidx, fns)
                _walk(st.orelse, scope, cidx, fns)
            elif isinstance(st, ast.If):
                _check_expr(st.test, scope, cidx)
                _walk(st.body, scope, cidx, fns)
                _walk(st.orelse, scope, cidx, fns)
            elif isinstance(st, ast.With):
                for item in st.items:
                    _check_expr(item.context_expr, scope, cidx)
                    if item.optional_vars is not None:
                        scope |= _targets(item.optional_vars)
                _walk(st.body, scope, cidx, fns)
            elif isinstance(st, ast.Try):
                _walk(st.body, scope, cidx, fns)
                for h in st.handlers:
                    if h.type is not None:
                        _check_expr(h.type, scope, cidx)
                    hs = set(scope) | ({h.name} if h.name else set())
                    _walk(h.body, hs, cidx, fns)
                _walk(st.orelse, scope, cidx, fns)
                _walk(st.finalbody, scope, cidx, fns)
            else:
                _check_expr(st, scope, cidx)

    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        tree = ast.parse(src, filename=f"w30_cell_{idx}")
        assert src.strip()
        fns: list[ast.FunctionDef] = []
        _walk(tree.body, defined_globals, idx, fns)
        st_mod = symtable.symtable(src, f"w30_cell_{idx}", "exec")
        fn_tables = {c.get_name(): c for c in st_mod.get_children() if c.get_type() == "function"}
        for fn in fns:
            ft = fn_tables.get(fn.name)
            if ft is None:
                continue
            for sym in ft.get_symbols():
                if sym.is_global() and sym.is_referenced() and sym.get_name() not in defined_globals:
                    raise AssertionError(
                        f"{nb_path.name} Cell {idx + 1} fn {fn.name!r} references undefined global {sym.get_name()!r}"
                    )
    return code_cells


def test_wave30_notebook_ast_scope_and_github_state_roundtrip(tmp_path: Path):
    """Validate Wave 30 dials, 6-cell sequential AST scope, and orphan colab/wave30-state sync/restore."""
    dials = json.loads((REPO_ROOT / "configs" / "colab_wave30_dials.json").read_text(encoding="utf-8"))
    assert dials["schema_version"] == 1
    assert dials["launch_threshold"] == 0.53
    assert dials["val_warmup_iters"] >= 3
    assert dials["n_sp_2p"] + dials["n_pfsp_2p"] + dials["n_4p_sp"] + dials["n_4p_pfsp"] == 128
    assert dials["state_branch"] == "colab/wave30-state"
    assert dials["persist_state_branch"] is True

    nb_path = REPO_ROOT / "notebooks" / "train_orbit_wars_pfsp_colab.ipynb"
    code_cells = _validate_notebook_sequential_scope(nb_path)
    cell3_src = "".join(code_cells[2]["source"])

    tree = ast.parse(cell3_src)
    wanted = {
        "_resolve_github_token",
        "_git_auth_env",
        "restore_wave30_state_from_github",
        "sync_wave30_state_to_github",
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
        "json": json,
        "Path": Path,
        "REPO_URL": "",
    }
    exec(compile(ast.Module(body=fn_nodes, type_ignores=[]), "<w30_cell3>", "exec"), ns)

    bare_remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(bare_remote)], check=True)

    vm1 = tmp_path / "vm1"
    (vm1 / "outputs").mkdir(parents=True)
    (vm1 / "checkpoints").mkdir(parents=True)
    (vm1 / "league" / "snaps").mkdir(parents=True)
    (vm1 / "checkpoints" / "gen30_pfsp_best.pt").write_bytes(b"BEST_W30_V1")
    (vm1 / "league" / "trainer_meta.pt").write_bytes(b"META_V1")
    (vm1 / "league" / "trainer_opt.pt").write_bytes(b"OPT_V1")
    (vm1 / "league" / "history.json").write_text('[{"iter": 50}]\n', encoding="utf-8")
    (vm1 / "league" / "snaps" / "snap_00001.pt").write_bytes(b"SNAP_PIN")
    (vm1 / "league" / "snaps" / "snap_00002.pt").write_bytes(b"SNAP_OLD")
    (vm1 / "league" / "snaps" / "snap_00003.pt").write_bytes(b"SNAP_NEW")
    (vm1 / "league" / "league_state.json").write_text(
        json.dumps(
            {
                "next_snap_id": 4,
                "entries": [
                    {"id": 1, "path": str(vm1 / "league" / "snaps" / "snap_00001.pt"), "pinned": True, "wr_ema": 0.5},
                    {"id": 2, "path": str(vm1 / "league" / "snaps" / "snap_00002.pt"), "pinned": False, "wr_ema": 0.6},
                    {"id": 3, "path": str(vm1 / "league" / "snaps" / "snap_00003.pt"), "pinned": False, "wr_ema": 0.5},
                ],
            }
        ),
        encoding="utf-8",
    )

    ok1 = ns["sync_wave30_state_to_github"](
        "colab/wave30-state", vm1, "block_1", enabled=True, max_snaps=2, repo_url=str(bare_remote), require_token=False
    )
    assert ok1 is True
    (vm1 / "checkpoints" / "gen30_pfsp_best.pt").write_bytes(b"BEST_W30_V2")
    ok2 = ns["sync_wave30_state_to_github"](
        "colab/wave30-state", vm1, "block_2", enabled=True, max_snaps=2, repo_url=str(bare_remote), require_token=False
    )
    assert ok2 is True
    n_commits = int(
        subprocess.check_output(
            ["git", "--git-dir", str(bare_remote), "rev-list", "--count", "refs/heads/colab/wave30-state"],
            text=True,
        ).strip()
    )
    assert n_commits == 1

    vm2 = tmp_path / "vm2"
    restored = ns["restore_wave30_state_from_github"]("colab/wave30-state", vm2, repo_url=str(bare_remote))
    assert restored is True
    assert (vm2 / "checkpoints" / "gen30_pfsp_best.pt").read_bytes() == b"BEST_W30_V2"
    assert (vm2 / "league" / "trainer_meta.pt").read_bytes() == b"META_V1"
    assert (vm2 / "league" / "trainer_opt.pt").read_bytes() == b"OPT_V1"
    # Pinned snap_00001 + most recent snap_00003 kept; older snap_00002 pruned by max_snaps=2
    assert (vm2 / "league" / "snaps" / "snap_00001.pt").is_file()
    assert (vm2 / "league" / "snaps" / "snap_00003.pt").is_file()
    assert not (vm2 / "league" / "snaps" / "snap_00002.pt").exists()
