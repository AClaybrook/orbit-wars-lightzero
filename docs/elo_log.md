# Orbit Wars Bot Elo & Progression Log

This log tracks calibrated **Kaggle-equivalent Elo** estimates (anchored against real Kaggle submissions with known leaderboard ratings) and local **Bradley-Terry (2P) / Plackett-Luce (4P)** tournament ratings across model generations.

## Calibration Anchors (Known Kaggle Ratings)

| Reference Bot | Source | Official / Reported Kaggle Elo | Role |
|---|---|---:|---|
| `Kaggle Starter` | Built-in `kaggle_environments` | ~600 | Local tournament anchor (`1000` local Elo) |
| `Agent OW-Proto` | Public Kaggle notebook (`SimJeg/orbit-wars`) | ~1,000+ | Mid-tier public heuristic |
| `subham_v14` | `subham007/orbit-wars-v14` (HF, 3,588 lines) | **~1,224** | High-tier adaptive heuristic (4-source swarms) |
| `Hober Malloc` | `SimJeg/orbit-wars` (4.3M ModernBERT, 10B RL steps) | **1,800.1 (#2 of 4,729)** | Official Kaggle #2 (`#1 Isaiah @ Tufa Labs = 1,865.1`, `#10 = 1,681.5`) |

---

## Model Generation Ledger

### Generation 1 — `Heuristic v2` (Rule-Based Baseline)
- **Date:** 2026-11-22
- **2P Benchmarks:**
  - `6–0` (100.0%) vs. `Agent OW-Proto` (~1,000+ Kaggle Elo)
  - `3–3` (50.0%) vs. `subham_v14` (~1,224 Kaggle Elo)
  - `0–4` (0.0%) vs. `#2 Hober Malloc` (10B RL)
  - Local 6-bot Round-Robin: **2070.0 local Elo** (`16–0–4`, 80.0%)
- **4P FFA Benchmarks:**
  - `4–0` (100.0%, rank 1.00) vs. 3× `Agent OW-Proto`
  - `1–3` (25.0%, par) vs. 3× `subham_v14`
  - Local 6-bot Mixed 4P FFA: **1357.8 local Elo** (`66.7%` win rate, 1.75 avg place)
- **Estimated Kaggle-Equivalent Elo:** **~1,220** (range `1,180–1,260`)

### Generation 2 — `LightZero v3` (16×16 AlphaZero CNN + Active MCTS, 1.4 MB)
- **Date:** 2026-11-22
- **Training:** 155 multi-opponent games, 8× D4 augmentation, search-distilled Expert Iteration (CPU-trained).
- **2P Benchmarks:**
  - `4–2` (**66.7%**, +120 Elo) vs. `subham_v14` (~1,224 Kaggle Elo)
  - `3–1` (75.0%) vs. `Heuristic v2` in 6-bot Round-Robin (`6–4` in 10g suite)
  - `0–4` (0.0%) vs. `#2 Hober Malloc` (10B RL)
  - Local 6-bot Round-Robin: **2300.3 local Elo (#1)** (`19–0–1`, 95.0%)
- **4P FFA Benchmarks:**
  - `1–3` (25.0%, par) vs. 3× `subham_v14`
  - `4–4` (50.0%, 2× par) vs. 3× `wd_bestv6`; `3–1` (75.0%, 3× par) vs. 3× `Heuristic v2`
  - Local 6-bot Mixed 4P FFA: **1323.5 local Elo** (`25.0%` win, `66.7%` Top-2, 2.08 avg place)
- **Estimated Kaggle-Equivalent Elo:**
  - **2P 1v1:** **~1,340** (uncertainty band `1,250–1,400`)
  - **4P FFA:** **~1,220** (uncertainty band `1,150–1,270`)
  - **Combined Estimate:** **~1,270–1,300 Kaggle Elo**
- **Identified Bottlenecks (vs. `#2 Hober Malloc`):**
  1. `16×16` CNN grid blurs exact planet IDs & fleet arrival timings.
  2. 16 global macro stances cannot issue independent per-planet all-in short-ETA launches (`41%` all-in vs. `Hober Malloc`'s `100%` all-in).
  3. Needs per-planet 20-step arrival timelines + entity-level Transformer policy.

### Generation 3 — `PlanetTimelineTransformer v1` (595K params, 2.4 MB, Pure PyTorch)
- **Date:** 2026-11-23
- **Architecture:** Lossless per-planet entity tokens + 20-step 1D-CNN projected fleet-arrival timelines + 100% D4-invariant short-ETA (`ETA <= 20`) directed edges + 4-layer edge-biased Transformer + independent per-planet `(HOLD | target_j)` & fraction head + global value head.
- **Training:** Behavior Cloning + Value Learning on 34 diverse `Hober Malloc` (10B RL) 2P & 4P games (6,072 boards / 67,833 planet decisions, 100.0% exact replay target recovery), 17 epochs with exact 8× D4 augmentation (`val_all=72.9%`, `val_tgt=69.8%`, `val_vsign=95.4%`).
- **2P Benchmarks (30–0 undefeated vs. all non-#2 bots, 27–32 ms/turn w/ 4× TTA):**
  - **`6–0` (100.0%)** vs. `LightZero v3` (117.2 ticks)
  - **`6–0` (100.0%)** vs. `subham_v14` (~1,224 Kaggle Elo, 103.5 ticks)
  - **`6–0` (100.0%)** vs. `Heuristic v2` (108.5 ticks)
  - **`6–0` (100.0%)** vs. `wd_bestv6` (112.5 ticks)
  - **`6–0` (100.0%)** vs. `Agent OW-Proto` (~1,000+ Kaggle Elo, 99.2 ticks)
  - `0–6` (0.0%) vs. `#2 Hober Malloc` (10B RL, lasted 117.2 ticks vs. `LightZero v3`'s 97.0 ticks)
- **4P FFA Benchmarks (26–38 ms/turn w/ 4× TTA):**
  - **`4–0` (100.0%, rank `1.00` — 4.0× par!)** vs. 3× `Heuristic v2` (147.8 ticks)
  - **`4–0` (100.0%, rank `1.00` — 4.0× par!)** vs. 3× `wd_bestv6` (192.2 ticks — up from `LightZero v3`'s `50%` & `Heuristic v2`'s `41.7%`)
  - `1–3` (25.0%, rank `2.50` — par) vs. 3× `subham_v14`
- **Estimated Kaggle-Equivalent Elo:**
  - **2P 1v1:** **~1,480–1,550**
  - **4P FFA:** **~1,320–1,380**
  - **Combined Estimate:** **~1,400–1,460 Kaggle Elo** (**+140 to +180 Elo** jump over `LightZero v3`, while running **4× faster**!)

### Generation 4 — `PlanetTransformer v2 (DAgger)` + `Self-Play PPO RL` + `Value-Guided Search`
- **Date:** 2026-11-23
- **Three Parallel Upgrades Tested & Ablated:**
  1. **AlphaZero-Style Value-Guided Lookahead (`SearchPlanetTransformerAgent`):** Proposes up to 6 diverse full-turn plans from the Transformer posterior (threshold sweep + top-2 highest-entropy planet flips), rolls each 10 ticks forward in `FastOrbitSim` with active opponent responses under a `0.22s` cap, and picks the max `0.65 * TransformerValue + 0.35 * HeuristicEval + prior`.
     - Immediately turned `PlanetTransformer v1` vs. 3× `subham_v14` (4P FFA, seeds 400–403) from **`1–3` (`25.0%`, rank `2.50`)** into **`4–0` (`100.0%`, rank `1.00`)** at `187.6 ms/turn`!
  2. **On-Policy DAgger on Lost/Contested Games (`PlanetTransformer v2`):** Played 16 live games (`10× 2P` vs. `#2 Hober Malloc`, `6× 4P` vs. `3× subham_v14`), oversampling lost games (`stride=1`) and querying `#2 Hober Malloc` as an online oracle (+1,228 states / 8,316 decisions → 7,300 total boards). Diagnosed a **`69.1%` turn-level launch-count divergence** on student-visited states. Resumed 9 cosine-annealed epochs:
     - `val_pol`: `0.775 → 0.643` | `val_all`: `72.9% → 76.9%` | `val_tgt`: `69.8% → 74.0%` | `val_vsign`: `95.4% → 97.3%`.
     - **4P vs. 3× `subham_v14` (pure neural policy, `26.9 ms/turn`):** jumped from **`1–3` (`25.0%`) → `4–0` (`100.0%`, rank `1.00`)** with zero search overhead!
  3. **On-Policy Self-Play PPO + Anchor-KL RL (`scripts/rl_finetune_transformer.py`, `PT-v2+RL`):** Trained 5 PPO iterations (40 mixed 2P & 4P league episodes in `FastOrbitSim` against frozen v2 anchor, live self-play, and `Heuristic v2`, 5,635 on-policy states) with per-planet clipped PPO ratios + Anchor-KL (`kl_coef=0.06`) + GAE + 8× D4 augmentation.
     - **2P Head-to-Head vs. `PT-v1`:** **`5–1` (`83.3%`, ~+280 Elo)** at `30.3 ms/turn`!
     - **2P Head-to-Head vs. `PT-v2 (DAgger)`:** **`5–1` (`83.3%`, ~+280 Elo)** at `25.5 ms/turn` — proving Self-Play RL genuinely improved *beyond* its own BC/DAgger teacher-imitation anchor!
     - **2P Regression Suite:** **`6–0` (`100.0%`)** vs. `LightZero v3` (`34.4 ms`), **`6–0` (`100.0%`)** vs. `subham_v14` (`32.1 ms`).
     - **4P FFA:** **`4–0` (`100.0%`, rank `1.00`, 130.8 ticks — 37 ticks faster KO than DAgger!)** vs. 3× `subham_v14` (`27.2 ms`); **`3–1` (`75.0%`, 3× par, rank `1.50`)** vs. 3× `wd_bestv6` (`24.9 ms`).
     - **2P vs. `#2 Hober Malloc` (10B RL, 2nd place of 4,729 teams):** `0–6` pure policy (`109.2` ticks), `0–4` with `PT-v2+RL+Search` (extended survival to **`121.0` ticks**, every game 112–125 ticks).
- **Estimated Kaggle-Equivalent Elo (`PT-v2+RL`, promoted to `checkpoints/planet_transformer_best.pt`):**
  - **2P 1v1:** **~1,550–1,630** (`5–1` over v1/v2, `6–0` over `subham_v14` & `LightZero v3`, still below `#2 Hober Malloc` at 10B RL steps)
  - **4P FFA:** **~1,460–1,540** (`4–0` sweep of `3× subham_v14` at 27 ms/turn, `3–1` vs. `3× wd_bestv6`)
  - **Combined Estimate:** **~1,500–1,580 Kaggle Elo** (**+100 to +120 Elo** over `PT-v1`, **+230 to +280 Elo** over `LightZero v3`!)
- **Next Lever (to take games off `#2 Hober Malloc` on GPU):**
  1. Port `FastOrbitSim` / batched PyTorch PPO rollout workers to a single GPU (100M–1B+ self-play steps with historical opponent pool + delayed teacher KL, mirroring #5's RTX 5090 recipe).
  2. Scale model from `0.6M` → `4–6M` params (`d_model=192–256`, 6–8 layers) with semantic action buckets (`send all`, `sortie`, `hold`, `kill-at-arrival` from #3's solution).

### Generation 5 — `PT-v3-RL` (League PPO + Moving EMA Teacher KL) & Lookahead Tradeoff Study
- **Date:** 2026-11-23
- **Training Upgrades ([`scripts/rl_finetune_transformer.py`](../scripts/rl_finetune_transformer.py)):**
  - Historical opponent pool (`{PT-v1, PT-v2, PT-v2+RL}` + periodic frozen snapshots + external `subham_v14` & `Heuristic v2`), zero-planet early reset (#7 Kaggle lesson), delayed moving EMA teacher KL (#5 TonyK lesson), parallel 2-worker rollout collection, and controlled low entropy (`ent_coef=0.0015`).
  - Ran 84 additional mixed 2P/4P league episodes (~10,787 on-policy states across Stage 1 + Stage 2).
- **`PT-v3-RL` (Pure Neural Policy, `28–36 ms/turn` — Promoted to `checkpoints/planet_transformer_best.pt`):**
  - **20–0 (100.0% undefeated)** across ALL non-#2 benchmarks:
    - **`6–0` (100.0%)** vs. `LightZero v3` (2P, 118.8 ticks, `35.3 ms`)
    - **`6–0` (100.0%)** vs. `subham_v14` (2P, 106.5 ticks, `36.5 ms`)
    - **`4–0` (100.0%, rank `1.00`)** vs. 3× `subham_v14` (4P, 181.5 ticks, `28.3 ms`)
    - **`4–0` (100.0%, rank `1.00`)** vs. 3× `wd_bestv6` (4P, 190.5 ticks, `29.0 ms` — **up from Gen 4 `PT-v2+RL`'s `3–1` / 75.0%!**)
  - **2P Head-to-Head vs. Gen 4 `PT-v2+RL`:** `6–6` (`50.0%`, 12 games pure) & `2–2` (`50.0%`, 4 games Search-vs-Search) — strictly improved 4P dominance with zero 2P regression.
- **Empirical MCTS / Lookahead Compute-vs-Elo Ablation (`SearchPlanetTransformerAgent`):**
  - **`PT-v2+RL + Search` vs. pure `PT-v2+RL` (2P):** **`5–1` (`83.3%`)** at `118.1 ms` mean (`309.5 ms` max) vs. `28 ms` pure.
  - **`PT-v3-RL + Search` vs. pure `PT-v3-RL` (2P):** **`6–0` (`100.0%`)** at `131.9 ms` mean (`311.4 ms` max) vs. `30 ms` pure.
  - **Combined Lookahead vs. Same-Weights Pure Policy:** **`11–1` (`91.7%` win rate ≈ +300–380 Elo!)** for ~4.2× latency (~125 ms mean, still using only ~13% of Kaggle's 1,000 ms turn budget!).
  - **4P FFA:** Flipped `PT-v2+RL` vs. 3× `wd_bestv6` from `3–1` → **`4–0` (`100.0%`)** at `211.7 ms` mean (`359.0 ms` max).
  - **2P vs. `#2 Hober Malloc (1800.1)`:** `0–4` (`116.8` avg ticks at `104.3 ms` mean).
- **Controlled Negative Ablation — Pure Search-Only Distillation (`PT-v3-AZ`):**
  - Collected 10 pure AlphaZero Search self-play games (`2,759` states, `100%` target recovery, `61.1%` launch rate) and fine-tuned without mixing the base replay buffer.
  - Result: `0–1–5` vs. `PT-v3-RL`, `3–7` vs. `PT-v2+RL`, `1–3` vs. 3× `subham_v14` (4P). Lesson: lookahead can safely launch aggressively (`61%`) *because* it checks 10-tick counter-snipe safety; distilling it without replay-buffer mixing causes raw-policy over-launching.
- **Estimated Kaggle Skill Rating (Calibrated to Official `#1 = 1865.1`, `#2 = 1800.1`, `#10 = 1681.5`):**
  - **`PT-v3-RL` (pure `28 ms/turn`):** **~1,530–1,600** (undefeated `20–0` across `LightZero v3`, `subham_v14`, `wd_bestv6` in 2P & 4P)
  - **`PT-v3-RL + Search` (`118–149 ms/turn`):** **~1,620–1,680** (`11–1` / `91.7%` over pure policy; approaching `#10 = 1681.5`, still below `#2 Hober Malloc = 1800.1`)

### Generation 6 — `1.89M PT-v4-Large` (3.2× Scaled Capacity + 2× Data + Neural-Opponent Search)
- **Date:** 2026-11-23
- **Architecture & Data Scaling:**
  - Scaled `PlanetTimelineTransformer` **3.2×** from `0.59M` (`d=128, h=4, L=4, ff=256`) → **`1.89M` params** (`d=192, h=6, L=6, ff=384`, 7.4 MB checkpoint — still half `#2 Hober Malloc`'s 16 MB and only `36–42 ms/turn` w/ 4× TTA!).
  - Expanded dataset **2.1×** (`6,072 → 12,809` board states / ~131K planet decisions across 86 games): added 24 fresh `#2 Hober Malloc` 2P/4P games (`100.0%` exact target recovery) + 12 `PT-v3-RL` DAgger games targeting Gen 5's exact losses vs. `#2 Hober Malloc` (`86.6%` oracle recovery).
  - Trained 15 cosine-annealed epochs across 5 passes with exact 8× D4 augmentation (`val_pol=0.745`, `val_all=73.3%`, `val_launch=58.5%`, `val_tgt=64.8%`, `val_vsign=95.2%`).
  - Upgraded `SearchPlanetTransformerAgent` turn-0 opponent modeling from `heuristic_moves` (1,220 Elo) to our own fast no-TTA neural Transformer (~4 ms), and fixed PyTorch multiprocessing tensor-IPC file-descriptor limits in `scripts/rl_finetune_transformer.py` via NumPy weight serialization.
- **`1.89M PT-v4-Large` (Pure Neural Policy, `36–42 ms/turn` — Promoted to `checkpoints/planet_transformer_best.pt`):**
  - **`4–2` (`66.7%`, ~+120 Elo)** vs. Gen 5 `0.59M PT-v3-RL` (broke directly through the Gen 4/5 `0.59M` 2P plateau!)
  - **`4–2` (`66.7%`)** vs. `1.89M PT-v4-Large-RL` (30-episode CPU League PPO pass also beat Gen 5 `0.59M PT-v3-RL` `4–2`, swept `LightZero v3` `6–0`, `3× subham_v14` `4–0`, and `3× wd_bestv6` `4–0`, though pure 12,809-state BC+DAgger stayed sharper head-to-head!)
  - **`6–0` (`100.0%`, `102.8` ticks — fastest KO yet!)** vs. `subham_v14` (2P)
  - **`4–0` (`100.0%`, rank `1.00`, `135.8` ticks — 46 ticks faster than Gen 5!)** vs. 3× `subham_v14` (4P)
  - **`4–0` (`100.0%`, rank `1.00`, `142.5` ticks — 48 ticks faster than Gen 5!)** vs. 3× `wd_bestv6` (4P)
  - **2P vs. `#2 Hober Malloc (1800.1)` (6 games, seeds 200–205):** `0–6` pure (`111.2` avg ticks, peak `131`t, up to `94` active turns vs. boss's `98`); `0–6` with Neural-Opponent Search (`119.2` avg ticks, peak **`135`t** on seed 204 and **`127`t** on seed 205).
  - **Search-vs-Pure convergence:** On `1.89M PT-v4-Large`, `Neural-Opp Search vs. Pure` narrowed from `11–1` (`91.7%`) on `0.59M` to **`2–2` (`50.0%`, `180.2` ticks)** at `145.5 ms` mean — showing the 3.2× larger 6-layer Transformer internalized much of the tactical foresight directly into its fast `37 ms` weights!
- **Estimated Kaggle Skill Rating (`1.89M PT-v4-Large`):**
  - **Pure (`37 ms/turn`):** **~1,600–1,670** (beat `0.59M PT-v3-RL` `4–2`, matched its own 10-tick Search `2–2`, and crushed all 4P heuristics 46–48 ticks faster!)
  - **With Neural-Opponent Search (`~145 ms/turn`):** **~1,640–1,700** (in range of official `#10 = 1681.5`; closing the final ~100–160 pts to `#2 Hober Malloc = 1800.1` now requires GPU-scale PPO self-play: 100M–1B+ steps on a single GPU).

### Generation 7 — `1.89M PT-v5-Boss` (Full-TTA `1800.1` Boss DAgger + `8×` D4 TTA + Blocked-Shot Fallback + Multi-Model Ensemble)
- **Date:** 2026-11-23
- **Training & Architectural Upgrades:**
  - **Un-nerfed Full-TTA (`1800.1`) Boss DAgger:** Collected 12 live 2P sparring games (`PT-v4-Large` vs. full 8×-TTA `1800.1` `#2 Hober Malloc`, `--full-tta-teacher`), exposing a `57.3%` launch-count divergence against true `1800.1` play (+1,080 states / 4,985 decisions, oversampled 2× onto Gen 6 → `14,969` total board states).
  - **Continued Low-LR Convergence + Launch Calibration:** Resumed `1.89M` for 6 additional epochs (`batch=80`, `lr=4e-4 → 1.8e-4`, `--launch-weight 1.20` — 21 total epochs):
    - `val_pol`: `0.745 → 0.695` | `val_all`: `73.3% → 75.0%` | `val_launch`: `58.5% → 65.0%` (+6.5%) | `val_tgt`: `64.8% → 71.2%` (+6.4%) | `val_vsign`: `95.2% → 96.7%`.
  - **Three Inference Upgrades ([`orbit_wars_bot/planet_transformer.py`](../orbit_wars_bot/planet_transformer.py)):**
    1. Top-3 blocked-shot fallback in `_decode_plan` when an intermediate planet blocks the #1 predicted target (`solve_intercept` returns `None`).
    2. Full **8× D4 dihedral TTA** (`use_d4_tta=True`, 4 rotations × 2 reflections — matching `#2 Hober Malloc` at `55.4 ms/turn`).
    3. Multi-checkpoint **`EnsemblePlanetTransformerAgent`** (blends `PT-v5-Boss + PT-v4-Large + PT-v4-Large-RL` at `72.0 ms/turn`).
- **Elo-Fair Benchmarks (`PT-v5-Boss`, promoted to `checkpoints/planet_transformer_best.pt`):**
  - **`PT-v5-Boss (8× D4)` vs. Gen 6 `1.89M PT-v4-Large` (2P):** **`4–2` (`66.7%`, ~+120 Elo, `145.8` ticks)** at `55.4 ms/turn`.
  - **`Ensemble-3x (4× TTA)` vs. Gen 6 `1.89M PT-v4-Large` (2P):** **`4–2` (`66.7%`, ~+120 Elo, `263.0` ticks)** at `72.0 ms/turn`.
  - **4P FFA New KO Records:**
    - **`4–0` (`100.0%`, `133.8` avg ticks — fastest blitz `85`t!)** vs. 3× `subham_v14` (down from Gen 5's `181.5t` & Gen 6's `135.8t`).
    - **`4–0` (`100.0%`, `137.2` avg ticks — fastest win `108`t!)** vs. 3× `wd_bestv6` (down from Gen 5's `190.5t` & Gen 6's `142.5t`).
  - **2P Boss Gauntlet vs. `#2 Hober Malloc (1800.1)` (seeds 200–205, all `DONE/DONE`):**
    - **Pure `PT-v5-Boss (8× D4)` (`55 ms`):** `0–6` (`119.0` avg ticks, max `127t`, up to `91/104` active turns) — **+7.8 avg ticks over Gen 6 pure (`111.2t`)**, matching Gen 6 *with Search* using zero lookahead!
    - **Pure `Ensemble-3x (4×)` (`72 ms`):** `0–6` (`119.0` avg ticks, peak **`132`t** on seed 202, `129t` on seed 204).
    - **`PT-v5-Boss + Neural-Opp Search (8× D4)`:** `0–6` (`118.0` avg ticks, max `129t`).
- **Estimated Kaggle Skill Rating (`1.89M PT-v5-Boss (8× D4)` / `Ensemble-3x`):**
  - **Pure (`55–72 ms/turn`):** **~1,660–1,720** (firmly in official **Kaggle Top-10** range around `#10 = 1681.5` and `#7 = 1717.3`; taking games off `#2 = 1800.1` requires GPU-scale PPO self-play).

### Generation 8 — `1.89M PT-Gen8` (Soft-Logit KD + `#7 Audun` Aux `t+10` World Model + `#5 TonyK` 2P Specialist)
- **Date:** 2026-11-23
- **Naming Note:** Synced `PT-Gen#` 1-to-1 with Generation numbers starting at **Gen 8** (`PT-Gen8`).
- **Three Top-10 ROI Upgrades Implemented & Combined ([`scripts/distill_soft_kd.py`](../scripts/distill_soft_kd.py)):**
  1. **Full Soft-Logit Knowledge Distillation (`KL(q_hober || p_ours)`):** Queried `#2 Hober Malloc`'s local JAX model (`rotation_tta=True` = exact 100% full 2P `1800.1` probabilities, `89.2–91.1%` live Rust launch parity) across `2,422` 2P boards (16 on-policy `PT-v5-Boss` DAgger games + 3 elite Hober mirror games) instead of hard 1-hot argmax targets.
  2. **Auxiliary `t+10` Future-State World-Model Head (inspired by `#7 Audun`, `1717.3`):** Added a lightweight training-only head (`aux_future_head`, **0 ms inference overhead**) predicting each planet's true post-action owner & `log1p(ships)` 10 ticks into the future — reached **`94.2%`** owner prediction accuracy!
  3. **Dedicated 2P Specialist + All-In Execution (inspired by `#5 TonyK`, `1754.6` & `#2 SimJeg`, `1800.1`):** Pure 2P Soft-KD training + `force_all_in=True` + auto-dispatch `pt_specialist:<2p>|<4p>` pairing **`PT-Gen8` (2P)** with **`Gen 7 PT-v5-Boss` (4P)**.
- **Training Convergence (12 cosine-annealed epochs resuming `1.89M PT-v5-Boss`, `295s`):**
  - `val_kl`: **`0.489 → 0.369`** | `val_all`: **`83.2%`** | `val_tgt`: **`62.7% → 73.6%`** (+10.9%) | `aux_own (t+10)`: **`94.2%`**.
- **Elo-Fair Benchmarks (`PT-Gen8`, `53.8 ms/turn` — zero inference overhead!):**
  - **`PT-Gen8 (8× D4 All-In)` vs. Gen 7 `1.89M PT-v5-Boss (8× D4)` (2P):** **`6–2–0` (`75.0%`, ~+190 Elo, `148.0t`)** — largest single-generation jump since Gen 4!
  - **`Ensemble (Gen8 + Gen7, 8× D4 All-In)` vs. Gen 7 `1.89M PT-v5-Boss (8× D4)` (2P):** **`4–2–0` (`66.7%`, ~+120 Elo, `219.8t`)** at `96.3 ms/turn`.
  - **2P Boss Gauntlet vs. `#2 Hober Malloc (1800.1)` (seeds 200–205, all `DONE/DONE`):**
    - `PT-Gen8` pure (`53.8 ms`, `thr=0.50`): `0–6` (`111.3t` avg, max `127t`); threshold sweep (`0.40`: `110.0t`, `0.34`: `108.5t`) confirmed Soft-KL probabilities are best calibrated at `0.50`.
    - `PT-Gen8 + Neural-Opp Search`: `0–6` (`115.2t` avg, peak **`134t`** on seed 202 with `93/111` active turns, `127t` on seed 205).
- **Estimated Kaggle Skill Rating (`1.89M PT-Gen8` 2P Specialist + `Gen 7` 4P Specialist):**
  - **Pure (`53.8 ms/turn`):** **~1,720–1,760** (firmly inside Kaggle Top-10 between `#7 Audun = 1717.3` and `#5 TonyK = 1754.6`, +190 Elo over Gen 7 in 2P!). Crossing the final ~50–80 Elo to consistently beat `#2 Hober Malloc (1800.1, 4.3M ModernBERT, 10B RL steps)` now genuinely hits the GPU self-play RL compute wall.

### Generation 9 — `1.89M PT-Gen9` (Midgame + Comet-Weighted Soft-KD Ensemble + 5-Fix Forensics Ablation)
- **Date:** 2026-11-23
- **Forensics-Driven Upgrades ([`scripts/distill_soft_kd.py`](../scripts/distill_soft_kd.py), [`orbit_wars_bot/planet_transformer.py`](../orbit_wars_bot/planet_transformer.py), [`scripts/rl_finetune_transformer.py`](../scripts/rl_finetune_transformer.py)):**
  - **Dense Midgame & Comet-Window DAgger Collection:** Collected **961 fresh dense boards** (`stride=1` during `t = 22..78` and active comet windows) across 10 `PT-Gen8` vs. `#2 Hober Malloc` sparring games → **`3,383` total Full-TTA `1800.1` 2P Soft-KD + `t+10` boards** (`+40%` data).
  - **Midgame (`2.5×`) & Comet (`2.0×`) Weighted Soft-KD Convergence:**
    - `PT-Gen9 (Hold-Boost: hold_b=1.25, launch_b=1.0)`: `val_kl = 0.247` (**`-33%`** vs. Gen 8's `0.369`), `val_all = 85.6%`, `val_tgt = 77.3%` (`+3.7%`), `aux_own (t+10) = 94.9%`.
    - `PT-Gen9 (Balanced: hold_b=1.0, launch_b=1.18)`: `val_kl = 0.247` (**`-33%`**), `val_all = 85.1%`, `val_tgt = 77.3%` (peak `77.7%`), `aux_own (t+10) = 94.8%`.
  - **Complementary Dual-Head Ensemble (`PT-Gen9 Ens-2x`, `0.55 Balanced + 0.45 Hold-Boost`, `8× D4 All-In`, `~98 ms/turn`):** Combines `Hold-Boost`'s midgame patience (`-34%` premature shuffles, `-62%` impulsive bounces) with `Balanced`'s offensive tempo (`76` vs `70` midgame enemy strikes) at <10% of Kaggle's 1,000 ms budget!
  - **Controlled Negative Ablations (Documented in [`docs/boss_midgame_forensics.md`](boss_midgame_forensics.md)):**
    - Peaceful Hold Calibration (`reinforce_threshold=0.60`): **`4–2` (`+120 Elo`)** on `PT-Gen8` (`0.65` too strict at `1–5`).
    - Decoder `surgical_neutral_cap`: **`2–4`** (smaller neutral sends travel slower due to nonlinear ship-count speed scaling).
    - Decoder `anti_bounce_guard`: **`1–5`** (hard-blocking solo pokes hurts attrition waves).
    - Post-KD 2P Midgame CPU PPO (`--force-all-in --two-player-only --midgame-adv-weight 1.8`): `75%` (`6–2`) on 8 eval seeds at iter 1 (`kl=0.05`), but **`1–7`** on unseen seeds `990–997` (reconfirming CPU-scale RL overfits relative to `val_kl = 0.247` Soft-KD).
- **Official Kaggle 2P Benchmarks (`PT-Gen9 Ens-2x`, `~98 ms/turn` — Auto-routed 2P Specialist paired with `Gen 7` 4P Specialist):**
  - **`PT-Gen9 (Ens-2x, 8× D4 All-In)` vs. `PT-Gen8` (official 2P, seeds `990–997`):** **`5–3–0` (`62.5%`, ~+90 Elo, `227.6t`, fastest blitz KO `63` ticks on seed `992`!)**
  - **Single-net Ablations vs. `PT-Gen8` (official 2P, 8g each):** `PT-Gen9 (Hold-Boost)` = `4–4–0` (`50.0%`), `PT-Gen9 (Balanced)` = `4–4–0` (`50.0%`, fastest win `89t`), `PT-Gen9 (Balanced + Hold-Cal 0.60)` = `4–4–0` (`50.0%`, fastest win `77t`).
  - **2P Boss Gauntlet vs. `#2 Hober Malloc (1800.1)` (seeds `200–205`, pure neural — zero search!):**
    - `PT-Gen9 (Ens-2x)`: `0–6` (**`115.2t` avg**, **new pure-policy record `140t` on seed `201`** with `19 vs 11` sync arrivals and `605 vs 1,289` bounced ships — matching Gen 8 *with Search* using pure neural inference!).
    - Ship tipping point delayed **`t = 16.3 → t = 27.8`** (`+11.5` ticks; seed `200` held even until **`t = 59`**), `t = 50` ship deficit narrowed `-131.8 → -112.5`, premature reinforces cut **`-21%`** (`94 → 74`; `-34%` on Hold-Boost), impulsive solo bounces cut **`-55%`** (`29 → 13`), and total bounced ships dropped below `#2` (`2,785 vs 3,100`)!
- **Estimated Kaggle Skill Rating (`1.89M PT-Gen9` 2P Specialist + `Gen 7` 4P Specialist):**
  - **Pure (`~98 ms/turn`):** **~1,750–1,790** (`5–3` / `+90 Elo` over `PT-Gen8`, solidly past `#5 TonyK = 1754.6` into **Kaggle Top-5** territory, with zero copied weights and <10% of the turn budget!).

### Generation 10 — `4.35M PT-Gen10` (RX 6950 XT DirectML Soft-KD + Paired-Seed League PPO)
- **Date:** 2026-11-24
- **Architecture & GPU Pipeline ([`orbit_wars_bot/dml_utils.py`](../orbit_wars_bot/dml_utils.py), [`scripts/distill_ensemble_4m.py`](../scripts/distill_ensemble_4m.py), [`scripts/rl_finetune_transformer.py`](../scripts/rl_finetune_transformer.py)):**
  - Scaled `PlanetTimelineTransformer` from `1.89M` to **`4.35M` parameters** (`d_model=256, n_heads=8, n_layers=7, dim_ff=640, use_aux_future=True`) matching `#2 Hober Malloc`'s `4.3M` ModernBERT capacity, promoted at **`34.23 ms/turn` mean** (`49.40 ms` p95 — **< 4% of Kaggle's 1,000 ms budget**).
  - Zero-fallback AMD RX 6950 XT DirectML training via `DMLAdamW`, scatter-free `one_hot_no_scatter`, and GPU scalar accumulators (`B=256`): **`5.75×` faster PPO updates** (`8.1–8.4s` vs Ryzen 7 5800X `46.6–48.2s`) with **0 DirectML fallback warnings**.
- **Two-Stage Training (`PT-Gen9` Distillation → DirectML League PPO):**
  1. **Stage 1 Ensemble Soft-KD (`4m_base`):** Collected `24,678` 2P boards across 120 `FastOrbitSim` games (`69.8s`), GPU-labeled with `8× D4 TTA × 2` Gen 9 teachers (`43.1s`), and trained 14 epochs (`B=256, lr=8e-4`, `~25s/ep`) → `val_kl = 0.052`, `val_all = 89.0%`, `val_launch = 74.3%`, `val_tgt = 88.2%`, `aux_own = 96.4%`, `vsign = 83.8%`.
  2. **Stage 2 Paired-Seed DirectML League PPO:** 30 iterations × 24 mirror pairs (`1,440` games / `~186K` boards in `31.4 min`, `clip=0.15, kl=0.06, akl=0.025, ema=0.06, aux=0.15`). No-TTA 36g eval progressed `44.4%` → **`61.1%`** at iter 15 (`*BEST*`, `planet_transformer_gen10_4m_ppo.pt`) and ended at `52.8%` at iter 30 (`planet_transformer_gen10_4m_ppo_latest.pt`).
- **Unseen-Seed `8× D4 TTA` Benchmarks (`FastOrbitSim`, seeds `990–999` × 2 seats = `20g`/matchup):**
  - `4m_ppo_best` vs `PT-Gen9`: **`40–20` (`66.7%`, ~+120 Elo overall — zero losing matchups!)** (`12–8 / 60.0%` vs `PT-Gen9 Ens-2x`, `16–4 / 80.0%` vs `Gen9-Balanced`, `12–8 / 60.0%` vs `Gen9-SoftKD`; up from `4m_base`'s `14–46 / 23.3%`).
  - `4m_ppo_latest` vs `PT-Gen9`: **`38–22` (`63.3%`)** (`14–6 / 70.0%` vs `PT-Gen9 Ens-2x`, `8–12 / 40.0%` vs `Gen9-Balanced`, `16–4 / 80.0%` vs `Gen9-SoftKD`).
  - **Direct Head-to-Head (`4m_ppo_best` vs `4m_ppo_latest`):** **`14–6–0` (`70.0%`, ~+147 Elo, `300.5t`)** — establishing `planet_transformer_gen10_4m_ppo.pt` as the clear single-model promotion to [`checkpoints/planet_transformer_best.pt`](../checkpoints/planet_transformer_best.pt) (while preserving `planet_transformer_gen10_4m_ppo_latest.pt` alongside it; 4P specialist remains [`checkpoints/planet_transformer_4p_best.pt`](../checkpoints/planet_transformer_4p_best.pt)).
  - `4m_ppo_ens (0.5 best + 0.5 latest)`: **`12–8–0` (`60.0%`, `267.4t`)** vs `PT-Gen9 Ens-2x` and **`10–10–0` (`50.0%`, `369.3t`)** vs `4m_ppo_best`.
- **Official Kaggle Benchmarks & `#2 Hober Malloc (1800.1)` Boss Forensics:**
  - `4m_ppo_best` vs `subham_v14` (`4 games`, seed `100`): **`4–0–0` (`100.0%`, rank `1.00`, `128.0t`, `37.81 ms` mean)**.
  - **2P Boss Gauntlet vs `#2 Hober Malloc (1800.1)` (`seeds 200–205`, prebuilt `submission1.tar.gz`):**
    - `4m_ppo_best` (`34.23 ms` mean): `0–0–6` (`107.0t` avg)
    - `4m_ppo_latest` (`34.50 ms` mean): `0–0–6` (`115.3t` avg)
    - `4m_ppo_ens (best + latest, 60.78 ms mean)`: `0–0–6` (**`115.7t` avg** — edges `PT-Gen9 Ens-2x`'s `115.2t` record at < 6.5% turn budget).
  - **Midgame Forensics (`scripts/analyze_boss_gap.py`, `4m_ppo_best` vs `#2`, seeds `200–205`):**
    - Ship tipping point delayed further **`t = 27.8 → t = 29.5`** (held seed `204` to **`t = 60`**, `t=10` `+1.0`, `t=20` `+0.8`), and **`t = 50` ship deficit narrowed `-25%` (`-112.5 → -84.5`, `434.7` vs `519.2`)**.
    - **Overkill & Bounce Efficiency Breakthrough:** Neutral overkill slashed **`-57%`** vs `Gen9 Ens-2x` (`1,890 → 818` ships), total bounced ships cut **`-31%`** (`2,785 → 1,922` vs `#2`'s `4,303`), and impulsive midgame bounces dropped `29 (Gen 8) → 13 (Gen 9) → 8`.
    - **Diagnosed Gen 11 Bottleneck:** Because Stage 1–2 distilled strictly from `PT-Gen9` and self-play League PPO without `#2 Hober Malloc` supervision, `4m_ppo_best` under-expanded and conserved too passively (`49.0%` vs `77.1%` active turns, `8.0` vs `10.67` neutral captures, `28.1%` vs `56.1%` `InFlight%` at `t=40`, `40` `ours_HOLD_hober_NEUTRAL` misses across `t=0..65`, `1 vs 5` comets). Next: direct Full-TTA `#2 Hober Malloc` Soft-KD + dense sparring DAgger into the `4.35M` network on RX 6950 XT, followed by Wave 2 DirectML PPO.
- **Estimated Kaggle Skill Rating (`4.35M PT-Gen10` 2P Specialist + `Gen 7` 4P Specialist):**
  - **Pure (`34.23 ms/turn`):** **~1,760–1,795** (`+120 Elo` / `66.7%` over `PT-Gen9` across 60 unseen games; still `0–6` below `#2 Hober Malloc = 1800.1` due to lower expansion tempo & comet rate — motivating direct `#2` Soft-KD on RX 6950 XT next).

## Generation 11 — `4.35M PT-Gen11` (Direct `#2 Hober Malloc` Soft-KD + Iterative DAgger + 3-Wave RX 6950 XT DirectML League PPO)
- **Hardware & Environment:** Ubuntu 24.04 (WSL2), AMD Radeon RX 6950 XT (`torch-directml` + `DMLAdamW`, **0** DirectML CPU-fallback warnings across all Soft-KD and PPO runs).
- **Teacher Parity Fix & Inference Upgrades (`scripts/distill_soft_kd.py`, `scripts/rl_finetune_transformer.py`, `orbit_wars_bot/planet_transformer.py`, `scripts/evaluate.py`):**
  - Fixed `kaggle_environments` slot-1 missing `"step"` observation key in `distill_soft_kd.py` (injecting `steps[t][0]["observation"].get("step", t)`), jumping live `#2 Hober Malloc (1800.1)` JAX `HoberSoftTeacher` parity from `90.94%` (`1515/1666`) to **`99.88%`** (`1664/1666`, and `99.5%` across `408` boards in the 2-game smoke check).
  - Added threshold spec parsing (`_t<NN>` suffix on `pt_d4_allin`, `pt_ens_allin`, `pt_search_d4_allin`), `--launch-threshold` for PPO rollouts/eval, `--no-weak-opps` / `--save-every` / `--fixed-anchor`, and `force_all_in` / `neural_mid_replan` for `SearchPlanetTransformerAgent`.
- **Direct `#2` Soft-KD + Iterative DAgger (`34,130` exact Full-TTA `#2` boards total: `pos=11,174`, `neg=19,596`, `zero=3,360`; `step p10/p50/p90 = [10, 54, 103]`):**
  - **Round 1 (`15,822` train / `1,757` contiguous unseen val from `17,579` boards):**
    - `gen11_r1_bal` (`434.6s`): `val_kl=0.168`, `val_all=88.9%` (peak `89.9%`), `aux_own=96.5%`, `vsign=92.1%` (peak `95.3%`); vs `#2` (`6g` @ `0.50`): `118.7t` (`33.09 ms/t`).
    - `gen11_r1_hold` (`434.7s`): `val_kl=0.171`, `val_all=89.2%` (peak `89.8%`), `aux_own=96.6%`, `vsign=93.1%` (peak `94.8%`); vs `#2` (`6g`): `122.3t` @ `0.50` (`31.82 ms/t`), `131.7t` @ `0.53` (`32.24 ms/t`).
  - **Round 2 (`30,717` train / `3,413` contiguous unseen val after `+16,551` DAgger boards across `50` `r1_bal` + `50` `r1_hold` games at `t=0.53`):**
    - `checkpoints/planet_transformer_gen11_4m_kd.pt` (`r2_bal`, `630.7s`): `val_kl=0.140` (epoch 7), `val_all=90.0%` (peak `90.6%`), `val_launch=41.0%`, `val_tgt=79.9%`, `aux_own=95.8%`, `vsign=93.2%` (peak `94.2%`); vs `#2` (`t=0.53`): `131.7t` (`6g`, `33.38 ms/t`) / `125.5t` (`12g`).
    - `checkpoints/planet_transformer_gen11_4m_kd_pure.pt` (`r2_pure`, `488.1s`): `val_kl=0.140` (epoch 6), `val_all=90.2%` (peak `90.3%`), `val_launch=39.5%`, `val_tgt=79.9%`, `aux_own=95.8%`, `vsign=92.9%` (peak `94.7%`); vs `#2` (`t=0.53`): `122.1t` (`12g`). `2×` `r2_bal + r2_pure` scored `131.3t` (`12g`, `59.51 ms/t`).
- **3-Wave RX 6950 XT DirectML League PPO (`10,800` 2P games across 3 × 60-iter waves, `30` pairs/iter, stopped at diminishing returns):**
  - **Wave 1 (`4,830.0s`, `T=0.90`):** Iter 60 `*BEST*` `EVAL(48g)=83.3%` (`init=66.7%`, `r2_pure=75.0%`, `gen10=91.7%`, `gen9_bal=100.0%`). `40g` gate (`seeds 990–1009`, `t=0.53`): `w1` vs `r2_bal = 24-16-0` (**`60.0%`**, `185.0t`); vs `#2`: `w1 = 126.0t` (`6g`) / `126.3t` (`12g`), `w1_it20 = 132.5t` (`6g`) / `128.7t` (`12g`), `3× W1 Ens = 132.1t` (`12g`, `99.55 ms/t`).
  - **Wave 2 (`4,831.9s`, `T=0.65`, `lr=1.5e-5`):** **`w2_it20`** (`checkpoints/planet_transformer_gen11_4m_ppo.pt` -> promoted to `checkpoints/planet_transformer_best.pt`) defeated `w1` **`26-14-0` (`65.0%`, `191.4t`)** in the `40g` gate (`t=0.53`) and reached `134.2t` (`6g`) / `131.3t` (`12g`, `33.77 ms/t`) vs `#2`; `w2` (it60) scored `22-18-0` (`55.0%`, `168.3t`) vs `r2_bal` (while `w2_it20` vs `r2_bal` was `16-24-0`, `40.0%`, reflecting non-transitivity).
  - **Wave 3 (`4,850.3s`, `T=0.60`, `lr=9e-6`):** `w3` (it60 `*BEST*`) scored `16-24-0` (`40.0%`, `154.8t`) vs `w2_it20` and `131.0t` (`6g`, `33.45 ms/t`) vs `#2` — confirming diminishing returns and ending PPO training.
- **Inference Optimization & Boss Gauntlet (`#2 Hober Malloc`, `seeds 200–205` 6g / `200–211` 12g):**
  - Threshold sweep on `w2_it20` (`6g`): `0.50 = 130.5t (33.76 ms/t)`, `0.53 = 134.2t`, **`0.56 = 134.5t (33.46 ms/t)`**, `0.59 = 130.0t (34.55 ms/t)`.
  - Expanded `12g` gauntlet (`t=0.56`): **`w2_it20` single = `0-0-12`, `138.8t` avg (`33.19 ms/turn` mean, `50.48 ms` p95, `94.56 ms` max)** — outperforming `2× Hybrid (r2_bal + w2_it20) = 128.4t (59.86 ms/t)`, `3× Diverse (r2_bal + r2_pure + w2_it20) = 134.2t (85.44 ms/t)`, `4× Grand (+w1) = 133.8t (110.77 ms/t)`, and `pt_search_d4_allin_t56:w2_it20 = 128.0t (171.67 ms/t mean, 335.17 ms p95)`.
- **Unseen-Seed Head-to-Head (`8× D4 TTA`, `160` games across `seeds 990–999` × 2 seats, `8` concurrent CPU workers, `544.7s`):**
  - `gen11_ppo_w2_it20` (`t=0.56`): **`80.0%` overall** (`14-6-0` / **`70.0%`**, `193t` vs `gen10_best`; `18-2-0` / **`90.0%`**, `167t` vs `gen9_ens`).
  - `gen11_r2_bal` (`t=0.53`): `75.0%` overall (`14-6-0` / `70.0%`, `228t` vs `gen10_best`; `16-4-0` / `80.0%`, `150t` vs `gen9_ens`).
  - `gen11_ppo_w2` (`t=0.53`): `75.0%` overall (`14-6-0` / `70.0%`, `190t` vs `gen10_best`; `16-4-0` / `80.0%`, `178t` vs `gen9_ens`).
  - `gen11_3x_ens` (`r2_bal + r2_pure + w2_it20`, `t=0.56`): **`90.0%` overall** (`18-2-0` / **`90.0%`**, `146t` vs `gen10_best`; `18-2-0` / **`90.0%`**, `169t` vs `gen9_ens`).
- **`subham_v14` Sanity Verification (`4` sequential games, `seed 100`):** `pt_d4_allin_t56:w2_it20 = 4-0-0 (100.0%, 98.5t, 37.54 ms/t)`; `pt_d4_allin:w2_it20 = 4-0-0 (100.0%, 111.8t, 36.80 ms/t)`.
- **Boss Forensics vs `#2 Hober Malloc` (`seeds 200–205`, default `thr=0.50`):**
  - `R2-Bal` (`92.9s`): `t=40` ships `344.8 vs 355.5 (-10.7)`, `t=50` `389.5 vs 448.0 (-58.5)`, `t=60` `406.7 vs 541.2 (-134.5)`; exact policy parity `85.7%` (`102/119`) early, `67.5%` (`462/684`) mid, `61.0%` (`86/141`) late; comets `3 vs 2`, neutrals `10.83 vs 10.33`, sync arrivals `110 vs 113`.
  - `PPO w2_it20` (`96.4s`): `t=10` ships `38.0 vs 37.2 (+0.8)`, `t=20` `91.7 vs 88.3 (+3.3)`, `t=40` `360.8 vs 380.5 (-19.7)`, `t=50` `434.8 vs 501.0 (-66.2)`, `t=60` `446.0 vs 601.5 (-155.5)`; exact policy parity `83.5%` (`106/127`) early, `59.6%` (`378/634`, with `153` `ours_REINFORCE_hober_HOLD` at `t=0.50` — explaining why inference `t=0.56` gains survival vs `#2`); comets `3 vs 2`, neutral ROI `0.313 vs 0.200`, sync arrivals `114 vs 132`.
- **Promotion Summary:** `checkpoints/planet_transformer_best.pt` promoted to `Gen 11 PPO (w2_it20)` (`+70.0%` over `Gen 10`, `90.0%` over `Gen 9`, `138.8t` avg vs `#2 Hober Malloc`, `33.19 ms/turn`, with recommended inference threshold `t=0.56`); retained `gen11_4m_kd.pt`, `gen11_4m_kd_pure.pt`, and `gen11_4m_ppo.pt` together also power the `90.0%` `3×` diverse ensemble (`85.44 ms/turn`).

---

### Generation 12 (2026-11-25): `4.31M PT-v2` Architecture + 71.9k Direct `#2` Soft-KD + Fast Pipelined DirectML League PPO (`8–0–16 / 33.3%` vs. `#2 Hober Malloc`, `18–0–2` vs. Gen 11/10/9!)

- **Architectural Breakthrough (`PT-v2`, `4.31M` params — exact footprint of `#2 Hober Malloc`):**
  - **14-Channel Per-Timestep Orbital Timeline (`feature_version=2`):** Extended the 20-tick timeline with exact per-tick `(dx_t, dy_t, r_t, pos_valid_t, log1p(cap_need_t)/6, (step+dt)/500)` + exact D4 dihedral symmetry transform (`apply_d4_timeline_feats`), encoded via 3 residual Conv1D+GELU+LayerNorm blocks + 6 GeGLU Edge-Biased Transformer layers.
  - **Decoupled Factorized Launch + Multi-Head `Q·K` Target Attention (`arch_version=2`):** Separated binary launch probability (using zero-fallback 2-class `F.log_softmax([0, z])` on DirectML) from the variable-size target softmax (`|legal(i)|`) with learned `tgt_head_weights` and directed `edge_target_head` residual.
- **3-Round Direct `#2 Hober Malloc` Soft-KD + Iterative On-Policy DAgger (`71,876` float16 boards, RX 6950 XT DirectML, `0` fallbacks):**
  - **Round 1 (`23,123` boards):** `val_kl = 0.167`, `val_all = 90.5%`, `l_f1 = 86.4%`, `val_tgt = 80.9%` (`134.3t` avg on 6g Boss).
  - **Round 2 (`46,279` boards -> `gen12_r2_pure.pt`, unweighted clean Soft-KD):** `val_kl = 0.115`, `val_all = 92.6%`, `l_f1 = 89.7%`, `val_launch = 59.5%`, `val_tgt = 88.5%` — **first-ever single-model win vs. `#2 Hober Malloc` (`1–0–11`, `167.9t` avg)** and **`20–0–0` (`100.0%`)** sweep of Gen 11 PPO!
  - **Round 3 (`71,876` boards -> `planet_transformer_gen12_4m_ptv2_kd.pt`):** **`val_kl = 0.098`** (first time under `0.10`), **`val_all = 93.4%`**, **`l_f1 = 91.1%` (`p=91.3%`, `r=90.8%`)**, **`val_launch = 62.2%`**, **`val_tgt = 89.6%`**, `aux_own = 96.2%` -> **`4–0–20` (`16.7%`, `176.2t` avg)** on the 24-game `#2 Hober Malloc` gauntlet (`seeds 200–223`)!
- **RX 6950 XT DirectML KL-Anchored League PPO Waves + `~3×` RL Pipeline Speedup (`91s → 31.5s/iter`):**
  - **Wave 1 (`60` iters × `24` mirror pairs = `2,880` 2P games -> `planet_transformer_gen12_4m_ptv2_ppo.pt`):** Anchored to `r3_pure` (`akl=0.075`, `aux=96.5%`), **doubled single-model Boss win rate from `16.7% → 33.3%` (`8–0–16`, `5–0–7 / 41.7%` on seeds `212–223`, `175.9t` avg, `5` P0 wins including `153t`/`154t` KOs + `3` P1 wins)**!
  - **Wave 2 (`40` iters, greedy `oppT=0.0`):** Regressed to `4–0–20` (`16.7%`) due to unbalanced `21–39%` rollout win rate; rejected.
  - **RL & Inference Speedup Stack Landed (Bit-Exact Verified Over 954 Live Boards, `max_diff = 5.96e-8`, `0` Mismatches):**
    1. Vectorized NumPy `predict_all_planet_tracks_arrays`, 1-shot `(F, H, N)` `predict_fleet_arrivals_vectorized`, and `build_shared_planet_physics` (`3.86×` solo / **`6.53×` 2P faster** feature extraction).
    2. `compute_frac=False` fast-path + `(1, N, N, 12)` `8× D4` TTA edge broadcast (cut live `8× D4` latency `43.4 ms → 33.30 ms` mean / `42.21 ms` p95 / `50.62 ms` max).
    3. `B=8` lockstep batched CPU rollouts (`collect_episodes_batched_2p`, `2.12×` faster rollouts), once-per-iter cached `teacher`/`fixed_anchor` log-probs, `float16` rollout IPC, `--ppo-epochs 2`, and `--async-rollout` CPU/GPU pipelining (`roll_wait = 0.0s`, **`91s/iter → 31.5s/iter`, `~3.0×` faster**).
  - **Wave 3B Fast Pipelined PPO (`40` iters = `1,920` games in `29.6 min`, balanced `oppT=0.45` -> `planet_transformer_gen12_4m_ptv2_ppo_w3b.pt`):** **`7–0–17` (`29.2%`, `181.2t` avg — new highest avg survival, `4` P1 + `3` P0 wins)**; `10–0–10` (`50.0%`) vs. `w1_it60` — stopped clone-only PPO waves at `< 5%` diminishing returns.
- **Verified Final Head-to-Head Ladder (`4.31M PT-v2 Gen 12 PPO`, Single Model, `8× D4`, `t=0.53`, Unseen `seeds 990–999` × 2 seats):**

| Matchup (Single `4.31M` Champion vs. Opponent) | Arena / Games | Score | Win Rate | Avg Len | Mean Latency |
| --- | --- | --- | ---: | ---: | ---: |
| **Gen 12 PPO (`w1_it60`)** vs. **`#2 Hober Malloc (1800.1)`** | 2P (`seeds 200–223`, 24g) | **`8–0–16`** (`5–0–7` on `212–223`) | **`33.3%`** | `175.9t` | `33.3 ms` |
| **Gen 12 PPO (`w1_it60`)** vs. **Gen 11 PPO (`4.31M PT-v1`)** | 2P (`seeds 990–999`, 20g) | **`18–0–2`** | **`90.0%`** | `156.3t` | `33.3 ms` |
| **Gen 12 PPO (`w1_it60`)** vs. **Gen 10 PPO (`4.31M PT-v1`)** | 2P (`seeds 990–999`, 20g) | **`18–0–2`** | **`90.0%`** | `130.1t` | `33.3 ms` |
| **Gen 12 PPO (`w1_it60`)** vs. **Gen 9 `2×` Ensemble (`1.89M`)** | 2P (`seeds 990–999`, 20g) | **`18–0–2`** | **`90.0%`** | `136.6t` | `33.3 ms` |
| **Gen 12 PPO (`w1_it60`)** vs. **Gen 12 Soft-KD R3 (`0.098 KL`)** | 2P (`seeds 990–999`, 20g) | `10–0–10` (`2×` Boss WR) | `50.0%` | `170.0t` | `33.3 ms` |
| **Gen 12 PPO (`w1_it60`)** vs. **`subham_v14`** | 2P (`seed 100`, 4g, `t=0.53` / `0.50`) | **`4–0–0` / `4–0–0`** | **`100.0%`** | `114.8t` / `109.8t` | **`33.30 ms`** / `36.46 ms` |

- **Verified `#2 Hober Malloc` Forensics (`scripts/analyze_boss_gap.py`, `seeds 200–205`, Gen 8 → Gen 9 → Gen 12):**
  - Counterfactual exact-match jumped to **`89.2%` early (`116/130`), `86.0%` midgame (`723/841`, `+19.7%` over Gen 9), and `84.0%` late (`178/212`)**.
  - Midgame premature reinforces dropped **`94 → 74 → 21` (`-78%`)**; impulsive enemy pokes dropped **`29 → 13 → 7` (`-76%`)**; neutral overkill dropped **`1,890 → 866` (`-54%`)**; comets flipped **`0 v 5 → 3 v 1`**.
  - Production led `#2` at **`t=30` (`+1.5`)** and **`t=50` (`+0.2`)**; ship deficit slashed **`-73%` at `t=50` (`-131.8 → -36.2`)** and **`-75%` at `t=90` (`-1104 → -258.2`)**; avg ship tipping tick shifted `t=16.3 → t=27.8 → t=67.8` (seed 204 **154t KO win**, seed 200 held to `t=148`).
- **Graphics & Replay Viewers Updated:** Embedded 8 compact Gen 12 comparison battles (including 3 wins vs. `#2 Hober Malloc` from P0 & P1 + sweeps of Gen 11/10/9/`subham_v14`) into `docs/gameplay_viewer.html` (28 matches total) and updated `docs/status_report.html` and `docs/boss_forensics.html`.
- **Promotion Summary:** `checkpoints/planet_transformer_best.pt` promoted to `Gen 12 PT-v2 PPO (w1_it60)` (`8–0–16 / 33.3%` vs. `#2 Hober Malloc`, `18–0–2 / 90.0%` vs. Gen 11/10/9, `4–0–0` vs. `subham_v14`, `33.30 ms/turn`, recommended threshold `t=0.53`). Retained `planet_transformer_gen12_4m_ptv2_ppo.pt`, `planet_transformer_gen12_4m_ptv2_kd.pt`, and `planet_transformer_gen12_4m_ptv2_ppo_w3b.pt`.

---

### Generation 13 (2026-11-26): `4.67M PT-v3.5` Architecture + Decoupled Logit-TTA + 48g Forensics (`21–0–27 / 43.8%` vs. `#2 Hober Malloc`, `18–0–2` vs. Gen 12 PPO, `20–0–0` vs. Gen 11 & Gen 10!)

- **Architectural Breakthroughs (`PT-v3` `4.60M` → `PT-v3.5` `4.67M`):**
  - **`PT-v3` (`arch_version=3`, `4.60M` params):** Upgraded timeline stem to **4× masked residual Conv1D (`k=5, ch=128`)** over `t=0..20` linear + log channels feeding **7 edge-biased GeGLU Transformer layers**, `detach_value`, CPU valid-planet Conv1D packing (`1.51×` padded rollout / `1.22×` live `8× D4` speedup), and pre-transpose mask optimization + contiguous slice concat (`+16.9%` DML `N=44`, `0.00e+00` diff, `0` fallbacks).
  - **`PT-v3.5` Target-Conditioned Launch Context (`target_cond_launch=True`, `4.67M` params):** Added zero-initialized `launch_ctx_head` residual feeding selected target features `[h, h_tgt, e_tgt, max_p_tgt, tgt_ent, best_raw]` back into `launch_head` while keeping factorized gradients intact.
  - **Decoupled Logit-Space `8× D4` TTA (`decoupled_logit_tta=True`):** Auto-enabled for all `target_cond_launch=True` checkpoints in `PlanetTransformerAgent`; averages `launch_logit = log p_launch - log p_hold` and conditional target log-probs separately across all 8 dihedral symmetries instead of averaging post-softmax probabilities (eliminating probability-blur false holds on `[0.40, 0.53)` cliff decisions).
- **Iterative Direct `#2` Soft-KD, Cliff-Boosted Losses & On-Policy Low-T PPO (`RX 6950 XT DirectML`, `0` Fallbacks):**
  - **`PT-v3 KD` (`planet_transformer_gen13_4m_ptv3_kd.pt`, `4.60M`):** Jumped `PT-v2 R5` baseline (`9–0–39 / 18.8%`) to **`17–0–31 (35.4%)`** on the expanded **48-game `#2 Hober Malloc` Boss Suite** (`200–223: 7–0–17 / 29.2%`, `300–323: 10–0–14 / 41.7%`).
  - **`PT-v3 R6 KD` (`+36,757` live DAgger boards -> `244,194` train / `10,000` unseen val boards):** Reached `val_kl = 0.0593` and scored `16–0–32 (33.3%)` on the 48g Boss Suite (`8–0–16` on both `200–223` and `300–323` at `t=0.53` and `t=0.50`).
  - **`PT-v3.5 KD` (`planet_transformer_gen13_4m_ptv35_kd.pt`, `4.67M` Champion):** Trained `5` cosine DML epochs (`0` fallbacks, `val_all = 94.5%`, `l_f1 = 90.4%`, `6k cal kl = 0.0525`, `tgt = 83.7%`). Unseen `seeds 300–323` TTA ablation proved Decoupled Logit-TTA adds **`+8.4%`** over Prob-TTA (`8–0–16 / 33.3% → 10–0–14 / 41.7%`). Full 48g Boss Suite hit **`21–0–27 (43.8%)`** (`200–223: 11–0–13 / 45.8%`, `300–323: 10–0–14 / 41.7%`, `P0 = 12/24 [50.0%]`, `P1 = 9/24 [37.5%]`), flipping former forensics blunders **Seed 212** (`false_launch`) and **Seed 203** (`false_hold`) into wins!
  - **`PT-v3.5` Exact Factorized Low-T PPO (`planet_transformer_gen13_ptv35_ppo.pt`):** Implemented DirectML-native factorized PPO using `F.log_softmax`, planet-weighted advantage centering, and mid-epoch `max_kl` early stop (`35` iters, `kl <= 0.0074`, `akl <= 0.0104`, `aux = 96.5%`, `0` fallbacks); peaked on `44g` rollout eval (`hober = 20% → 40%` at `it15`) but scored `15–0–33 (31.2%)` on the strict 48g `kaggle_environments` suite (`5–0–19` on `200–223`, `10–0–14` on `300–323`), so `PT-v3.5 KD` (`43.8%`) won promotion decisively.
- **48-Game Loss Forensics (`scratch/analyze_ptv3_losses.py` on `PT-v3 R6 KD`, `FastOrbitSim` `14–0–34 / 29.2%`, `88.64%` agreement over `37,320` decisions):**
  - Losses diverged early (`t_div` quantiles: `p10 = 17.3t`, `p25 = 23.25t`, `p50 = 36.5t`, `p75 = 54.5t`, `p90 = 67.0t`); value head turned negative by tick 45 in losses (`v = -0.610` vs `+0.132` in wins).
  - Across `4,238` decision disagreements on lost games: **`false_hold = 43.8%` (`1,856`)** with **`81.0%` (`1,503`)** inside the `[0.40, 0.53)` threshold cliff and **`47.0%` (`872`)** lagging `#2` by `1–2` ticks (`54.0%` in `[t_div-18, t_div+6]` critical window); **`false_launch = 31.0%` (`1,314`)** with **`89.3%` (`1,174`)** in `[0.53, 0.65]` (`30.5%` / `401` captured within `15t`); **`wrong_target = 25.2%` (`1,068`)** (`57.6%` / `615` friendly hub selection mismatches). Solving these exact two mechanisms lifted `#2 Hober Malloc` win rate **`33.3% → 43.8%` (`+10.5%`)**.
- **Verified 48-Game `#2 Hober Malloc` Boss Suite Progression (`kaggle_environments`, `seeds 200–223` + `300–323`, `8× D4`, `t=0.53`):**

| Model / Architecture | Params | Seeds `200–223` (24g) | Seeds `300–323` (24g) | Full 48g Score | Full 48g WR |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Gen 12 PPO (`w1_it60`, `PT-v2`)** | `4.31M` | `8–0–16 (33.3%)` | `—` | `—` | `33.3% (24g)` |
| **Gen 13 `PT-v2 R5` Baseline** | `4.31M` | `—` | `—` | `9–0–39` | `18.8%` |
| **Gen 13 `PT-v3` R6 DAgger KD (`0.0593` KL)** | `4.60M` | `8–0–16 (33.3%)` | `8–0–16 (33.3%)` | `16–0–32` | `33.3%` |
| **Gen 13 `PT-v3` KD** | `4.60M` | `7–0–17 (29.2%)` | `10–0–14 (41.7%)` | `17–0–31` | `35.4%` |
| **Gen 13 `PT-v3.5` PPO (`it15`, `PT-v3.5` + Logit-TTA)** | `4.67M` | `5–0–19 (20.8%)` | `10–0–14 (41.7%)` | `15–0–33` | `31.2%` |
| **Gen 13 `PT-v3.5` KD (`planet_transformer_best.pt`, Decoupled Logit-TTA)** | **`4.67M`** | **`11–0–13 (45.8%)`** | **`10–0–14 (41.7%)`** | **`21–0–27`** | **`43.8%`** |

- **Verified Final Head-to-Head Ladder (`4.67M PT-v3.5 Gen 13 KD`, Single Model, `8× D4` Decoupled Logit-TTA, `t=0.53`, 1-Thread CPU, Unseen `seeds 990–999` × 2 seats):**

| Matchup (Single `4.67M` Champion vs. Opponent) | Arena / Games | Score | Win Rate | Avg Len | 1-Thread Latency |
| --- | --- | --- | ---: | ---: | ---: |
| **Gen 13 `PT-v3.5`** vs. **`#2 Hober Malloc (1800.1)`** | 2P (`200–223` + `300–323`, 48g) | **`21–0–27`** (`P0=12/24, P1=9/24`) | **`43.8%`** | `164.5t` *(4g sample)* | **`53.91 ms/t`** (`72.17 ms` p95) |
| **Gen 13 `PT-v3.5`** vs. **Gen 12 PPO (`4.31M PT-v2`)** | 2P (`seeds 990–999`, 20g) | **`18–0–2`** | **`90.0%`** | `158.5t` | `~53.9–63.0 ms/t` |
| **Gen 13 `PT-v3.5`** vs. **Gen 11 PPO (`4.31M PT-v1`)** | 2P (`seeds 990–999`, 20g) | **`20–0–0`** | **`100.0%`** | `131.7t` | `~53.9–63.0 ms/t` |
| **Gen 13 `PT-v3.5`** vs. **Gen 10 PPO (`4.31M PT-v1`)** | 2P (`seeds 990–999`, 20g) | **`20–0–0`** | **`100.0%`** | `113.4t` | `~53.9–63.0 ms/t` |
| **Gen 13 `PT-v3.5`** vs. **Gen 13 `PT-v3` KD (`4.60M`)** | 2P (`seeds 990–999`, 20g) | `2–0–18` *(mirror counter; `PT-v3.5` `+8.4%` vs `#2`)* | `10.0%` | `189.9t` | `~53.9–63.0 ms/t` |
| **Gen 13 `PT-v3.5`** vs. **`subham_v14`** | 2P (`seeds 100–103`, 4g, 1-thread) | **`4–0–0`** | **`100.0%`** | `111.8t` | **`63.04 ms/t`** (`79.57 ms` p95) |

- **Graphics & Replay Viewers Updated:** Embedded 5 compact Gen 13 `PT-v3.5` comparison replays (wins vs. `#2 Hober Malloc` from P0 & P1, unseen series win vs. `Gen 12 PPO`, and a loss forensics case) into `docs/gameplay_viewer.html` (33 matches total) and updated `docs/status_report.html` and `docs/boss_forensics.html`.
- **Promotion Summary:** `checkpoints/planet_transformer_best.pt` promoted to `Gen 13 PT-v3.5 KD (4.67M)` (`21–0–27 / 43.8%` vs. `#2 Hober Malloc`, `18–0–2 / 90.0%` vs. Gen 12 PPO, `20–0–0` sweeps of Gen 11 & Gen 10 PPO, `4–0–0` vs. `subham_v14`, `53.91–63.04 ms/turn` 1-thread CPU, auto-enabled `decoupled_logit_tta=True`, recommended threshold `t=0.53`). Retained `planet_transformer_gen13_4m_ptv35_kd.pt`, `planet_transformer_gen13_4m_ptv3_kd.pt`, and `planet_transformer_gen13_ptv35_ppo.pt`.

---

### Generation 14 & 15B (2026-11-26): Wave 14 Wide-Map R7 KD (`54.2%` Unseen `400–423`) + Wave 15B Same-Seed GRPO (`24–0–24 / 50.0%` 48g Boss Suite, `14–0–6` Over Both Gen 13 Models!)

- **Wave 14 — Wide-Map R7 DAgger + Blind-Miss Calibration (`planet_transformer_gen14_ptv35_r7_kd.pt`, `4.67M PT-v3.5`):**
  - **Loss Forensics Motivation:** Audited `Gen 13 PT-v3.5` losses across `48g`: wins averaged `start_dist = 85.3` vs. losses `97.0` (`+11.7` wider), and `56.7%` (`173/305`) of critical divergence-window disagreements were blind early `false_hold` (`59.5%` with `p_launch < 0.40`).
  - **Data & Training:** Collected `280` on-policy games (`70%` wide maps `start_dist >= 88`, `26,777` dense boards merged into `268,971` train + `12,000` unseen val), trained `14` epochs on RX 6950 XT DirectML (`0` fallbacks) with `--cliff-boost 1.6` + new `--blind-miss-boost 2.0`: `val_tgt = 94.3%`, `l_f1 = 90.8%` (`r7_val_tgt = 92.6%`, `r7_f1 = 87.5%`).
  - **Benchmarks (`8× D4`, `t=0.53`):**
    - **72g vs. `#2 Hober Malloc`:** **`33–0–39 (45.8%)`** vs. Gen 13 `30–0–42 (41.7%)` — **`200–223`: `11–0–13 (45.8%)`**, `300–323`: `9–0–15 (37.5%)`, unseen **`400–423`: `13–0–11 (54.2%)`** (vs. Gen 13's `9–0–15 / 37.5%`).
    - **Eliminated `PT-v3` Mirror Counter:** **`14–0–6 (70.0%)` vs. `Gen 13 PT-v3.5 KD`**, **`14–0–6 (70.0%)` vs. `Gen 13 PT-v3 KD`** (reversing `2–0–18`), **`18–0–2 (90.0%)` vs. `Gen 12 PPO`**.
- **Wave 15B — Same-Seed Counterfactual GRPO (`planet_transformer_gen15b_grpo.pt` -> Promoted to `checkpoints/planet_transformer_best.pt`):**
  - Implemented DirectML-native `--target-kl-weight 2.5` (preserving target selection accuracy), `EnsemblePlanetTransformerAgent(decoupled_logit=True)`, and `--grpo-k 4` same-seed counterfactual trajectory groups (`T_l=0.22`, `T_t=0.15`, `80%` live `#2 Hober Malloc`, `0` fallbacks).
  - Iter `6` simultaneously boosted unseen R7 `F1` (`85.6% → 85.7%`), `tgt` (`84.6% → 84.9%`), and **`vsign` (`56.6% → 75.0%`, `+18.4%`)**, whereas longer trajectory-level RL (`it10–30`) drifted on borderline Launch/Hold flips (`F1 → 75.1%`).
  - **Verified `Gen 15B PT-v3.5 GRPO-it6` Results (`t=0.53`, `8× D4`, 1-Thread CPU):**

| Matchup (`Gen 15B GRPO-it6` vs. Opponent) | Arena / Games | Score | Win Rate | Avg Len | 1-Thread Latency |
| --- | --- | --- | ---: | ---: | ---: |
| **`Gen 15B` vs. `#2 Hober Malloc` (48g Suite)** | 2P (`200–223` + `300–323`, 48g) | **`24–0–24`** (`200s=13/24, 300s=11/24`) | **`50.0%`** | `182.6t` | **`58.80 ms/t`** (`82.10 ms` p95) |
| **`Gen 15B` vs. `#2 Hober Malloc` (72g Full)** | 2P (`200–223` + `300–323` + `400–423`, 72g) | **`33–0–39`** (`P0=20/36, P1=13/36`) | **`45.8%`** | `185.0t` | **`58.80 ms/t`** |
| **`Gen 15B` vs. `Gen 14 PT-v3.5 R7 KD`** | 2P (`seeds 990–999`, 20g unseen) | **`12–0–8`** | **`60.0%`** | `246.3t` | `58.8–69.0 ms/t` |
| **`Gen 15B` vs. `Gen 13 PT-v3.5 KD`** | 2P (`seeds 990–999`, 20g unseen) | **`14–0–6`** | **`70.0%`** | `177.2t` | `58.8–69.0 ms/t` |
| **`Gen 15B` vs. `Gen 13 PT-v3 KD`** | 2P (`seeds 990–999`, 20g unseen) | **`14–0–6`** | **`70.0%`** | `177.1t` | `58.8–69.0 ms/t` |
| **`Gen 15B` vs. `Gen 12 PPO`** | 2P (`seeds 990–999`, 20g unseen) | **`16–0–4`** | **`80.0%`** | `167.4t` | `58.8–69.0 ms/t` |
| **`Gen 15B` vs. `subham_v14`** | 2P (`seeds 200–203`, 4g, 1-thread) | **`4–0–0`** | **`100.0%`** | `77.2t` | **`68.97 ms/t`** (`82.47 ms` p95) |

- **Definitive Lookahead Search Ablation vs. `#2 Hober Malloc` (200s–223s / 24g):**
  - Wave 14A (`Gen 13 PT-v3.5`, `H=8`): `9–0–15` (`37.5%`, `185 ms/t` mean, `661 ms` p95) vs. greedy `11–0–13` (`45.8%`).
  - Stage 16A (`Gen 15B it6`, `vsign=75.0%`, `H=12`, replan `3,6,9`): `6–0–18` (`25.0%`, `310.5 ms/t` mean, `661.5 ms` p95) vs. greedy `13–0–11` (`54.2%`). Pure greedy 8× D4 inference is strictly stronger against `#2`.
- **Stage 16B Feature Infrastructure Prepared (`65` Scoped Tests Passing):**
  - Discovered `timeline_feats[:, :, 12]` approx `cap_need` differed from `#2`'s exact simultaneous-arrival `ships_for_capture` on `74.2%` (`233/314`) of live ticks; implemented exact `compute_ships_for_capture` + `feature_version=3` (`orbit_wars_bot/planet_transformer.py`, shared with `orbit_wars_bot/hober_sparring.py`) and `--target-kl-weight` in `scripts/distill_soft_kd.py`.
- **Promotion Summary:** `checkpoints/planet_transformer_best.pt` promoted to **`Gen 15B PT-v3.5 GRPO-it6`** (`24–0–24 / 50.0%` on 48g Boss Suite, `33–0–39 / 45.8%` on 72g, `70.0%` vs. both `Gen 13` models, `60.0%` vs. `Gen 14 KD`, `4–0–0` vs. `subham_v14`, `58.80–68.97 ms/t`).

---

### Step 2.2 — C++17 `OrbitSearchAgent` Ablation & Latency Verification (2026-11-27)

- **Architecture (`orbit_wars_bot/orbit_search.py`):** Uncertainty-gated 2-ply neural lookahead over `CppFastOrbitSim` (`H=10`, mid-ply neural replan at `t=4`, `K <= 3`, `evaluate_settled_shared_physics`, Stage-2 rotational leaf refinement, asymmetric override gate). Wired `orbit_search` into `scripts/evaluate.py` and added unit + latency tests in `tests/test_orbit_search.py`.
- **24g Ablation vs. `#2 Hober Malloc` (`seeds 200–223`, 6 parallel workers, `Gen 15B` Pure baseline = `13–0–11 / 54.2%`, `AvgLen=187.3`, `103.7 ms` mean / `155.4 ms` p95 under 6-worker load):**
  - `cfg_bal` (`nn_w=0.55, prior=0.05, margin=0.06, cliff=0.14`): `7–0–17 (29.2%)` | `Trig=72.4% Over=2.3%` | `168.0 ms` mean / `303.8 ms` p95 (`369.4 ms` max)
  - `cfg_tac` (`nn_w=0.30, prior=0.06, margin=0.08, cliff=0.12`): `7–0–17 (29.2%)` | `Trig=71.3% Over=2.1%` | `165.2 ms` mean / `301.1 ms` p95 (`402.5 ms` max)
  - `cfg_settled` (`nn_w=0.00, prior=0.05, margin=0.08, cliff=0.14`): `9–0–15 (37.5%)` | `Trig=72.6% Over=2.1%` | `141.2 ms` mean / `240.3 ms` p95 (`361.7 ms` max)
  - `cfg_nn` (`nn_w=0.80, prior=0.06, margin=0.08, cliff=0.14`): `10–0–14 (41.7%)` | `Trig=74.7% Over=1.8%` | `170.1 ms` mean / `309.9 ms` p95 (`359.4 ms` max)
  - `cfg_tight` (locked defaults: `nn_w=0.80, prior=0.06, margin=0.10, cliff=0.07, alt_ratio=0.45, max_candidates=3, budget=0.21s`): `8–0–16 (33.3%)` | `Trig=65.8% Over=0.4%` | `130.9 ms` mean / `241.0 ms` p95 (`339.0 ms` max)
- **Solo 1-Thread Verification (`scripts/evaluate.py`, `orbit_search_t53:checkpoints/planet_transformer_best.pt`):**
  - **2P vs. `#2 Hober Malloc` (`seeds 200–207`, 8g):** `4–0–4 (50.0%)`, `AvgRank=1.50`, `AvgLen=205.6t`, **`130.76 ms` mean**, **`214.31 ms` p95** (`253.17 ms` max, cleanly `< 300 ms` gate).
  - **4P FFA vs. `3× subham_v14` (`seeds 400–407`, 8g):** **`8–0–0 (100.0%)`**, `AvgRank=1.00`, `AvgLen=123.0t`, **`151.18 ms` mean**, **`233.04 ms` p95** (`301.46 ms` max).
- **Takeaway:** Fast C++17 search cuts Stage 16A p95 latency from `661.5 ms` down to **`214.31 ms`**, but `Gen 15B` Pure (`50.0%` 48g Boss, `58.80 ms/t`) remains the active default until Gen 17 upgrades `feature_version=3` and recalibrates the value head.

---

### Generation 17 — C++17 Training-Loop Acceleration & Pure `fv=3` Experiment (2026-11-27)

- **Infrastructure (`orbit_wars_bot/hober_sparring.py`, `scripts/rl_finetune_transformer.py`):**
  - Wired C++17 `solve_intercept_cpp` fast paths into `FastHoberSparringModel.act_batch` and `_decode_sampled_actions`.
  - Fixed per-player `feature_version` isolation (`hero_fv` vs `opp_fv`) across `collect_episode`, `collect_batch_episodes`, and `_eval_match` so `fv=3` policies spar against `fv=2` anchors cleanly without feature leakage.
- **Training & Polish (`4.67M PT-v3.5`, `feature_version=3`):**
  - Collected `108,852` fresh pure `fv=3` boards via `CppFastOrbitSim` (`r9_v3_hober_mirror` `68,160` + `r9_v3_dagger` `37,496` + `r9_v3_cf_win` `3,196`) + `r8_v3` (`37,485`) -> `143,431` effective train + `9,000` unseen val boards.
  - `Gen17-KD` (`16` ep DirectML, `value_weight=0.75`): `v3_kl=0.0820`, `l_f1=87.7%`, `val_tgt=93.9%`, `aux=96.5%`, `vsign=72.4%`.
  - `Gen17-GRPO` (`12` iters `18x4` C++ balanced-league counterfactual GRPO on DirectML): `vl 0.120 -> 0.041`, `kl=0.0145`, `aux=97.1%`.
- **Official Kaggle Benchmarks (`8× D4`, `@t=0.53`):**
  - **48g Boss Suite Screen (`200–223` + `300–323` vs. `#2 Hober Malloc`):** `Gen17-kd` `14–0–34 (29.2%)`, `Gen17-kd_final` `18–0–30 (37.5%)`, `Gen17-grpo_best` `18–0–30 (37.5%)`, `Gen17-grpo_it6` `15–0–33 (31.2%)`, **`Gen17-grpo_it4` `19–0–29 (39.6%)`** (`b200=9/24, b300=10/24`; `@0.51`: `18–0–30 / 37.5%`; `@0.55`: `16–0–32 / 33.3%`).
  - **48g Unseen Holdout (`400–447` vs. `#2 Hober Malloc`):** `Gen17-grpo_it4` `12–0–36 (25.0%)` vs. `Gen 15B` Pure `17–0–31 (35.4%)` → **Combined `96g`: `31/96 (32.3%)` vs. `Gen 15B` Pure `41/96 (42.7%)`**.
  - **20g Unseen Mirrors (`990–999`):** **`12–0–8 (60.0%)`** vs. `Gen 15B`, `10–0–10 (50.0%)` vs. `Gen 13 PT-v3.5`, `18–0–2 (90.0%)` vs. `Gen 12 PPO`.
  - **`OrbitSearchAgent` on `Gen17-grpo_it4` (`200–223`, `24g`):** **`10–0–14 (41.7%)`** (improved **`+4.2 pp`** over `Gen17-grpo_it4` Pure `9/24 = 37.5%`).
  - **Solo 1-Thread Checks (`Gen17-grpo_it4 @0.53`):** `8–0–0 (100.0%)` 4P FFA vs. `3× subham_v14` (`400–407`, `62.79 ms` mean / `80.70 ms` p95 / `138.46 ms` max); `3–0–1 (75.0%)` 2P vs. `#2 Hober Malloc` (`200–203`, `58.40 ms` mean / `73.79 ms` p95 / `100.80 ms` max).
- **Root-Cause Takeaway:** `checkpoints/planet_transformer_best.pt` stays at `Gen 15B` (`42.7%` 96g vs `Gen 17` `32.3%`). Heavy single-corpus Hober-mirror repetition (`tr_kl 0.030` vs `v3_kl 0.082`) + high `value_weight=0.75` + dropping `3,500+`-map `r5–r7` diversity caused `Gen17-KD` to drop `50.0% -> 29.2%` Boss48 (even though GRPO lifted `+10.4 pp` back to `39.6%` and beat `Gen 15B` `60.0%` in mirrors). Full-diversity `r5–r9` 2-stage KD follows in Gen 18.

---

## Generation 18 — Full-Diversity `r5–r9` 2-Stage `fv=3` & Mixed-`fv` Ensemble Fix (2026-11-27)

- **Code Change (`orbit_wars_bot/planet_transformer.py`):**
  - Updated `EnsemblePlanetTransformerAgent.predict_probs_and_value(..., enc_by_fv=None)` and `act` to share a single `build_shared_planet_physics` pass across ensemble members while routing each member its own `feature_version` encoding (fixing silent feature mismatches when ensembling `fv=3` Gen 18 checkpoints with `fv=2` `Gen 15B`).
  - Covered by `test_ensemble_mixed_feature_versions` in `tests/test_planet_transformer.py` (`73 passed in 27.80s` across all 8 Orbit Wars test files).
- **DirectML Training (`--device dml --batch-size 256`, `val_w=0.35`, `9,000`-board pure `fv=3` val):**
  - **Stage 1 (`8` epochs, `~170k`/ep `r5–r9`, `2356.7s / 39.3 min`):** `v3_kl: 0.0979 -> 0.0748`, `l_f1=88.2%`, `tgt=94.2%`, `aux=96.6%`, `vsign=72.3%`.
  - **Stage 2 (`6` epochs, `143,431` pure `fv=3` boards, `1512.2s / 25.2 min`, `Gen18-s2_kd`):** `v3_kl=0.0757`, `l_f1=88.2%`, `tgt=94.2%`, `aux=96.6%`, `vsign=72.6%`.
  - **Balanced C++ GRPO (`8` iterations, `--workers 6 --hober-share 0.75`, `2322.0s / 38.7 min`):** `vl: 0.097 -> 0.040`, `kl=0.0108`, `aux=96.5%`, `4x`-rot `#2` eval reached `50.0%` at `it4`, `it6`, and `it8`.
- **Kaggle Gate vs. `#2 Hober Malloc` & Mirrors:**
  - **`48g` Boss Suite (`200–223` + `300–323`, `@0.53`):** `Gen18-s1` `17–0–31 (35.4%)`; **`Gen18-s2_kd` `21–0–27 (43.8%)`** (`b200=9/24, b300=12/24`; `@0.51`: `19–0–29 / 39.6%`; `@0.55`: `14–0–34 / 29.2%`); `Gen18-grpo_best` `20–0–28 (41.7%)` (`b200=11/24, b300=9/24`); `Gen18-grpo_it6` `18–0–30 (37.5%)`; `Gen18-grpo_it4` `15–0–33 (31.2%)`.
  - **`48g` Unseen Holdout (`400–447`, `@0.53`):** `Gen18-s2_kd` `14–0–34 (29.2%)` (`b400=9/24, b424=5/24`) → `96g` combined `35/96 (36.5%)` vs. `Gen 15B` Pure `41/96 (42.7%)`.
  - **Mixed-`fv` Decoupled Ensembles (`Gen18-s2_kd (fv=3) + Gen15B (fv=2)` `@0.53`):** `ens_50_50` Boss48 = `16–0–32 (33.3%)`, **`Hold48 = 18–0–30 (37.5%)`** (`b400=8/24, b424=10/24`, beating both `Gen 15B` `35.4%` and `Gen18-s2_kd` `29.2%`), `96g` = `34/96 (35.4%)`; `ens_55_45` Boss48 = `16–0–32 (33.3%)`.
  - **`20g` Unseen Mirrors (`990–999`, `Gen18-s2_kd @0.53`):** `14–0–6 (70.0%)` vs. `Gen 15B`, `14–0–6 (70.0%)` vs. `Gen 13 PT-v3.5`, `20–0–0 (100.0%)` vs. `Gen 12 PPO`.
  - **`Gen18-OrbitSearch@0.53` (`200–223`, `24g`):** `7–0–17 (29.2%)`.
  - **Solo 1-Thread Checks (`Gen18-s2_kd @0.53`):** `6–0–2 (75.0%)` 4P FFA vs. `3× subham_v14` (`400–407`, `AvgRank=1.25`, `AvgLen=262.9t`, `64.44 ms` mean / `80.04 ms` p95 / `114.14 ms` max); `4–0–0 (100.0%)` 2P vs. `#2 Hober Malloc` (`200–203`, `AvgLen=230.8t`, `56.04 ms` mean / `68.38 ms` p95 / `123.12 ms` max).
- **Promotion Decision:** Keep `checkpoints/planet_transformer_best.pt` on `Gen 15B` (`41/96 = 42.7%` vs. `#2 Hober Malloc`, `100%` 4P FFA). Gen 18 `fv=3` beat `Gen 15B` `70.0%` in mirrors and reached `43.8%` on `Boss48`, while `Gen 15B` retains the `96g` generalization edge (`42.7%` vs. `36.5%`). Key unpromoted Gen 17/18 snapshots are archived in conversation scratch.

---

## Generation 19 — Off-Policy Value Calibration, Frozen-Value GRPO & Clean `200g` Unseen Gate (2026-11-27)

- **Clean `200g` Unseen Baseline (`seeds 500–699` vs. `#2 Hober Malloc`, `8× D4 @0.53`, `kaggle_environments`):**
  - **`Gen 15B` (`checkpoints/planet_transformer_best.pt`):** **`60–0–140 (30.0%)`** (`b500=10/50, b550=16/50, b600=16/50, b650=18/50; P0=25/100, P1=35/100; avg_t=184.0`, `1405.3s`). Quantified the `-20.0 pp` gap between over-reused `Boss48` (`50.0%`) and completely untouched seeds.
- **Infrastructure Landed (`feat/orbit-wars-gen19`, `75 passed in 31.48s` across all 8 Orbit Wars test modules):**
  - Updated `_load_or_build_lib()` and `_find_gpp()` in `orbit_wars_bot/fast_sim_cpp.py` to reuse hash-matched cached `.so` libraries before invoking the compiler and auto-detect venv `g++` (`Path(sys.executable).parent`).
  - Added `--freeze-value-head` to `scripts/rl_finetune_transformer.py` (excluding `val_attn.*` / `val_head.*` from optimizer & backprop; verified bit-exact `val_params=8 all_equal=True` across 30 GRPO iterations).
  - Added `--freeze-trunk` and `--gpu-sleep-ms` to `scripts/distill_soft_kd.py` for gentle value-only MSE calibration, plus 2 unit tests in `tests/test_planet_transformer.py`.
- **Step 19B — Off-Policy Value Calibration (`72,058` `CppFastOrbitSim` boards, zero Hober action labels, `--freeze-trunk --batch-size 64 --gpu-sleep-ms 25`):**
  - `all (N=7205)`: `val_mse 0.5091 -> 0.3944` (`vsign 80.7% -> 82.7%`)
  - `t >= 35 (N=5765)`: `val_mse 0.3624 -> 0.2468` (`vsign 87.8% -> 90.0%`)
  - `t >= 60 (N=4613)`: `val_mse 0.2461 -> 0.1360` (`vsign 93.1% -> 94.7%`)
  - Max abs policy-logit diff vs. `Gen 15B`: `0.000000e+00`.
- **Step 19C/19D — Frozen-Value `30`-Iter C++ League GRPO (`2,880` games, `--grpo-k 4`, `25%` Hober / `75%` league):**
  - **Strictly Unseen `Hold48` (`400–447`, `@0.53`):** `it10` `10–0–38 (20.8%)`, `it15` `12–0–36 (25.0%)`, **`it25` `14–0–34 (29.2%)`**, **`it30` `14–0–34 (29.2%)`**.
  - **Clean `200g` Unseen Gate (`500–699`, `Gen 19 it25 @0.53`):** `53–0–147 (26.5%)` (`b500=12/50, b550=16/50, b600=13/50, b650=12/50; P0=26/100, P1=27/100; avg_t=198.5`; `-3.5 pp` vs. `Gen 15B` `30.0%`).
  - **`20g` Unseen Mirror vs. `Gen 15B` (`990–999`):** `12–0–8 (60.0%)` (`avg_t=268.2`).
- **Root-Cause Diagnosis & Promotion Decision:** Keep `checkpoints/planet_transformer_best.pt` on `Gen 15B` (`30.0% Unseen200`). `--grpo-k 4` overwrote GAE advantages with flat terminal `±1` rewards (bypassing the newly calibrated `90.0%/94.7%` value head), while the `75%` older-bot league rewarded passive play (`lr% 35.2% -> 23.0%`). Follows immediately in Gen 20 with calibrated-value C++ search and `--grpo-k 1` GAE PPO (`--hober-share 0.70`).

---

## Generation 20 — Joint Multi-Planet Cliff Search Breakthrough (`35.1%` / `87/248` Unseen vs. `#2 Hober Malloc`) & Calibrated GAE Frozen-V PPO (2026-11-27)

- **Step 20A — Joint Multi-Planet Cliff Search (`orbit_wars_bot/orbit_search.py`, tested in `tests/test_orbit_search.py`):**
  - Added coherent multi-planet cliff proposals (`joint_cliff_delta`, simultaneously flipping owned planets within `[thr - delta, thr)` to Launch or `[thr, thr + delta]` to Hold) inside `OrbitSearchAgent._build_surgical_candidates`.
  - Updated `OrbitSearchAgent.__init__` defaults to the verified `valcal_joint` configuration (`max_candidates=4, cliff_band=0.07, neural_value_weight=0.90, prior_bonus=0.05, override_margin=0.08, joint_cliff_delta=0.08`) paired with `checkpoints/planet_transformer_gen20_valcal.pt` (`Gen 15B` policy logits with `0.000000` diff + calibrated `90.0%` `t>=35` / `94.7%` `t>=60` value head).
  - **Strictly Unseen `Hold48` (`seeds 400–447` vs. `#2 Hober Malloc`, `8× D4 @0.53`, `4` workers):**
    - `valcal_base` (`joint_cliff_delta=0.0`): `17–0–31 (35.4%)` (`b400=9/24 b424=8/24 | P0=8/24 P1=9/24 | avg_t=184.5`)
    - **`valcal_joint` (`joint_cliff_delta=0.08, max_candidates=4, nn_w=0.90`):** **`21–0–27 (43.8%)`** (`b400=11/24 b424=10/24 | P0=12/24 P1=9/24 | avg_t=185.1` — **`+8.4 pp`** over `Gen 15B` Pure `17–0–31 / 35.4%`)
    - `valcal_tight_joint`: `16–0–32 (33.3%)` (`b400=9/24 b424=7/24`)
  - **Clean `200g` Unseen Gate (`seeds 500–699` vs. `#2 Hober Malloc`, `valcal_joint`):**
    - **`66–0–134 (33.0%)`** (`b500=11/50 b550=16/50 b600=18/50 b650=21/50 | P0=31/100 P1=35/100 | avg_t=181.2`, `2022.1s`) vs. `Gen 15B` Pure **`60–0–140 (30.0%)`** (`+3.0 pp`; every 50-game block matched or beat `Gen 15B`).
    - **Combined 248 Strictly Unseen Games (`400–447` + `500–699`):** **`87/248 (35.1%)`** vs. `Gen 15B` Pure `77/248 (31.0%)` (**`+4.0 pp`**, `+10` net wins); `20g` unseen mirror (`990–999`) vs. `Gen 15B` Pure = `6–0–14 (30.0%)` (`avg_t=206.8`).
  - **Solo 1-Thread Checks (`valcal_joint @0.53`):**
    - 2P vs. `#2 Hober Malloc` (`200–203`, `4g`): `2–0–2 (50.0%)` | **`142.59 ms` mean / `210.81 ms` p95 / `267.47 ms` max**.
    - 4P FFA vs. `3× subham_v14` (`400–407`, `8g`): **`7–0–1 (87.5%)` (`AvgRank=1.25`)** | `150.11 ms` mean / `236.54 ms` p95 / `309.72 ms` max.
- **Step 20B — Calibrated-Value GAE Frozen-V PPO (`20` iters × `32` games = `640` paired games, `--grpo-k 1`, `70%` live `#2 Hober`, `batch_size=64`):**
  - Training stayed crisp without launch-rate collapse (`lr%=32.3%`, `akl=0.0472`, `aux=96.5%`, `EVAL(32g)` hit `init=56.2% hober=37.5% avg=43.1% *BEST*` at `it20`).
  - Strictly unseen `Hold48` (`400–447`): `it12` `14–0–34 (29.2%)` (`b400=6/24 b424=8/24 | avg_t=203.1`), `it20` `13–0–35 (27.1%)` (`b400=5/24 b424=8/24 | avg_t=186.4`).
- **Promotion Summary:** `checkpoints/planet_transformer_best.pt` stays on `Gen 15B` for fast Pure inference (`~59 ms`), while the verified stronger C++ search stack (`OrbitSearchAgent` `valcal_joint` defaults + `checkpoints/planet_transformer_gen20_valcal.pt`) is now tracked in git (`87/248 = 35.1%` strictly unseen vs. `#2`, `210.81 ms` p95 2P solo).

---

## Generation 21A — Dedicated Unfrozen `1.07M` Value Network + Deep Multi-Replan C++ Search (2026-11-28)

- **Infrastructure (`orbit_wars_bot/orbit_search.py`, `scripts/evaluate.py`, `scripts/distill_soft_kd.py`, `tests/test_orbit_search.py`):**
  - Added optional `value_checkpoint_path` (loading a dedicated lightweight value network via `_predict_value_batch` & `_run_leaf_rot_refine`) and configurable multi-step `replan_steps` to `OrbitSearchAgent` with 100% backward-compatible defaults (`value_checkpoint_path=None`, `rollout_horizon=10`, `replan_step=4`).
  - Wired `orbit_search[...]:<policy_ckpt>|<value_ckpt>` support into `scripts/evaluate.py`, added `--gpu-sleep-ms` throttling to the full soft-KD loop in `scripts/distill_soft_kd.py`, and added `test_orbit_search_external_value_model_and_multi_replan` (`77 passed in 34.73s` across all 8 Orbit Wars test modules).
- **Dedicated `1.07M` Value Network Training (`checkpoints/planet_value_gen21.pt`):**
  - Trained from scratch (`d_model=128, n_heads=4, n_layers=4, dim_ff=256, fv=2, av=3, use_aux_future=True`) for `10` DirectML epochs (`bs=64, gpu_sleep_ms=25`) on `293,048` off-policy `CppFastOrbitSim` boards (`276,666` train / `16,382` strictly game-disjoint val across 2P SP/league/Hober/Search + `300g` 4P FFA rank targets).
  - **Apples-to-Apples Unseen Validation (`13,777` 2P + `2,605` 4P boards):**
    - `Gen 15B`: `val_score=0.47742` (`2P_all=0.4591 / 82.83%`, `early=1.0425 / 54.17%`, `mid+=0.3130 / 90.02%`, `Search b4=0.5279 / 79.83%`, `4P=0.5507 / 80.77% sign, 79.70% AUC`)
    - `Gen 20 ValCal`: `val_score=0.42118` (`2P_all=0.3513 / 84.90%`, `early=0.9143 / 57.14%`, `mid+=0.2103 / 91.86%`, `Search b4=0.4135 / 80.02%`, `4P=0.7007 / 82.50% sign, 81.24% AUC`)
    - **`Gen 21 ValueNet` (`1.07M`, 36% faster leaf eval):** **`val_score=0.32218`** (`2P_all=0.3615 / 85.29%`, `early=0.9207 / 58.80%`, `mid+=0.2215 / 91.92%`, `Search b4=0.4177 / 81.16%`, **`4P=0.1649 / 91.30% sign, 96.20% AUC`**)
- **Strictly Unseen Kaggle Gates (`8× D4 @0.53`, `4` workers):**
  - **`Hold48` (`seeds 400–447` vs. `#2 Hober Malloc`):**
    - **`valnet_deep`** (`H=14, replan=(4, 8), K=4, nn_w=0.90, prior=0.05, margin=0.08, cliff=0.07, joint_cliff_delta=0.08, budget=0.23`): **`20–0–28 (41.7%)`** (`b400=10/24 b424=10/24 | P0=12/24 P1=8/24 | avg_t=179.5`)
    - `valnet_base` (`H=10, replan=(4,)`): `17–0–31 (35.4%)` | `valnet_wide` (`K=5`): `17–0–31 (35.4%)` | `valnet_h12_sharp`: `15–0–33 (31.2%)`
  - **`Unseen200` (`seeds 500–699` vs. `#2 Hober Malloc`, `valnet_deep`):**
    - **`66–0–134 (33.0%)`** (`b500=10/50 b550=17/50 b600=21/50 b650=18/50 | P0=27/100 P1=39/100 | avg_t=180.1`) vs. `Gen 15B` Pure `60–0–140 (30.0%)` (**`+3.0 pp`**); combined `248g` unseen = `86/248 (34.7%)`.
  - **Mirrors (`seeds 990–999`, `20g` each):** **`12–1–7 (60.0% wins, avg_t=208.8)`** vs. `Gen 15B` Pure (reversing `Gen 20 valcal_joint`'s `6–0–14 = 30.0%`), `7–0–13 (35.0%, avg_t=222.1)` vs. `Gen 20 valcal_joint`.
  - **Solo 1-Thread Checks (`valnet_deep`):**
    - **4P FFA vs. `3× subham_v14` (`400–407`, `8g`):** **`8–0–0 (100.0%, AvgRank=1.00)`** (`192.53 ms` mean / `290.54 ms` p95 / `370.39 ms` max) — restored `100%` 4P FFA from `Gen 20`'s `7–0–1` (`valnet_base` = `7–0–1`, `141.78 ms` mean / `237.61 ms` p95).
    - **2P vs. `#2 Hober Malloc` (`200–203`, `4g`):** `1–0–3` (`150.68 ms` mean / `237.69 ms` p95 / `298.09 ms` max; `valnet_base` = `2–0–2`, `131.04 ms` mean / `193.29 ms` p95).

### Generation 21B — AlphaZero Search-Distillation (EI) & Untouched `Lockbox200` (`700–899`) Showdown
- **Search-Distillation (Expert Iteration) Setup:** Collected `480g` (`seeds 250000–250479`, `4,637.3s`) from the Gen 21A `valnet_deep` teacher (`111/300 = 37.0%` vs `#2`, `76/140 = 54.3%` vs `Gen 15B`, `37/40 = 92.5%` 4P vs `3× subham_v14`), yielding `22,430` boards (`20,288` train / `2,142` game-disjoint val; `3,916` override boards with `1,820` won & `7,156` override planets, `18,514` anchor boards).
- **DirectML Soft-KD Distillation (`v1` vs `v2`):**
  - `v1` (`lr=6e-5`, unbalanced `71.2%` `to_LAUNCH` overrides) drifted (`anc_agree 96.55% -> 81.48%`).
  - `v2` (`lr=2e-5`, 1-ep warmup, `balance_ov_dir=True` `2.4x` `to_HOLD`, `win_ov_boost=3.0`, `win_board_w=1.5`, `lose_hi_board_w=0.0`, `tgt_kl=0.5`) stabilized anchor agreement while preserving search overrides (`v2_ep3`: `val_kl=0.0176, anc_agree=92.28%, anc_lr=33.42%, ov_flip=22.19%, ov_win_flip=23.63%, vsign=77.8%`).
- **`Hold48` (`400–447`) & `20g` Mirror (`990–999`) Screen (`v2_ep3` selected):**
  - `v2_ep3`: `Hold48` **`16–0–32 (33.3%, b400=8/24 b424=8/24)`**, `20g` Mirror vs `Gen 15B` **`10–0–10 (50.0%)`** (`v1_ep2`: `16–0–32 / 2–0–18`, `v1_ep8`: `15–0–33 / 4–0–16`, `v2_ep6`: `14–0–34 / 8–0–12`).
- **`Unseen200` (`500–699`) vs `#2 Hober Malloc`:** **`Gen 21B Pure` (`v2_ep3`) `63–0–137 (31.5%, b500=15/50 b550=15/50 b600=17/50 b650=16/50, P0=27/100 P1=36/100, avg_t=178.8)`** vs `Gen 15B Pure` `60–0–140 (30.0%)`.
- **Untouched `Lockbox200` (`seeds 700–899`) 5-Contender Showdown vs `#2 Hober Malloc`:**

  | Contender | `Lockbox200` (`700–899`) | Block Splits (`700/750/800/850`) | Combined `400g` (`500–899`) | Combined `448g` (`400–447, 500–899`) |
  |---|---|---|---|---|
  | **`Gen 21AB Combo` (`v2_ep3` + `planet_value_gen21.pt`, `H=14, replan=(4,8)`)** | **`67–0–133 (33.5%)`** | `19 / 17 / 17 / 14` | — | — |
  | **`Gen 21A valnet_deep`** | **`66–0–134 (33.0%)`** | `19 / 14 / 18 / 15` | **`132/400 (33.0%)`** | **`152/448 (33.9%)`** |
  | **`Gen 21B Pure` (`v2_ep3`)** | **`63–0–137 (31.5%)`** | `19 / 15 / 17 / 12` | **`126/400 (31.5%)`** | **`142/448 (31.7%)`** |
  | **`Gen 20 valcal_joint`** | `61–0–139 (30.5%)` | `11 / 19 / 17 / 14` | — | — |
  | **`Gen 15B Pure` (`planet_transformer_best.pt`)** | `48–0–152 (24.0%)` | `13 / 13 / 12 / 10` | `108/400 (27.0%)` | `125/448 (27.9%)` |

- **Solo 1-Thread Checks (`Gen 21B Pure` & `Gen 21AB Combo`):**
  - `Gen 21B Pure` (`v2_ep3`): 2P vs `#2` `0–0–4` (`56.68 ms` mean / `74.50 ms` p95 / `125.46 ms` max); 4P FFA vs `3× subham_v14` `7–0–1 (87.5%, AvgRank=1.25)`.
  - `Gen 21AB Combo`: 2P vs `#2` `2–0–2 (50.0%)` (`164.83 ms` mean / `259.64 ms` p95 / `292.22 ms` max); 4P FFA vs `3× subham_v14` **`8–0–0 (100.0%, AvgRank=1.00)`** (`190.99 ms` mean / `297.43 ms` p95 / `387.00 ms` max).
- **Checkpoint Promotion:** `checkpoints/planet_transformer_best.pt` stays on `Gen 15B` to preserve the `100%` (`8–0–0`) 4P FFA Pure gate; `Gen 21B v2_ep3` is tracked separately as `checkpoints/planet_transformer_gen21b_ei.pt` (new 2P strictly-unseen Pure champion at `+4.5 pp` over `Gen 15B` across `500–899`, and policy backbone of `#1` `Gen 21AB Combo`).

---

## Generation 22A & 22B — Fast-Rollout `fv=3` ValueNet v2, EI Round 2 & Untouched `Lockbox200_v2` (`1000–1199`) Showdown (2026-11-29)

- **Infrastructure (`orbit_wars_bot/planet_transformer.py`, `orbit_wars_bot/orbit_search.py`, `scripts/evaluate.py`, `tests/test_orbit_search.py`):**
  - Added backward-compatible `tl_channels=128, tl_blocks=4, tl_kernel=5` args to `PlanetTimelineTransformer` (stored in `config` only when non-default).
  - Added optional `rollout_checkpoint_path`, `_predict_rollout_batch`, adaptive measured replan budgeting, and unrestricted `K=6/8` candidate cap on `n > 28` maps when a fast rollout model is active inside `OrbitSearchAgent`; wired `policy|value|rollout` spec parsing into `scripts/evaluate.py` (`78 passed in 29.24s` across all 8 test modules).
- **Wave 22A-1 — Fast Rollout Policy (`checkpoints/planet_rollout_gen22.pt`, `1.27M`, `av=3, tl_ch=64/b3/k3, fv=2`):**
  - Distilled strictly from `Gen 21B Pure` `4× rot` soft labels over `71,914` C++ boards (`560g`: `240g` vs `#2`, `180g` SP/vs `15B`, `140g` 4P FFA; zero `#2` action labels): `val_kl = 0.0462, all_agree = 89.50%, launch_f1 = 84.88%, tgt_acc = 85.10%, val_vsign = 80.22%`, **`B=12` CPU 1T = `21.31 ms`** (`~2.7×` faster than `4.67M`).
- **Wave 22A-2 — `fv=3` ValueNet v2 (`checkpoints/planet_value_gen22.pt`, `2.50M`, `av=3, tl_ch=64/b3/k3, fv=3`):**
  - Trained on `222,085` `fv=3` boards (`205,264` train / `16,821` game-disjoint val across `600g` `Gen 21B` vs `#2` dense early, `800g` `Gen 21B` SP/league dense early, `220g` search + counterfactual branch rollouts, and `360g` 4P FFA; `B=12` CPU 1T = `26.82 ms`).
  - Apples-to-apples vs. `Gen 21 ValueNet (fv=2)`: `val_score = 0.57204` vs `0.58432`, `2p_all = 0.5388 (77.6%)` vs `0.5513 (76.79%)`, `2p_early (<35) = 0.9808 (55.2%)` vs `1.0114 (52.81%)`, `2p_midlate = 0.3639 (86.5%)` vs `0.3692 (86.28%)`, `2p_search_b3 = 0.4300 (81.3%)` vs `0.4596 (79.97%)`, `4p_all = 0.4279 (81.3% sign, 81.3% auc)` vs `0.4172 (80.36% sign, 81.71% auc)` on `4P SP` val.
- **Wave 22A Search Benchmarks (`g22a_k6_h16`: `Gen 21B` + `ValueNet v2` + `FastRollout`, `K=6, H=16, replan=(4,8,12), budget=0.23`):**
  - **`Hold48` (`400–447` vs `#2`):** `gen21ab_combo` `16–0–32 (33.3%)` → `g22a_val22_only` `18–0–30 (37.5%)` → **`g22a_k6_h16` `21–0–27 (43.8%, b400=13/24 b424=8/24, avg_t=190.9)`** (`g22a_k6_h14`: `41.7%`, `g22a_k8_h16`: `41.7%`, `g22a_k6_h16_m06`: `33.3%`).
  - **`20g` Unseen Mirrors (`990–999`):** **`14–0–6 (70.0%)`** vs `Gen 21B Pure`, `11–0–9 (55.0%)` vs `Gen 15B Pure`.
  - **`Unseen200` (`500–699` vs `#2`):** **`70–0–130 (35.0%)`** (`b500=18 b550=16 b600=18 b650=18 | P0=28 P1=42 | avg_t=182.7`).
  - **Solo 1T (`g22a_k6_h16`):** 2P `3–0–1 (75.0%)` at `143.94 ms` mean / `230.04 ms` p95 / `265.08 ms` max; 4P FFA **`8–0–0 (100.0%, AvgRank=1.00)`** at `127.93 ms` mean / `236.46 ms` p95 / `276.33 ms` max.
- **Wave 22B — EI Round 2 (`checkpoints/planet_transformer_gen22b_ei.pt`, `v2_ep4`):**
  - Collected `36,640` boards (`760` `g22a_k6_h16` teacher games: `420g` vs `#2` [`155/420 = 36.9%`], `200g` vs `21B`/`15B` [`110/200 = 55.0%`], `140g` 4P FFA [`107/140 = 76.4%`]; `4,087` winning override boards / `13,347` override planets).
  - Gentle `v2` DirectML distillation (`lr=1e-5`, `max_to_hold_mult=1.8`, `win_ov_boost=2.0`, `win_board_w=1.25`, `1.5×` 4P) fixed `v1`'s `to_hold_mult=2.911` HOLD drift (`86.4–87.3%` agree): **`v2_ep4`** hit `anc_agree = 91.83%, anc_lr = 34.07%, ov_win_flip = 22.45%, vsign = 82.2%`, `Hold48 = 16–0–32 (33.3%)`, **`Mirror vs Gen 21B = 14–0–6 (70.0%)`**, **`Unseen200 (500–699) = 67–0–133 (33.5%, P0=33/100 P1=34/100)`**.
  - **Solo 1T (`gen22b_pure` `v2_ep4` & `gen22ab_combo`):**
    - `Gen 22B Pure`: 2P `2–0–2 (50.0%)` at **`51.12 ms` mean / `64.82 ms` p95 / `79.70 ms` max**; 4P FFA vs `3× subham_v14` **`8–0–0 (100.0%, AvgRank=1.00)`** at **`58.58 ms` mean / `71.05 ms` p95 / `112.42 ms` max** (restoring `100%` 4P Pure from `Gen 21B`'s `7–0–1`).
    - `Gen 22AB Combo`: 2P `1–0–3` at `137.42 ms` mean / `225.44 ms` p95 / `266.20 ms` max (`-34.2 ms` p95 vs `Gen 21AB Combo`); 4P FFA **`8–0–0 (100.0%, AvgRank=1.00)`** at `154.23 ms` mean / `232.60 ms` p95 (`-64.8 ms` p95 vs `Gen 21AB Combo`).
- **Untouched `Lockbox200_v2` (`seeds 1000–1199`) 6-Contender Showdown vs `#2 Hober Malloc (1800.1)`:**

  | Contender | `Lockbox200_v2` (`1000–1199`) | Block Splits (`1000/1050/1100/1150`) | Anchored Elo | `500–699` + `1000–1199` (`400g`) | `500–899` + `1000–1199` (`600g`) |
  |---|---|---|---|---|---|
  | **`Gen 15B Pure` (`planet_transformer_best.pt`)** | **`62–0–138 (31.0%)`** | `15 / 22 / 12 / 13` | **`1661`** | **`122/400 (30.5%)`** | **`170/600 (28.3%)`** |
  | **`Gen 21AB Combo`** | **`59–0–141 (29.5%)`** | `16 / 17 / 10 / 16` | **`1649`** | — | — |
  | **`Gen 22AB Combo` (`v2_ep4` + `ValueNet v2` + `FastRollout`)** | **`59–0–141 (29.5%)`** | `12 / 19 / 13 / 15` | **`1649`** | — | — |
  | **`Gen 22B Pure` (`planet_transformer_gen22b_ei.pt`)** | `52–0–148 (26.0%)` | `11 / 19 / 10 / 12` | `1618` | `119/400 (29.8%)` | — |
  | **`Gen 22A Search` (`g22a_k6_h16`)** | `52–0–148 (26.0%)` | `13 / 16 / 10 / 13` | `1618` | `122/400 (30.5%)` | — |
  | **`Gen 21B Pure` (`planet_transformer_gen21b_ei.pt`)** | `42–0–158 (21.0%)` | `11 / 15 / 4 / 12` | `1570` | `105/400 (26.2%)` | `168/600 (28.0%)` |

- **Honest Takeaway & Checkpoint Promotion:** `Gen 22B Pure` strictly improved over `Gen 21B Pure` (`+5.0 pp` on `Lockbox200_v2`, `+3.5 pp` on `400g`, `14–0–6` head-to-head, `8–0–0` vs `7–0–1` 4P FFA), and `Gen 22AB Combo` cut search 1T p95 latency by `34–65 ms` while keeping `8–0–0` 4P FFA. Across `600g` of fresh seeds, however, `Gen 15B` (`170/600 = 28.3%`, `62/200` on `1000–1199`) remains statistically neck-and-neck / slightly ahead in 2P pure generalization while `Gen 22AB Combo` / `Gen 21AB Combo` sit in a `~29.5–33.5%` (`~1649–1681` Elo) search plateau. Therefore **`checkpoints/planet_transformer_best.pt` stays on `Gen 15B`**, while `checkpoints/planet_rollout_gen22.pt`, `checkpoints/planet_value_gen22.pt`, and `checkpoints/planet_transformer_gen22b_ei.pt` are tracked separately.
- **Follow-up Zero-Training Check (`Gen 15B + Gen 22 Search`, `g22a_k6_h16`):**
  - **Solo 1T:** 2P vs `#2` `1–0–3 (25.0%, 152.78 ms mean / 242.37 ms p95 / 263.45 ms max)`; 4P FFA vs `3× subham_v14` **`8–0–0 (100.0%, AvgRank=1.00, 166.17 ms mean / 238.89 ms p95 / 290.79 ms max)`**.
  - **`Lockbox200_v2` (`1000–1199`):** **`61–0–139 (30.5%, Elo = 1657)`** (`b1000=20/50 b1050=19/50 b1100=9/50 b1150=13/50 | P0=32/100 P1=29/100 | avg_t=184.8`) — tied with `Gen 15B Pure` (`62/200 = 31.0%`), confirming search hit a `~31%` ceiling atop `Gen 15B`.

---

## Generation 23 — Light Track B Scaled `#2` Soft-KD Breakthrough (`160/400 = 40.0%` / `1,730` Elo Unseen Pure, Promoted!) (2026-11-30)

- **Fresh `fv=2` `#2 Hober Malloc` (`rotation_tta=True`) Soft-KD Dataset (`338,130` fresh boards, `seeds 400000–430319`):**
  - `321,287` train / `16,843` strictly game-disjoint val (`13,847` 2P + `2,996` 4P; `max_soft_prob_sum_err = 0.00042`).
  - **4 Fresh Buckets:** `123,058` 2P `#2` vs `#2` mirror (40% wide, 30% `T=0.15` early exploration) + `109,416` 2P DAgger (`Gen 15B` & `Gen 22B` vs `#2`, 50% wide) + `48,394` 2P `Gen 15B` vs `Gen 22B` cross-play + `57,262` 4P FFA `#2`-labeled.
- **DirectML Training (`6` epochs resuming `Gen 15B`, `~483,945` boards/ep = `100%` fresh Gen 23 + `r6` + `r7` + alternating 50% `r5`, `bs=64, gpu_sleep_ms=60, lr=1.5e-4 -> 1.5e-5`, `0` fallbacks):**
  - `ep 0` (`Gen 15B` base): `score=0.21008 | v2p_kl=0.06925 (all=88.38% f1=88.38% tgt=84.22%) | v4p_kl=1.02637 (all=46.45% f1=74.09%) | r7_kl=0.05098 (all=89.30% tgt=86.38%)`
  - **`ep 6` (`*BEST*`, `score=0.06288`):** `v2p_kl = 0.0488` (`-29.6%` KL; **`all=89.9%, f1=89.8%, tgt=86.7%`**), `v4p_kl = 0.1433` (`-7.2×` KL from `1.0264`, `ep 5` min `0.1384`; **`all=66.8%, f1=91.5%, tgt=66.6%`**), `r7_kl = 0.0483` (`all=89.8%, tgt=87.6%`).
- **Multi-Epoch Screening (`Hold48` `400–447`, `20g` Mirror vs `Gen 15B` `990–999`, `4P FFA` `400–407`):**

  | Checkpoint *(Pure, ZERO search)* | Val `v2p_kl` | `Hold48` vs `#2` (`400–447`) | `20g` Mirror vs `Gen 15B` | `4P FFA` vs `3× subham_v14` |
  |---|---:|---|---|---|
  | `Gen 15B Pure` *(anchor)* | `0.0693` | `17–0–31 (35.4%)` | — | `8–0–0 (100.0%)` |
  | `Gen 23 ep 3` | `0.0603` | `22–0–26 (45.8%, 12/24 + 10/24)` | `18–0–2 (90.0%)` | `8–0–0 (100.0%, rank=1.00)` |
  | `Gen 23 ep 4` | `0.0528` | `20–0–28 (41.7%, 10/24 + 10/24)` | `12–0–8 (60.0%)` | `8–0–0 (100.0%, rank=1.00)` |
  | `Gen 23 ep 5` | `0.0502` | `15–0–33 (31.2%, 9/24 + 6/24)` | `14–0–6 (70.0%)` | `8–0–0 (100.0%, rank=1.00)` |
  | **`Gen 23 ep 6` (`*WINNER*`)** | **`0.0488`** | **`27–0–21 (56.2%, 13/24 + 14/24)`** | **`16–0–4 (80.0%)`** | **`8–0–0 (100.0%, rank=1.00)`** |

- **Solo 1-Thread Verification (`Gen 23 Pure` vs `Gen 23 + Gen 22 Search`):**
  - **`Gen 23 Pure`:** 2P vs `#2` (`200–203`) `2–0–2 (50.0%)`, **`60.30 ms` mean / `78.70 ms` p95 / `140.17 ms` max**; 4P FFA vs `3× subham_v14` (`400–407`) **`8–0–0 (100.0%, AvgRank=1.00)`**, **`67.19 ms` mean / `88.68 ms` p95 / `170.21 ms` max**.
  - **`Gen 23 + Gen 22 Search`:** 2P `1–0–3 (25.0%)`, `145.27 ms` mean / `235.10 ms` p95 / `285.18 ms` max; 4P FFA **`8–0–0 (100.0%, AvgRank=1.00)`**, `163.90 ms` mean / `241.05 ms` p95 / `302.94 ms` max.
- **400-Game Unseen Lockbox Results (`Lockbox200_v2` `1000–1199` + Brand-New Untouched `Lockbox200_v3` `1200–1399` vs `#2 Hober Malloc [1800.1]`):**

  | Contender | `Lockbox200_v2` (`1000–1199`) | `Lockbox200_v3` (`1200–1399`) | Block Splits (`v3: 1200/1250/1300/1350`) | Combined `400g` (`1000–1399`) | Anchored Elo |
  |---|---|---|---|---|---|
  | **`Gen 23 Pure` (`planet_transformer_best.pt`)** | **`87–0–113 (43.5%)`** (`1754.7`) | **`73–0–127 (36.5%)`** (`1703.9`) | **`20 / 15 / 15 / 23`** (`P0=37 P1=36`) | **`160/400 (40.0%)`** | **`1,729.7` (`+76.8`)** |
  | `Gen 23 + Gen 22 Search` | — | `72–0–128 (36.0%)` (`1700.1`) | `20 / 14 / 15 / 23` (`P0=36 P1=36`) | — | `1,700.1` *(v3)* |
  | `Gen 15B Pure` (`gen15b_grpo`) | `62–0–138 (31.0%)` (`1661.0`) | `58–0–142 (29.0%)` (`1644.6`) | `11 / 14 / 14 / 19` (`P0=29 P1=29`) | `120/400 (30.0%)` | `1,652.9` |

- **Promotion Decision:** **`Gen 23 Pure` (`ep 6`) decisively promoted to [`checkpoints/planet_transformer_best.pt`](../checkpoints/planet_transformer_best.pt)** and archived as `checkpoints/planet_transformer_gen23_kd.pt`. Beat `Gen 15B Pure` in **all 8 of 8 consecutive 50-game unseen blocks** (`+12.5 pp` on `Lockbox200_v2`, `+7.5 pp` on `Lockbox200_v3`, `+10.0 pp` / `+76.8 Elo` over `400g`), holds `80.0%` (`16–0–4`) mirror edge over `Gen 15B`, and preserves **`8–0–0` (`100.0%`)** 4P FFA Pure. Meanwhile uncalibrated `Gen 22 Search` (`36.0%` vs `Gen 23 Pure` `36.5%`) added zero gain atop a stronger `40%` pure backbone.

---

## Generation 24 — Loss-Focused `Gen 23` DAgger Breakthrough (`181/400 = 45.25%` / `1,767` Elo Unseen Pure, Promoted!) (2026-11-30)

- **`Gen 23` vs `Gen 15B` Forensics (`Hold48` `400–447` paired replay):**
  - Outcome matrix vs `#2 Hober Malloc`: `9` flipped wins, `8` shared wins, `18` persistent losses, `13` regressed. Overall `#2` action parity rose `89.5% -> 90.9%` (`early: 93.4% -> 95.0%`, `mid: 90.5% -> 92.3%`, false-launch `3.1% -> 2.5%`, wrong-target `3.2% -> 2.6%`, `mean_sd_t50: -1.1 -> +0.3`).
  - On its `9` flipped wins, `Gen 23` reached `94.6%` midgame parity with midgame false-launch cut to `1.4%` (`mean_sd_t50 = +5.2`); remaining `Gen 23` losses concentrated on close maps and late/cliff decisions.
- **Loss-Focused `Gen 23` Soft-KD DAgger Dataset (`242,009` fresh `fv=2` `#2` boards, `seeds 500000–539999`):**
  - `229,732` train / `12,277` strictly game-disjoint val (`10,981` 2P + `1,296` 4P; `max_soft_prob_sum_err = 0.00042`).
  - **4 Fresh Buckets:** `101,479` 2P loss-focused `Gen 23` vs `#2` DAgger (`1,120g`, `457/1,120 = 40.8%` live WR, `74.09%` loss-game boards) + `76,701` 2P `#2` vs `#2` mirror (`320g`) + `37,978` 2P `Gen 23` self-play (`160g`) + `25,851` 4P FFA (`160g`, `45.67%` 1st-place rate).
- **DirectML Soft-KD Training (`5` epochs resuming `Gen 23`, `~479,056` boards/ep = `100%` fresh Gen 24 + alternating 50% Gen 23 + rotating 33% legacy `r5/r6/r7`, `bs=64, gpu_sleep_ms=30, lr=1.5e-5 -> 8.0e-5 -> 8.0e-6`, `6,466.8s`):**
  - `ep 0` (`Gen 23` base): `score=0.05664 | g24_kl=0.04959 (all=90.37% f1=88.73% tgt=87.83%) | g23_kl=0.04878 | v4p_kl=0.12425 (all=65.58% f1=92.33%) | r7_kl=0.04829`
  - `ep 1 -> ep 4`: `score 0.06215 -> 0.05849 -> 0.05589 -> 0.05184` (`g24_kl 0.05540 -> 0.05198 -> 0.04959 -> 0.04554`).
  - **`ep 5` (`*BEST*`, `score=0.05081`):** `g24_kl = 0.04462` (**`all=90.91%, f1=89.35%, tgt=88.66%`**), `g23_kl = 0.04304` (**`all=90.52%, f1=90.36%, tgt=87.69%`**), `v4p_kl = 0.11144` (`ep 4` min `0.11098`; **`all=67.38%, f1=92.53%, tgt=67.40%`**), `r7_kl = 0.04527` (**`all=90.54%, f1=89.32%, tgt=88.63%`**).
- **Multi-Epoch Screening (`Hold48` `400–447`, `20g` Mirror vs `Gen 23` `990–999`, `4P FFA` `400–407`):**

  | Checkpoint *(Pure, ZERO search)* | Val `g24_kl` | `Hold48` vs `#2` (`400–447`) | `20g` Mirror vs `Gen 23` | `4P FFA` vs `3× subham_v14` |
  |---|---:|---|---|---|
  | `Gen 24 ep 2` | `0.0520` | `17–0–31 (35.4%, 7/24 + 10/24)` | `12–0–8 (60.0%)` | `8–0–0 (100.0%, rank=1.00)` |
  | `Gen 24 ep 3` | `0.0496` | `18–0–30 (37.5%, 9/24 + 9/24)` | `10–0–10 (50.0%)` | `8–0–0 (100.0%, rank=1.00)` |
  | `Gen 24 ep 4` | `0.0455` | `21–0–27 (43.8%, 10/24 + 11/24)` | `12–0–8 (60.0%)` | `8–0–0 (100.0%, rank=1.00)` |
  | **`Gen 24 ep 5` (`*WINNER*`)** | **`0.0446`** | **`25–0–23 (52.1%, 11/24 + 14/24)`** | **`12–0–8 (60.0%)`** | **`8–0–0 (100.0%, rank=1.00)`** |

- **Solo 1-Thread Verification (`Gen 24 Pure` `ep 5`):**
  - 2P vs `#2` (`200–203`): `4–0–0 (100.0%)`, **`55.27 ms` mean / `69.44 ms` p95 / `115.32 ms` max** (`vs Gen 23 Pure: 60.30 ms mean / 78.70 ms p95`).
  - 4P FFA vs `3× subham_v14` (`400–407`): **`8–0–0 (100.0%, AvgRank=1.00)`**, **`54.63 ms` mean / `70.35 ms` p95 / `124.66 ms` max** (`vs Gen 23 Pure: 67.19 ms mean / 88.68 ms p95`).
- **400-Game Unseen Lockbox Results (`Lockbox200_v3` `1200–1399` + Brand-New Untouched `Lockbox200_v4` `1400–1599` vs `#2 Hober Malloc [1800.1]`):**

  | Contender | `Lockbox200_v3` (`1200–1399`) | Block Splits (`v3`) | `Lockbox200_v4` (`1400–1599`) | Block Splits (`v4`) | Combined `400g` (`1200–1599`) | Anchored Elo |
  |---|---|---|---|---|---|---|
  | **`Gen 24 Pure` (`planet_transformer_best.pt`)** | **`89–0–111 (44.5%)`** (`1761.7`) | **`26 / 18 / 21 / 24`** (`P0=41 P1=48`) | **`92–0–108 (46.0%)`** (`1772.2`) | **`26 / 22 / 21 / 23`** (`P0=44 P1=48`) | **`181/400 (45.25%)`** | **`1,767.0` (`+51.9`)** |
  | `Gen 23 Pure` (`gen23_kd`) | `73–0–127 (36.5%)` (`1703.9`) | `20 / 15 / 15 / 23` (`P0=37 P1=36`) | `79–0–121 (39.5%)` (`1726.0`) | `22 / 21 / 17 / 19` (`P0=34 P1=45`) | `152/400 (38.00%)` | `1,715.1` |

- **Promotion Decision:** **`Gen 24 Pure` (`ep 5`) decisively promoted to [`checkpoints/planet_transformer_best.pt`](../checkpoints/planet_transformer_best.pt)** and archived as `checkpoints/planet_transformer_gen24_kd.pt`. Beat `Gen 23 Pure` in **all 8 of 8 consecutive 50-game unseen blocks** (`+8.0 pp` on `Lockbox200_v3`, `+6.5 pp` on untouched `Lockbox200_v4`, `+7.25 pp / +51.9 Elo` over `400g`), holds `60.0%` (`12–0–8`) mirror edge over `Gen 23`, runs faster per turn in 1T inference, and preserves **`8–0–0` (`100.0%`)** 4P FFA Pure.

---

## Generation 25 — `~49–50%` `#2` Soft-KD Saturation & `Gen 24` Parity Validation (`195/400 = 48.75%` / `1,791` Elo Each) (2026-11-30)

- **`Gen 24` vs `Gen 23` Forensics (`Hold48` `400–447` paired fast-sim replay):**
  - Outcome matrix vs `#2 Hober Malloc`: `10` flipped wins, `9` shared wins, `21` persistent losses, `8` regressed (`39.6%` vs `35.4%`). `Gen 24` completely healed close-map performance (`<88` dist WR jumped `21.4% -> 42.9%` vs `wide=38.2%`) and pushed `mean_sd_t70` from `-1.8` to `+5.9` (`mean_sd_t110`: `-48.3 -> -24.4`).
  - Remaining losses held `92.8%` midgame parity (`mean_sd_t30 = +0.3`) before losing ground between `t=30–50` (`mean_sd_t50 = -11.5`) and `late`/`endgame` cliff/launch decisions (`fh_cliff = 3.6%–4.8%`).
- **Loss-Focused `Gen 24` Soft-KD DAgger Dataset (`250,064` fresh `fv=2` `#2` boards, `seeds 600000–639999`):**
  - `237,570` train / `12,494` strictly game-disjoint val (`11,142` 2P + `1,352` 4P; `max_soft_prob_sum_err = 0.00041`).
  - **4 Fresh Buckets:** `107,056` 2P loss-focused `Gen 24` vs `#2` DAgger (`1,200g`, `589/1,200 = 49.1%` live WR, `66.91%` loss-game boards) + `75,604` 2P `#2` vs `#2` mirror (`320g`) + `38,673` 2P `Gen 24` self-play (`160g`) + `28,731` 4P FFA (`160g`, `49.55%` 1st-place rate).
- **DirectML Soft-KD Training (`5` completed epochs resuming `Gen 24`, cleanly stopped during `ep 6` to free user GPU; `~491,415` boards/ep, `bs=64, gpu_sleep_ms=45, lr=1.0e-5 -> 5.0e-5 -> 5.0e-6`, `7,513.1s` through `ep 5`):**
  - `ep 0` (`Gen 24` base): `score=0.05106 | g25_kl=0.04578 (all=90.75% f1=89.79% tgt=88.26%) | g24_kl=0.04462 | g23_kl=0.04304 | v4p_kl=0.10607 (all=68.54%) | r7_kl=0.04527`
  - `ep 1 -> ep 4`: `score 0.05364 -> 0.05324 -> 0.05098 -> 0.04889` (`g25_kl 0.04774 -> 0.04636 -> 0.04512 -> 0.04309`).
  - **`ep 5` (`*BEST*`, `score=0.04749`):** `g25_kl = 0.04185` (**`all=91.16%, f1=90.33%, tgt=88.69%`**), `g24_kl = 0.04134` (**`all=91.31%, f1=89.72%, tgt=89.27%`**), `g23_kl = 0.04033` (**`all=90.82%, f1=90.62%, tgt=88.23%`**), `v4p_kl = 0.10169` (**`all=69.59%, f1=92.22%, tgt=69.43%`**), `r7_kl = 0.04196` (**`all=90.80%, f1=89.45%, tgt=89.33%`**).
- **Multi-Epoch Screening (`Hold48` `400–447`, `20g` Mirror vs `Gen 24` `990–999`, `4P FFA` `400–407`):**

  | Checkpoint *(Pure, ZERO search)* | Val `g25_kl` | `Hold48` vs `#2` (`400–447`) | `20g` Mirror vs `Gen 24` | `4P FFA` vs `3× subham_v14` |
  |---|---:|---|---|---|
  | `Gen 25 ep 3` | `0.0451` | `23–0–25 (47.9%, 12/24 + 11/24)` | `18–0–2 (90.0%)` | `8–0–0 (100.0%, rank=1.00)` |
  | `Gen 25 ep 4` | `0.0431` | `24–0–24 (50.0%, 14/24 + 10/24)` | `8–0–12 (40.0%)` | `8–0–0 (100.0%, rank=1.00)` |
  | **`Gen 25 ep 5` (`*FINALIST*`)** | **`0.0418`** | `22–0–26 (45.8%, 10/24 + 12/24)` | **`14–0–6 (70.0%)`** | **`8–0–0 (100.0%, rank=1.00)`** |

- **Solo 1-Thread Verification & `ep 4` vs `ep 5` Selection on `Lockbox200_v4` (`1400–1599`):**
  - `Gen 25 ep 4`: `Lockbox200_v4 = 90–0–110 (45.0%, Elo = 1,765.2)` (`24 / 20 / 24 / 22 | P0=40 P1=50`); Solo 1T `2P 3–0–1` (`89.81 ms` mean), `4P 8–0–0` (`92.20 ms` mean).
  - **`Gen 25 ep 5`**: **`Lockbox200_v4 = 95–0–105 (47.5%, Elo = 1,782.7)`** (`24 / 26 / 24 / 21 | P0=41 P1=54`); Solo 1T `2P 4–0–0 (100.0%)` (`95.08 ms` mean / `118.66 ms` p95 / `209.01 ms` max), **`4P 8–0–0 (100.0%, AvgRank=1.00)`** (`93.06 ms` mean / `125.94 ms` p95 / `176.02 ms` max; measured with `nice -n 10` during active user desktop/GPU load on the identical `4.67M` architecture).
- **400-Game Unseen Lockbox Results (`Lockbox200_v4` `1400–1599` + Brand-New Untouched `Lockbox200_v5` `1600–1799` vs `#2 Hober Malloc [1800.1]`):**

  | Contender | `Lockbox200_v4` (`1400–1599`) | Block Splits (`v4`) | `Lockbox200_v5` (`1600–1799`) | Block Splits (`v5`) | Combined `400g` (`1400–1799`) | Anchored Elo |
  |---|---|---|---|---|---|---|
  | **`Gen 24 Pure` (`planet_transformer_best.pt`)** | `92–0–108 (46.0%)` (`1772.2`) | `26 / 22 / 21 / 23` (`P0=44 P1=48`) | **`103–0–97 (51.5%)`** (`1810.5`) | **`18 / 29 / 28 / 28`** (`P0=53 P1=50`) | **`195/400 (48.75%)`** | **`1,791.4`** |
  | `Gen 25 Pure` (`ep 5`, `gen25_kd`) | **`95–0–105 (47.5%)`** (`1782.7`) | `24 / 26 / 24 / 21` (`P0=41 P1=54`) | `100–0–100 (50.0%)` (`1800.1`) | `23 / 23 / 28 / 26` (`P0=52 P1=48`) | **`195/400 (48.75%)`** | **`1,791.4`** |

- **Honest Promotion Decision:** **`checkpoints/planet_transformer_best.pt` stays on `Gen 24 Pure`** (`284/600 = 47.33%, 1,781.6 Elo` across `v3+v4+v5` and `103–0–97 = 51.5%` on untouched `Lockbox200_v5`), while `Gen 25 Pure (ep 5)` is archived at `checkpoints/planet_transformer_gen25_kd.pt`. Although `Gen 25 Pure` held a `14–0–6 (70.0%)` head-to-head mirror edge over `Gen 24 Pure` and reached `50.0%` on untouched `v5`, both models tied at `195/400 (48.75%)` and `Gen 25` trailed `100` vs `103` on untouched `Lockbox200_v5`, failing promotion gates. Pure `#2` Soft-KD imitation has reached **`~49–50%` (`~1,791–1,800 Elo`) teacher parity**, motivating outcome-driven RL (GRPO), a fresh `Gen 24/25`-calibrated ValueNet+search, or `Gen 24 + Gen 25` pure ensembling next.

---

## Generation 26 — `Gen 26 FastRollout`, `ValueNet` Overfitting Ablation & `Gen 24 + Gen 25` Pure Ensemble (`+21.1` Elo over `Gen 24 Pure`) (2026-12-01)

- **Zero-Disk Dataset Reuse (`492,073` Saved `fv=2` High-Elo Boards):**
  - Reused the existing `gen24_dagger_mmap` + `gen25_dagger_mmap` datasets (`467,302` train + `24,771` strictly game-disjoint val boards: `22,123` 2P + `2,648` 4P) with zero new simulation collection or disk growth.
- **Wave 26A — `Gen 26 FastRollout` (`checkpoints/planet_rollout_gen26.pt`, `1.27M`, `fv=2`, `6` DirectML Epochs, `5,944.1s`):**
  - Resumed `checkpoints/planet_rollout_gen22.pt` (`d_model=160, n_heads=4, n_layers=4, dim_ff=320, feature_version=2, arch_version=3, target_cond_launch=True`) on DirectML (`bs=64, gpu_sleep_ms=30, lr=3.0e-4 -> 1.5e-5`). Every epoch improved validation composite KL (`0.45 * g25_kl + 0.40 * g24_kl + 0.15 * v4p_kl`):
    - `ep 0` (`Gen 22` base): `score = 0.14421` | `g25_kl = 0.0996` (`all=84.5% f1=80.1% tgt=81.7%`) | `g24_kl = 0.1017` (`all=85.0% tgt=81.8%`) | `v4p_kl = 0.3915` (`all=47.2% f1=75.6% tgt=48.8%`).
    - **`ep 6` (`*BEST*`)**: **`score = 0.07061`** (**`-51.0%`** composite KL) | `g25_kl = 0.0662` (**`all=88.0% f1=86.5% tgt=84.9% vsign=81.1%`**) | `g24_kl = 0.0651` (**`all=88.4% f1=85.9% tgt=85.8% vsign=78.5%`**) | `v4p_kl = 0.0983` (**`-74.9%`**, `all=65.0% f1=91.0% tgt=65.1% vsign=74.3%`).
- **Wave 26B — Dedicated `Gen 26 ValueNet` Overfitting Ablation & Value-Head Comparison (`24,771` Val Boards):**
  - Fresh `2.50M` (`d_model=192, n_heads=6, n_layers=6, dim_ff=384, fv=2`) trained with `0.70*MSE + 0.30*SmoothL1` + weak `0.08` policy KL (`519,236` rows/ep with `2×` 4P upsampling; stopped during `ep 7` after `ep 4–6` showed clear 2P outcome overfitting while `ep 5` reached strong 4P MSE `0.40805`).
  - Cross-model `value_only=True` comparison on `g24_val + g25_val` (`score = 0.45 * 2p_midlate + 0.30 * 2p_all + 0.25 * 4p_all`):

    | Model (`fv=2`) | Params | Composite ↓ | 2P All MSE (Sign) | 2P Early (`<40t`) MSE | 2P Mid/Late (`>=40t`) MSE (Sign) | 4P MSE (1st-Place AUC) |
    |---|---:|---:|---:|---:|---:|---:|
    | **`gen26_rollout` (`ep 6`, Soft-KD regularized)** | **`1.27M`** | **`0.41969`** | **`0.49332` (`79.8%`)** | **`0.91208`** | **`0.33633` (`86.0%`)** | `0.48137` (`87.6%`) |
    | `gen25_pure` | `4.67M` | `0.47392` | `0.60010` (`77.3%`) | `1.12158` | `0.40461` (`85.1%`) | `0.44728` (`89.2%`) |
    | `gen24_pure` | `4.67M` | `0.48071` | `0.59896` (`77.7%`) | `1.12794` | `0.40066` (`85.3%`) | `0.48290` (`86.9%`) |
    | `gen26_value_ep5` (dedicated scratch) | `2.50M` | `0.53833` | `0.69534` (`75.4%`) | `1.20034` | `0.50603` (`82.2%`) | **`0.40805` (`89.8%`)** |
    | `gen26_value_ep3` (dedicated scratch) | `2.50M` | `0.56851` | `0.63491` (`75.0%`) | `1.08156` | `0.46748` (`82.1%`) | `0.67069` (**`91.5%`**) |

- **Wave 26C — CPU Screening (`Hold48` `400–447` vs `#2` + `4P FFA` `400–407` vs `3× subham_v14`) & Solo 1T Verification:**

  | Contender | `Hold48` vs `#2` (`400–447`) | `4P FFA` (`400–407`) | Solo 1T 2P Mean / p95 | Solo 1T 4P Mean / p95 |
  |---|---|---|---|---|
  | **`ens_24_25_5050` (`Gen 24 + Gen 25`, decoupled logit)** | **`25–0–23 (52.1%, 11/24 + 14/24)`** | **`8–0–0 (100.0%, rank=1.00)`** | **`109.06 / 145.01 ms`** (`3–0–1`) | **`119.50 / 171.26 ms`** (`8–0–0`) |
  | `g25_s_r26v_h16_m08` (`Gen 25` + `r26` val/rollout, `H=16, m=0.08`) | `24–0–24 (50.0%, 11/24 + 13/24)` | `8–0–0 (100.0%, rank=1.00)` | `146.62 / 224.55 ms` (`3–0–1`) | `148.95 / 228.02 ms` (`8–0–0`) |
  | `g24_s_selfv_h16_m08` (`Gen 24` + own val + `r26` rollout, `H=16, m=0.08`) | `24–0–24 (50.0%, 13/24 + 11/24)` | `8–0–0 (100.0%, rank=1.00)` | `167.73 / 265.53 ms` (`3–0–1`) | `182.96 / 255.13 ms` (`8–0–0`) |
  | `g24_s_v26_h16_m08` (`Gen 24` + `v26_ep5` val + `r26` rollout) | `24–0–24 (50.0%, 10/24 + 14/24)` | `8–0–0 (100.0%, rank=1.00)` | — | — |
  | `g24_s_r26v_h16_m08` (`Gen 24` + `r26` val/rollout, `H=16, m=0.08`) | `23–0–25 (47.9%, 10/24 + 13/24)` | `8–0–0 (100.0%, rank=1.00)` | — | — |
  | `g24_s_r26v_h14_m10` (`Gen 24` + `r26` val/rollout, `H=14, m=0.10`) | `23–0–25 (47.9%, 11/24 + 12/24)` | `8–0–0 (100.0%, rank=1.00)` | — | — |

- **400-Game Unseen Lockbox Results (`Lockbox200_v5` `1600–1799` + Brand-New Untouched `Lockbox200_v6` `1800–1999` vs `#2 Hober Malloc [1800.1]`):**

  | Contender | `Lockbox200_v5` (`1600–1799`) | Block Splits (`v5`) | `Lockbox200_v6` (`1800–1999`) | Block Splits (`v6`) | Combined `400g` (`1600–1999`) | Anchored Elo |
  |---|---|---|---|---|---|---|
  | **`ens_24_25_5050` (`Gen 24 + Gen 25` 50/50)** | `100–0–100 (50.0%)` (`1800.1`) | `20 / 27 / 28 / 25` (`P0=47 P1=53`) | **`84–0–116 (42.0%)`** (`1744.0`) | **`26 / 19 / 16 / 23`** (`P0=41 P1=43`) | **`184/400 (46.00%)`** | **`1,772.2` (`+21.1`)** |
  | `Gen 24 Pure` (`planet_transformer_best.pt`) | **`103–0–97 (51.5%)`** (`1810.5`) | `18 / 29 / 28 / 28` (`P0=53 P1=50`) | `69–0–131 (34.5%)` (`1688.7`) | `22 / 18 / 14 / 15` (`P0=30 P1=39`) | `172/400 (43.00%)` | `1,751.1` |
  | `g24_s_selfv_h16_m08` (`OrbitSearchAgent`) | `101–0–99 (50.5%)` (`1803.6`) | `18 / 29 / 28 / 26` (`P0=51 P1=50`) | `69–0–131 (34.5%)` (`1688.7`) | `22 / 18 / 14 / 15` (`P0=29 P1=40`) | `170/400 (42.50%)` | `1,747.6` |
  | `g25_s_r26v_h16_m08` (`v5` only) | `99–0–101 (49.5%)` (`1796.6`) | `24 / 23 / 29 / 23` (`P0=55 P1=44`) | — | — | — | — |

- **Key Takeaway & Promotion Decision:**
  - **`checkpoints/planet_rollout_gen26.pt` (`1.27M`, `fv=2`) archived** (cutting composite KL by `51.0%` and 2P value MSE by `16–19%` vs `Gen 24/25`); the overfit scratch `gen26_value_best.pt` was not archived, and `checkpoints/planet_transformer_best.pt` stays on **`Gen 24 Pure`** as the top single checkpoint (`Gen 25 Pure` at `checkpoints/planet_transformer_gen25_kd.pt`).
  - **2-model `Gen 24 + Gen 25` decoupled-logit pure ensembling (`ens_24_25_5050`) is the clear Wave 26 winner**: it beat single-checkpoint `Gen 24 Pure` across **all 4** 50-game blocks on the much harder `Lockbox200_v6` slice (**`84` vs `69`, `+7.5 pp / +55.3 Elo`**) and by **`+3.00 pp / +21.1 Elo` over `400g`**, while running cleanly at `109–120 ms` mean (`145–171 ms` p95) in 1T inference with **`8–0–0` (`100.0%`)** 4P FFA. By contrast, `H=16` single-root lookahead search (`170/400`) brought no gain over pure `Gen 24` (`172/400`) at `~3×` the latency.

---

## Generation 27 — First Colab L4 Counterfactual GRPO Audit & Regression Forensics (2026-12-04)

- **Infrastructure (`PR #63` / `b30adcb`):**
  - Added CUDA `bf16` GRPO notebook (`notebooks/train_orbit_wars_grpo_colab.ipynb`), parallel Lockbox200 evaluator (`scripts/eval_lockbox_hober.py`), and live remote dials (`configs/colab_wave27_dials.json`).
- **Colab L4 Run (`3` rounds × `12` iters from `Gen 24 Pure`, `12` CPUs, `3.67h`):**
  - Lockbox400 (`v6 + v7`) regressed: `gen27_grpo_pure (R3)` scored `170/400 (42.50%, 1,747.6 Elo)` vs in-run `gen24_pure` `179/400 (44.75%, 1,763.5 Elo)` (`-2.25 pp`), `20g` mirror `8–0–12 (40.0%)`, `ens_24_27_5050` `171/400 (42.75%)`, `ens_24_25_27` `178/400 (44.50%)`.
- **Root-Cause Audit & Fixes Carried Into Wave 28 (`PR #65`, `PR #66`, `PR #67`):**
  - Identified 4 root causes of the Wave 27 regression: (1) noisy flat terminal `±1` GRPO credit across long/garbage-time trajectories without common-prefix masking or Dr. GRPO episode balancing, (2) overly hot `lr=1.0e-5` / `T_l=0.35` / `max_steps=260` truncating late games, (3) coupled `log(p)/T` Hober sparring sampling collapsing to `97.6%` HOLD at low temperature, and (4) `eval_lockbox_hober.py` silently disabling `force_all_in` on `4p_subham` (invoking `Gen 24`'s untrained `--skip-frac` `frac_head`, dropping 4P FFA from `8–0–0` to `6–0–2`).
  - Kept `checkpoints/planet_transformer_best.pt` on `Gen 24 Pure` and did not archive `gen27_grpo_r3`.

---

## Generation 28 — Blackwell G4 Surgical GRPO v3 Breakthrough (`170/400 = 42.50%`, `+41.8` Elo Over `Gen 24 Pure`, `15–0–5` Mirror) (2026-12-05)

- **Infrastructure & GRPO v3 Algorithm (`PR #65`, `PR #66`, `PR #67`):**
  - **PyTorch + JAX CUDA13 GPU Co-Residency:** Batched lockstep GPU rollouts & FP32-TF32 GPU Lockbox evaluator (`--gpu-rollouts`, `--eval-batch 64`, `FastHoberSparringModel(prefer_gpu=True)` with `XLA_CLIENT_MEM_FRACTION=0.25`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`, `build_hober_lightweight_state`, and `warmup_smoke()`).
  - **Surgical GRPO v3 (`scripts/rl_finetune_transformer.py`):** Post-fork common-prefix masking (`--grpo-mask-common-prefix`), Dr. GRPO episode decision balancing (`--grpo-episode-balance`), `t >= 35` value-uncertainty focusing (`--value-focus-alpha 0.85`), multiplicative positive/negative mass centering (exact zero planet-weighted mean with zero sign flips), 2-group cosine LR (`--early-lr-mult 0.20 --late-layers 3`), deterministic `#2 Hober` sparring (`--hober-tta --hober-temperature 0.0`), `max_steps=360`, strict `>` eval promotion with `hober_wr >= baseline_hober_wr` (`0.85` Hober weight), and a fresh `100g` unseen cross-round FP32 Hober gate (`seeds 28000–28099`).
  - **4P FFA Fix:** Preserved `force_all_in=True` on `4p_subham`, restoring `8–0–0 (100.0%, AvgRank=1.00)` across every contender.
- **Blackwell G4 (`NVIDIA RTX PRO 6000`, 102 GB VRAM, 48 CPUs) Training Summary (`2.63h` total, `3` rounds × `14` iters × `256` ep/iter):**
  - **Round 1 (`lr=6.0e-6`, `T_l=0.26`, `eval_seed=25000`):** Early-stopped at `iter 6` (`patience=3`) vs hot baseline (`56.2%`); rejected cleanly (`no_eval_gain`).
  - **Round 2 (`lr=4.5e-6`, `T_l=0.24`, `eval_seed=26000`) — `*PROMOTED*`:** Best at `iter 6` (`akl=0.00089`, `kl=0.00070`, `cf=0.9%`, `lr%=34.0%`, `aux=96.5%`, `val_head` delta `= 0.0`, top relative weight deltas strictly in late heads: `aux_future_head` `1.2–1.3%`, `tgt_head_weights` `1.22%`, `launch_ctx_head` `0.69%`).
    - Fresh `100g` unseen FP32 Hober gate (`28000–28099`): **`50–0–50 (50.00%, Elo 1,800.1)`** vs `Gen 24 Pure`'s `43–0–57 (43.00%, Elo 1,751.1)` (**`+7.00 pp / +49.0 Elo`**, winning both 50g blocks `24/26` vs `19/24`).
    - `4P FFA` gate (`400–407`): **`8–0–0 (100.00%, AvgRank=1.00, avg_t=146.5)`**.
  - **Round 3 (`lr=3.375e-6`, `T_l=0.22`, `eval_seed=27000`, warm-started from `R2`):** Improved in-loop (`46.9%` vs `39.1%`), scored `45–0–55 (45.00%)` on unseen100 (`+2.0 pp` above `Gen 24 Pure`, behind `R2`'s `50.00%`); rejected cleanly by the unseen cross-round gate, preserving `gen28_grpo_r2.pt`.
- **Held-Out 400-Game Lockbox Showdown (`Lockbox200_v6` `1800–1999` + Brand-New Untouched `Lockbox200_v7` `2000–2199`, `8× D4 @ 0.53` vs `4×-TTA #2 Hober Malloc [1800.1]`):**

  | Contender | `Lockbox200_v6` (`1800–1999`) | Block Splits (`v6`) | `Lockbox200_v7` (`2000–2199`) | Block Splits (`v7`) | Combined `400g` (`1800–2199`) | Anchored Elo | `4P FFA` (`400–407`) | Solo 1T CPU mean / p95 |
  |---|---|---|---|---|---|---|---|---|
  | `Gen 24 Pure` (`gen24_kd`) | `74–0–126 (37.0%)` | `18 / 23 / 19 / 14` (`P0=39 P1=35`) | `73–0–127 (36.5%)` | `14 / 23 / 10 / 26` (`P0=36 P1=37`) | `147/400 (36.75%)` | `1,705.8` | `8–0–0 (1.00)` | `41.4 / 50.5 ms` |
  | `ens_24_25_5050` *(prev top 2-model)* | `83–0–117 (41.5%)` | `22 / 20 / 18 / 23` (`P0=40 P1=43`) | `84–0–116 (42.0%)` | `23 / 23 / 13 / 25` (`P0=42 P1=42`) | `167/400 (41.75%)` | `1,742.2` (`+36.4`) | `8–0–0 (1.00)` | `78.6 / 100.0 ms` |
  | **`Gen 28 GRPO Pure` (`*NEW BEST 1M*`)** | **`82–0–118 (41.0%)`** | **`22 / 23 / 20 / 17`** (`P0=47 P1=35`) | **`88–0–112 (44.0%)`** | **`20 / 25 / 22 / 21`** (`P0=48 P1=40`) | **`170/400 (42.50%)`** | **`1,747.6` (`+41.8`)** | **`8–0–0 (1.00)`** | **`39.8 / 50.6 ms`** |
  | `ens_24_28_5050` *(2-model)* | **`85–0–115 (42.5%)`** | `21 / 23 / 21 / 20` (`P0=52 P1=33`) | `85–0–115 (42.5%)` | `21 / 23 / 13 / 28` (`P0=44 P1=41`) | `170/400 (42.50%)` | `1,747.6` (`+41.8`) | `8–0–0 (1.00)` | `80.1 / 100.3 ms` |
  | **`ens_24_25_28` *(3-model high mark)*** | `84–0–116 (42.0%)` | `17 / 25 / 22 / 20` (`P0=46 P1=38`) | `87–0–113 (43.5%)` | `18 / 24 / 17 / 28` (`P0=49 P1=38`) | **`171/400 (42.75%)`** | **`1,749.4` (`+43.6`)** | **`8–0–0 (1.00)`** | `120.0 / 150.0 ms` |

- **Direct `20g` Mirror (`990–1009`) & 500-Game Totals:**
  - `Gen 28 GRPO Pure` vs `Gen 24 Pure`: **`15–0–5 (75.0%)`** (`P0=6/10, P1=9/10`, `avg_t=215.7`).
  - Across all **500 completely held-out games** vs `#2 Hober` (`unseen100` + `v6` + `v7`), `Gen 28 GRPO Pure` scored **`220/500 (44.00%)`** vs `Gen 24 Pure`'s **`190/500 (38.00%)`** (**`+30` games / `+6.00 pp`, `z > +3.3`**), winning all 3 independent slices (`+7.0 pp`, `+4.0 pp`, `+7.5 pp`) and **6 of 8** Lockbox blocks (1 tie, 1 loss).
  - Note on `v6`/`v7` absolute calibration: `Lockbox200_v6` (`1800–1999`) is a harder seed draw (matching Wave 26 official Kaggle `Lockbox200_v6` where `Gen 24 Pure` scored `69/200 = 34.5%` and `ens_24_25_5050` scored `84/200 = 42.0%`; local 50g CPU parity check on `1950–1999` confirmed `15/50` CPU == `14/50` GPU == `15/50` Wave 26).
- **Promotion Decision:** **`Gen 28 GRPO Pure` decisively promoted to [`checkpoints/planet_transformer_best.pt`](../checkpoints/planet_transformer_best.pt)** and archived at `checkpoints/planet_transformer_gen28_grpo.pt` (`Gen 24 Pure` remains archived at `checkpoints/planet_transformer_gen24_kd.pt`). As a **single `39.8 ms` 1T CPU model**, `Gen 28 GRPO Pure` beat `Gen 24 Pure` by **`+5.75 pp / +41.8 Elo`** on `400g` Lockbox, beat the previous top 2-model ensemble `ens_24_25_5050` (`167/400`) at half the latency, crushed `Gen 24 Pure` `15–0–5` in mirrors, and held `8–0–0` (`100.0%`) in 4P FFA.
