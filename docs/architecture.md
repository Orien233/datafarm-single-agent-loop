# Architecture: Codex Single-Agent Loop + Host-Launched Isolated Subagents

DataFarm Single-Agent Loop generates independently verified, action-labelled robot episodes in
simulation from a YAML task request (or natural-language sentence).

## Core Design: Codex IS the Harness

Instead of maintaining a bespoke Python LLM tool-calling engine or multiple competing stage
orchestrators, **Codex itself (`codex exec` / `codex exec resume`) is the Single-Agent Loop
harness**, supervised by a thin host controller (`src/datafarm/orchestration/codex_loop.py`).

```text
User (request.yaml / sentence / --purpose develop|collect|full)
  │
  ▼
datafarm loop prepare / run   (orchestration/codex_loop.py, entry/loop_cli.py)
  │  • Exclusive cross-platform lock (.runtime/.loop.lock via kernel/file_lock.py)
  │  • Strips seeds.holdout into host-private .host/holdout-seeds.json (0600)
  │  • Supervises ONE Codex session in <work>/workspace/
  │  • Host completion gate rejects premature status="complete"
  ▼
Codex Single-Agent Loop (native tool use, file editing, debugging, context management)
  ├── Deterministic Host CLI Stages (`datafarm stage ...`):
  │     request-draft -> scene-author / scene_assemble -> task-plan -> grounding
  │     -> expert-harness / scene-job -> observation-quality -> episode-export
  └── Host-Launched Isolated Subagent Gates (`datafarm gate ...`, zero shared history):
        • scene-visual:       fresh isolated `scene-visual-reviewer` subagent
        • judge-build:        fresh isolated `judge_author` + `judge_reviewer` -> seals `.host/judge/`
        • eval-holdout:       host-private frozen Judge over `.host/holdout-seeds.json` (seed-leak checked)
        • independent-review: fresh isolated `task-verifier` -> `.runtime/reviews/<id>/completion.json`
```

## Zero-Trust Boundaries & No `dev_only` Shortcuts

`dev_only` / `complete_dev` / `dev_completed` bypasses are removed. Every zero-trust boundary is
enforced on the host:

| Boundary | Host Mechanism | Isolation Guarantee |
|---|---|---|
| **Scene Visual Gate** | `datafarm gate scene-visual` | Fresh read-only subagent; disjoint `session_id` in `.runtime/identities.json` |
| **Judge Build & Freeze** | `datafarm gate judge-build` | Separate `judge_author` and `judge_reviewer` sessions; `judge.py` sealed in `.host/judge/`; main Codex receives only public `TaskContract` + `freeze_sha256` |
| **Holdout Evaluation** | `datafarm gate eval-holdout` | Private `.host/holdout-seeds.json` evaluated by frozen Judge; `assert_no_seed_leak()` guards the returned aggregate summary |
| **Independent Delivery Review** | `datafarm gate independent-review` | Fresh `task-verifier` subagent with verified disjoint `session_id`; host writes `.runtime/reviews/<id>/completion.json` |
| **Expert Execution** | `expert/audit.py` + `adapters/sandbox/` + `judge/worker.py` | Static AST audit, OS sandbox (`bwrap`/`proot`), isolated `-I -S -B` Judge worker, `ManifestGuard` tamper detection |

## Simulation Backends

- **Isaac Line (PhysX)**: Isaac Lab 3.0 with `isaaclab_physx` (`PhysxCfg` TGS solver,
  `PhysxArticulationCfg`, `PhysxArticulationAPI` / `PhysxCollisionAPI`, `omni.physx` contact
  reports, `isaaclab.controllers.differential_ik` DLS IK) and Isaac RTX rendering.
- **Native MuJoCo Line (`mujoco_native`)**: portable MuJoCo 3.12 simulation and EGL rendering.

## Package Layering (`import-linter` — 6/6 Contracts Kept)

Imports point downward only, enforced by `make lint` (`[tool.importlinter]` in `pyproject.toml`):

```text
entry
  └─▶ orchestration   (codex_loop, subagent_gate, driver, runtime, batch, cost_budget, progress, task_wait)
        └─▶ adapters  (agent_harness/codex, llm, sandbox, sim, export, assets, inputs, process, fakes)
              └─▶ business siblings (expert : evolution : simulation : ledger : cap : scene : judge)
                    └─▶ render (delivery, episode_binding, image_transforms, native_online_capture, terminal_capture)
                          └─▶ task (capabilities, contract, observation_quality, planning, request_profile, review_identity, to_task, white_delivery)
                                └─▶ request
                                      └─▶ ir (asset_record, episode_state, execution_outcome, native_expert_ast, render_spec, scene_graph)
                                            └─▶ grounding (quantities)
                                                  └─▶ instructions : config : batch_protocol
                                                        └─▶ kernel (artifacts, binding, file_lock, identifiers, io, schema, store, measurements)
```

Upstream legacy real-episode / video-model / trainer packages (`adapters/render/{h3,seedance}`,
`render/{verify,policy}`, `training`, `adapters/trainer`, `vendor/`, `orchestration/phases`,
`adapters/sim/{sapien_replay,usdcraft}`, `adapters/inputs/lerobot_episode`) have been pruned.
