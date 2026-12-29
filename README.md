# DataFarm Single-Agent Loop

A simulation-native robot data factory refactored around **Codex as the Single-Agent Loop Harness**
plus **Host-Launched Isolated Subagent Gates**.

Starting from a [task request in YAML](docs/ir/request.md) or natural-language sentence, a single
Codex session drives scene authoring, task planning, grounding, expert development, episode
collection, observation quality checks, and HDF5 export via deterministic `datafarm` CLI tools —
while the host enforces zero-trust boundaries (frozen Judge compilation, private Holdout
evaluation, scene visual review, and independent delivery review) by spawning fresh, zero-history
isolated Codex subagents.

> This repository is derived from `datafarm-lite` (MIT, based on PyRUA-DataFarm `d788388`).
> Upstream real-episode / video-model / openpi-trainer legacy modules (`h3`, `seedance`,
> `videox_fun`, `sapien_replay`, `usdcraft`, `vendor/trainer`, `training/`, `pipeline_phases`)
> and `dev_only` shortcuts have been pruned.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,workflow]'
datafarm doctor --profile core
```

### Run the Codex Single-Agent Loop

```bash
# 1. Prepare a clean workspace (strips seeds.holdout into host-private .host/holdout-seeds.json)
datafarm loop prepare --work runs/task-1 --request examples/request/plate-drawer-airbot.yaml --purpose full

# 2. Run / resume Codex as the Single-Agent Loop harness (requires explicit --approve-model)
datafarm loop run --work runs/task-1 --approve-model

# 3. Inspect workspace state, session identities, and host gate receipts
datafarm loop status --work runs/task-1
```

### Host-Launched Isolated Subagent Gates

Codex invokes these host gates directly whenever reaching a zero-trust boundary (each launches a
fresh, zero-history, read-only isolated subagent with verified disjoint `session_id`):

- `datafarm gate scene-visual` — isolated `scene-visual-reviewer` subagent on rendered PNGs
- `datafarm gate judge-build` — isolated `judge_author` + `judge_reviewer` subagents; seals Judge in `.host/judge/` and returns only the public `TaskContract` + `freeze_sha256`
- `datafarm gate eval-holdout` — host-private evaluation on `.host/holdout-seeds.json` returning only a seed-leak-checked summary
- `datafarm gate independent-review` — isolated `task-verifier` subagent writing `.runtime/reviews/<id>/completion.json`

### Simulation Backends

- **Isaac Lab 3.0 (PhysX)**: primary Isaac simulation backend (`isaaclab_physx` / `PhysxCfg`,
  PhysX contact reports, `isaaclab.controllers.differential_ik` DLS IK, `PhysxCollisionAPI`
  contact offsets, and Isaac RTX rendering).
- **MuJoCo Native (`mujoco_native`)**: portable CPU/EGL simulation & rendering backend.

### Deterministic Stage CLIs

All simulation-native stages remain directly accessible via `datafarm stage <name> [args...]`:
`request-draft`, `scene-author`, `task-plan`, `grounding`, `phase35`, `expert-harness`,
`scene-job`, `judge`, `observation-quality`, `episode-export`, `runs`.

## Development Checks

```bash
make test
make lint   # standing rules + import-linter (6/6 contracts)
make audit  # instruction-layer cold-context graph audit
```

## Architecture & Docs

- [docs/architecture.md](docs/architecture.md) — layered architecture, Codex single-agent loop, and host subagent gates
- [AGENTS.md](AGENTS.md) — Codex harness instructions and invariants
- [docs/README.md](docs/README.md) — full documentation index
