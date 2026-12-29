# datafarm-single-agent-loop: instructions for Codex (Single-Agent Loop Harness)

This repository is the simulation-native, **Codex Single-Agent Loop** architecture derived from
`datafarm-lite` (MIT, upstream PyRUA-DataFarm `d788388`). It takes a YAML task request (or
natural-language sentence), builds and qualifies the scene in simulation, compiles an
independently frozen Judge, authors and verifies an Expert policy, runs bounded episode
collection and observation quality checks, and exports action-labelled HDF5 episodes.

It takes no real calibration episode and renders no video-model observations: its output is
**synthetic simulation data** (never reported as real-ready data). The Isaac simulation line runs
on **Isaac Lab 3.0 + PhysX** (`isaaclab_physx` / `PhysxCfg` + Isaac RTX), alongside the portable
`mujoco_native` backend.

## Architecture: Codex IS the Single-Agent Loop Harness

- **Main Single-Agent Loop (`datafarm loop`)**: One Codex session (`codex exec` / `codex exec resume`)
  drives the end-to-end simulation lifecycle inside `<work>/workspace/`.
- **Deterministic Stage CLIs (`datafarm stage <name>`)**: All deterministic simulation, planning,
  grounding, rollout, observation-quality, and HDF5 export steps are invoked directly by Codex via
  `datafarm stage ...` (or `tools/*.py`).
- **Host-Launched Isolated Subagent Gates (`datafarm gate <name>`)**: There are **no `dev_only`
  shortcuts**. Every zero-trust or independent-verification boundary is executed by the **host**,
  which spawns fresh, zero-history, read-only isolated Codex subagents with strictly disjoint
  session identities recorded in `.runtime/identities.json`:
  - `datafarm gate scene-visual`: independent `scene-visual-reviewer` subagent on rendered PNGs.
  - `datafarm gate judge-build`: independent `judge_author` + `judge_reviewer` subagents; seals
    `judge.py` and `freeze.json` inside host-private `.host/judge/` and returns ONLY the public
    `TaskContract` and `freeze_sha256`.
  - `datafarm gate eval-holdout`: host-private evaluation on `.host/holdout-seeds.json` using the
    frozen Judge; returns ONLY a seed-leak-checked summary.
  - `datafarm gate independent-review`: independent `task-verifier` subagent writing
    `.runtime/reviews/<id>/completion.json`.

## Authority and instruction loading

1. Read `prompts/instructions/instruction-layers.md`, `authority-and-scope.md`, and `mode-and-style-contract.md`.
2. Read `prompts/roles/single-agent-loop.md` and load stage skills from `.agents/skills/` listed in
   `configs/agent-instructions.json`.
3. Use `python tools/pipeline_agent.py context --role single-agent-loop --output /tmp/datafarm-context`
   for a fully expanded, hash-recorded context.
4. The user's current instructions take priority. Ask only for genuinely missing intent,
   inaccessible inputs/resources, or permissions after inspecting what is available.

## Invariants

- General rules/skills/roles are first-layer source. A task's adapter, brief, judge spec, scene,
  configs, and reports are second-layer OUTPUTS. Outputs of other tasks are never global rules.
- The producer must not self-certify success. Task-contract review, Judge compilation/freeze,
  scene visual review, holdout evaluation, and delivery review must go through `datafarm gate ...`
  with host-verified disjoint session identities.
- Keep all attempts, failures, provider IDs, seeds, budgets, and code/prompt/input SHA-256 hashes.
  Never alter raw actions/images/metrics to pass a gate.
- Protect credentials, `.host/` holdout seeds, and frozen Judge bundles. Never log keys or put
  secrets in argv.
- Runtime reads only explicit instructions and scoped experience. Keep new task outputs under
  the run workspace.

Engineering: install with `pip install -e '.[dev,workflow]'`, then run `make test lint audit`.
Report implementation, CPU tests, real runs, and unknowns separately.
