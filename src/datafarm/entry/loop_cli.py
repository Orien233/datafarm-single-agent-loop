"""Unified CLI composition root for the Codex Single-Agent Loop, Host Subagent Gates, and Stages.

Provides:
- ``datafarm loop {prepare, run, status}``: thin host supervisor over ONE Codex session.
- ``datafarm gate {scene-visual, judge-build, eval-holdout, independent-review}``:
  host-launched isolated zero-history Codex subagents and host-private holdout gates.
- ``datafarm stage <name> [args...]``: delegates directly to authoritative simulation-native
  stage entrypoints without duplicating stage logic.
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Sequence

from datafarm.kernel.io import read_json
from datafarm.orchestration.codex_loop import PURPOSES, prepare_loop, run_codex_loop, status_loop
from datafarm.orchestration.subagent_gate import (
    run_holdout_eval_gate,
    run_independent_review_gate,
    run_judge_build_gate,
    run_scene_visual_gate,
)


STAGE_MODULES: dict[str, str] = {
    "request-draft": "datafarm.entry.request_cli",
    "scene-author": "datafarm.entry.scene_author_cli",
    "task-plan": "datafarm.entry.task_plan",
    "grounding": "datafarm.entry.phase35_grounding",
    "phase35": "datafarm.entry.phase35",
    "expert-harness": "datafarm.entry.expert_cli",
    "scene-job": "datafarm.entry.scene_job",
    "judge": "datafarm.entry.judge_cli",
    "observation-quality": "datafarm.entry.observation_quality_cli",
    "episode-export": "datafarm.entry.episode_export",
    "runs": "datafarm.entry.runs_cli",
}


def add_parsers(subparsers: argparse._SubParsersAction) -> None:
    # --- datafarm loop ---
    loop_parser = subparsers.add_parser(
        "loop",
        help="prepare, run/resume, or inspect the Codex Single-Agent Loop workspace",
    )
    loop_sub = loop_parser.add_subparsers(dest="loop_command", required=True)

    prep = loop_sub.add_parser("prepare", help="prepare a clean Codex Single-Agent Loop workspace")
    prep.add_argument("--work", type=Path, required=True)
    src = prep.add_mutually_exclusive_group(required=True)
    src.add_argument("--request", type=Path, help="task request YAML (seeds.holdout is stripped into .host/)")
    src.add_argument("--sentence", help="natural-language task sentence")
    prep.add_argument("--purpose", choices=PURPOSES, default="develop")
    prep.add_argument("--target-count", type=int, default=1)

    run = loop_sub.add_parser("run", help="run or resume Codex as the Single-Agent Loop harness")
    run.add_argument("--work", type=Path, required=True)
    run.add_argument("--codex-config", type=Path, default=None, help="JSON config for codex exec")
    run.add_argument("--max-sessions", type=int, default=8)
    run.add_argument("--approve-model", action="store_true")

    stat = loop_sub.add_parser("status", help="inspect Codex loop state, identities, and host gate receipts")
    stat.add_argument("--work", type=Path, required=True)

    # --- datafarm gate ---
    gate_parser = subparsers.add_parser(
        "gate",
        help="invoke host-launched isolated Codex subagents or host-private verification gates",
    )
    gate_sub = gate_parser.add_subparsers(dest="gate_command", required=True)

    gv = gate_sub.add_parser("scene-visual", help="host-launched isolated scene-visual-reviewer subagent")
    gv.add_argument("--work", type=Path, required=True)
    gv.add_argument("--gate-id", required=True)
    gv.add_argument("--request", type=Path, required=True)
    gv.add_argument("--scene-summary", type=Path, required=True)
    gv.add_argument("--view", action="append", required=True, metavar="NAME=PATH",
                    help="rendered view snapshot binding, e.g. overhead=/path/overhead.png")
    gv.add_argument("--codex-config", type=Path, required=True)

    gj = gate_sub.add_parser("judge-build", help="host-launched isolated judge_author + judge_reviewer freeze")
    gj.add_argument("--work", type=Path, required=True)
    gj.add_argument("--gate-id", required=True)
    gj.add_argument("--task", type=Path, required=True)
    gj.add_argument("--scene", type=Path, required=True)
    gj.add_argument("--observations", type=Path, required=True)
    gj.add_argument("--cases", type=Path, required=True)
    gj.add_argument("--provider-config", type=Path, required=True)
    gj.add_argument("--approve-model", action="store_true")

    gh = gate_sub.add_parser("eval-holdout", help="host-private holdout evaluation returning safe summary only")
    gh.add_argument("--work", type=Path, required=True)
    gh.add_argument("--gate-id", required=True)
    gh.add_argument("--round-dir", type=Path, required=True)

    gr = gate_sub.add_parser("independent-review", help="host-launched isolated task-verifier delivery review")
    gr.add_argument("--work", type=Path, required=True)
    gr.add_argument("--review-id", required=True)
    gr.add_argument("--subjects", type=Path, required=True, help="JSON list of {path, sha256} subject refs")
    gr.add_argument("--instructions", required=True)
    gr.add_argument("--codex-config", type=Path, required=True)

    # --- datafarm stage ---
    stage_parser = subparsers.add_parser(
        "stage",
        help="delegate directly to an authoritative simulation-native stage CLI",
    )
    stage_parser.add_argument("stage_name", choices=sorted(STAGE_MODULES))
    stage_parser.add_argument("stage_args", nargs=argparse.REMAINDER)


def handle_loop(args: argparse.Namespace) -> int:
    if args.loop_command == "prepare":
        result = prepare_loop(
            args.work,
            purpose=args.purpose,
            request_path=args.request,
            sentence=args.sentence,
            target_count=args.target_count,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    if args.loop_command == "run":
        codex_cfg = read_json(args.codex_config) if args.codex_config else None
        result = run_codex_loop(
            args.work,
            codex_config=codex_cfg,
            max_sessions=args.max_sessions,
            approve_model=args.approve_model,
        )
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        if result.status == "completed":
            return 0
        if result.status in ("needs-input", "needs-approval"):
            return 75 if result.status == "needs-input" else 2
        return 1
    if args.loop_command == "status":
        print(json.dumps(status_loop(args.work), indent=2, ensure_ascii=False))
        return 0
    raise AssertionError(args.loop_command)


def handle_gate(args: argparse.Namespace) -> int:
    if args.gate_command == "scene-visual":
        import yaml
        req_view = yaml.safe_load(args.request.read_text(encoding="utf-8")) or {}
        if isinstance(req_view, dict) and isinstance(req_view.get("seeds"), dict):
            req_view["seeds"].pop("holdout", None)
        views: dict[str, Path] = {}
        for item in args.view:
            if "=" not in item:
                raise ValueError(f"--view must be NAME=PATH (got {item!r})")
            name, raw_path = item.split("=", 1)
            views[name.strip()] = Path(raw_path.strip())
        receipt = run_scene_visual_gate(
            args.work,
            gate_id=args.gate_id,
            request_view=req_view,
            scene_summary=read_json(args.scene_summary),
            view_paths=views,
            codex_config=read_json(args.codex_config),
        )
        print(json.dumps(receipt.to_dict(), indent=2, ensure_ascii=False))
        return 0 if receipt.ok else 1

    if args.gate_command == "judge-build":
        if not args.approve_model:
            raise ValueError("judge-build requires explicit --approve-model")
        from datafarm.judge.compiler import JudgeCompiler
        from datafarm.judge.provider import JudgeCodexProvider

        provider_cfg = read_json(args.provider_config)

        def _build(build_dir: Path, bundle_dir: Path) -> dict:
            compiler = JudgeCompiler(JudgeCodexProvider(provider_cfg))
            out = compiler.build(
                task=read_json(args.task),
                scene=read_json(args.scene),
                observations=read_json(args.observations),
                cases=read_json(args.cases),
                work_dir=build_dir,
                bundle_dir=bundle_dir,
            )
            return {
                "ok": bool(out.get("frozen") or out.get("freeze_sha256")),
                "freeze_sha256": out.get("freeze_sha256"),
                "task_contract": out.get("task_contract") or {},
                "author_session_id": out.get("author_session_id"),
                "reviewer_session_id": out.get("reviewer_session_id"),
                "ready_for_cap": bool(out.get("ready_for_cap", True)),
            }

        receipt = run_judge_build_gate(args.work, gate_id=args.gate_id, build_fn=_build)
        print(json.dumps(receipt.to_dict(), indent=2, ensure_ascii=False))
        return 0 if receipt.ok else 1

    if args.gate_command == "eval-holdout":
        from datafarm.expert.handoff import agent_safe_holdout_summary
        from datafarm.expert.holdout import evaluate_holdout
        from datafarm.expert.layout import RoundPaths
        from datafarm.expert.round import load_round_adapter

        paths = RoundPaths(args.round_dir)
        adapter = load_round_adapter(paths)
        holdout_path = Path(args.work).resolve() / ".host" / "holdout-seeds.json"
        forbidden = read_json(holdout_path).get("seeds", []) if holdout_path.is_file() else []

        def _eval(_exec_dir: Path) -> dict:
            raw = evaluate_holdout(paths, adapter)
            summary = agent_safe_holdout_summary(raw)
            return {"ok": bool(summary.get("passed", 0) > 0), **summary}

        receipt = run_holdout_eval_gate(
            args.work,
            gate_id=args.gate_id,
            eval_fn=_eval,
            forbidden_seeds=forbidden,
        )
        print(json.dumps(receipt.to_dict(), indent=2, ensure_ascii=False))
        return 0 if receipt.ok else 1

    if args.gate_command == "independent-review":
        receipt = run_independent_review_gate(
            args.work,
            review_id=args.review_id,
            subjects=read_json(args.subjects),
            instructions=args.instructions,
            codex_config=read_json(args.codex_config),
        )
        print(json.dumps(receipt.to_dict(), indent=2, ensure_ascii=False))
        return 0 if receipt.ok else 1

    raise AssertionError(args.gate_command)


def handle_stage(args: argparse.Namespace) -> int:
    module = importlib.import_module(STAGE_MODULES[args.stage_name])
    forward = list(args.stage_args)
    if forward and forward[0] == "--":
        forward = forward[1:]
    return int(module.main(forward))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="datafarm-loop")
    subparsers = parser.add_subparsers(dest="command", required=True)
    add_parsers(subparsers)
    args = parser.parse_args(argv)
    if args.command == "loop":
        return handle_loop(args)
    if args.command == "gate":
        return handle_gate(args)
    if args.command == "stage":
        return handle_stage(args)
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
