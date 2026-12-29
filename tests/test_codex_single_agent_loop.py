"""CPU tests for the Codex Single-Agent Loop harness, host-launched isolated subagents,
and removal of dev_only shortcuts.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from datafarm.entry import cli, native_scene_rollout, phase35, phase35_grounding, scene_job
from datafarm.kernel.io import atomic_write_json, read_json, sha256_file
from datafarm.orchestration.codex_loop import prepare_loop, run_codex_loop, status_loop
from datafarm.orchestration.subagent_gate import (
    register_loop_identity,
    run_holdout_eval_gate,
    run_independent_review_gate,
    run_judge_build_gate,
    run_scene_visual_gate,
)


def _sample_request(path: Path) -> Path:
    path.write_text(
        "schema: datafarm.request/1\n"
        "task: pick up red block and place in bin\n"
        "seeds:\n"
        "  dev: [1, 2, 3]\n"
        "  holdout: [91001, 91002]\n",
        encoding="utf-8",
    )
    return path


def test_prepare_loop_strips_holdout_seeds_into_host_private_dir(tmp_path):
    req = _sample_request(tmp_path / "request.yaml")
    work = tmp_path / "run-1"
    info = prepare_loop(work, purpose="full", request_path=req, target_count=2)

    assert info["purpose"] == "full"
    assert info["holdout_seed_count"] == 2
    public_yaml = (work / "workspace" / "request.yaml").read_text(encoding="utf-8")
    assert "91001" not in public_yaml and "91002" not in public_yaml
    private_seeds = read_json(work / ".host" / "holdout-seeds.json")
    assert private_seeds["seeds"] == [91001, 91002]
    assert (work / "workspace" / "AGENTS.md").is_file()
    assert (work / "workspace" / "state.json").is_file()


def test_live_codex_requires_explicit_approve_model(tmp_path):
    req = _sample_request(tmp_path / "request.yaml")
    work = tmp_path / "run-approval"
    prepare_loop(work, purpose="develop", request_path=req)
    result = run_codex_loop(work, approve_model=False)
    assert result.status == "needs-approval"
    assert result.sessions == 0


def test_isolated_subagents_reject_reused_main_loop_session_id(tmp_path):
    req = _sample_request(tmp_path / "request.yaml")
    work = tmp_path / "run-disjoint"
    prepare_loop(work, purpose="full", request_path=req)
    register_loop_identity(work, namespace="main-loop", role="single-agent-loop", session_id="codex-thread-main")
    atomic_write_json(work / ".runtime" / "author.json", {"session_id": "codex-thread-main"})

    view = tmp_path / "overhead.png"
    Image.new("RGB", (8, 8), (12, 34, 56)).save(view)

    # Reusing the main Codex session_id in an isolated visual subagent must fail closed.
    with pytest.raises(ValueError, match="reused"):
        run_scene_visual_gate(
            work,
            gate_id="v1",
            request_view={"task": "pick"},
            scene_summary={"nodes": ["robot", "block"]},
            view_paths={"overhead": view},
            codex_config={"model": "codex-test"},
            runner=lambda **kw: {"session_id": "codex-thread-main", "answer": {"ok": True, "issues": []}},
        )

    # Distinct session_id succeeds and records zero_shared_history.
    receipt = run_scene_visual_gate(
        work,
        gate_id="v2",
        request_view={"task": "pick"},
        scene_summary={"nodes": ["robot", "block"]},
        view_paths={"overhead": view},
        codex_config={"model": "codex-test"},
        runner=lambda **kw: {"session_id": "codex-thread-visual-2", "answer": {"ok": True, "issues": []}},
    )
    assert receipt.ok is True
    assert receipt.session_id == "codex-thread-visual-2"
    assert read_json(Path(receipt.execution_dir) / "execution.json")["zero_shared_history"] is True


def test_judge_build_gate_sanitizes_private_source_and_enforces_author_reviewer_disjointness(tmp_path):
    req = _sample_request(tmp_path / "request.yaml")
    work = tmp_path / "run-judge"
    prepare_loop(work, purpose="develop", request_path=req)

    # Same author/reviewer session ID must be rejected.
    with pytest.raises(ValueError, match="reused|disjoint"):
        run_judge_build_gate(
            work,
            gate_id="j-bad",
            build_fn=lambda bdir, bundledir: {
                "ok": True,
                "freeze_sha256": "a" * 64,
                "author_session_id": "same-sid",
                "reviewer_session_id": "same-sid",
                "task_contract": {"task_version": "v1"},
            },
        )

    # Disjoint sessions succeed and strip any private judge source/code fields.
    receipt = run_judge_build_gate(
        work,
        gate_id="j-ok",
        build_fn=lambda bdir, bundledir: {
            "ok": True,
            "freeze_sha256": "b" * 64,
            "author_session_id": "judge-author-sid-1",
            "reviewer_session_id": "judge-reviewer-sid-1",
            "task_contract": {
                "task_version": "v1",
                "criteria": ["block_in_bin"],
                "judge_source": "SECRET_DEF_EVALUATE()",
                "judge_code": "SECRET_CODE",
            },
        },
    )
    assert receipt.ok is True
    assert receipt.summary["private_bundle_sealed"] is True
    assert "judge_source" not in receipt.summary["task_contract"]
    assert "judge_code" not in receipt.summary["task_contract"]
    assert receipt.summary["task_contract"]["criteria"] == ["block_in_bin"]


def test_holdout_gate_blocks_seed_leak_and_returns_safe_summary(tmp_path):
    req = _sample_request(tmp_path / "request.yaml")
    work = tmp_path / "run-holdout"
    prepare_loop(work, purpose="develop", request_path=req)

    with pytest.raises(Exception):
        run_holdout_eval_gate(
            work,
            gate_id="h-leak",
            eval_fn=lambda _d: {"ok": True, "passed": 1, "leaked": "failed on seed 91001"},
            forbidden_seeds=[91001, 91002],
        )

    receipt = run_holdout_eval_gate(
        work,
        gate_id="h-safe",
        eval_fn=lambda _d: {"ok": True, "passed": 2, "scored": 2, "pass_rate": 1.0},
        forbidden_seeds=[91001, 91002],
    )
    assert receipt.ok is True
    assert receipt.summary["passed"] == 2


def test_codex_single_agent_loop_rejects_premature_done_and_completes_after_host_gates(tmp_path):
    req = _sample_request(tmp_path / "request.yaml")
    work = tmp_path / "run-e2e"
    prepare_loop(work, purpose="full", request_path=req)

    prompts_seen: list[str] = []

    def fake_codex_session(cfg, prompt, state_path, session_dir, cwd):
        prompts_seen.append(prompt)
        turn = len(prompts_seen)
        # Persist main Codex thread ID just like codex/native.py does.
        atomic_write_json(state_path, {"session_id": "codex-main-thread-001", "status": "returned"})
        st = read_json(cwd / "state.json")
        if turn == 1:
            # Turn 1: Codex prematurely claims complete without running host gates.
            st["status"] = "complete"
            atomic_write_json(cwd / "state.json", st)
            return 0

        # Turn 2: Codex receives host rejection feedback and invokes all formal host gates.
        assert "HOST COMPLETION GATE REJECTED" in prompt
        assert "judge-build" in prompt

        run_judge_build_gate(
            work,
            gate_id="j1",
            build_fn=lambda _b, _u: {
                "ok": True,
                "freeze_sha256": "c" * 64,
                "author_session_id": "judge-author-99",
                "reviewer_session_id": "judge-reviewer-99",
                "task_contract": {"task_version": "v1"},
            },
        )
        run_holdout_eval_gate(
            work,
            gate_id="h1",
            eval_fn=lambda _d: {"ok": True, "passed": 2, "scored": 2},
            forbidden_seeds=[91001, 91002],
        )
        artifact_file = cwd / "episode.h5"
        artifact_file.write_bytes(b"synthetic-hdf5")
        subjects = [{"path": str(artifact_file), "sha256": sha256_file(artifact_file)}]
        run_independent_review_gate(
            work,
            review_id="rev-001",
            subjects=subjects,
            instructions="Independently verify delivered episodes.",
            codex_config={"model": "codex-reviewer"},
            runner=lambda **kw: {
                "session_id": "codex-verifier-99",
                "answer": {"verdict": "pass", "rationale": "all checks verified", "evidence": subjects},
            },
        )
        st["status"] = "complete"
        st["artifacts"] = {
            "expert_submission": {"sha256": "d" * 64},
            "observation_quality": {"ok": True},
            "hdf5_export": {"path": str(artifact_file), "sha256": sha256_file(artifact_file)},
        }
        atomic_write_json(cwd / "state.json", st)
        return 0

    result = run_codex_loop(
        work,
        codex_config={"model": "codex-main", "sandbox": "workspace-write"},
        max_sessions=4,
        approve_model=True,
        session_runner=fake_codex_session,
    )
    assert result.status == "completed"
    assert result.sessions == 2
    assert result.session_id == "codex-main-thread-001"

    status = status_loop(work)
    assert status["main_session_id"] == "codex-main-thread-001"
    assert len(status["gates"]) == 3
    assert set(status["identities"]) >= {"main-loop", "judge-author-j1", "judge-reviewer-j1", "review-rev-001"}


def test_cli_loop_prepare_and_status(tmp_path, capsys):
    work = tmp_path / "cli-work"
    rc = cli.main(["loop", "prepare", "--work", str(work), "--sentence", "place cup on tray", "--purpose", "develop"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["purpose"] == "develop"

    rc = cli.main(["loop", "status", "--work", str(work)])
    assert rc == 0
    st = json.loads(capsys.readouterr().out)
    assert st["schema"] == "datafarm.codex-loop-status/1"


def test_dev_only_bypasses_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="dev_only"):
        scene_job.execute_job({"family": "t", "dev_only": True}, lambda *a, **k: {}, tmp_path / "e.py", 1, "a1", tmp_path / "out")
    with pytest.raises(ValueError, match="dev_only"):
        native_scene_rollout.validate_config({"dev_only": True}, seed=1)
    with pytest.raises(ValueError, match="dev-only"):
        phase35_grounding.run_preparation(lambda: None, {}, {"settle": {"tolerances": {}}, "penetration": {}}, purpose="dev-only", probes=[])
    with pytest.raises(SystemExit):
        phase35.main(["run", "--config", str(tmp_path / "c.json"), "--work", str(tmp_path / "w"), "--purpose", "dev-only"])
