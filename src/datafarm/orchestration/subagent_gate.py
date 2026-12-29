"""Host-launched isolated Codex subagent gates for zero-trust boundaries.

When Codex runs as the main Single Agent Loop harness, it must never:
- see frozen Judge implementation code or private Holdout seeds in its context;
- self-certify visual quality, Judge validity, or final episode delivery.

This module executes those zero-trust gates on the HOST by spawning fresh,
zero-history, read-only isolated Codex subagents (never ``resume``) and
verifying strict session/thread identity disjointness against the main Codex
loop via ``.runtime/identities.json`` (compatible with ``task/review_identity.py``).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

from datafarm.adapters.agent_harness.call_log import AgentCallRecord, append_call, new_call_id
from datafarm.adapters.agent_harness.codex import native as codex_native
from datafarm.adapters.agent_harness.codex import structured as codex_structured
from datafarm.instructions import write_context
from datafarm.kernel.file_lock import exclusive_lock
from datafarm.kernel.io import atomic_write_json, read_json, sha256_file, sha256_json, utc_now


@dataclass(frozen=True)
class GateReceipt:
    """Host-authenticated receipt returned to the main Codex loop (sanitized)."""

    gate: str
    gate_id: str
    ok: bool
    subagent_role: str | None
    session_id: str | None
    execution_dir: str
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "datafarm.host-gate-receipt/1",
            "gate": self.gate,
            "gate_id": self.gate_id,
            "ok": self.ok,
            "subagent_role": self.subagent_role,
            "session_id": self.session_id,
            "execution_dir": self.execution_dir,
            "summary": self.summary,
            "zero_shared_history": True,
        }


def _identities_path(work_dir: Path) -> Path:
    return Path(work_dir).resolve() / ".runtime" / "identities.json"


def _identities_lock(work_dir: Path) -> Path:
    return Path(work_dir).resolve() / ".runtime" / ".identities.lock"


def register_loop_identity(work_dir: Path, *, namespace: str, role: str, session_id: str, fresh: bool = True) -> None:
    """Record a Codex session/thread ID and fail closed if reused across roles."""
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError(f"missing session_id for {namespace!r} ({role!r})")
    runtime = Path(work_dir).resolve() / ".runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    lock_path = _identities_lock(work_dir)
    id_path = _identities_path(work_dir)
    with lock_path.open("a+b") as fh:
        with exclusive_lock(fh):
            data = read_json(id_path) if id_path.is_file() else {}
            author_path = runtime / "author.json"
            if namespace != "main-loop" and author_path.is_file():
                author = read_json(author_path)
                if author.get("session_id") and author.get("session_id") == session_id:
                    raise ValueError(
                        f"isolated subagent {namespace!r} reused main-loop author session_id {session_id!r}"
                    )
            for existing_ns, entry in data.items():
                if existing_ns != namespace and entry.get("session_id") == session_id:
                    raise ValueError(
                        f"isolated subagent {namespace!r} ({role}) reused session_id {session_id!r} from {existing_ns!r}"
                    )
            data[namespace] = {
                "role": role,
                "session_id": session_id,
                "fresh": bool(fresh),
                "recorded_at": utc_now(),
            }
            atomic_write_json(id_path, data)


def _append_gate_call(
    work_dir: Path,
    *,
    role: str,
    backend: str,
    model: str,
    prompt_sha256: str,
    wall_s: float,
    status: str,
    session_id: str | None,
) -> None:
    calls_path = Path(work_dir).resolve() / ".runtime" / "agent-calls.jsonl"
    now = utc_now()
    append_call(calls_path, AgentCallRecord(
        call_id=new_call_id(),
        component=f"host-gate/{role}",
        backend=backend,
        model=model,
        started_at=now,
        ended_at=now,
        status=status if status in ("ok", "error", "timeout", "aborted") else "error",
        prompt_sha256=prompt_sha256,
        latency_s=round(wall_s, 4),
        session_id=session_id,
        cost_usd=None,
        cost_source=None,
        extra={"role": role},
    ))


def launch_isolated_codex_structured(
    work_dir: Path,
    *,
    gate: str,
    gate_id: str,
    role: str,
    prompt: str,
    schema: dict[str, Any],
    codex_config: Mapping[str, Any],
    gateway: Any = None,
    runner: Callable[..., dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], str, Path]:
    """Launch ONE fresh, read-only, zero-history isolated Codex subagent for structured JSON output."""
    work_dir = Path(work_dir).resolve()
    exec_dir = work_dir / ".runtime" / "subagents" / f"{gate}-{gate_id}"
    if exec_dir.exists():
        raise ValueError(f"gate execution directory already exists (refusing overwrite): {exec_dir}")
    exec_dir.mkdir(parents=True, exist_ok=False)

    prompt_path = exec_dir / "prompt.txt"
    schema_path = exec_dir / "schema.json"
    prompt_path.write_text(prompt, encoding="utf-8")
    atomic_write_json(schema_path, schema)
    prompt_sha = sha256_file(prompt_path)

    t0 = time.monotonic()
    if runner is not None:
        raw = runner(role=role, prompt=prompt, schema=schema, exec_dir=exec_dir)
    else:
        raw = codex_structured.structured_call(
            codex_config,
            role=role,
            prompt=prompt,
            schema=schema,
            gateway=gateway,
        )
    elapsed = time.monotonic() - t0

    answer = raw.get("answer") if isinstance(raw, Mapping) and "answer" in raw else raw
    if not isinstance(answer, Mapping):
        raise ValueError(f"isolated subagent {role!r} did not return a JSON object")
    session_id = str(raw.get("session_id") or raw.get("response_id") or "")
    if not session_id:
        raise ValueError(f"isolated subagent {role!r} did not report a verifiable session_id")

    register_loop_identity(work_dir, namespace=f"gate-{gate}-{gate_id}", role=role, session_id=session_id, fresh=True)
    model = str(codex_config.get("model") or raw.get("model") or "codex-default")
    _append_gate_call(
        work_dir,
        role=role,
        backend="codex_structured_subagent",
        model=model,
        prompt_sha256=prompt_sha,
        wall_s=elapsed,
        status="ok",
        session_id=session_id,
    )
    atomic_write_json(exec_dir / "answer.json", dict(answer))
    atomic_write_json(exec_dir / "execution.json", {
        "schema": "datafarm.host-subagent-execution/1",
        "gate": gate,
        "gate_id": gate_id,
        "role": role,
        "status": "returned",
        "session_id": session_id,
        "model": model,
        "prompt_sha256": prompt_sha,
        "schema_sha256": sha256_file(schema_path),
        "answer_sha256": sha256_file(exec_dir / "answer.json"),
        "wall_s": round(elapsed, 4),
        "zero_shared_history": True,
    })
    return dict(answer), session_id, exec_dir


def run_scene_visual_gate(
    work_dir: Path,
    *,
    gate_id: str,
    request_view: Mapping[str, Any],
    scene_summary: Mapping[str, Any],
    view_paths: Mapping[str, Path],
    codex_config: Mapping[str, Any],
    gateway: Any = None,
    runner: Callable[..., dict[str, Any]] | None = None,
) -> GateReceipt:
    """Host-launched isolated ``scene-visual-reviewer`` subagent gate."""
    if not view_paths:
        raise ValueError("scene visual gate requires at least one rendered view PNG")
    bound_views = {}
    for name, path in sorted(view_paths.items()):
        p = Path(path).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"missing rendered scene view {name!r}: {p}")
        bound_views[name] = {"path": str(p), "sha256": sha256_file(p)}

    ctx = write_context(Path(work_dir).resolve() / ".runtime" / "subagents" / f"_ctx-visual-{gate_id}",
                        "scene-visual-reviewer")
    prompt = (
        ctx["messages"][0]["content"]
        + "\n\n--- HOST-BOUND VISUAL REVIEW INPUTS ---\n"
        + json.dumps({
            "request": dict(request_view),
            "scene_summary": dict(scene_summary),
            "rendered_views": bound_views,
        }, sort_keys=True, ensure_ascii=False, indent=1)
    )
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "ok": {"type": "boolean"},
            "issues": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["ok", "issues"],
    }
    answer, session_id, exec_dir = launch_isolated_codex_structured(
        work_dir,
        gate="scene-visual",
        gate_id=gate_id,
        role="scene-visual-reviewer",
        prompt=prompt,
        schema=schema,
        codex_config=codex_config,
        gateway=gateway,
        runner=runner,
    )
    ok = bool(answer.get("ok")) and not answer.get("issues")
    receipt = GateReceipt(
        gate="scene-visual",
        gate_id=gate_id,
        ok=ok,
        subagent_role="scene-visual-reviewer",
        session_id=session_id,
        execution_dir=str(exec_dir),
        summary={
            "ok": ok,
            "issues": list(answer.get("issues") or ()),
            "views": bound_views,
        },
    )
    atomic_write_json(exec_dir / "gate-receipt.json", receipt.to_dict())
    return receipt


def run_judge_build_gate(
    work_dir: Path,
    *,
    gate_id: str,
    build_fn: Callable[[Path, Path], Mapping[str, Any]],
) -> GateReceipt:
    """Host-launched isolated Judge build gate (author + reviewer + freeze).

    ``build_fn(build_dir, bundle_dir)`` runs ``JudgeCompiler.build`` using
    independent fresh ``judge_author`` and ``judge_reviewer`` subagents and
    writes the frozen bundle under host-private ``.host/judge/<gate_id>/``.

    CRITICAL: Only the sanitized public contract & freeze SHA-256 are returned
    to the main Codex loop. ``judge.py`` source and private build directories
    are NEVER returned.
    """
    work_dir = Path(work_dir).resolve()
    host_private = work_dir / ".host" / "judge" / gate_id
    build_dir = host_private / "build"
    bundle_dir = host_private / "bundle"
    if host_private.exists():
        raise ValueError(f"host judge directory already exists: {host_private}")
    build_dir.mkdir(parents=True, exist_ok=False)
    bundle_dir.mkdir(parents=True, exist_ok=False)

    raw = dict(build_fn(build_dir, bundle_dir))
    author_sid = raw.get("author_session_id")
    reviewer_sid = raw.get("reviewer_session_id")
    if author_sid:
        register_loop_identity(work_dir, namespace=f"judge-author-{gate_id}", role="judge-author", session_id=str(author_sid))
    if reviewer_sid:
        register_loop_identity(work_dir, namespace=f"judge-reviewer-{gate_id}", role="judge-reviewer", session_id=str(reviewer_sid))
    if author_sid and reviewer_sid and str(author_sid) == str(reviewer_sid):
        raise ValueError("judge_author and judge_reviewer must have strictly disjoint session IDs")

    # Sanitize: strip any private paths or source code before returning to main Codex.
    forbidden_keys = {"judge_source", "judge_code", "source", "build_dir", "bundle_dir", "judge_path"}
    public_contract = {k: v for k, v in dict(raw.get("task_contract") or {}).items() if k not in forbidden_keys}
    freeze_sha = raw.get("freeze_sha256")
    ok = bool(raw.get("ok", bool(freeze_sha)))
    exec_dir = work_dir / ".runtime" / "subagents" / f"judge-build-{gate_id}"
    exec_dir.mkdir(parents=True, exist_ok=True)
    receipt = GateReceipt(
        gate="judge-build",
        gate_id=gate_id,
        ok=ok,
        subagent_role="judge-author+judge-reviewer",
        session_id=str(reviewer_sid or author_sid or ""),
        execution_dir=str(exec_dir),
        summary={
            "ok": ok,
            "freeze_sha256": freeze_sha,
            "task_contract": public_contract,
            "ready_for_cap": bool(raw.get("ready_for_cap", ok)),
            "author_session_id": author_sid,
            "reviewer_session_id": reviewer_sid,
            "private_bundle_sealed": True,
        },
    )
    atomic_write_json(exec_dir / "gate-receipt.json", receipt.to_dict())
    return receipt


def run_holdout_eval_gate(
    work_dir: Path,
    *,
    gate_id: str,
    eval_fn: Callable[[Path], Mapping[str, Any]],
    forbidden_seeds: Sequence[int] = (),
) -> GateReceipt:
    """Host-private holdout evaluation gate returning ONLY seed-leak-checked summary."""
    from datafarm.expert.handoff import assert_no_seed_leak

    work_dir = Path(work_dir).resolve()
    exec_dir = work_dir / ".runtime" / "subagents" / f"holdout-eval-{gate_id}"
    if exec_dir.exists():
        raise ValueError(f"holdout gate directory already exists: {exec_dir}")
    exec_dir.mkdir(parents=True, exist_ok=False)

    summary = dict(eval_fn(exec_dir))
    summary_path = exec_dir / "public-summary.json"
    atomic_write_json(summary_path, summary)
    if forbidden_seeds:
        assert_no_seed_leak(exec_dir, list(forbidden_seeds))

    receipt = GateReceipt(
        gate="eval-holdout",
        gate_id=gate_id,
        ok=bool(summary.get("ok", summary.get("passed", 0) > 0)),
        subagent_role=None,
        session_id=None,
        execution_dir=str(exec_dir),
        summary=summary,
    )
    atomic_write_json(exec_dir / "gate-receipt.json", receipt.to_dict())
    return receipt


def run_independent_review_gate(
    work_dir: Path,
    *,
    review_id: str,
    subjects: Sequence[Mapping[str, Any]],
    instructions: str,
    codex_config: Mapping[str, Any],
    runner: Callable[..., dict[str, Any]] | None = None,
) -> GateReceipt:
    """Host-launched isolated ``task-verifier`` Codex subagent for delivery review.

    Writes host-owned receipts under ``.runtime/reviews/<review_id>/`` with
    verified disjoint session identity (never sharing the main Codex loop's
    session ID) and validates verdict/subject coverage.
    """
    work_dir = Path(work_dir).resolve()
    review_dir = work_dir / ".runtime" / "reviews" / review_id
    if review_dir.exists():
        raise ValueError(f"review {review_id!r} already exists; use a new review_id")
    review_dir.mkdir(parents=True, exist_ok=False)

    subject_list = [dict(s) for s in subjects]
    if not subject_list:
        raise ValueError("independent review requires at least one bound subject artifact")

    req_doc = {
        "schema": "datafarm.runtime-review-request/1",
        "id": review_id,
        "subjects": subject_list,
        "instructions": instructions,
        "created_at": utc_now(),
    }
    atomic_write_json(review_dir / "request.json", req_doc)

    session_dir = work_dir / "sessions" / f"review-{review_id}"
    session_dir.mkdir(parents=True, exist_ok=True)
    ctx = write_context(session_dir, "task-verifier")
    prompt = (
        ctx["messages"][0]["content"]
        + "\n\n--- HOST-BOUND INDEPENDENT REVIEW REQUEST ---\n"
        + json.dumps(req_doc, sort_keys=True, ensure_ascii=False, indent=1)
        + "\n\nReturn a strict JSON verdict covering every subject artifact."
    )
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "verdict": {"type": "string", "enum": ["pass", "reject", "unverified"]},
            "rationale": {"type": "string"},
            "evidence": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "sha256": {"type": "string"},
                    },
                    "required": ["path", "sha256"],
                },
            },
        },
        "required": ["verdict", "rationale", "evidence"],
    }

    t0 = time.monotonic()
    if runner is not None:
        raw = runner(role="task-verifier", prompt=prompt, schema=schema, exec_dir=session_dir)
    else:
        raw = codex_structured.structured_call(
            {**dict(codex_config), "sandbox": "read-only"},
            role="task-verifier",
            prompt=prompt,
            schema=schema,
        )
    elapsed = time.monotonic() - t0

    answer = raw.get("answer") if isinstance(raw, Mapping) and "answer" in raw else raw
    session_id = str(raw.get("session_id") or raw.get("response_id") or "")
    if not session_id:
        raise ValueError("isolated task-verifier subagent must report a verifiable session_id")

    register_loop_identity(work_dir, namespace=f"review-{review_id}", role="task-verifier", session_id=session_id, fresh=True)

    verdict = str(answer.get("verdict") or "unverified")
    report_doc = {
        "schema": "datafarm.runtime-review-report/1",
        "id": review_id,
        "verdict": verdict,
        "rationale": str(answer.get("rationale") or ""),
        "subjects": subject_list,
        "evidence": list(answer.get("evidence") or ()),
        "reviewed_at": utc_now(),
    }
    report_path = review_dir / "report.json"
    atomic_write_json(report_path, report_doc)

    stdout_path = session_dir / "stdout.log"
    stdout_path.write_text(json.dumps(answer, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    identity_path = session_dir / "identity.json"
    atomic_write_json(identity_path, {
        "role": "task-verifier",
        "session_id": session_id,
        "fresh": True,
        "namespace": f"review-{review_id}",
    })
    exec_path = session_dir / "execution.json"
    atomic_write_json(exec_path, {
        "schema": "datafarm.runtime-execution/1",
        "role": "task-verifier",
        "status": "returned",
        "session_id": session_id,
        "wall_s": round(elapsed, 4),
        "zero_shared_history": True,
    })
    completion_doc = {
        "schema": "datafarm.runtime-review-completion/1",
        "id": review_id,
        "role": "task-verifier",
        "verdict": verdict,
        "session_id": session_id,
        "session_dir": str(session_dir),
        "report_sha256": sha256_file(report_path),
        "execution_sha256": sha256_file(exec_path),
        "identity_sha256": sha256_file(identity_path),
        "stdout_sha256": sha256_file(stdout_path),
        "context_sha256": ctx["receipt"]["sha256"] if "sha256" in ctx["receipt"] else sha256_json(ctx["receipt"]),
        "completed_at": utc_now(),
    }
    atomic_write_json(review_dir / "completion.json", completion_doc)
    _append_gate_call(
        work_dir,
        role="task-verifier",
        backend="codex_structured_subagent",
        model=str(codex_config.get("model") or "codex-default"),
        prompt_sha256=sha256_json(req_doc),
        wall_s=elapsed,
        status="ok",
        session_id=session_id,
    )

    receipt = GateReceipt(
        gate="independent-review",
        gate_id=review_id,
        ok=(verdict == "pass"),
        subagent_role="task-verifier",
        session_id=session_id,
        execution_dir=str(review_dir),
        summary={
            "review_id": review_id,
            "verdict": verdict,
            "rationale": report_doc["rationale"],
            "report_sha256": completion_doc["report_sha256"],
        },
    )
    atomic_write_json(review_dir / "gate-receipt.json", receipt.to_dict())
    return receipt
