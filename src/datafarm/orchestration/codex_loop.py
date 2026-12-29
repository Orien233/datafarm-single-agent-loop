"""Thin Codex Single-Agent Loop supervisor (Codex IS the harness).

Instead of re-implementing an LLM tool-calling loop in Python, this module
supervises ONE native Codex session (``codex exec`` / ``codex exec resume``)
running in a prepared workspace:
- Host owns workspace preparation, immutable input locks, exclusive locking,
  private ``.host/`` secrets (holdout seeds, frozen Judge bundles), and
  deterministic completion validation.
- Codex owns the single-agent reasoning/editing/debugging loop and invokes
  deterministic ``datafarm`` CLI tools and host-launched isolated subagent
  gates (``datafarm gate ...``).
- No ``dev_only`` shortcuts: completion requires real host-verified artifacts
  and independent host subagent receipts.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Callable, Mapping

from datafarm.adapters.agent_harness.call_log import AgentCallRecord, append_call, new_call_id
from datafarm.adapters.agent_harness.codex import native as codex_native
from datafarm.config import source_root
from datafarm.instructions import write_context
from datafarm.kernel.file_lock import exclusive_lock
from datafarm.kernel.io import atomic_write_json, read_json, sha256_file, sha256_json, utc_now
from datafarm.orchestration.subagent_gate import register_loop_identity


PURPOSES = ("develop", "collect", "full")


@dataclass(frozen=True)
class CodexLoopResult:
    """Host-verified outcome of running/resuming the Codex single-agent loop."""

    status: str  # "completed" | "needs-approval" | "needs-input" | "max-sessions" | "failed"
    work_dir: str
    purpose: str
    sessions: int
    session_id: str | None
    artifacts: dict[str, Any]
    missing: tuple[str, ...] = ()
    open_questions: tuple[str, ...] = ()
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "datafarm.codex-loop-result/1",
            "status": self.status,
            "work_dir": self.work_dir,
            "purpose": self.purpose,
            "sessions": self.sessions,
            "session_id": self.session_id,
            "artifacts": self.artifacts,
            "missing": list(self.missing),
            "open_questions": list(self.open_questions),
            "detail": self.detail,
        }


CompletionCheck = Callable[[Path, Mapping[str, Any]], tuple[bool, list[str]]]
CodexSessionRunner = Callable[[Mapping[str, Any], str, Path, Path, Path], int]


def _strip_holdout_from_request(request_text: str) -> tuple[str, list[int]]:
    """Strip any ``seeds.holdout`` entries from request YAML before exposing to Codex."""
    import yaml
    try:
        parsed = yaml.safe_load(request_text)
    except Exception:
        return request_text, []
    if not isinstance(parsed, dict):
        return request_text, []
    seeds = parsed.get("seeds")
    holdout: list[int] = []
    if isinstance(seeds, dict) and "holdout" in seeds:
        raw = seeds.pop("holdout")
        if isinstance(raw, list):
            holdout = [int(x) for x in raw if type(x) is int]
        return yaml.safe_dump(parsed, sort_keys=False, allow_unicode=True), holdout
    return request_text, []


def prepare_loop(
    work_dir: Path,
    *,
    purpose: str = "develop",
    request_path: Path | None = None,
    sentence: str | None = None,
    holdout_seeds: list[int] | None = None,
    target_count: int = 1,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Initialize a clean Codex Single-Agent Loop workspace with host-private ``.host/``."""
    if purpose not in PURPOSES:
        raise ValueError(f"unsupported purpose: {purpose!r}; expected one of {PURPOSES}")
    if (request_path is None) == (sentence is None):
        raise ValueError("supply exactly one of request_path or sentence")
    if type(target_count) is not int or target_count < 1:
        raise ValueError("target_count must be a positive integer")

    work = Path(work_dir).resolve()
    if work.exists() and any(work.iterdir()):
        raise ValueError(f"workspace is not empty: {work}; use resume instead")

    repo = Path(repo_root).resolve() if repo_root else source_root()
    workspace = work / "workspace"
    host_dir = work / ".host"
    runtime_dir = work / ".runtime"
    sessions_dir = work / "sessions"
    for d in (workspace, host_dir, runtime_dir, sessions_dir):
        d.mkdir(parents=True, exist_ok=True)

    extracted_holdout: list[int] = []
    input_meta: dict[str, Any] = {"purpose": purpose, "target_count": target_count}
    if request_path is not None:
        src = Path(request_path).resolve(strict=True)
        raw_text = src.read_text(encoding="utf-8")
        public_text, extracted_holdout = _strip_holdout_from_request(raw_text)
        (workspace / "request.yaml").write_text(public_text, encoding="utf-8")
        input_meta["source_request_path"] = str(src)
        input_meta["source_request_sha256"] = sha256_file(src)
        input_meta["public_request_sha256"] = sha256_file(workspace / "request.yaml")
    else:
        assert sentence is not None
        (workspace / "sentence.txt").write_text(sentence, encoding="utf-8")
        input_meta["sentence"] = sentence
        input_meta["sentence_sha256"] = sha256_file(workspace / "sentence.txt")

    private_seeds = list(holdout_seeds) if holdout_seeds is not None else extracted_holdout
    atomic_write_json(
        host_dir / "holdout-seeds.json",
        {"schema": "datafarm.host-holdout-seeds/1", "seeds": private_seeds, "created_at": utc_now()},
        mode=0o600,
    )

    input_lock = {
        "schema": "datafarm.codex-loop-input/1",
        "purpose": purpose,
        "target_count": target_count,
        "repo_root": str(repo),
        **input_meta,
        "created_at": utc_now(),
    }
    input_lock["sha256"] = sha256_json({k: v for k, v in input_lock.items() if k != "sha256"})
    atomic_write_json(runtime_dir / "input.json", input_lock)

    initial_state = {
        "schema": "datafarm.codex-loop-state/1",
        "purpose": purpose,
        "status": "working",
        "phase": "start",
        "next_action": "Inspect workspace inputs and execute the simulation-native workflow via datafarm CLI and host gates.",
        "artifacts": {},
        "open_questions": [],
        "updated_at": utc_now(),
    }
    atomic_write_json(workspace / "state.json", initial_state)

    (workspace / "AGENTS.md").write_text(
        f"# DataFarm Single-Agent Loop Workspace\n\n"
        f"- Repository root: `{repo}`\n"
        f"- Purpose: `{purpose}` (no `dev_only` bypasses; formal host gates required)\n"
        f"- Read `{repo / 'AGENTS.md'}` and load skills from `{repo / '.agents/skills/'}` as needed.\n"
        f"- Maintain `state.json` (`status`, `phase`, `next_action`, `artifacts`, `open_questions`).\n"
        f"- Use deterministic `datafarm` CLI tools for simulation stages and `datafarm gate ...` for\n"
        f"  zero-trust boundaries (Judge build/freeze, Scene visual review, Holdout eval, Independent review).\n"
        f"- Never attempt to read `../.host/` or fabricate host gate receipts.\n",
        encoding="utf-8",
    )
    return {
        "workspace": str(workspace),
        "work_dir": str(work),
        "purpose": purpose,
        "input_sha256": input_lock["sha256"],
        "holdout_seed_count": len(private_seeds),
    }


def default_completion_check(work_dir: Path, state: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Verify host-owned gate receipts exist for the requested purpose."""
    work = Path(work_dir).resolve()
    purpose = str(state.get("purpose") or "develop")
    subagents = work / ".runtime" / "subagents"
    reviews = work / ".runtime" / "reviews"
    missing: list[str] = []

    def has_passing_gate(prefix: str) -> bool:
        if not subagents.is_dir():
            return False
        for receipt_path in sorted(subagents.glob(f"{prefix}*/gate-receipt.json")):
            try:
                doc = read_json(receipt_path)
            except Exception:
                continue
            if doc.get("ok") is True and doc.get("zero_shared_history") is True:
                return True
        return False

    def has_passing_review() -> bool:
        if not reviews.is_dir():
            return False
        for receipt_path in sorted(reviews.glob("*/gate-receipt.json")):
            try:
                doc = read_json(receipt_path)
            except Exception:
                continue
            if doc.get("ok") is True and doc.get("zero_shared_history") is True:
                return True
        return False

    artifacts = state.get("artifacts") or {}
    if purpose in ("develop", "full"):
        if not has_passing_gate("judge-build-"):
            missing.append("passing host gate receipt: judge-build")
        if not has_passing_gate("holdout-eval-"):
            missing.append("passing host gate receipt: eval-holdout")
        if "expert_submission" not in artifacts:
            missing.append("state.artifacts.expert_submission")
    if purpose in ("collect", "full"):
        if "hdf5_export" not in artifacts:
            missing.append("state.artifacts.hdf5_export")
        if "observation_quality" not in artifacts:
            missing.append("state.artifacts.observation_quality")
        if not has_passing_review():
            missing.append("passing host gate receipt: independent-review")
    return (len(missing) == 0, missing)


def _build_session_prompt(
    work: Path,
    state: Mapping[str, Any],
    *,
    session_index: int,
    rejection_missing: list[str],
    repo_root: Path | None,
) -> str:
    session_dir = work / "sessions" / f"loop-{session_index:03d}"
    session_dir.mkdir(parents=True, exist_ok=True)
    role = "single-agent-loop"
    try:
        ctx = write_context(session_dir, role, root=repo_root)
    except (FileNotFoundError, KeyError):
        ctx = write_context(session_dir, "orchestrator", root=repo_root)
    system = ctx["messages"][0]["content"]
    input_lock = read_json(work / ".runtime" / "input.json")
    parts = [
        system,
        "--- HOST WORKSPACE CONTEXT ---",
        json.dumps({
            "work_dir": str(work),
            "workspace": str(work / "workspace"),
            "session_index": session_index,
            "input": input_lock,
            "state": dict(state),
        }, sort_keys=True, ensure_ascii=False, indent=1),
    ]
    if rejection_missing:
        parts.append(
            "--- HOST COMPLETION GATE REJECTED PRIOR COMPLETION CLAIM ---\n"
            "You cannot mark status='complete' until all required host gates pass.\n"
            "Missing obligations:\n" + "\n".join(f"- {item}" for item in rejection_missing)
        )
    return "\n\n".join(parts)


def run_codex_loop(
    work_dir: Path,
    *,
    codex_config: Mapping[str, Any] | None = None,
    max_sessions: int = 8,
    approve_model: bool = False,
    completion_check: CompletionCheck | None = None,
    session_runner: CodexSessionRunner | None = None,
    repo_root: Path | None = None,
) -> CodexLoopResult:
    """Drive the Codex Single-Agent Loop until host-verified completion or stop."""
    work = Path(work_dir).resolve()
    runtime_dir = work / ".runtime"
    workspace = work / "workspace"
    if not (runtime_dir / "input.json").is_file() or not (workspace / "state.json").is_file():
        raise FileNotFoundError(f"workspace not prepared: {work}; run `datafarm loop prepare` first")

    cfg = dict(codex_config or {"sandbox": "workspace-write"})
    validator = completion_check or default_completion_check
    runner = session_runner or codex_native.run
    lock_path = runtime_dir / ".loop.lock"

    with lock_path.open("a+b") as lock_fh:
        try:
            with exclusive_lock(lock_fh, blocking=False):
                return _run_locked(
                    work,
                    cfg=cfg,
                    max_sessions=max_sessions,
                    approve_model=approve_model,
                    validator=validator,
                    runner=runner,
                    repo_root=repo_root,
                )
        except BlockingIOError:
            raise RuntimeError(f"another Codex loop holds lock on {work}") from None


def _run_locked(
    work: Path,
    *,
    cfg: Mapping[str, Any],
    max_sessions: int,
    approve_model: bool,
    validator: CompletionCheck,
    runner: CodexSessionRunner,
    repo_root: Path | None,
) -> CodexLoopResult:
    runtime_dir = work / ".runtime"
    workspace = work / "workspace"
    author_state_path = runtime_dir / "author.json"
    input_lock = read_json(runtime_dir / "input.json")
    purpose = str(input_lock["purpose"])

    if not approve_model and runner is codex_native.run:
        state = read_json(workspace / "state.json")
        return CodexLoopResult(
            status="needs-approval",
            work_dir=str(work),
            purpose=purpose,
            sessions=0,
            session_id=read_json(author_state_path).get("session_id") if author_state_path.is_file() else None,
            artifacts=dict(state.get("artifacts") or {}),
            detail="Explicit --approve-model is required before launching live Codex sessions.",
        )

    rejection_missing: list[str] = []
    sessions_run = 0
    for idx in range(1, max_sessions + 1):
        state = read_json(workspace / "state.json")
        if state.get("status") == "needs-input":
            questions = [str(q) for q in (state.get("open_questions") or ()) if str(q).strip()]
            return CodexLoopResult(
                status="needs-input",
                work_dir=str(work),
                purpose=purpose,
                sessions=sessions_run,
                session_id=read_json(author_state_path).get("session_id") if author_state_path.is_file() else None,
                artifacts=dict(state.get("artifacts") or {}),
                open_questions=tuple(questions),
                detail="Agent paused requesting user input.",
            )

        session_dir = work / "sessions" / f"loop-{idx:03d}"
        session_dir.mkdir(parents=True, exist_ok=True)
        prompt = _build_session_prompt(
            work,
            state,
            session_index=idx,
            rejection_missing=rejection_missing,
            repo_root=repo_root,
        )
        t0 = time.monotonic()
        exit_code = runner(cfg, prompt, author_state_path, session_dir, workspace)
        elapsed = time.monotonic() - t0
        sessions_run += 1

        author_info = read_json(author_state_path) if author_state_path.is_file() else {}
        session_id = author_info.get("session_id")
        if session_id:
            register_loop_identity(work, namespace="main-loop", role="single-agent-loop", session_id=str(session_id))

        now = utc_now()
        append_call(runtime_dir / "agent-calls.jsonl", AgentCallRecord(
            call_id=new_call_id(),
            component="codex-single-agent-loop",
            backend="codex-native",
            model=str(cfg.get("model") or "codex-default"),
            started_at=now,
            ended_at=now,
            status="ok" if exit_code == 0 else "error",
            prompt_sha256=sha256_json({"session": idx, "prompt_len": len(prompt)}),
            latency_s=round(elapsed, 4),
            session_id=session_id,
            cost_usd=None,
            cost_source=None,
            extra={"role": "single-agent-loop", "exit_code": exit_code},
        ))

        if exit_code != 0:
            state = read_json(workspace / "state.json")
            return CodexLoopResult(
                status="failed",
                work_dir=str(work),
                purpose=purpose,
                sessions=sessions_run,
                session_id=session_id,
                artifacts=dict(state.get("artifacts") or {}),
                detail=f"Codex session {idx} exited with code {exit_code}",
            )

        state = read_json(workspace / "state.json")
        if state.get("status") == "needs-input":
            questions = [str(q) for q in (state.get("open_questions") or ()) if str(q).strip()]
            return CodexLoopResult(
                status="needs-input",
                work_dir=str(work),
                purpose=purpose,
                sessions=sessions_run,
                session_id=session_id,
                artifacts=dict(state.get("artifacts") or {}),
                open_questions=tuple(questions),
                detail="Agent paused requesting user input.",
            )

        if state.get("status") == "complete":
            ok, missing = validator(work, state)
            if ok:
                return CodexLoopResult(
                    status="completed",
                    work_dir=str(work),
                    purpose=purpose,
                    sessions=sessions_run,
                    session_id=session_id,
                    artifacts=dict(state.get("artifacts") or {}),
                    detail="Host completion validator verified all required gates and artifacts.",
                )
            rejection_missing = missing
            state["status"] = "working"
            state["host_rejection"] = missing
            atomic_write_json(workspace / "state.json", state)
        else:
            rejection_missing = []

    state = read_json(workspace / "state.json")
    return CodexLoopResult(
        status="max-sessions",
        work_dir=str(work),
        purpose=purpose,
        sessions=sessions_run,
        session_id=read_json(author_state_path).get("session_id") if author_state_path.is_file() else None,
        artifacts=dict(state.get("artifacts") or {}),
        missing=tuple(rejection_missing),
        detail=f"Reached max_sessions={max_sessions} without host-verified completion.",
    )


def status_loop(work_dir: Path) -> dict[str, Any]:
    """Return a host-read status snapshot of a Codex Single-Agent Loop workspace."""
    work = Path(work_dir).resolve()
    runtime_dir = work / ".runtime"
    workspace = work / "workspace"
    input_lock = read_json(runtime_dir / "input.json")
    state = read_json(workspace / "state.json")
    author = read_json(runtime_dir / "author.json") if (runtime_dir / "author.json").is_file() else {}
    identities = read_json(runtime_dir / "identities.json") if (runtime_dir / "identities.json").is_file() else {}
    gates = []
    for folder in (runtime_dir / "subagents", runtime_dir / "reviews"):
        if folder.is_dir():
            for path in sorted(folder.glob("*/gate-receipt.json")):
                gates.append(read_json(path))
    return {
        "schema": "datafarm.codex-loop-status/1",
        "work_dir": str(work),
        "purpose": input_lock.get("purpose"),
        "state": state,
        "main_session_id": author.get("session_id"),
        "identities": identities,
        "gates": gates,
    }
