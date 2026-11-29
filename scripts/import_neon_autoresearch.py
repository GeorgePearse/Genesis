# /// script
# requires-python = ">=3.12"
# dependencies = ["asyncpg>=0.30"]
# ///
"""Load gemini-4-neon autoresearch experiments into Genesis run directories.

Two sources:

- Atlas autoresearch conversations (``--pg-url``): every gemini-4-neon conversation with an experiment brief becomes
  ``<out>/neon/<model>/<conversation_id>/``. Each arm of the brief is a program: its launch overrides are the code
  (JSON), its idea the text feedback, its parent arm (or the arm it replicates) the parent, its best validation
  metric the combined score.
- Local autoresearch loops (``--loop-run``): a ``runs/<stamp>/`` directory of the reactive-activations MNIST speed loop
  (``trials.jsonl`` + ``<id>/train.py``) becomes ``<out>/neon/<task>/<stamp>/``. The parent of a trial is the best
  confirmed trial when it ran, the loop's own rule; the score is the speed-up over the baseline's median seconds.

Each run directory holds ``programs.sqlite`` (the schema of ``genesis-evolve``) and ``run_summary.json``, so
``genesis inspect --root <out>`` lists it. Re-running replaces the runs it writes.
"""

import argparse
import asyncio
import difflib
import json
import shutil
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS programs (
    id TEXT PRIMARY KEY, code TEXT NOT NULL, language TEXT NOT NULL, parent_id TEXT, archive_inspiration_ids TEXT,
    top_k_inspiration_ids TEXT, generation INTEGER NOT NULL, timestamp REAL NOT NULL, code_diff TEXT,
    combined_score REAL, public_metrics TEXT, private_metrics TEXT, text_feedback TEXT, complexity REAL,
    embedding TEXT, embedding_pca_2d TEXT, embedding_pca_3d TEXT, embedding_cluster_id INTEGER,
    correct BOOLEAN DEFAULT 0, children_count INTEGER NOT NULL DEFAULT 0, metadata TEXT, migration_history TEXT,
    island_idx INTEGER, system_prompt_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_programs_generation ON programs(generation);
CREATE INDEX IF NOT EXISTS idx_programs_timestamp ON programs(timestamp);
CREATE INDEX IF NOT EXISTS idx_programs_complexity ON programs(complexity);
CREATE INDEX IF NOT EXISTS idx_programs_parent_id ON programs(parent_id);
CREATE INDEX IF NOT EXISTS idx_programs_children_count ON programs(children_count);
CREATE INDEX IF NOT EXISTS idx_programs_island_idx ON programs(island_idx);
CREATE INDEX IF NOT EXISTS idx_programs_system_prompt_id ON programs(system_prompt_id);
CREATE TABLE IF NOT EXISTS archive (
    program_id TEXT PRIMARY KEY, FOREIGN KEY (program_id) REFERENCES programs(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS metadata_store (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS generation_event_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, generation INTEGER NOT NULL, status TEXT NOT NULL, source_job_id TEXT,
    details TEXT, created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_generation_event_log_generation ON generation_event_log(generation);
CREATE TABLE IF NOT EXISTS attempt_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, generation INTEGER NOT NULL, stage TEXT NOT NULL, status TEXT NOT NULL,
    details TEXT, created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_attempt_log_generation ON attempt_log(generation);
"""

NAMESPACE = uuid.UUID("6f1d2a8e-5b0c-4c4e-9a59-1f4a0e2c7d31")


@dataclass
class Program:
    key: str
    code: str
    language: str
    parent: str | None
    timestamp: float
    score: float | None
    correct: bool
    feedback: str
    metrics: dict[str, Any]
    metadata: dict[str, Any]
    winner: bool = False
    generation: int = 0
    id: str = ""
    children: int = 0


@dataclass
class Run:
    path: Path
    task: str
    goal: str
    programs: list[Program]
    config: dict[str, Any] = field(default_factory=dict)
    cost_usd: float = 0.0
    stop_reason: str = "completed"


def program_id(run: str, key: str) -> str:
    return str(uuid.uuid5(NAMESPACE, f"{run}/{key}"))


def write_run(run: Run) -> dict[str, Any]:
    """Write ``programs.sqlite`` and ``run_summary.json``; return the summary."""
    by_key = {p.key: p for p in run.programs}
    for p in run.programs:
        p.id = program_id(str(run.path), p.key)
        if p.parent not in by_key:
            p.parent = None
    for p in run.programs:
        depth, cursor, seen = 0, p, {p.key}
        while cursor.parent and cursor.parent not in seen:
            seen.add(cursor.parent)
            cursor, depth = by_key[cursor.parent], depth + 1
        p.generation = depth
        if p.parent:
            by_key[p.parent].children += 1

    if run.path.exists():
        shutil.rmtree(run.path)
    run.path.mkdir(parents=True)
    db = sqlite3.connect(run.path / "programs.sqlite")
    db.executescript(SCHEMA)
    for p in sorted(run.programs, key=lambda p: (p.generation, p.timestamp)):
        parent = by_key[p.parent] if p.parent else None
        diff = None
        if parent:
            diff = "".join(
                difflib.unified_diff(
                    parent.code.splitlines(keepends=True), p.code.splitlines(keepends=True), parent.key, p.key
                )
            )
        db.execute(
            "INSERT INTO programs (id, code, language, parent_id, archive_inspiration_ids, top_k_inspiration_ids, "
            "generation, timestamp, code_diff, combined_score, public_metrics, private_metrics, text_feedback, "
            "complexity, correct, children_count, metadata, island_idx) "
            "VALUES (?, ?, ?, ?, '[]', '[]', ?, ?, ?, ?, ?, '{}', ?, ?, ?, ?, ?, 0)",
            (
                p.id, p.code, p.language, parent.id if parent else None, p.generation, p.timestamp, diff,
                p.score, json.dumps(p.metrics), p.feedback, float(len(p.code)), p.correct, p.children,
                json.dumps({"source_key": p.key, "patch_name": p.metadata.get("arm") or p.key,
                            "api_costs": p.metrics.get("usd", 0.0), **p.metadata}, default=str),
            ),
        )
        db.execute(
            "INSERT INTO generation_event_log (generation, status, source_job_id, details, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (p.generation, "evaluated" if p.correct else "failed", p.key, p.feedback[:500], p.timestamp),
        )
    scored = [p for p in run.programs if p.correct and p.score is not None]
    best = max(scored, key=lambda p: p.score or 0.0, default=None)
    archive = {p.id for p in run.programs if p.winner} | ({best.id} if best else set())
    db.executemany("INSERT INTO archive (program_id) VALUES (?)", [(i,) for i in archive])
    if best:
        db.execute("INSERT INTO metadata_store (key, value) VALUES ('best_program_id', ?)", (best.id,))
    db.execute("INSERT INTO metadata_store (key, value) VALUES ('imported_from', ?)", (json.dumps(run.config),))
    db.commit()
    db.close()

    times = [p.timestamp for p in run.programs]
    summary = {
        "best": None if best is None else {
            "id": best.id, "code": best.code, "language": best.language, "parent_id": by_key[best.parent].id
            if best.parent else None, "generation": best.generation, "combined_score": best.score,
            "public_metrics": best.metrics, "text_feedback": best.feedback, "correct": True,
            "metadata": {"source_key": best.key, **best.metadata},
        },
        "num_generations": 1 + max((p.generation for p in run.programs), default=0),
        "generations_completed": len(run.programs),
        "failed_proposals": sum(not p.correct for p in run.programs),
        "programs": len(run.programs),
        "correct_programs": len(scored),
        "cost_usd": round(run.cost_usd, 4),
        "stop_reason": run.stop_reason,
        "elapsed_secs": max(times) - min(times) if times else 0.0,
        "evolution_failed": len(scored) <= 1,
        "results_dir": str(run.path),
        "task": run.task,
        "goal": run.goal,
        "imported_from": run.config,
    }
    (run.path / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


BRIEFS = """
SELECT b.id, b.conversation_id, b.goal, b.rubrics, b.evaluator, b.budgets, b.created_at, b.sealed_at, c.model
FROM machine_learning.vlm_chat_experiment_briefs b
JOIN machine_learning.vlm_chat_conversations c ON c.id = b.conversation_id
WHERE c.model ILIKE '%neon%' AND c.deleted_at IS NULL
ORDER BY b.created_at
"""

ARMS = """
SELECT a.id, a.name, a.phase, a.idea, a.overrides, a.run_name, a.training_run_id, a.state, a.best_val_metric,
       a.best_val_step, a.delta_vs_base, a.usd, a.is_winner, a.replicate_of, a.parent_arm, a.gain_vs_parent,
       a.gain_percentile, a.created_at, a.completed_at,
       CASE WHEN r.description LIKE '{%' THEN r.description::jsonb -> 'vlm_chat_trial' END AS trial
FROM machine_learning.vlm_chat_experiment_arms a
LEFT JOIN machine_learning.training_runs r ON r.id = a.training_run_id
WHERE a.brief_id = $1
ORDER BY a.created_at, a.id
"""


def as_json(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


async def atlas_runs(pg_url: str, out: Path) -> list[Run]:
    import asyncpg

    conn = await asyncpg.connect(pg_url)
    try:
        return await _atlas_runs(conn, out)
    finally:
        await conn.close()


async def _atlas_runs(conn: Any, out: Path) -> list[Run]:
    async with conn.transaction(readonly=True):
        runs = []
        for b in await conn.fetch(BRIEFS):
            arms = await conn.fetch(ARMS, b["id"])
            if not arms:
                continue
            trial0 = next((as_json(a["trial"]) for a in arms if a["trial"]), None) or {}
            evaluator = as_json(b["evaluator"]) or {}
            metric = evaluator.get("val_metric") or evaluator.get("metric") or "val_metric"
            task = trial0.get("model") or evaluator.get("scorer") or "atlas"
            programs = []
            for a in arms:
                trial = as_json(a["trial"]) or {}
                parent = a["parent_arm"] or a["replicate_of"]
                code = json.dumps(as_json(a["overrides"]) or {}, indent=2, sort_keys=True) + "\n"
                score = a["best_val_metric"]
                programs.append(Program(
                    key=str(a["id"]),
                    code=code,
                    language="json",
                    parent=str(parent) if parent else None,
                    timestamp=a["created_at"].timestamp(),
                    score=score,
                    correct=score is not None and a["state"] == "done",
                    feedback=a["idea"] or a["name"],
                    metrics={
                        metric: score, "metric": metric, "best_val_step": a["best_val_step"], "delta_vs_base": a["delta_vs_base"],
                        "gain_vs_parent": a["gain_vs_parent"], "gain_percentile": a["gain_percentile"],
                        "usd": float(a["usd"]),
                    },
                    metadata={
                        "arm": a["name"], "phase": a["phase"], "state": a["state"], "run_name": a["run_name"],
                        "training_run_id": a["training_run_id"], "replicate_of": a["replicate_of"],
                        "parent_arm": a["parent_arm"], "is_winner": a["is_winner"],
                        "start": trial.get("start"), "completed_at": a["completed_at"],
                    },
                    winner=a["is_winner"],
                ))
            running = any(a["state"] == "running" for a in arms)
            runs.append(Run(
                path=out / "neon" / task / b["conversation_id"],
                task=task,
                goal=b["goal"],
                programs=programs,
                config={
                    "source": "atlas", "conversation_id": b["conversation_id"], "brief_id": b["id"],
                    "model": b["model"], "rubrics": as_json(b["rubrics"]), "evaluator": as_json(b["evaluator"]),
                    "budgets": as_json(b["budgets"]), "created_at": b["created_at"].isoformat(),
                    "sealed_at": b["sealed_at"].isoformat() if b["sealed_at"] else None,
                },
                cost_usd=sum(float(a["usd"]) for a in arms),
                stop_reason="running" if running else ("sealed" if b["sealed_at"] else "completed"),
            ))
        return runs


def loop_run(run_dir: Path, task: str, out: Path) -> Run:
    rows = [json.loads(x) for x in (run_dir / "trials.jsonl").read_text().splitlines() if x.strip()]
    base_seconds = rows[0]["summary"]["seconds"]
    best = rows[0]
    programs = []
    for i, t in enumerate(rows):
        s = t["summary"]
        trial_dir = run_dir / t["id"]
        code_path = trial_dir / "train.py"
        stamp = code_path.stat().st_mtime if code_path.exists() else 0.0
        passed = s.get("status") == "pass" and s.get("seconds") is not None
        programs.append(Program(
            key=t["id"],
            code=code_path.read_text() if code_path.exists() else "",
            language="python",
            parent=None if i == 0 else best["id"],
            timestamp=stamp,
            score=base_seconds / s["seconds"] if passed else None,
            correct=passed,
            feedback=f"{t.get('hypothesis', '')}\n\nChange: {t.get('change', '')}".strip(),
            metrics={k: v for k, v in s.items()} | {"usd": t.get("usd", 0.0)},
            metadata={"status": s.get("status"), "confirmed": s.get("confirmed", False)},
        ))
        if i and passed and s.get("confirmed") and s["seconds"] < best["summary"]["seconds"]:
            best = t
    final = run_dir / "final.json"
    return Run(
        path=out / "neon" / task / run_dir.name,
        task=task,
        goal=(run_dir / "system.md").read_text() if (run_dir / "system.md").exists() else task,
        programs=programs,
        config={"source": "local_loop", "run_dir": str(run_dir), "model": "gemini-4-neon",
                "final": json.loads(final.read_text()) if final.exists() else None,
                "score": "baseline median seconds / trial median seconds"},
        cost_usd=sum(t.get("usd", 0.0) for t in rows),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--pg-url", help="Postgres holding machine_learning.vlm_chat_experiment_*; read only")
    ap.add_argument("--loop-run", type=Path, action="append", default=[], help="a local loop runs/<stamp> directory")
    ap.add_argument("--loop-task", default="mnist_speed")
    args = ap.parse_args()

    runs = [loop_run(d, args.loop_task, args.out) for d in args.loop_run]
    if args.pg_url:
        runs += asyncio.run(atlas_runs(args.pg_url, args.out))
    for run in runs:
        s = write_run(run)
        best = s["best"]
        print(f"{run.path}: {s['programs']} programs, {s['correct_programs']} scored, "
              f"best {best['combined_score']:.4f} ({best['metadata'].get('arm', best['metadata']['source_key'])})"
              if best else f"{run.path}: {s['programs']} programs, none scored")
    print(f"{len(runs)} runs written under {args.out} at {datetime.now().isoformat(timespec='seconds')}")


if __name__ == "__main__":
    main()
