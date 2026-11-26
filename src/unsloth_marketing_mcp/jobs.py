"""A small durable job queue: SQLite records plus one asyncio worker (one GPU job at a time).

Tools hand back a job id within a bounded wait, so no tool call outlives Claude Desktop's timeout.
Records survive restarts: a video that Studio was rendering is picked up again on the next start.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

TERMINAL = {"completed", "failed", "cancelled", "interrupted"}

Handler = Callable[["Job", "JobManager"], Awaitable[dict[str, Any]]]


class Job(dict):
    @property
    def id(self) -> str:
        return self["id"]

    @property
    def params(self) -> dict[str, Any]:
        return self["params"]


class JobStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, kind TEXT, status TEXT, stage TEXT, progress REAL,
                created REAL, updated REAL, params TEXT, result TEXT, error TEXT, studio_id TEXT,
                dedupe TEXT)"""
        )

    def _row(self, r: tuple) -> Job:
        keys = ("id", "kind", "status", "stage", "progress", "created", "updated", "params", "result", "error", "studio_id", "dedupe")
        d = dict(zip(keys, r))
        d["params"] = json.loads(d["params"] or "{}")
        d["result"] = json.loads(d["result"]) if d["result"] else None
        return Job(d)

    def create(self, kind: str, params: dict[str, Any], dedupe: Optional[str] = None) -> Job:
        jid = f"{kind[:3]}_{uuid.uuid4().hex[:10]}"
        now = time.time()
        self.db.execute(
            "INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (jid, kind, "queued", "queued", None, now, now, json.dumps(params), None, None, None, dedupe),
        )
        return self.get(jid)  # type: ignore[return-value]

    def find_active_duplicate(self, dedupe: str) -> Optional[Job]:
        r = self.db.execute(
            "SELECT * FROM jobs WHERE dedupe=? AND status IN ('queued','running') ORDER BY created DESC LIMIT 1",
            (dedupe,),
        ).fetchone()
        return self._row(r) if r else None

    def get(self, jid: str) -> Optional[Job]:
        r = self.db.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
        return self._row(r) if r else None

    def update(self, jid: str, **fields: Any) -> None:
        if "result" in fields and fields["result"] is not None:
            fields["result"] = json.dumps(fields["result"])
        fields["updated"] = time.time()
        cols = ", ".join(f"{k}=?" for k in fields)
        self.db.execute(f"UPDATE jobs SET {cols} WHERE id=?", (*fields.values(), jid))

    def recent(self, limit: int = 20) -> list[Job]:
        rows = self.db.execute("SELECT * FROM jobs ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
        return [self._row(r) for r in rows]

    def unfinished(self) -> list[Job]:
        rows = self.db.execute(
            "SELECT * FROM jobs WHERE status IN ('queued','running') ORDER BY created"
        ).fetchall()
        return [self._row(r) for r in rows]

    def queue_position(self, jid: str) -> Optional[int]:
        rows = self.db.execute("SELECT id FROM jobs WHERE status='queued' ORDER BY created").fetchall()
        ids = [r[0] for r in rows]
        return ids.index(jid) + 1 if jid in ids else None


class Cancelled(Exception):
    pass


class JobManager:
    def __init__(self, store: JobStore, handlers: dict[str, Handler]):
        self.store = store
        self.handlers = handlers
        self.queue: asyncio.Queue[str] = asyncio.Queue()
        self.current: Optional[str] = None
        self._worker: Optional[asyncio.Task] = None
        self._changed = asyncio.Event()
        self._cancel_requested: set[str] = set()
        self._recovered = False

    # -- lifecycle --------------------------------------------------------------------------
    def _ensure_worker(self) -> None:
        if not self._recovered:
            self._recovered = True
            for job in self.store.unfinished():
                # A video Studio already accepted can be followed again; anything else restarts.
                if job["kind"] == "video" and job["studio_id"]:
                    self.store.update(job.id, status="queued", stage="resuming")
                    self.queue.put_nowait(job.id)
                elif job["status"] == "queued":
                    self.queue.put_nowait(job.id)
                else:
                    self.store.update(job.id, status="interrupted", error="The connector restarted while this job ran. Submit it again.")
        if self._worker is None or self._worker.done():
            self._worker = asyncio.get_running_loop().create_task(self._run())

    async def _run(self) -> None:
        while True:
            jid = await self.queue.get()
            job = self.store.get(jid)
            if not job or job["status"] != "queued":
                continue
            self.current = jid
            self.store.update(jid, status="running", stage="starting")
            self._notify()
            try:
                result = await self.handlers[job["kind"]](job, self)
                self.store.update(jid, status="completed", stage="done", progress=100.0, result=result)
            except Cancelled:
                self.store.update(jid, status="cancelled", stage="cancelled")
            except Exception as e:  # report every failure on the job, keep the worker alive
                self.store.update(jid, status="failed", stage="failed", error=str(e) or type(e).__name__)
            finally:
                self.current = None
                self._cancel_requested.discard(jid)
                self._notify()

    def _notify(self) -> None:
        self._changed.set()
        self._changed = asyncio.Event()

    # -- API used by tools ------------------------------------------------------------------
    def submit(self, kind: str, params: dict[str, Any], dedupe: Optional[str] = None) -> tuple[Job, bool]:
        self._ensure_worker()
        if dedupe:
            dup = self.store.find_active_duplicate(dedupe)
            if dup:
                return dup, True
        job = self.store.create(kind, params, dedupe)
        self.queue.put_nowait(job.id)
        return job, False

    def progress(self, jid: str, stage: str, progress: Optional[float] = None, **extra: Any) -> None:
        if jid in self._cancel_requested:
            raise Cancelled()
        self.store.update(jid, stage=stage, progress=progress, **extra)

    def check_cancel(self, jid: str) -> None:
        if jid in self._cancel_requested:
            raise Cancelled()

    def request_cancel(self, jid: str) -> str:
        job = self.store.get(jid)
        if not job:
            return "unknown"
        if job["status"] == "queued":
            self.store.update(jid, status="cancelled", stage="cancelled")
            return "cancelled"
        if job["status"] == "running":
            self._cancel_requested.add(jid)
            return "cancelling"
        return job["status"]

    async def wait(self, jid: str, wait_s: float) -> Optional[Job]:
        self._ensure_worker()
        deadline = time.monotonic() + max(0.0, wait_s)
        while True:
            job = self.store.get(jid)
            if job is None or job["status"] in TERMINAL:
                return job
            left = deadline - time.monotonic()
            if left <= 0:
                return job
            try:
                await asyncio.wait_for(self._changed.wait(), timeout=min(left, 2.0))
            except asyncio.TimeoutError:
                pass
