"""FastAPI web UI for re-audit requests and human review.

The UI deliberately calls the same functions as ``auditor.cli`` so a browser
action and a CLI command produce identical database writes.
"""
from __future__ import annotations

import html
import json
import logging
import os
from pathlib import Path
from typing import Any, Iterable, Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from markupsafe import Markup

from auditor import db
from auditor.llm_client import HeuristicMockLLMClient
from auditor.reaudit import (
    DEFAULT_DEPS_PATH,
    DEFAULT_POLICIES_PATH,
    preview_reaudit,
    run_reaudit,
)
from auditor.review_queue import (
    get_review_item,
    list_review_items,
    record_review_decision,
    review_queue_summary,
)
from auditor.rules import load_policies

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = BASE_DIR / "templates"
DB_PATH = os.environ.get("AUDITOR_DB", "auditor.db")

app = FastAPI(title="Post-call compliance auditor", version="0.1.0")
templates = Jinja2Templates(directory=str(TEMPLATE_DIR))


def _db_path() -> Path:
    return Path(os.environ.get("AUDITOR_DB", DB_PATH))


def _connect():
    path = _db_path()
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    con = db.connect(str(path))
    db.init_schema(con)
    return con


def get_connection():
    """Public connection helper for tests and small scripts."""
    return _connect()


def _render(request: Request, name: str, context: dict[str, Any], status_code: int = 200):
    context.setdefault("request", request)
    return templates.TemplateResponse(
        request=request,
        name=name,
        context=context,
        status_code=status_code,
    )


def _wants_json(request: Request, form: Any = None) -> bool:
    if "application/json" in request.headers.get("accept", "").lower():
        return True
    if request.query_params.get("format", "").lower() == "json":
        return True
    if form is not None and str(form.get("format", "")).lower() == "json":
        return True
    return False


def _form_list(form: Any, *names: str) -> list[str]:
    values: list[str] = []
    for name in names:
        if hasattr(form, "getlist"):
            raw_values = form.getlist(name)
        else:
            raw = form.get(name)
            raw_values = [] if raw is None else [raw]
        for raw in raw_values:
            values.extend(part.strip() for part in str(raw).split(",") if part.strip())
    return list(dict.fromkeys(values))


def _selected_policies(form: Any) -> list[str]:
    return _form_list(form, "policies", "policy", "policy_ids", "policy_id")


def _include_dependents(form: Any) -> bool:
    raw = form.getlist("include_dependents") if hasattr(form, "getlist") else []
    if not raw:
        return True
    return str(raw[-1]).strip().lower() not in {"", "0", "false", "off", "no"}


def _policy_rows(con) -> list[dict[str, Any]]:
    db_versions = {
        str(row[0]): int(row[1])
        for row in con.execute("SELECT policy_id, MAX(version) FROM policies GROUP BY policy_id")
    }
    rows: dict[str, dict[str, Any]] = {}
    try:
        configured = load_policies(DEFAULT_POLICIES_PATH)
    except Exception:
        configured = {}
    for policy in configured:
        rows[policy.policy_id] = {
            "policy_id": policy.policy_id,
            "version": max(db_versions.get(policy.policy_id, 0), int(policy.version)),
            "type": policy.type.value if hasattr(policy.type, "value") else str(policy.type),
            "text": policy.text,
        }
    for policy_id, version in db_versions.items():
        rows.setdefault(
            policy_id,
            {"policy_id": policy_id, "version": version, "type": "local", "text": ""},
        )
    return sorted(rows.values(), key=lambda item: item["policy_id"])


def _job_row(row) -> dict[str, Any]:
    job_id, params_json, status, done, total = row[:5]
    params: dict[str, Any] = {}
    try:
        params = json.loads(params_json or "{}")
    except (TypeError, ValueError):
        params = {}
    total = int(total or 0)
    done = int(done or 0)
    percent = round((done / total) * 100.0, 1) if total else (100.0 if status == "DONE" else 0.0)
    return {
        "job_id": int(job_id),
        "params": params,
        "params_json": params_json,
        "status": status,
        "done": done,
        "total": total,
        "percent": percent,
        "progress": round(done / total, 4) if total else (1.0 if status == "DONE" else 0.0),
    }


def _jobs(con, limit: int = 25) -> list[dict[str, Any]]:
    rows = con.execute(
        "SELECT job_id, params_json, status, done, total FROM reaudit_jobs "
        "ORDER BY job_id DESC LIMIT ?",
        (int(limit),),
    ).fetchall()
    return [_job_row(row) for row in rows]


def _job(con, job_id: int) -> Optional[dict[str, Any]]:
    row = con.execute(
        "SELECT job_id, params_json, status, done, total FROM reaudit_jobs WHERE job_id = ?",
        (int(job_id),),
    ).fetchone()
    return _job_row(row) if row else None


def _preview_dict(preview) -> dict[str, Any]:
    if hasattr(preview, "to_dict"):
        return preview.to_dict()
    return dict(preview)


def _highlight_html(text: str, spans: Iterable[tuple[Any, Any]]) -> Markup:
    """Escape transcript text and wrap evidence character spans in ``<mark>``."""
    text = text or ""
    cleaned: list[tuple[int, int]] = []
    for start, end in spans:
        if start is None or end is None:
            continue
        start, end = int(start), int(end)
        start, end = max(0, start), min(len(text), end)
        if start < end:
            cleaned.append((start, end))
    if not cleaned:
        return Markup(html.escape(text))
    cleaned.sort()
    merged: list[tuple[int, int]] = []
    for start, end in cleaned:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    parts: list[str] = []
    cursor = 0
    for start, end in merged:
        parts.append(html.escape(text[cursor:start]))
        parts.append("<mark>" + html.escape(text[start:end]) + "</mark>")
        cursor = end
    parts.append(html.escape(text[cursor:]))
    return Markup("".join(parts))


def _prepare_detail(detail: dict[str, Any]) -> dict[str, Any]:
    prepared = dict(detail)
    turns = []
    for turn in prepared.get("turns") or []:
        item = dict(turn)
        spans = [
            (highlight.get("char_start"), highlight.get("char_end"))
            for highlight in item.get("highlights") or []
        ]
        item["highlighted_html"] = _highlight_html(item.get("text", ""), spans)
        turns.append(item)
    prepared["turns"] = turns
    return prepared


def _decision_value(raw: str) -> str:
    normalized = str(raw or "").strip().upper().replace(" ", "_").replace("-", "_")
    aliases = {
        "CONFIRM": "CONFIRM_VIOLATION",
        "CONFIRMED": "CONFIRM_VIOLATION",
        "CONFIRM_VIOLATION": "CONFIRM_VIOLATION",
        "VIOLATION": "CONFIRM_VIOLATION",
        "FALSE_POSITIVE": "FALSE_POSITIVE",
        "FALSEPOSITIVE": "FALSE_POSITIVE",
        "FALSE": "FALSE_POSITIVE",
        "ESCALATE": "ESCALATE",
        "ESCALATED": "ESCALATE",
    }
    return aliases.get(normalized, normalized)


def _run_reaudit_job(
    job_id: int,
    policies: list[str],
    since: Optional[str],
    until: Optional[str],
    include_dependents: bool,
) -> None:
    con = _connect()
    try:
        run_reaudit(
            con,
            policies or None,
            since=since,
            until=until,
            include_dependents=include_dependents,
            job_id=job_id,
            llm_client=HeuristicMockLLMClient(),
            policies_path=DEFAULT_POLICIES_PATH,
            deps_path=DEFAULT_DEPS_PATH,
            sync=True,
        )
    except Exception:  # the job row must never stay RUNNING forever
        try:
            with con:
                con.execute(
                    "UPDATE reaudit_jobs SET status = 'FAILED' WHERE job_id = ?",
                    (int(job_id),),
                )
        except Exception:
            pass
        logger.exception("Re-audit job %s failed", job_id)
    finally:
        con.close()


@app.get("/", include_in_schema=False)
def index():
    return RedirectResponse(url="/review", status_code=303)


@app.get("/reaudit", response_class=HTMLResponse)
def reaudit_page(request: Request):
    con = _connect()
    try:
        active_job_id = request.query_params.get("job_id")
        context = {
            "policies": _policy_rows(con),
            "jobs": _jobs(con),
            "selected": request.query_params.getlist("policies")
            + request.query_params.getlist("policy"),
            "since": request.query_params.get("since", ""),
            "until": request.query_params.get("until", ""),
            "include_dependents": request.query_params.get("include_dependents", "1")
            not in {"0", "false", "off"},
            "preview": None,
            "active_job_id": active_job_id,
            "error": None,
        }
        if active_job_id:
            try:
                context["active_job"] = _job(con, int(active_job_id))
            except (TypeError, ValueError):
                context["active_job"] = None
        return _render(request, "reaudit.html", context)
    finally:
        con.close()


@app.post("/reaudit/preview", response_class=HTMLResponse)
async def reaudit_preview(request: Request):
    form = await request.form()
    selected = _selected_policies(form)
    since = str(form.get("since") or "").strip() or None
    until = str(form.get("until") or "").strip() or None
    include_dependents = _include_dependents(form)
    con = _connect()
    try:
        try:
            preview = preview_reaudit(
                con,
                selected or None,
                since=since,
                until=until,
                include_dependents=include_dependents,
                policies_path=DEFAULT_POLICIES_PATH,
                deps_path=DEFAULT_DEPS_PATH,
            )
        except Exception as exc:
            if _wants_json(request, form):
                return JSONResponse({"error": str(exc)}, status_code=400)
            return _render(
                request,
                "reaudit.html",
                {
                    "policies": _policy_rows(con),
                    "jobs": _jobs(con),
                    "selected": selected,
                    "since": since or "",
                    "until": until or "",
                    "include_dependents": include_dependents,
                    "preview": None,
                    "active_job_id": None,
                    "error": str(exc),
                },
                status_code=400,
            )
        payload = _preview_dict(preview)
        if _wants_json(request, form):
            return JSONResponse(payload)
        return _render(
            request,
            "reaudit.html",
            {
                "policies": _policy_rows(con),
                "jobs": _jobs(con),
                "selected": selected,
                "since": since or "",
                "until": until or "",
                "include_dependents": include_dependents,
                "preview": payload,
                "active_job_id": None,
                "error": None,
            },
        )
    finally:
        con.close()


@app.post("/reaudit/run")
async def reaudit_run(request: Request, background_tasks: BackgroundTasks):
    form = await request.form()
    selected = _selected_policies(form)
    since = str(form.get("since") or "").strip() or None
    until = str(form.get("until") or "").strip() or None
    include_dependents = _include_dependents(form)
    con = _connect()
    try:
        try:
            preview = preview_reaudit(
                con,
                selected or None,
                since=since,
                until=until,
                include_dependents=include_dependents,
                policies_path=DEFAULT_POLICIES_PATH,
                deps_path=DEFAULT_DEPS_PATH,
            )
        except Exception as exc:
            if _wants_json(request, form):
                return JSONResponse({"error": str(exc)}, status_code=400)
            return _render(
                request,
                "reaudit.html",
                {
                    "policies": _policy_rows(con),
                    "jobs": _jobs(con),
                    "selected": selected,
                    "since": since or "",
                    "until": until or "",
                    "include_dependents": include_dependents,
                    "preview": None,
                    "active_job_id": None,
                    "error": str(exc),
                },
                status_code=400,
            )
        params = {
            "requested_policies": selected,
            "since": since,
            "until": until,
            "include_dependents": include_dependents,
            "source": "ui",
        }
        with con:
            cursor = con.execute(
                "INSERT INTO reaudit_jobs (params_json, status, done, total) VALUES (?,?,?,?)",
                (json.dumps(params, sort_keys=True), "QUEUED", 0, int(preview.affected_calls)),
            )
            job_id = int(cursor.lastrowid)
        background_tasks.add_task(
            _run_reaudit_job, job_id, selected, since, until, include_dependents
        )
        if _wants_json(request, form):
            return JSONResponse(
                {
                    "job_id": job_id,
                    "status": "QUEUED",
                    "done": 0,
                    "total": int(preview.affected_calls),
                    "affected_calls": int(preview.affected_calls),
                    "estimated_llm_calls": int(preview.estimated_llm_calls),
                },
                status_code=202,
            )
        return RedirectResponse(url=f"/reaudit?job_id={job_id}", status_code=303)
    finally:
        con.close()


@app.get("/reaudit/jobs/{job_id}")
@app.get("/reaudit/jobs/{job_id}/status")
def reaudit_job_status(job_id: int):
    con = _connect()
    try:
        job = _job(con, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="re-audit job not found")
        return JSONResponse(job)
    finally:
        con.close()


@app.get("/review", response_class=HTMLResponse)
def review_page(request: Request):
    status = request.query_params.get("status", "OPEN")
    reason = request.query_params.get("reason") or None
    call_id = request.query_params.get("call_id") or None
    item_id = request.query_params.get("item_id")
    try:
        limit = int(request.query_params.get("limit", 200))
    except (TypeError, ValueError):
        limit = 200
    con = _connect()
    try:
        items = list_review_items(
            con,
            status=None if str(status).lower() == "all" else status,
            reason=reason,
            call_id=call_id,
            limit=limit,
        )
        detail = None
        selected_item_id = None
        if item_id:
            try:
                selected_item_id = int(item_id)
                detail = get_review_item(con, selected_item_id)
                detail = _prepare_detail(detail) if detail else None
            except (TypeError, ValueError):
                detail = None
        return _render(
            request,
            "review.html",
            {
                "items": items,
                "summary": review_queue_summary(con),
                "status": status,
                "reason": reason or "",
                "call_id": call_id or "",
                "detail": detail,
                "selected_item_id": selected_item_id,
            },
        )
    finally:
        con.close()


@app.get("/review/{item_id}", response_class=HTMLResponse)
def review_detail(request: Request, item_id: int):
    con = _connect()
    try:
        detail = get_review_item(con, item_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="review item not found")
        return _render(
            request,
            "review.html",
            {
                "items": list_review_items(con, limit=200),
                "summary": review_queue_summary(con),
                "status": "all",
                "reason": "",
                "call_id": "",
                "detail": _prepare_detail(detail),
                "selected_item_id": item_id,
            },
        )
    finally:
        con.close()


@app.post("/review/{item_id}/decide")
async def review_decide(request: Request, item_id: int):
    form = await request.form()
    decision = _decision_value(str(form.get("decision") or ""))
    note = str(form.get("note") or "").strip() or None
    reviewer = str(form.get("reviewer") or form.get("reviewer_id") or "ui_reviewer").strip()
    con = _connect()
    try:
        try:
            result = record_review_decision(
                con,
                item_id,
                reviewer=reviewer,
                decision=decision,
                note=note,
            )
        except KeyError as exc:
            if _wants_json(request, form):
                return JSONResponse({"error": str(exc)}, status_code=404)
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            if _wants_json(request, form):
                return JSONResponse({"error": str(exc)}, status_code=400)
            return _render(
                request,
                "review.html",
                {
                    "items": list_review_items(con, limit=200),
                    "summary": review_queue_summary(con),
                    "status": "all",
                    "reason": "",
                    "call_id": "",
                    "detail": _prepare_detail(get_review_item(con, item_id)),
                    "selected_item_id": item_id,
                    "error": str(exc),
                },
                status_code=400,
            )
        if _wants_json(request, form):
            return JSONResponse(result)
        return RedirectResponse(url=f"/review/{item_id}", status_code=303)
    finally:
        con.close()


def create_app() -> FastAPI:
    """Factory for ASGI servers that prefer an explicit app object."""
    return app
