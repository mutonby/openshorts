"""Local project library using the same working files as the editor."""
import json
import heapq
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Query, Request

import project_files
from jsonfile import write_json_atomic
from local_store import require_local_admin

# Lowercase only, like project_files.JOB_ID: on a case-insensitive file system
# an uppercase id would name the same folder past its deleted marker and lease.
JOB = re.compile(r"^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$")


def directory(output_dir, job_id):
    if not JOB.fullmatch(job_id):
        raise HTTPException(404, "Project not found")
    root = Path(output_dir).resolve()
    path = root / job_id
    if path.is_symlink() or not path.is_dir() or project_files.deleted(root, job_id):
        raise HTTPException(404, "Project not found")
    return path


def read_project(path, canonical, *, compact=False):
    metadata = next(path.glob("*_metadata.json"), None)
    if metadata is None or metadata.is_symlink():
        return None
    try:
        data = json.loads(metadata.read_text())
        created = datetime.fromtimestamp(metadata.stat().st_mtime, timezone.utc).isoformat()
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("shorts"), list):
        return None
    base = metadata.name.removesuffix("_metadata.json")
    clips, videos = [], []
    for index, item in enumerate(data.get("shorts", [])):
        if not isinstance(item, dict):
            continue
        if isinstance(item.get("quality"), dict) and item["quality"].get("valid") is False:
            continue
        try:
            filename = os.path.basename(urlsplit(str(item.get("video_url") or "")).path)
        except ValueError:
            filename = ""
        filename = filename or canonical(str(path), base, index)
        video = path / filename
        try:
            size = video.stat().st_size
            if not size or not video.is_file() or video.is_symlink():
                continue
        except OSError:
            continue
        video_url = f"/videos/{path.name}/{filename}"
        if not compact:
            clips.append(dict(item, clip_index=index, video_url=video_url))
        videos.append({"id": f"{path.name}:{index}", "job_id": path.name, "clip_index": index,
            "title": item.get("title") or item.get("video_title_for_youtube_short") or "Short",
            "filename": filename, "size_bytes": size, "view_url": video_url,
            "download_url": video_url, "created_at": created})
    summary = {"job_id": path.name, "status": "completed", "title": data.get("title") or (videos[0]["title"] if videos else base),
        "clip_count": len(videos), "size_bytes": sum(video["size_bytes"] for video in videos),
        "created_at": created, "updated_at": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()}
    if compact:
        return {**summary, "videos": videos}
    state = {"v": 1, "clips": []}
    try:
        state_path = path / ".editor-state.json"
        if not state_path.is_symlink():
            saved = json.loads(state_path.read_text())
            if isinstance(saved, dict) and isinstance(saved.get("clips"), list):
                state = {"v": 1, "clips": [entry for entry in saved["clips"]
                    if isinstance(entry, dict) and type(entry.get("index")) is int]}
    except (OSError, ValueError):
        pass
    return {**summary,
        "result": {"clips": clips, "cost_analysis": data.get("cost_analysis")}, "project_state": state, "videos": videos}


def build_router(output_dir, canonical, job_lock):
    router = APIRouter()

    def page(limit, cursor, job_id):
        root = Path(output_dir())
        boundary = None
        if cursor:
            try:
                stamp, name = cursor.split("|", 1)
                if not JOB.fullmatch(name):
                    raise ValueError
                boundary = (int(stamp), name)
            except ValueError:
                raise HTTPException(400, "Invalid library cursor") from None

        def candidates():
            if not root.is_dir():
                return
            for path in (root / job_id,) if job_id else root.iterdir():
                if not JOB.fullmatch(path.name) or path.is_symlink() or not path.is_dir():
                    continue
                if project_files.deleted(root, path.name):
                    continue
                try:
                    value = (path.stat().st_mtime_ns, path.name)
                    if (boundary is None or value < boundary) and next(path.glob("*_metadata.json"), None):
                        yield value
                except FileNotFoundError:
                    continue

        entries = heapq.nlargest(limit + 1, candidates())
        rows = []
        for _, name in entries[:limit]:
            try:
                row = read_project(root / name, canonical, compact=True)
            except OSError:
                continue
            if row and row["clip_count"]:
                rows.append(row)
        next_cursor = f"{entries[limit - 1][0]}|{entries[limit - 1][1]}" if len(entries) > limit else None
        return rows, next_cursor

    @router.get("/api/projects")
    def list_projects(request: Request, limit: int = Query(50, ge=1, le=200),
                      cursor: str | None = Query(None, max_length=128)):
        require_local_admin(request)
        rows, next_cursor = page(limit, cursor, None)
        return {"projects": [{key: value for key, value in row.items() if key != "videos"} for row in rows],
                "next_cursor": next_cursor}

    @router.get("/api/history")
    def history(request: Request, limit: int = Query(50, ge=1, le=500),
                cursor: str | None = Query(None, max_length=128),
                job_id: str | None = Query(None, max_length=64)):
        require_local_admin(request)
        if job_id is not None and not JOB.fullmatch(job_id):
            raise HTTPException(404, "Project not found")
        rows, next_cursor = page(limit, cursor, job_id)
        return {"videos": [video for row in rows for video in row["videos"]],
                "projects": [{key: value for key, value in row.items() if key != "videos"} for row in rows],
                "next_cursor": next_cursor}

    @router.put("/api/projects/{job_id}/state")
    async def save_state(job_id: str, request: Request):
        require_local_admin(request)
        raw = await request.body()
        if len(raw) > 262144:
            raise HTTPException(413, "State too large")
        try:
            body = json.loads(raw)
            entries = body["clips"]
            if not isinstance(entries, list) or len(entries) > 100:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            raise HTTPException(400, "Invalid project state") from None
        async with job_lock(job_id):
            path = directory(output_dir(), job_id)
            try:
                lease = project_files.lock(output_dir(), job_id)
            except project_files.Busy:
                raise HTTPException(409, "This project is busy. Try again when it finishes.") from None
            try:
                path = directory(output_dir(), job_id)
                row = read_project(path, canonical)
                if row is None:
                    raise HTTPException(404, "Project not found")
                previous = {entry["index"]: entry for entry in row["project_state"].get("clips", [])}
                actual = {clip["clip_index"]: clip for clip in row["result"]["clips"]}
                for entry in entries:
                    index = entry.get("index") if isinstance(entry, dict) else None
                    if type(index) is not int or index not in actual:
                        continue
                    filename = actual[index]["video_url"].rsplit("/", 1)[-1]
                    old = previous.get(index) or {}
                    previous[index] = {"index": index, "original_file": old.get("original_file") or filename,
                        "server_file": filename, "active_layers": entry.get("active_layers")}
                write_json_atomic(path / ".editor-state.json", {"v": 1, "clips": list(previous.values())})
            finally:
                if lease:
                    lease.close()
        return {"success": True}

    return router
