"""Local project library using the same working files as the editor."""
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request

import project_files
from jsonfile import write_json_atomic
from local_store import require_local_admin

JOB = re.compile(r"^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$", re.I)


def directory(output_dir, job_id):
    if not JOB.fullmatch(job_id):
        raise HTTPException(404, "Project not found")
    root = Path(output_dir).resolve()
    path = root / job_id
    if path.is_symlink() or not path.is_dir() or project_files.deleted(root, job_id):
        raise HTTPException(404, "Project not found")
    return path


def read_project(path, canonical):
    metadata = next(path.glob("*_metadata.json"), None)
    if metadata is None or metadata.is_symlink():
        return None
    try:
        data = json.loads(metadata.read_text())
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
        clip = dict(item, clip_index=index, video_url=f"/videos/{path.name}/{filename}")
        clips.append(clip)
        videos.append({"id": f"{path.name}:{index}", "job_id": path.name, "clip_index": index,
            "title": item.get("title") or item.get("video_title_for_youtube_short") or "Short",
            "filename": filename, "size_bytes": size, "view_url": clip["video_url"],
            "download_url": clip["video_url"], "created_at": datetime.fromtimestamp(metadata.stat().st_mtime, timezone.utc).isoformat()})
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
    return {"job_id": path.name, "status": "completed", "title": data.get("title") or (videos[0]["title"] if videos else base),
        "clip_count": len(clips), "size_bytes": sum(video["size_bytes"] for video in videos),
        "created_at": datetime.fromtimestamp(metadata.stat().st_mtime, timezone.utc).isoformat(),
        "updated_at": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
        "result": {"clips": clips, "cost_analysis": data.get("cost_analysis")}, "project_state": state, "videos": videos}


def build_router(output_dir, canonical, job_lock):
    router = APIRouter()

    def projects():
        rows = []
        root = Path(output_dir())
        if root.is_dir():
            for path in root.iterdir():
                if JOB.fullmatch(path.name) and path.is_dir() and not path.is_symlink() and not project_files.deleted(root, path.name):
                    try:
                        row = read_project(path, canonical)
                        if row and row["clip_count"]:
                            rows.append(row)
                    except OSError:
                        continue
        return sorted(rows, key=lambda row: row["updated_at"], reverse=True)

    @router.get("/api/projects")
    async def list_projects(request: Request):
        require_local_admin(request)
        return {"projects": [{key: value for key, value in row.items() if key not in ("result", "videos")}
                             for row in projects()]}

    @router.get("/api/history")
    async def history(request: Request):
        require_local_admin(request)
        return {"videos": [video for row in projects() for video in row["videos"]]}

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
