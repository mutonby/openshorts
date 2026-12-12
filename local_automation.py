"""Durable local channel and generated-video automation, without a Cloud plan."""
import asyncio
import hashlib
import fcntl
import json
import logging
import os
import re
import time
import uuid
from datetime import datetime, timezone
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from local_store import QUEUE_ORDER, RECORD_STATUS, WORKFLOW_ID, Store, require_local_admin
from security_utils import assert_public_url

CLIP_FIELDS = {"exact_range", "framing_method", "captions", "auto_hook",
    "auto_hook_style", "auto_hook_design",
    "endcard_settings", "intro_id", "color_filter", "source_audio_language"}
logger = logging.getLogger(__name__)


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def scheduled(value):
    if value is None:
        return now_iso()
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError
        return parsed.astimezone(timezone.utc).isoformat()
    except (ValueError, AttributeError):
        raise HTTPException(400, "Schedule must include a timezone.") from None


class Workflow(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=120)
    kind: str = Field(default="channel", pattern=r"^(channel|generated)$")
    source_url: str | None = Field(default=None, max_length=2083)
    rights_acknowledged: bool = False
    enabled: bool = False
    interval_minutes: int = Field(default=360, ge=15, le=10080, strict=True)
    output_format: str = Field(default="vertical", pattern=r"^(vertical|horizontal|square)$")
    clip_min_seconds: int = Field(default=15, ge=5, le=595, strict=True)
    clip_max_seconds: int = Field(default=60, ge=10, le=600, strict=True)
    target_clips: int = Field(default=3, ge=1, le=60, strict=True)
    min_publish_score: int | None = Field(default=None, ge=0, le=100, strict=True)
    autopublish: bool = False
    platforms: list[str] = Field(default_factory=list, max_length=9)
    pinterest_board_id: str | None = Field(default=None, pattern=r"^[0-9]{1,32}$")
    publish_hour: int = Field(default=17, ge=0, le=23, strict=True)
    timezone: str = Field(default="UTC", max_length=100)
    batch_minutes: int = Field(default=20, ge=1, le=180, strict=True)
    max_videos_per_check: int = Field(default=1, ge=1, le=10, strict=True)
    clip_settings: dict = Field(default_factory=dict)
    template_id: str = Field(default="narrated-story", max_length=80)
    prompt: str = Field(default="", max_length=10000)
    schedule_interval_hours: int = Field(default=24, ge=1, le=720, strict=True)
    require_approval: bool = True

    @field_validator("name", "prompt", mode="before")
    @classmethod
    def strip_text(cls, value):
        return value.strip() if isinstance(value, str) else value

    @model_validator(mode="after")
    def check(self):
        import social_platforms
        if self.kind == "channel":
            parsed = urlsplit(self.source_url or "")
            host = (parsed.hostname or "").lower().removeprefix("www.")
            if parsed.scheme != "https" or host not in ("youtube.com", "twitch.tv", "kick.com"):
                raise ValueError("Use an authorized public YouTube, Twitch, or Kick channel URL.")
            if parsed.username or parsed.password:
                raise ValueError("A channel URL cannot contain credentials.")
            if not self.rights_acknowledged:
                raise ValueError("Confirm that you may use the source channel's videos.")
        elif not self.prompt.strip():
            raise ValueError("Enter a prompt or script for generated videos.")
        if self.clip_max_seconds < self.clip_min_seconds + 5:
            raise ValueError("Maximum clip length must exceed the minimum by at least five seconds.")
        if self.kind == "channel" and self.clip_min_seconds > self.batch_minutes * 60:
            raise ValueError("The batch window must fit the minimum clip duration.")
        if set(self.clip_settings) - CLIP_FIELDS:
            raise ValueError("Unsupported clip settings.")
        import endcard
        import framing
        import hook_design
        import media_library
        import video_looks
        from hooks import HOOK_STYLES
        settings = self.clip_settings
        for flag in ("exact_range", "captions", "auto_hook"):
            if settings.get(flag) is not None and type(settings[flag]) is not bool:
                raise ValueError("Caption and generation toggles must be true or false.")
        if settings.get("framing_method") is not None and (not isinstance(settings["framing_method"], str) or settings["framing_method"] not in framing.FRAMING_METHODS):
            raise ValueError("Choose an available framing mode.")
        if settings.get("color_filter") is not None and (not isinstance(settings["color_filter"], str) or settings["color_filter"] not in video_looks.LOOKS):
            raise ValueError("Choose an available color look.")
        if settings.get("auto_hook_style") is not None and (not isinstance(settings["auto_hook_style"], str) or settings["auto_hook_style"] not in HOOK_STYLES):
            raise ValueError("Choose an available opening title style.")
        if settings.get("intro_id") is not None and not isinstance(settings["intro_id"], str):
            raise ValueError("Choose an available opening intro.")
        media_library.intro_duration(settings.get("intro_id"))
        if settings.get("source_audio_language") is not None:
            from youtube_io import normalize_audio_language
            language = normalize_audio_language(settings["source_audio_language"])
            if not language or "youtube.com" not in (urlsplit(self.source_url or "").hostname or ""):
                raise ValueError("Choose a source audio language for a YouTube channel.")
            settings["source_audio_language"] = language
        if settings.get("auto_hook_design") is not None:
            design = settings["auto_hook_design"]
            settings["auto_hook_design"] = hook_design.generation_config(design if isinstance(design, str) else json.dumps(design))
        if settings.get("endcard_settings") is not None:
            settings["endcard_settings"] = endcard.generation_config(settings["endcard_settings"], allow_asset=True)
        if self.kind == "generated":
            from local_generation import TEMPLATES
            if self.template_id not in TEMPLATES:
                raise ValueError("Choose an available local video template.")
        if any(platform not in social_platforms.PLATFORMS for platform in self.platforms):
            raise ValueError("Unsupported publishing platform.")
        if self.autopublish and not self.platforms:
            raise ValueError("Select a publishing platform.")
        if self.autopublish and "pinterest" in self.platforms and not self.pinterest_board_id:
            raise ValueError("Choose a Pinterest board.")
        try:
            ZoneInfo(self.timezone)
        except ZoneInfoNotFoundError:
            raise ValueError("Choose a valid timezone.") from None
        return self


class PreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    workflow_id: str | None = None
    template_id: str = "narrated-story"
    prompt: str = Field(min_length=1, max_length=10000)
    count: int = Field(default=3, ge=1, le=10, strict=True)
    scenes: int = Field(default=4, ge=1, le=8, strict=True)
    language: str = Field(default="en", pattern=r"^[a-z]{2,3}$")
    voice: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_+.-]{1,80}$")

    @field_validator("prompt", mode="before")
    @classmethod
    def strip_prompt(cls, value):
        return value.strip() if isinstance(value, str) else value


class QueueRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    preview_id: str
    idea_ids: list[str] = Field(min_length=1, max_length=10)
    workflow_id: str | None = None
    scheduled_date: str | None = None
    approved: bool = False


class Approval(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scheduled_date: str | None = None


class QueueEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str | None = Field(default=None, min_length=1, max_length=180)
    script: str | None = Field(default=None, min_length=1, max_length=3000)
    visual_prompt: str | None = Field(default=None, max_length=2000)
    scheduled_date: str | None = None

    @field_validator("title", "script", "visual_prompt", mode="before")
    @classmethod
    def strip_text(cls, value):
        return value.strip() if isinstance(value, str) else value


class QueueOrder(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entry_ids: list[str] = Field(min_length=1, max_length=500)


def _get_public(url):
    """Bounded public fetch; redirects are validated again at every hop."""
    import ssrf_guard
    for _ in range(4):
        assert_public_url(url)
        with ssrf_guard.guarded(), httpx.Client(timeout=20, trust_env=False, follow_redirects=False) as client:
            with client.stream("GET", url, headers={"User-Agent": "OpenShorts channel reader"}) as response:
                if response.is_redirect:
                    from urllib.parse import urljoin
                    url = urljoin(url, response.headers["location"])
                    continue
                response.raise_for_status()
                chunks, size = [], 0
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > 2 * 1024 * 1024:
                        raise ValueError("The channel response is too large.")
                    chunks.append(chunk)
                return b"".join(chunks)
    raise ValueError("The channel redirected too many times.")


def channel_videos(source_url):
    parsed = urlsplit(source_url)
    host = (parsed.hostname or "").removeprefix("www.")
    if host == "youtube.com":
        match = re.search(r"/channel/(UC[A-Za-z0-9_-]{22})(?:/|$)", parsed.path)
        if match:
            channel = match[1]
        else:
            page = _get_public(source_url).decode("utf-8", "replace")
            match = re.search(r'"(?:externalId|channelId)"\s*:\s*"(UC[A-Za-z0-9_-]{22})"', page)
            if not match:
                raise ValueError("Could not identify this public channel.")
            channel = match[1]
        import xml.etree.ElementTree as ET
        document = ET.fromstring(_get_public(f"https://www.youtube.com/feeds/videos.xml?channel_id={channel}"))
        namespace = {"a": "http://www.w3.org/2005/Atom", "yt": "http://www.youtube.com/xml/schemas/2015"}
        return [{"id": entry.findtext("yt:videoId", namespaces=namespace),
            "title": entry.findtext("a:title", namespaces=namespace) or "Video",
            "published_at": entry.findtext("a:published", namespaces=namespace),
            "url": f"https://www.youtube.com/watch?v={entry.findtext('yt:videoId', namespaces=namespace)}"}
            for entry in document.findall("a:entry", namespace)][:20]
    if host == "twitch.tv":
        import channel_watch
        return [{"id": str(video["id"]), "url": video["url"], "title": video.get("title") or "Broadcast",
                 "published_at": None, "live": video.get("live", False)}
                for video in channel_watch.recent(source_url)][:20]
    if host == "kick.com":
        # yt-dlp handles public Kick channel recordings; all network access
        # remains under the same guarded connection policy as other ingest.
        import ssrf_guard
        from yt_dlp import YoutubeDL
        with ssrf_guard.guarded(), YoutubeDL({"quiet": True, "extract_flat": True, "playlistend": 20}) as client:
            result = client.extract_info(source_url.rstrip("/") + "/videos", download=False)
        return [{"id": str(entry["id"]), "url": entry.get("webpage_url") or entry["url"],
                 "title": entry.get("title") or "Broadcast", "published_at": None,
                 "duration": entry.get("duration"), "live": entry.get("is_live", False)}
                for entry in (result or {}).get("entries", []) if entry.get("id")][:20]
    raise ValueError("Unsupported channel")


class Runner:
    # Consecutive checks a processing run's job may be unknown before the
    # run is marked for review (a restart re-adds resumed jobs first).
    MISSING_CHECKS = 10

    def __init__(self, output_dir, *, submit, job_status, publish, render_generated, preview, templates,
                 list_channel=channel_videos, probe=None, is_active=lambda: True):
        self.output_dir = output_dir
        self.submit = submit
        self.job_status = job_status
        self.publish = publish
        self.render_generated = render_generated
        self.preview = preview
        self.templates = templates
        self.list_channel = list_channel
        self.probe = probe
        self.is_active = is_active
        self.lock = asyncio.Lock()

    @property
    def store(self):
        return Store(self.output_dir())

    def _runtime_update(self, snapshot, **changes):
        with self.store.transaction() as connection:
            current = Store.read(connection, "workflows", snapshot["id"])
            if current is not None and current.get("revision", 0) == snapshot.get("revision", 0):
                current.update(changes)
                Store.write(connection, "workflows", current["id"], current)

    @staticmethod
    def _unchanged(current, snapshot):
        return current is not None and current.get("revision", 0) == snapshot.get("revision", 0)

    async def check(self, ident, *, manual=False):
        async with self.lock:
            if not self.is_active():
                raise HTTPException(503, "This automation worker is handing over. Try again shortly.")
            workflow = self.store.get("workflows", ident)
            if workflow is None:
                raise HTTPException(404, "Automation not found")
            if not manual and not workflow["enabled"]:
                return {"runs": [], "message": "Automation is paused"}
            if workflow["kind"] == "generated":
                request = PreviewRequest(workflow_id=ident, template_id=workflow["template_id"], prompt=workflow["prompt"], count=1)
                preview = await self.make_preview(request)
                current = self.store.get("workflows", ident)
                if not self._unchanged(current, workflow) or not self.is_active():
                    return {"queue": [], "message": "Automation settings changed; review the storyboard before queuing it"}
                result = self.enqueue(QueueRequest(preview_id=preview["preview_id"],
                    idea_ids=[idea["id"] for idea in preview["ideas"]], workflow_id=ident,
                    approved=not workflow.get("require_approval", True)))
                self._runtime_update(workflow, next_run_at=time.time() + workflow["schedule_interval_hours"] * 3600)
                return result
            entries = await asyncio.to_thread(self.list_channel, workflow["source_url"])
            if not manual and not workflow.get("channel_baselined"):
                with self.store.transaction() as connection:
                    current_workflow = Store.read(connection, "workflows", ident)
                    if not self._unchanged(current_workflow, workflow):
                        return {"runs": [], "message": "Automation was changed or stopped"}
                    for video in entries:
                        if video.get("id") and not video.get("published_at"):
                            key = hashlib.sha256(f"{ident}:{video['id']}".encode()).hexdigest()
                            Store.write(connection, "channel_baseline", key, {"workflow_id": ident, "video_id": video["id"]})
                    current_workflow["channel_baselined"] = True
                    Store.write(connection, "workflows", ident, current_workflow)
            results = []
            new_videos = 0
            for entry in entries:
                if new_videos >= workflow["max_videos_per_check"]:
                    break
                if not entry.get("id") or entry.get("live"):
                    continue
                baseline_key = hashlib.sha256(f"{ident}:{entry['id']}".encode()).hexdigest()
                if not manual and self.store.get("channel_baseline", baseline_key):
                    continue
                if not manual and entry.get("published_at") and entry["published_at"] < workflow["created_at"]:
                    continue
                duration = entry.get("duration")
                if workflow.get("batch_minutes") and duration is None and self.probe:
                    duration = await self.probe(entry["url"])
                ranges = [(None, None)]
                if duration and duration > workflow["batch_minutes"] * 60:
                    step = workflow["batch_minutes"] * 60
                    if duration > 24 * 3600:
                        raise ValueError("Split recordings longer than 24 hours into separate sources")
                    ranges = [(start, min(start + step, duration)) for start in range(0, int(duration), step)]
                    if len(ranges) > 1 and ranges[-1][1] - ranges[-1][0] < workflow["clip_min_seconds"]:
                        ranges[-2] = (ranges[-2][0], ranges[-1][1])
                        ranges.pop()
                submitted = False
                for start, end in ranges:
                    key = hashlib.sha256(f"{ident}:{entry['id']}:{start}".encode()).hexdigest()[:32]
                    with self.store.transaction() as connection:
                        current_workflow = Store.read(connection, "workflows", ident)
                        if not self._unchanged(current_workflow, workflow) or not self.is_active():
                            return {"runs": results, "message": "Automation was changed or stopped"}
                        if Store.read(connection, "runs", key):
                            continue
                        run = {"id": key, "workflow_id": ident, "video_url": entry["url"], "title": entry["title"],
                            "status": "submitting", "created_at": now_iso(), "job_id": None,
                            "message": "Submitting the source", "posted": [], "source_start": start, "source_end": end}
                        Store.write(connection, "runs", key, run)
                    payload = {"url": entry["url"], "acknowledged": True, "output_format": workflow["output_format"],
                        "target_clips": workflow["target_clips"], "clip_min_seconds": workflow["clip_min_seconds"],
                        "clip_max_seconds": workflow["clip_max_seconds"], **workflow["clip_settings"]}
                    if start is not None:
                        payload.update(source_start=start, source_end=end)
                    try:
                        response = await self.submit(payload)
                        run.update(status="processing", job_id=response["job_id"], message="Processing the source")
                    except Exception as error:
                        run.update(status="failed", message=f"Submission failed: {type(error).__name__}. Check the source before retrying.")
                    self.store.put("runs", key, run)
                    results.append(run)
                    submitted = True
                if submitted:
                    new_videos += 1
            self._runtime_update(workflow, last_checked_at=now_iso(), next_run_at=time.time() + workflow["interval_minutes"] * 60)
            return {"runs": results, "message": "No new eligible videos" if not results else "Sources submitted"}

    async def make_preview(self, body):
        if body.workflow_id and not self.store.get("workflows", body.workflow_id):
            raise HTTPException(404, "Automation not found")
        excluded = [idea["title"] for row in self.store.all("previews", 1000) for idea in row.get("ideas", [])]
        try:
            result = await self.preview(body.model_dump(), excluded)
        except HTTPException:
            raise
        except Exception as error:
            raise HTTPException(502, "The local model could not produce a valid storyboard. Check its endpoint and model, then retry.") from error
        if not result.get("ideas"):
            raise HTTPException(422, "No new ideas were generated. Change the prompt and try again.")
        with self.store.transaction() as connection:
            seen = {value.strip().casefold() for value in excluded}
            ideas = []
            for idea in result["ideas"]:
                normalized = idea["title"].strip().casefold()
                key = hashlib.sha256(normalized.encode()).hexdigest()
                if normalized not in seen and not Store.read(connection, "idea_titles", key):
                    ideas.append({**idea, "id": uuid.uuid4().hex})
                    seen.add(normalized)
                    Store.write(connection, "idea_titles", key, {"title": idea["title"]})
            if not ideas:
                raise HTTPException(409, "These ideas were already generated. Change the prompt.")
            record = {**result, "preview_id": uuid.uuid4().hex, "ideas": ideas, "settings": body.model_dump(), "created_at": now_iso()}
            Store.write(connection, "previews", record["preview_id"], record)
        return record

    def enqueue(self, body):
        preview = self.store.get("previews", body.preview_id)
        if preview is None:
            raise HTTPException(404, "Preview not found")
        available = {idea["id"]: idea for idea in preview["ideas"]}
        if len(set(body.idea_ids)) != len(body.idea_ids) or set(body.idea_ids) - set(available):
            raise HTTPException(400, "Choose ideas from this preview.")
        if body.workflow_id and not self.store.get("workflows", body.workflow_id):
            raise HTTPException(404, "Automation not found")
        result = []
        with self.store.transaction() as connection:
            if body.workflow_id and not Store.read(connection, "workflows", body.workflow_id):
                raise HTTPException(404, "Automation not found")
            for idea_id in body.idea_ids:
                ident = hashlib.sha256(f"{body.preview_id}:{idea_id}".encode()).hexdigest()[:32]
                entry = Store.read(connection, "queue", ident)
                if entry is None:
                    entry = {"id": ident, "workflow_id": body.workflow_id, "preview_id": body.preview_id,
                        "idea": available[idea_id], "settings": preview["settings"], "job_id": str(uuid.uuid4()),
                        "status": "approved" if body.approved else "draft", "scheduled_date": scheduled(body.scheduled_date),
                        "created_at": now_iso(), "message": "Ready to generate" if body.approved else "Awaiting approval"}
                    Store.write(connection, "queue", ident, entry)
                    Store.write(connection, "queue_jobs", entry["job_id"], {"queue_id": ident})
                result.append(entry)
        return {"queue": result}

    async def reconcile(self):
        runs = await asyncio.to_thread(
            self.store.all, "runs", None,
            where=f"{RECORD_STATUS} IN ('publishing', 'submitting', 'processing')",
        )
        for run in runs:
            if run["status"] == "publishing":
                run.update(status="publish_unconfirmed", message="The app restarted while publishing. Reconcile the social calendar before retrying.")
                self.store.put("runs", run["id"], run)
            if run["status"] == "submitting":
                run.update(status="unconfirmed", message="The app restarted during submission. Check recent jobs before submitting again.")
                self.store.put("runs", run["id"], run)
            if run["status"] != "processing" or not run.get("job_id"):
                continue
            job = await self.job_status(run["job_id"])
            if not job or job.get("status") in ("cancelled", "canceled"):
                # A cancelled job, or one this API no longer knows (removed,
                # or lost in a restart), never finishes: after a few checks
                # the run says so instead of staying "processing" forever.
                missing = int(run.get("missing_checks") or 0) + 1
                if job or missing >= self.MISSING_CHECKS:
                    with self.store.transaction() as connection:
                        current = Store.read(connection, "runs", run["id"])
                        if current is not None and current["status"] == "processing":
                            current.update(status="unconfirmed", missing_checks=missing, message=(
                                "The job was cancelled; no clips were published." if job else
                                "The job is no longer known to this server. Check recent projects before running again."))
                            Store.write(connection, "runs", run["id"], current)
                    print(f"⚠️ Automation run {run['id']}: job {run['job_id']} "
                          f"{'was cancelled' if job else 'is no longer known'}; marked for review.")
                else:
                    with self.store.transaction() as connection:
                        current = Store.read(connection, "runs", run["id"])
                        if current is not None and current["status"] == "processing":
                            current["missing_checks"] = missing
                            Store.write(connection, "runs", run["id"], current)
                continue
            if job.get("status") not in ("completed", "failed"):
                continue
            clips = (job.get("result") or {}).get("clips") or []
            with self.store.transaction() as connection:
                current = Store.read(connection, "runs", run["id"])
                if current is None or current["status"] != "processing":
                    continue
                workflow = Store.read(connection, "workflows", run["workflow_id"])
                can_publish = workflow and workflow["autopublish"] and workflow["enabled"] and job["status"] == "completed"
                current.update(status="publishing" if can_publish else job["status"],
                    message="Scheduling qualifying clips" if can_publish else (
                        "Clips ready for review" if job["status"] == "completed" else "Source processing failed"))
                Store.write(connection, "runs", run["id"], current)
                run = current
            if can_publish:
                minimum = workflow.get("min_publish_score")
                qualified = [clip for clip in clips if minimum is None or
                    (type(clip.get("predicted_score")) in (int, float) and clip["predicted_score"] >= minimum)]
                try:
                    stopped = False
                    for offset, clip in enumerate(qualified):
                        if not self._unchanged(self.store.get("workflows", workflow["id"]), workflow) or not self.is_active():
                            stopped = True
                            break
                        response = await self.publish(run["job_id"], clip.get("clip_index", clips.index(clip)), workflow, offset,
                                                      f"{run['id']}:{clip.get('clip_index', offset)}")
                        run["posted"].append(response)
                        self.store.put("runs", run["id"], run)
                    run.update(status="completed", message=("Automation changed or stopped; review the remaining clips" if stopped else
                        "Clips scheduled" if qualified else "No clips met the publishing score; review them manually"))
                except Exception as error:
                    run.update(status="publish_unconfirmed", message=f"Publishing needs review ({type(error).__name__}); no automatic duplicate retry")
            self.store.put("runs", run["id"], run)

    async def process_queue(self):
        while self.is_active():
            pending = await asyncio.to_thread(
                self.store.all, "queue", 1,
                where=f"{RECORD_STATUS}='approved' AND json_extract(data, '$.scheduled_date') <= ?",
                params=(now_iso(),), order=QUEUE_ORDER,
            )
            if not pending:
                break
            entry = pending[0]
            with self.store.transaction() as connection:
                current = Store.read(connection, "queue", entry["id"])
                if current is None or current["status"] != "approved" or current["scheduled_date"] > now_iso():
                    continue
                current.update(status="rendering", message="Rendering locally")
                Store.write(connection, "queue", entry["id"], current)
                entry = current
            try:
                result = await self.render_generated(entry["job_id"], entry["idea"], entry["settings"])
                latest = self.store.get("queue", entry["id"])
                if latest["status"] == "cancelled":
                    continue
                latest.update(status="completed", message="Video ready", video_url=result["video_url"])
                self.store.put("queue", entry["id"], latest)
                workflow = self.store.get("workflows", entry.get("workflow_id") or "")
                if workflow and workflow["enabled"] and workflow["autopublish"] and self.is_active():
                    if workflow.get("min_publish_score") is not None:
                        latest["message"] = "Video ready for review; generated templates have no predicted score"
                    else:
                        latest.update(status="publishing", message="Scheduling the generated video")
                        self.store.put("queue", entry["id"], latest)
                        try:
                            latest["posted"] = await self.publish(entry["job_id"], 0, workflow, 0, entry["id"])
                            latest.update(status="completed", message="Video scheduled")
                        except Exception as error:
                            latest.update(status="publish_unconfirmed", message=f"Publishing needs review ({type(error).__name__}); no automatic duplicate retry")
                    self.store.put("queue", entry["id"], latest)
            except Exception as error:
                latest = self.store.get("queue", entry["id"])
                if latest["status"] != "cancelled":
                    latest.update(status="failed", message=f"Generation failed: {type(error).__name__}")
                    self.store.put("queue", entry["id"], latest)

    def _worker_lease(self):
        # Keep startup recovery from reclaiming a render still owned by another
        # process. Project leases alone only reject the duplicate encoder after
        # its durable queue state has already been changed.
        store = self.store
        store.get("settings", "desktop")
        descriptor = os.open(store.directory / "automation-worker.lock",
                             os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        handle = os.fdopen(descriptor, "ab")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            return None
        except BaseException:
            handle.close()
            raise
        return handle

    def _recover_queue(self):
        # Only the process holding the worker lease may recover these claims.
        # Rendering is idempotent by job ID; external posting is not replayed.
        for entry in self.store.all("queue", None, where=f"{RECORD_STATUS} IN ('rendering', 'publishing')"):
            if entry["status"] == "rendering":
                entry.update(status="approved", message="Resuming the interrupted local render")
                self.store.put("queue", entry["id"], entry)
            elif entry["status"] == "publishing":
                entry.update(status="publish_unconfirmed", message="Publishing was interrupted. Check the social calendar.")
                self.store.put("queue", entry["id"], entry)

    async def run(self):
        while True:
            try:
                lease = await asyncio.to_thread(self._worker_lease) if self.is_active() else None
                if lease is not None:
                    with lease:
                        if self.is_active():
                            await asyncio.to_thread(self._recover_queue)
                        while self.is_active():
                            await self.reconcile()
                            due = await asyncio.to_thread(
                                self.store.all, "workflows", None,
                                where="json_extract(data, '$.enabled') = 1 AND "
                                      "COALESCE(json_extract(data, '$.next_run_at'), 0) <= ?",
                                params=(time.time(),),
                            )
                            for workflow in due:
                                try:
                                    await self.check(workflow["id"])
                                except Exception as error:
                                    await asyncio.to_thread(self._runtime_update, workflow,
                                        last_error=type(error).__name__, next_run_at=time.time() + 300)
                            await self.process_queue()
                            await asyncio.sleep(15)
            except Exception as error:
                logger.warning("Local automation will retry after %s", type(error).__name__)
            await asyncio.sleep(5)


def build_router(runner):
    router = APIRouter(prefix="/api/local")

    def save_workflow(body=None, *, ident=None, changes=None):
        import endcard
        import local_endcard_assets
        # Keep artwork validation and the saved workflow reference under the
        # same library lease as deletion, before taking the state transaction.
        with local_endcard_assets.library(runner.output_dir()) as artwork:
            with runner.store.transaction() as connection:
                if ident is None:
                    value = {**body.model_dump(), "id": uuid.uuid4().hex, "revision": 1,
                             "created_at": now_iso(), "next_run_at": time.time()}
                else:
                    previous = Store.read(connection, "workflows", ident)
                    if previous is None:
                        raise HTTPException(404, "Automation not found")
                    try:
                        validated = Workflow.model_validate({**{key: value for key, value in previous.items()
                            if key in Workflow.model_fields}, **changes})
                    except ValueError as error:
                        raise HTTPException(422, "Invalid automation settings") from error
                    value = {**previous, **validated.model_dump(), "revision": previous.get("revision", 0)+1}
                card = (value.get("clip_settings") or {}).get("endcard_settings") or {}
                if card.get("asset_id") and card["asset_id"] not in endcard.assets(artwork):
                    raise HTTPException(400, "Choose available reusable end-card artwork before saving.")
                Store.write(connection, "workflows", value["id"], value)
                return value

    @router.get("/automation")
    def overview(request: Request):
        require_local_admin(request)
        return {"workflows": runner.store.all("workflows"), "runs": runner.store.all("runs"),
            "queue": runner.store.all("queue"), "templates": runner.templates(),
            "capabilities": {"local": True, "channel_automation": True, "generated_queue": True}}

    @router.get("/templates")
    async def templates(request: Request):
        require_local_admin(request)
        return {"templates": runner.templates()}

    @router.post("/automation/workflows")
    async def create_workflow(body: Workflow, request: Request):
        require_local_admin(request)
        return await asyncio.to_thread(save_workflow, body)

    @router.patch("/automation/workflows/{ident}")
    @router.put("/automation/workflows/{ident}")
    async def update_workflow(ident: str, request: Request):
        require_local_admin(request)
        try:
            changes = await request.json()
        except ValueError:
            raise HTTPException(400, "Automation settings must be valid JSON.") from None
        allowed = set(Workflow.model_fields)
        if not isinstance(changes, dict) or set(changes) - allowed:
            raise HTTPException(400, "Unsupported automation settings")
        return await asyncio.to_thread(save_workflow, ident=ident, changes=changes)

    @router.delete("/automation/workflows/{ident}")
    def delete_workflow(ident: str, request: Request):
        require_local_admin(request)
        with runner.store.transaction() as connection:
            connection.execute("DELETE FROM records WHERE collection='workflows' AND id=?", (ident,))
            for entry in connection.execute(
                f"SELECT id,data FROM records WHERE collection='queue' AND {WORKFLOW_ID}=? "
                f"AND {RECORD_STATUS} IN ('draft', 'approved')", (ident,),
            ).fetchall():
                value = json.loads(entry["data"])
                value.update(status="cancelled", message="Automation deleted")
                Store.write(connection, "queue", entry["id"], value)
        return {"deleted": True}

    @router.post("/automation/workflows/{ident}/run")
    async def check(ident: str, request: Request):
        require_local_admin(request)
        return await runner.check(ident, manual=True)

    @router.get("/automation/workflows/{ident}/runs")
    def runs(ident: str, request: Request):
        require_local_admin(request)
        return {"runs": runner.store.all("runs", where=f"{WORKFLOW_ID}=?", params=(ident,))}

    @router.post("/automation/generated/preview")
    async def preview(body: PreviewRequest, request: Request):
        require_local_admin(request)
        return await runner.make_preview(body)

    @router.post("/automation/generated/queue")
    def queue(body: QueueRequest, request: Request):
        require_local_admin(request)
        return runner.enqueue(body)

    @router.post("/automation/generated/queue/{ident}/approve")
    def approve(ident: str, body: Approval, request: Request):
        require_local_admin(request)
        with runner.store.transaction() as connection:
            entry = Store.read(connection, "queue", ident)
            if entry is None:
                raise HTTPException(404, "Queue item not found")
            if entry["status"] not in ("draft", "failed"):
                raise HTTPException(409, "Only a draft or failed item can be approved.")
            entry.update(status="approved", scheduled_date=scheduled(body.scheduled_date), message="Ready to generate")
            Store.write(connection, "queue", ident, entry)
        return entry

    @router.patch("/automation/generated/queue/{ident}")
    def edit(ident: str, body: QueueEdit, request: Request):
        require_local_admin(request)
        with runner.store.transaction() as connection:
            entry = Store.read(connection, "queue", ident)
            if entry is None:
                raise HTTPException(404, "Queue item not found")
            if entry["status"] not in ("draft", "approved", "failed"):
                raise HTTPException(409, "This item has already started")
            changes = body.model_dump(exclude_unset=True)
            for key in ("title", "script", "visual_prompt"):
                if key in changes and changes[key] is not None:
                    entry["idea"][key] = changes[key]
            if "scheduled_date" in changes:
                entry["scheduled_date"] = scheduled(changes["scheduled_date"])
            entry.update(status="draft", message="Edited; awaiting approval")
            Store.write(connection, "queue", ident, entry)
        return entry

    @router.put("/automation/generated/queue/order")
    def order(body: QueueOrder, request: Request):
        require_local_admin(request)
        if len(set(body.entry_ids)) != len(body.entry_ids):
            raise HTTPException(400, "Queue IDs must be unique")
        with runner.store.transaction() as connection:
            entries = [Store.read(connection, "queue", ident) for ident in body.entry_ids]
            if any(entry is None for entry in entries):
                raise HTTPException(404, "Queue item not found")
            for position, entry in enumerate(entries):
                entry["order"] = position
                Store.write(connection, "queue", entry["id"], entry)
        return {"queue": entries}

    @router.post("/automation/generated/queue/{ident}/cancel")
    async def cancel(ident: str, request: Request):
        require_local_admin(request)
        with runner.store.transaction() as connection:
            entry = Store.read(connection, "queue", ident)
            if entry is None:
                raise HTTPException(404, "Queue item not found")
            if entry["status"] not in ("draft", "approved", "rendering", "failed", "cancelled"):
                raise HTTPException(409, "This video has already completed or entered publishing. Review its social calendar.")
            entry.update(status="cancelled", message="Cancelled; a render already in progress may finish in the project library")
            Store.write(connection, "queue", ident, entry)
        return entry

    return router
