"""Local narrated templates, with optional OpenAI-compatible idea generation."""
import asyncio
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from jsonfile import write_json_atomic


TEMPLATES = {
    "narrated-story": ("Narrated story", "A narrated sequence of illustrated text cards", (20, 30, 55)),
    "product-showcase": ("Product showcase", "Introduce a product, its benefits, and a call to action", (18, 55, 52)),
    "facts": ("Facts", "Present a short sequence of facts from your script", (53, 26, 63)),
    "quote": ("Quote", "A spoken quotation with an attribution card", (55, 40, 23)),
    "photo-story": ("Photo story", "A narrated visual story using your local image service", (26, 46, 55)),
}


class GenerationCancelled(Exception):
    pass


def speech_binary():
    return shutil.which("espeak-ng") or shutil.which("espeak")


def neural_voice():
    model = os.environ.get("LOCAL_TTS_MODEL")
    if model and Path(model).is_file() and Path(model + ".json").is_file() and importlib.util.find_spec("piper"):
        return model
    return None


def speech_available():
    return bool(neural_voice() or speech_binary())


def templates():
    return [{"id": ident, "name": value[0], "description": value[1],
             "supports_images": True, "supports_voice": True,
             "available": speech_available(),
             "defaults": {"duration_seconds": 30, "scenes": 4, "language": "en"}}
            for ident, value in TEMPLATES.items()]


class Idea(BaseModel):
    title: str = Field(min_length=1, max_length=180)
    script: str = Field(min_length=1, max_length=3000)
    visual_prompt: str = Field(default="", max_length=2000)
    duration_seconds: int = Field(default=30, ge=5, le=120)

    @field_validator("title", "script", "visual_prompt", mode="before")
    @classmethod
    def strip_text(cls, value):
        return value.strip() if isinstance(value, str) else value


class Ideas(BaseModel):
    ideas: list[Idea] = Field(min_length=1, max_length=10)


async def preview(settings, excluded):
    if settings["template_id"] not in TEMPLATES:
        from fastapi import HTTPException
        raise HTTPException(400, "Unknown template")
    import llm_backend
    endpoint = os.environ.get("LOCAL_GENERATION_LLM_BASE_URL")
    if endpoint or llm_backend.active():
        prompt = (f"Write {settings['count']} different short video scripts in {settings['language']} "
                  f"for the {settings['template_id']} template. Use only supported facts in the user's material. "
                  "Do not invent quotations or testimonials. Each script must be suitable for 30 seconds of narration. "
                  "Return JSON {ideas:[{title,script,visual_prompt,duration_seconds}]}. "
                  f"Avoid these previous titles: {json.dumps(excluded[-100:])}. "
                  f"User material: {settings['prompt']}")
        options = {"endpoint": endpoint, "model": os.environ.get("LOCAL_GENERATION_LLM_MODEL"),
                   "api_key": os.environ.get("LOCAL_GENERATION_LLM_KEY", "local")} if endpoint else {}
        result, _ = await asyncio.to_thread(llm_backend.generate_json, prompt, Ideas, **options)
        return {"ideas": Ideas.model_validate(result).model_dump()["ideas"], "method": "local_model", "warnings": []}
    # Offline mode preserves the supplied script. It never invents AI output.
    script = settings["prompt"].strip()[:3000]
    title = re.split(r"[.!?\n]", script, maxsplit=1)[0].strip()[:100] or "Untitled story"
    return {"ideas": [Idea(title=title, script=script, visual_prompt=title,
                           duration_seconds=min(120, max(5, round(len(script.split()) / 2.5)))).model_dump()],
            "method": "template", "warnings": ["Using your supplied script. Configure a local language model for generated variations."]}


def _run(command, **kwargs):
    safe = {key: value for key, value in os.environ.items() if key in (
        "PATH", "HOME", "SYSTEMROOT", "WINDIR", "TMPDIR", "TEMP", "LANG", "LC_ALL", "FONTCONFIG_PATH",
        "FONTCONFIG_FILE", "LD_LIBRARY_PATH", "PYTHONPATH", "XDG_CACHE_HOME")}
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600, env=safe, **kwargs)
    if result.returncode:
        raise RuntimeError(f"Local rendering failed ({Path(command[0]).name})")
    return result.stdout


def _lines(draw, text, font, width):
    lines, current = [], ""
    for word in text.split():
        candidate = (current + " " + word).strip()
        if current and draw.textlength(candidate, font=font) > width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def _card(target, text, title, template_id, index, count):
    from PIL import Image, ImageDraw, ImageFont
    width, height = 720, 1280
    color = TEMPLATES[template_id][2]
    image = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(image)
    for y in range(height):
        scale = 0.55 + y / height * 0.6
        draw.line((0, y, width, y), fill=tuple(round(c * scale) for c in color))
    draw.rounded_rectangle((44, 210, width-44, height-180), radius=32, fill=(14, 19, 30), outline=(95, 122, 145), width=2)
    font_path = Path(__file__).with_name("fonts") / "Montserrat-ExtraBold.ttf"
    if not font_path.exists():
        font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    small = ImageFont.truetype(str(font_path), 24)
    draw.text((60, 80), title[:45], font=small, fill=(230, 232, 237))
    for size in range(42, 19, -2):
        font = ImageFont.truetype(str(font_path), size)
        lines = _lines(draw, text, font, width-150)
        if len(lines) * size * 1.5 <= height-480:
            break
    y = max(260, (height-len(lines)*size*1.5)/2)
    for line in lines:
        draw.text((width/2, y), line, font=font, anchor="mt", fill="white")
        y += size * 1.5
    draw.text((60, height-100), f"{index+1} / {count}", font=small, fill=(205, 212, 225))
    image.save(target)


def _image_from_service(target, prompt):
    """A configured local image service returns bytes inline, never an arbitrary fetch URL."""
    import base64
    import httpx
    from PIL import Image
    import io
    endpoint = os.environ.get("LOCAL_IMAGE_BASE_URL", "").rstrip("/")
    if not endpoint:
        return False
    with httpx.Client(timeout=600, trust_env=False) as client:
        with client.stream("POST", endpoint + "/images/generations", json={"model": os.environ.get("LOCAL_IMAGE_MODEL", "local"),
                "prompt": prompt[:2000], "size": "512x768", "n": 1, "response_format": "b64_json"}) as response:
            response.raise_for_status()
            chunks, size = [], 0
            for chunk in response.iter_bytes(1024 * 1024):
                size += len(chunk)
                if size > 32 * 1024 * 1024:
                    raise ValueError("Image response too large")
                chunks.append(chunk)
            payload = json.loads(b"".join(chunks))["data"][0]["b64_json"]
        if not isinstance(payload, str):
            raise ValueError("Invalid image response")
        if len(payload) > 24 * 1024 * 1024:
            raise ValueError("Image response too large")
        raw = base64.b64decode(payload, validate=True)
    with Image.open(io.BytesIO(raw)) as image:
        if image.width * image.height > 25_000_000:
            raise ValueError("Image dimensions too large")
        image.convert("RGB").save(target)
    return True


def _request_fingerprint(idea, settings):
    selected = {"template_id": settings["template_id"], "scenes": settings.get("scenes", 4),
                "language": settings.get("language", "en"), "voice": settings.get("voice")}
    return hashlib.sha256(json.dumps({"idea": idea, "settings": selected},
        sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _media_digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def _completed_result(directory, job_id, fingerprint):
    try:
        metadata = directory / "generated_metadata.json"
        if metadata.is_symlink():
            return None
        saved = json.loads(metadata.read_text())
        if saved.get("generation", {}).get("request_sha256") != fingerprint:
            return None
        current = saved["shorts"][0]["video_url"]
        prefix = f"/videos/{job_id}/"
        if not isinstance(current, str) or not current.startswith(prefix):
            return None
        name = current.removeprefix(prefix)
        if not name or name.startswith(".") or "/" in name or "\\" in name:
            return None
        committed = saved.get("generation", {}).get("media_sha256")
        if not isinstance(committed, dict):
            return None
        for filename in {name, "generated_clip_1.mp4", "generated-source.mp4"}:
            candidate = directory / filename
            if candidate.is_symlink() or not candidate.is_file() or not candidate.stat().st_size:
                return None
            if committed.get(filename) != _media_digest(candidate):
                return None
        return {"video_url": current}
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        return None


def render(output_dir, job_id, idea, settings, *, on_progress=None):
    report = on_progress or (lambda message: None)
    idea = Idea.model_validate(idea).model_dump()
    template_id = settings["template_id"]
    if template_id not in TEMPLATES:
        raise ValueError("Unknown template")
    directory = Path(output_dir) / job_id
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / "generated_clip_1.mp4"
    metadata = directory / "generated_metadata.json"
    # A recovered queue item reuses its durable job identifier.
    fingerprint = _request_fingerprint(idea, settings)
    completed = _completed_result(directory, job_id, fingerprint)
    if completed:
        return completed
    binary = speech_binary()
    model = neural_voice()
    if not binary and not model:
        raise RuntimeError("Install espeak-ng for local speech generation")
    script = idea["script"]
    words = script.split()
    count = min(settings.get("scenes", 4), max(1, len(words)//5))
    voice = settings.get("voice") or os.environ.get("LOCAL_TTS_VOICE") or settings.get("language", "en")
    if not re.fullmatch(r"[a-zA-Z0-9_+.-]{1,80}", voice):
        raise ValueError("Invalid local voice")
    with tempfile.TemporaryDirectory(prefix=".generate-", dir=directory) as working:
        work = Path(working)
        clips, segments, clock = [], [], 0.0
        for index in range(count):
            report(f"Creating narration for scene {index+1} of {count}")
            text = " ".join(words[index*len(words)//count:(index+1)*len(words)//count])
            audio, picture, clip = work / f"{index}.wav", work / f"{index}.png", work / f"{index}.mp4"
            if model and not settings.get("voice") and settings.get("language", "en") == "en":
                _run([sys.executable, "-m", "piper", "-m", model, "-f", str(audio)], input=text.encode())
            else:
                if not binary:
                    raise RuntimeError("This language needs an installed local speech voice")
                audio.write_bytes(_run([binary, "--stdin", "--stdout", "-v", voice, "-s", "155"], input=text.encode()))
            duration = float(_run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                   "default=noprint_wrappers=1:nokey=1", str(audio)]).decode().strip())
            duration = max(0.5, duration)
            if clock + duration > 120:
                raise ValueError("Shorten the script to fit within two minutes")
            _card(picture, text, idea["title"], template_id, index, count)
            if os.environ.get("LOCAL_IMAGE_BASE_URL"):
                report(f"Generating image {index+1} of {count}")
                _image_from_service(picture, f"{idea.get('visual_prompt', '')}. Scene {index+1}: {text}")
            report(f"Rendering scene {index+1} of {count}")
            _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-loop", "1", "-i", str(picture),
                  "-i", str(audio), "-vf", "scale=720:1280:force_original_aspect_ratio=increase,crop=720:1280,setsar=1",
                  "-t", f"{duration:.4f}", "-r", "24", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
                  "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000", "-ac", "2", str(clip)])
            clips.append(clip)
            tokens = text.split()
            segments.append({"start": clock, "end": clock+duration, "text": text,
                "words": [{"word": " " + token, "start": clock + number*duration/len(tokens),
                           "end": clock + (number+1)*duration/len(tokens)} for number, token in enumerate(tokens)]})
            clock += duration
        manifest = work / "concat.txt"
        manifest.write_text("".join(f"file '{clip.name}'\n" for clip in clips))
        result = work / "result.mp4"
        _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "1", "-i", str(manifest),
              "-c", "copy", "-movflags", "+faststart", str(result)])
        transcript = {"language": settings.get("language", "en"), "segments": segments}
        timing_method = "estimated"
        if os.environ.get("LOCAL_GENERATION_ASR", "1") != "0":
            report("Aligning the captions with the narration")
            import transcribe_backends
            try:
                aligned = transcribe_backends.transcribe_media(str(result))
                if any(segment.get("words") for segment in aligned.get("segments", [])):
                    transcript = aligned
                    timing_method = "speech_recognition"
            except Exception:
                # Timings remain editable when no ASR model is installed.
                pass
            finally:
                transcribe_backends.release_models()
        served = result
        if os.environ.get("LOCAL_IMAGE_BASE_URL"):
            report("Rendering the final captions")
            import subtitles
            captions = work / "captions.ass"
            captioned = work / "captioned.mp4"
            if not subtitles.generate_ass(transcript, 0, clock, captions, fontsize=28, font_name="Montserrat ExtraBold"):
                raise RuntimeError("The generated video has no caption words")
            _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(result.resolve()),
                  "-vf", "ass=captions.ass", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-c:a", "copy",
                  "-movflags", "+faststart", str(captioned.resolve())], cwd=work)
            served = captioned
        facts = json.loads(_run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(served)]))
        streams = facts.get("streams", [])
        if not any(stream.get("codec_type") == "video" for stream in streams) or not any(stream.get("codec_type") == "audio" for stream in streams):
            raise RuntimeError("The generated video is missing picture or speech")
        clock = float(facts["format"]["duration"])
        os.replace(result, destination)
        if served != result:
            published = directory / "subtitled_0_generated_clip_1.mp4"
            os.replace(served, published)
        else:
            published = destination
    write_json_atomic(directory / "generated_transcript.json", transcript)
    source = directory / "generated-source.mp4"
    shutil.copyfile(destination, source)
    report("Saving the editable project")
    # Video/source replacement and metadata publication are separate filesystem
    # operations. Recovery must not pair an old request's metadata with files
    # written by a later render interrupted before publishing its metadata.
    media_sha256 = {path.name: _media_digest(path) for path in {source, destination, published}}
    write_json_atomic(metadata, {"title": idea["title"], "source_video": source.name, "transcript": transcript,
        "generation": {"template": template_id, "caption_timing": timing_method,
        "request_sha256": fingerprint, "media_sha256": media_sha256,
        "voice": Path(model).stem if model and not settings.get("voice") and settings.get("language", "en") == "en" else voice,
        "script_sha256": hashlib.sha256(script.encode()).hexdigest(), "visuals": "local_model" if os.environ.get("LOCAL_IMAGE_BASE_URL") else "text_cards"},
        "shorts": [{"title": idea["title"], "start": 0, "end": clock, "duration": clock,
                    **({"caption_style": {"style": "karaoke", "font_size": 28, "font_name": "Montserrat ExtraBold"}}
                       if published != destination else {}),
                    "output_format": "vertical", "video_url": f"/videos/{job_id}/{published.name}", "quality": {"valid": True}}]})
    return {"video_url": f"/videos/{job_id}/{published.name}"}
