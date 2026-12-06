"""Pipeline, API, and FFmpeg tests for the Snapchat textbar hook style and positions."""
import asyncio
import json
import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import hooks


class TestAutoHookSnapbarEnv(unittest.TestCase):
    def test_main_auto_hook_reads_snapbar_and_top_middle(self):
        import main

        captured = {}

        def fake_add_hook(video_path, text, output_path, **kwargs):
            captured["video_path"] = video_path
            captured["text"] = text
            captured["output_path"] = output_path
            captured.update(kwargs)
            return True

        with tempfile.TemporaryDirectory() as tmp:
            clip_path = os.path.join(tmp, "clip_1.mp4")
            with open(clip_path, "wb") as f:
                f.write(b"fake")
            clip = {"viral_hook_text": "Wait for this part"}
            with patch.dict(
                os.environ,
                {
                    "AUTO_HOOK_STYLE": "snapbar",
                    "AUTO_HOOK_POSITION": "top-middle",
                    "AUTO_HOOK_SECONDS": "6",
                },
            ), patch("hooks.add_hook_to_video", side_effect=fake_add_hook):
                res = main.auto_hook_clip(clip_path, clip)

        self.assertIsNotNone(res)
        out_path, cfg = res
        self.assertTrue(os.path.basename(out_path).startswith("hooked_"))
        self.assertEqual(captured["style"], "snapbar")
        self.assertEqual(captured["position"], "top-middle")
        self.assertEqual(captured["duration"], 6.0)
        self.assertEqual(
            cfg,
            {
                "text": "Wait for this part",
                "style": "snapbar",
                "position": "top-middle",
                "duration_seconds": 6.0,
            },
        )

    def test_main_auto_hook_reads_middle_position(self):
        import main

        captured = {}

        def fake_add_hook(video_path, text, output_path, **kwargs):
            captured.update(kwargs)
            return True

        with tempfile.TemporaryDirectory() as tmp:
            clip_path = os.path.join(tmp, "clip_1.mp4")
            with open(clip_path, "wb") as f:
                f.write(b"fake")
            clip = {"viral_hook_text": "Look closely"}
            with patch.dict(
                os.environ,
                {
                    "AUTO_HOOK_STYLE": "snapbar",
                    "AUTO_HOOK_POSITION": "middle",
                },
            ), patch("hooks.add_hook_to_video", side_effect=fake_add_hook):
                res = main.auto_hook_clip(clip_path, clip)

        self.assertIsNotNone(res)
        _, cfg = res
        self.assertEqual(captured["position"], "middle")
        self.assertEqual(cfg["position"], "middle")


class TestApiSnapbarContract(unittest.TestCase):
    def test_process_forwards_auto_hook_style_and_position(self):
        import httpx
        import app as app_module

        async def _run():
            async def fake_put(_item):
                return None

            with patch.object(app_module.job_queue, "put", side_effect=fake_put), patch.object(
                app_module, "_validate_source_url", return_value=None
            ), patch.object(
                app_module, "resolve_gemini", return_value="fake-key"
            ):
                transport = httpx.ASGITransport(app=app_module.app)
                async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                    return await c.post(
                        "/api/process",
                        json={
                            "url": "https://example.com/video.mp4",
                            "acknowledged": True,
                            "auto_hook": "1",
                            "auto_hook_style": "snapbar",
                            "auto_hook_position": "top-middle",
                        },
                    )

        resp = asyncio.run(_run())
        self.assertEqual(resp.status_code, 200, resp.text)
        job_id = resp.json()["job_id"]
        try:
            env = app_module.jobs[job_id]["env"]
            self.assertEqual(env["AUTO_HOOK"], "1")
            self.assertEqual(env["AUTO_HOOK_STYLE"], "snapbar")
            self.assertEqual(env["AUTO_HOOK_POSITION"], "top-middle")
        finally:
            app_module.jobs.pop(job_id, None)

    def test_hook_endpoint_burns_snapbar_at_top_middle_and_updates_metadata(self):
        import httpx
        import app as app_module

        with tempfile.TemporaryDirectory() as tmp:
            job_id = "test-snapbar-hook-job"
            job_dir = os.path.join(app_module.OUTPUT_DIR, job_id)
            os.makedirs(job_dir, exist_ok=True)
            clip_name = "sample_clip_1.mp4"
            clip_path = os.path.join(job_dir, clip_name)

            # Generate a tiny real 1-second 360x640 video with ffmpeg.
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=gray:s=360x640:d=1",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    clip_path,
                ],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            meta_path = os.path.join(job_dir, "sample_metadata.json")
            with open(meta_path, "w") as f:
                json.dump(
                    {
                        "shorts": [
                            {
                                "video_url": f"/videos/{job_id}/{clip_name}",
                                "viral_hook_text": "Original hook",
                            }
                        ]
                    },
                    f,
                )

            app_module.jobs[job_id] = {
                "status": "completed",
                "result": {
                    "clips": [
                        {
                            "video_url": f"/videos/{job_id}/{clip_name}",
                            "viral_hook_text": "Original hook",
                        }
                    ]
                },
            }

            async def _run():
                transport = httpx.ASGITransport(app=app_module.app)
                async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                    return await c.post(
                        "/api/hook",
                        json={
                            "job_id": job_id,
                            "clip_index": 0,
                            "text": "snap text filter thingy!",
                            "style": "snapbar",
                            "position": "top-middle",
                            "size": "M",
                            "duration_seconds": 5,
                        },
                    )

            try:
                resp = asyncio.run(_run())
                self.assertEqual(resp.status_code, 200, resp.text)
                body = resp.json()
                self.assertTrue(body["success"])
                self.assertEqual(body["burned_hook"]["style"], "snapbar")
                self.assertEqual(body["burned_hook"]["position"], "top-middle")
                out_name = body["new_video_url"].split("/")[-1]
                self.assertTrue(os.path.exists(os.path.join(job_dir, out_name)))
            finally:
                app_module.jobs.pop(job_id, None)
                import shutil

                shutil.rmtree(job_dir, ignore_errors=True)
                _ = tmp


if __name__ == "__main__":
    unittest.main()
