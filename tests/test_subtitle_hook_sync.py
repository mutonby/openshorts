"""Regression tests for subtitle <-> hook edit synchronization.

Covers:
1. Custom subtitle design + edited words survive a subsequent /api/hook edit
   (and /api/edit) via persisted subtitle_config + _reapply_captions.
2. Updating a clip's hook then applying subtitles (individually or in bulk)
   chains onto the updated hook file and preserves the clip's hook metadata.
3. Style-only subtitle updates (words=None) preserve previously edited words.
4. Removing subtitles clears subtitle_config so a later hook doesn't re-add them.
"""
import asyncio
import json
import os
import shutil
import subprocess
import unittest
from unittest.mock import patch

import app as app_module


def _make_sample_mp4(path):
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi",
            "-i", "color=c=black:s=360x640:d=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            path,
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


class TestSubtitleHookSynchronization(unittest.TestCase):
    def setUp(self):
        self.job_id = "test-sub-hook-sync-job"
        self.job_dir = os.path.join(app_module.OUTPUT_DIR, self.job_id)
        shutil.rmtree(self.job_dir, ignore_errors=True)
        os.makedirs(self.job_dir, exist_ok=True)

        self.clean_files = []
        shorts = []
        mem_clips = []
        for idx in range(3):
            name = f"vid_clip_{idx + 1}.mp4"
            _make_sample_mp4(os.path.join(self.job_dir, name))
            self.clean_files.append(name)
            clip_entry = {
                "video_url": f"/videos/{self.job_id}/{name}",
                "start": 0.0,
                "end": 1.0,
                "viral_hook_text": f"Initial hook {idx}",
            }
            shorts.append(dict(clip_entry))
            mem_clips.append(dict(clip_entry))

        self.meta_path = os.path.join(self.job_dir, "vid_metadata.json")
        with open(self.meta_path, "w") as f:
            json.dump(
                {
                    "transcript": {
                        "language": "en",
                        "segments": [
                            {
                                "start": 0.0,
                                "end": 1.0,
                                "text": "Original words here",
                                "words": [
                                    {"word": " Original", "start": 0.0, "end": 0.3},
                                    {"word": " words", "start": 0.3, "end": 0.6},
                                    {"word": " here", "start": 0.6, "end": 0.9},
                                ],
                            }
                        ],
                    },
                    "shorts": shorts,
                },
                f,
            )

        app_module.jobs[self.job_id] = {
            "status": "completed",
            "result": {"clips": mem_clips},
        }

    def tearDown(self):
        app_module.jobs.pop(self.job_id, None)
        shutil.rmtree(self.job_dir, ignore_errors=True)

    def _post(self, path, payload):
        import httpx

        async def _run():
            transport = httpx.ASGITransport(app=app_module.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                return await c.post(path, json=payload)

        return asyncio.run(_run())

    def _get(self, path):
        import httpx

        async def _run():
            transport = httpx.ASGITransport(app=app_module.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                return await c.get(path)

        return asyncio.run(_run())

    def test_custom_subtitle_design_and_words_survive_hook_edit(self):
        custom_words = [
            {"text": "Custom", "startMs": 0, "endMs": 400},
            {"text": "Edited", "startMs": 400, "endMs": 800},
        ]
        sub_resp = self._post(
            "/api/subtitle",
            {
                "job_id": self.job_id,
                "clip_index": 0,
                "position": "top",
                "font_size": 56,
                "font_name": "Montserrat ExtraBold",
                "font_color": "#00FF88",
                "highlight_color": "#FF4444",
                "style": "karaoke",
                "effect": "highlight",
                "uppercase": False,
                "reveal": True,
                "shadow": 2,
                "words": custom_words,
            },
        )
        self.assertEqual(sub_resp.status_code, 200, sub_resp.text)
        sub_body = sub_resp.json()
        self.assertIn("subtitle_config", sub_body)
        self.assertEqual(sub_body["subtitle_config"]["position"], "top")
        self.assertEqual(sub_body["subtitle_config"]["font_name"], "Montserrat ExtraBold")
        self.assertEqual(sub_body["subtitle_config"]["words"], custom_words)

        # Transcript endpoint must reflect the edited words and saved design.
        tr_resp = self._get(f"/api/clip/{self.job_id}/0/transcript")
        self.assertEqual(tr_resp.status_code, 200, tr_resp.text)
        tr_body = tr_resp.json()
        self.assertEqual([w["text"] for w in tr_body["captions"]], ["Custom", "Edited"])
        self.assertEqual(tr_body["subtitle_config"]["position"], "top")

        # Now update the hook on clip 0. Spy on generate_ass to ensure _reapply_captions
        # uses the saved custom style & words instead of reverting to default auto-captions.
        seen = {}
        orig_generate_ass = app_module.generate_ass

        def spy_generate_ass(transcript, start, end, out_path, **kwargs):
            seen["transcript"] = transcript
            seen["kwargs"] = kwargs
            return orig_generate_ass(transcript, start, end, out_path, **kwargs)

        sub_filename = sub_body["new_video_url"].split("/")[-1]
        with patch("app.generate_ass", side_effect=spy_generate_ass):
            hook_resp = self._post(
                "/api/hook",
                {
                    "job_id": self.job_id,
                    "clip_index": 0,
                    "text": "Updated Snap Hook",
                    "style": "snapbar",
                    "position": "top-middle",
                    "input_filename": sub_filename,
                },
            )
        self.assertEqual(hook_resp.status_code, 200, hook_resp.text)
        hook_body = hook_resp.json()
        self.assertIn("kwargs", seen, "expected _reapply_captions to re-burn saved captions")
        self.assertEqual(seen["kwargs"]["alignment"], "top")
        self.assertEqual(seen["kwargs"]["fontsize"], 56)
        self.assertEqual(seen["kwargs"]["font_name"], "Montserrat ExtraBold")
        self.assertEqual(seen["kwargs"]["highlight_color"], "#FF4444")
        self.assertEqual(seen["kwargs"]["effect"], "highlight")
        self.assertEqual(seen["kwargs"]["uppercase"], False)
        self.assertEqual(seen["kwargs"]["reveal"], True)
        self.assertEqual(seen["kwargs"]["shadow"], 2)
        burned_words = [
            w["word"].strip()
            for seg in seen["transcript"]["segments"]
            for w in seg.get("words", [])
        ]
        self.assertEqual(burned_words, ["Custom", "Edited"])

        # Resulting file must be subtitled_<ts>_hooked_<ts>_vid_clip_1.mp4
        final_name = hook_body["new_video_url"].split("/")[-1]
        self.assertRegex(final_name, r"^subtitled_\d+_hooked_\d+_vid_clip_1\.mp4$")

    def test_style_only_subtitle_update_preserves_previously_edited_words(self):
        custom_words = [
            {"text": "Keep", "startMs": 0, "endMs": 400},
            {"text": "Me", "startMs": 400, "endMs": 800},
        ]
        r1 = self._post(
            "/api/subtitle",
            {
                "job_id": self.job_id,
                "clip_index": 0,
                "style": "karaoke",
                "words": custom_words,
            },
        )
        self.assertEqual(r1.status_code, 200, r1.text)
        f1 = r1.json()["new_video_url"].split("/")[-1]

        seen = {}
        orig_generate_ass = app_module.generate_ass

        def spy_generate_ass(transcript, start, end, out_path, **kwargs):
            seen["transcript"] = transcript
            return orig_generate_ass(transcript, start, end, out_path, **kwargs)

        with patch("app.generate_ass", side_effect=spy_generate_ass):
            r2 = self._post(
                "/api/subtitle",
                {
                    "job_id": self.job_id,
                    "clip_index": 0,
                    "style": "karaoke",
                    "highlight_color": "#00FFFF",
                    "words": None,
                    "input_filename": f1,
                },
            )
        self.assertEqual(r2.status_code, 200, r2.text)
        self.assertNotEqual(r2.json()["new_video_url"], r1.json()["new_video_url"])
        self.assertEqual(r2.json()["subtitle_config"]["words"], custom_words)
        burned_words = [
            w["word"].strip()
            for seg in seen["transcript"]["segments"]
            for w in seg.get("words", [])
        ]
        self.assertEqual(burned_words, ["Keep", "Me"])

    def test_hook_then_subtitle_chains_onto_updated_hook_file(self):
        h_resp = self._post(
            "/api/hook",
            {
                "job_id": self.job_id,
                "clip_index": 0,
                "text": "Clip 0 New Hook",
                "style": "snapbar",
                "position": "middle",
            },
        )
        self.assertEqual(h_resp.status_code, 200, h_resp.text)
        hook_file = h_resp.json()["new_video_url"].split("/")[-1]
        self.assertRegex(hook_file, r"^hooked_\d+_vid_clip_1\.mp4$")

        # Apply subtitles (both without input_filename and with the updated hook_file)
        s_resp = self._post(
            "/api/subtitle",
            {
                "job_id": self.job_id,
                "clip_index": 0,
                "style": "karaoke",
                "highlight_color": "#A3FF12",
            },
        )
        self.assertEqual(s_resp.status_code, 200, s_resp.text)
        sub_file = s_resp.json()["new_video_url"].split("/")[-1]
        self.assertEqual(sub_file.split("_", 2)[2], hook_file)
        # Hook metadata must remain intact
        self.assertEqual(
            app_module.jobs[self.job_id]["result"]["clips"][0]["auto_hook"]["text"],
            "Clip 0 New Hook",
        )

    def test_remove_subtitles_clears_subtitle_config(self):
        r1 = self._post(
            "/api/subtitle",
            {
                "job_id": self.job_id,
                "clip_index": 0,
                "style": "karaoke",
                "highlight_color": "#FF4444",
            },
        )
        self.assertEqual(r1.status_code, 200, r1.text)
        f1 = r1.json()["new_video_url"].split("/")[-1]

        r_rem = self._post(
            "/api/subtitle/remove",
            {
                "job_id": self.job_id,
                "clip_index": 0,
                "input_filename": f1,
            },
        )
        self.assertEqual(r_rem.status_code, 200, r_rem.text)
        self.assertIsNone(app_module.jobs[self.job_id]["result"]["clips"][0].get("subtitle_config"))

        # Subsequent hook edit should NOT re-apply removed subtitles.
        r_hook = self._post(
            "/api/hook",
            {
                "job_id": self.job_id,
                "clip_index": 0,
                "text": "Hook without subs",
                "style": "snapbar",
                "position": "top",
                "input_filename": r_rem.json()["new_video_url"].split("/")[-1],
            },
        )
        self.assertEqual(r_hook.status_code, 200, r_hook.text)
        final_name = r_hook.json()["new_video_url"].split("/")[-1]
        self.assertRegex(final_name, r"^hooked_\d+_vid_clip_1\.mp4$")

    def test_rerender_recut_preserves_hook_and_custom_subtitle_design(self):
        # 1. Customize hook (including size='L') and custom subtitle design.
        h_resp = self._post(
            "/api/hook",
            {
                "job_id": self.job_id,
                "clip_index": 0,
                "text": "Saved Snap Hook",
                "style": "snapbar",
                "position": "top-middle",
                "size": "L",
            },
        )
        self.assertEqual(h_resp.status_code, 200, h_resp.text)

        s_resp = self._post(
            "/api/subtitle",
            {
                "job_id": self.job_id,
                "clip_index": 0,
                "position": "top",
                "font_size": 56,
                "font_name": "Montserrat ExtraBold",
                "highlight_color": "#FF4444",
                "style": "karaoke",
                "effect": "highlight",
                "uppercase": False,
                "reveal": True,
                "shadow": 2,
                "words": [
                    {"text": "Old", "startMs": 0, "endMs": 400},
                    {"text": "Words", "startMs": 400, "endMs": 800},
                ],
                "input_filename": h_resp.json()["new_video_url"].split("/")[-1],
            },
        )
        self.assertEqual(s_resp.status_code, 200, s_resp.text)

        # 2. Recut / trim the clip (fast path within 0..1s canonical clip).
        seen = {}
        orig_generate_ass = app_module.generate_ass
        orig_add_hook = app_module.add_hook_to_video

        def spy_generate_ass(transcript, start, end, out_path, **kwargs):
            seen["ass_kwargs"] = kwargs
            seen["ass_words"] = [
                w["word"].strip()
                for seg in transcript.get("segments", [])
                for w in seg.get("words", [])
            ]
            return orig_generate_ass(transcript, start, end, out_path, **kwargs)

        def spy_add_hook(video_path, text, output_path, **kwargs):
            seen["hook_text"] = text
            seen["hook_kwargs"] = kwargs
            return orig_add_hook(video_path, text, output_path, **kwargs)

        with patch("app.generate_ass", side_effect=spy_generate_ass), patch(
            "app.add_hook_to_video", side_effect=spy_add_hook
        ):
            recut_resp = self._post(
                "/api/clip/rerender",
                {
                    "job_id": self.job_id,
                    "clip_index": 0,
                    "segments": [{"start": 0.0, "end": 0.8}],
                    "reapply_captions": True,
                },
            )
        self.assertEqual(recut_resp.status_code, 200, recut_resp.text)
        body = recut_resp.json()
        out_name = body["new_video_url"].split("/")[-1]
        self.assertRegex(out_name, r"^subtitled_\d+_hooked_\d+_recut_\d+_[a-f0-9]+_vid_clip_1\.mp4$")
        self.assertTrue(os.path.exists(os.path.join(self.job_dir, out_name)))

        # Both the saved hook and custom subtitle design were re-applied.
        self.assertEqual(seen.get("hook_text"), "Saved Snap Hook")
        self.assertEqual(seen["hook_kwargs"]["style"], "snapbar")
        self.assertEqual(seen["hook_kwargs"]["position"], "top-middle")
        self.assertEqual(seen["hook_kwargs"]["font_scale"], 1.3)

        self.assertEqual(seen["ass_kwargs"]["alignment"], "top")
        self.assertEqual(seen["ass_kwargs"]["fontsize"], 56)
        self.assertEqual(seen["ass_kwargs"]["font_name"], "Montserrat ExtraBold")
        self.assertEqual(seen["ass_kwargs"]["highlight_color"], "#FF4444")
        self.assertEqual(seen["ass_kwargs"]["effect"], "highlight")
        self.assertEqual(seen["ass_kwargs"]["uppercase"], False)
        self.assertEqual(seen["ass_kwargs"]["reveal"], True)
        self.assertEqual(seen["ass_kwargs"]["shadow"], 2)
        # Because segments changed on recut, words re-synced to the new cut instead of stale words.
        self.assertEqual(seen["ass_words"], ["Original", "words", "here"])

        # Metadata & in-memory clip keep auto_hook and subtitle_config (with words cleared).
        mem_clip = app_module.jobs[self.job_id]["result"]["clips"][0]
        self.assertEqual(mem_clip["auto_hook"]["text"], "Saved Snap Hook")
        self.assertEqual(mem_clip["auto_hook"]["size"], "L")
        self.assertEqual(mem_clip["subtitle_config"]["font_name"], "Montserrat ExtraBold")
        self.assertIsNone(mem_clip["subtitle_config"]["words"])

    def test_reframe_preserves_hook_and_custom_subtitle_design_and_words(self):
        import recut as recut_mod

        custom_words = [
            {"text": "Reframe", "startMs": 0, "endMs": 400},
            {"text": "Words", "startMs": 400, "endMs": 800},
        ]
        self._post(
            "/api/hook",
            {
                "job_id": self.job_id,
                "clip_index": 0,
                "text": "Reframe Hook",
                "style": "snapbar",
                "position": "middle",
            },
        )
        self._post(
            "/api/subtitle",
            {
                "job_id": self.job_id,
                "clip_index": 0,
                "position": "top",
                "font_size": 56,
                "font_name": "Montserrat ExtraBold",
                "style": "karaoke",
                "words": custom_words,
            },
        )
        # Provide a tiny source video so /api/clip/reframe passes the source check.
        src_path = os.path.join(self.job_dir, "src.mp4")
        _make_sample_mp4(src_path)
        with open(self.meta_path, "r") as f:
            meta = json.load(f)
        meta["source_video"] = "src.mp4"
        with open(self.meta_path, "w") as f:
            json.dump(meta, f)

        def fake_perform_recut(**kwargs):
            name = f"recut_1_{kwargs['clean_name']}"
            shutil.copy(os.path.join(self.job_dir, "vid_clip_1.mp4"), os.path.join(kwargs["output_dir"], name))
            return name, name

        seen = {}
        orig_generate_ass = app_module.generate_ass
        orig_add_hook = app_module.add_hook_to_video

        def spy_generate_ass(transcript, start, end, out_path, **kwargs):
            seen["ass_kwargs"] = kwargs
            seen["ass_words"] = [
                w["word"].strip()
                for seg in transcript.get("segments", [])
                for w in seg.get("words", [])
            ]
            return orig_generate_ass(transcript, start, end, out_path, **kwargs)

        def spy_add_hook(video_path, text, output_path, **kwargs):
            seen["hook_text"] = text
            seen["hook_kwargs"] = kwargs
            return orig_add_hook(video_path, text, output_path, **kwargs)

        with patch.object(recut_mod, "perform_recut", side_effect=fake_perform_recut), patch(
            "app.generate_ass", side_effect=spy_generate_ass
        ), patch("app.add_hook_to_video", side_effect=spy_add_hook):
            resp = self._post(
                "/api/clip/reframe",
                {
                    "job_id": self.job_id,
                    "clip_index": 0,
                    "crop_overrides": {"0": 0.5},
                    "reapply_captions": True,
                },
            )
        self.assertEqual(resp.status_code, 200, resp.text)
        out_name = resp.json()["new_video_url"].split("/")[-1]
        self.assertRegex(out_name, r"^subtitled_\d+_hooked_\d+_recut_1_vid_clip_1\.mp4$")
        self.assertEqual(seen.get("hook_text"), "Reframe Hook")
        self.assertEqual(seen["hook_kwargs"]["position"], "middle")
        self.assertEqual(seen["ass_kwargs"]["alignment"], "top")
        self.assertEqual(seen["ass_words"], ["Reframe", "Words"])


if __name__ == "__main__":
    unittest.main()
