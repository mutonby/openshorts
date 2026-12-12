import assert from "node:assert/strict";
import { test } from "node:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { isLargeCanvas, localVideoUrl, renderRequestSchema } from "./render-input.js";

test("renders accept bounded video metadata and reject resource exhaustion", () => {
  const valid = { jobId: "project-1", clipIndex: 0, props: {
    videoUrl: "/videos/project-1/clip.mp4", durationInFrames: 150, fps: 30, width: 1080, height: 1920,
  } };
  assert.equal(renderRequestSchema.safeParse(valid).success, true);
  assert.equal(renderRequestSchema.safeParse({ ...valid, props: { ...valid.props, width: 2160, height: 3840, fps: 60 } }).success, true);
  assert.equal(isLargeCanvas(1080, 1920), false);
  assert.equal(isLargeCanvas(1440, 2560), true);
  for (const patch of [{ width: 100000 }, { durationInFrames: 36001 }, { fps: 0.1 },
    { width: 3840, height: 3840 }, { fps: 240 }]) {
    assert.equal(renderRequestSchema.safeParse({ ...valid, props: { ...valid.props, ...patch } }).success, false);
  }
});

test("render sources stay in the requested local project without external fetching", () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "render-input-"));
  try {
    fs.mkdirSync(path.join(root, "project-1"));
    fs.writeFileSync(path.join(root, "project-1", "clip name.mp4"), "fixture");
    assert.equal(localVideoUrl("https://example.invalid/videos/project-1/clip%20name.mp4?signature=x", "project-1", root, 3100),
      "http://127.0.0.1:3100/output/project-1/clip%20name.mp4");
    for (const source of ["http://169.254.169.254/latest/meta-data", "file:///etc/passwd",
      "/videos/other/clip.mp4", "/videos/project-1/..%2fsecret.mp4", "/videos/project-1/.hidden.mp4",
      "/videos/project-1/missing.mp4", "http://user:secret@example.invalid/videos/project-1/clip%20name.mp4"]) {
      assert.throws(() => localVideoUrl(source, "project-1", root, 3100));
    }
    fs.symlinkSync(path.join(root, "project-1", "clip name.mp4"), path.join(root, "project-1", "linked.mp4"));
    assert.throws(() => localVideoUrl("/videos/project-1/linked.mp4", "project-1", root, 3100));
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});
