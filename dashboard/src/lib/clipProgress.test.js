import assert from 'node:assert/strict';
import { test } from 'node:test';
import { clipProgress } from './clipProgress.js';
import { pollFailureAction } from './jobPoll.js';

test('download progress displays counts and resets when the transfer ends', () => {
  const report = '90% · 1,032 of 1,141 fragments · 8.0 GiB received';
  const logs = [`Downloading source… ${report}`];
  assert.equal(clipProgress(logs).transfer, report);
  assert.equal(clipProgress(logs).stage, 'Downloading source');
  assert.equal(clipProgress([...logs, 'Video downloaded']).transfer, null);
  assert.equal(clipProgress([...logs, '[download] Download completed']).stage, 'Preparing source');
  assert.equal(clipProgress([...logs, 'Hype scan: 19 candidate moments']).stage, 'Scanning stream for highlights');
  assert.equal(clipProgress([...logs, '🎙️ [ASR] focused transcription: 19 stretches']).stage, 'Transcribing audio');
});

test('temporary status failures keep the same job available for reconnecting', () => {
  assert.equal(pollFailureAction({ status: 503 }), 'retry');
  assert.equal(pollFailureAction(new Error('timed out')), 'retry');
  assert.equal(pollFailureAction({ status: 404 }), 'gone');
});

test('the extra gameplay check updates the current stage', () => {
  const logs = ['Preparing candidate previews (8 windows).', 'Checking 5 extra gameplay ranges for on-screen events.'];
  assert.equal(clipProgress(logs).stage, 'Checking extra gameplay ranges');
});
