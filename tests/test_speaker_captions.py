import json
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

import caption_controls
import speaker_captions
import subtitles


SPEAKERS = {"1": {"name": "Host", "color": "#7DE8FF"}, "2": {"name": "Guest", "color": "#FDB76E"}}
CUES = [{"startMs": 200, "endMs": 800, "group": True, "speaker": "1"},
        {"startMs": 800, "endMs": 1430, "speaker": "2"}]
WORDS = [{"word": " Watch", "start": .2, "end": .51}, {"word": " this", "start": .52, "end": .86},
         {"word": " Here", "start": .8, "end": 1.12}, {"word": " now", "start": 1.14, "end": 1.43}]


def test_speaker_styles_preserve_authored_boundaries_in_classic_and_karaoke(tmp_path):
    transcript = caption_controls.with_overrides({"segments": [{"words": WORDS}]}, CUES, SPEAKERS)
    target = tmp_path / 'speakers.ass'
    assert subtitles.generate_ass(transcript, 0, 3, target, karaoke=False)
    rows = [line for line in target.read_text(encoding='utf-8-sig').splitlines() if line.startswith('Dialogue:')]
    assert len(rows) == 2
    assert '0:00:00.20,0:00:00.80' in rows[0] and rows[0].endswith(r'{\c&HFFE87D&}Watch this')
    assert '0:00:00.80,0:00:01.43' in rows[1] and rows[1].endswith(r'{\c&H6EB7FD&}Here now')
    assert subtitles.generate_ass(transcript, 0, 3, target, effect='highlight')
    ass = target.read_text(encoding='utf-8-sig')
    assert 'Style: Speaker1,' in ass and 'Style: Speaker2,' in ass
    assert r'{\rSpeaker1}Watch' in ass and r'{\rSpeaker2}Here' in ass
    assert WORDS[1]['end'] == .86


def test_speaker_ids_and_colors_are_validated_and_follow_reordered_cuts():
    assert caption_controls.normalize_speakers({"3": {"name": "  Friend  ", "color": "#aaff04"}}) == {
        "3": {"name": "Friend", "color": "#AAFF04"}}
    with pytest.raises(caption_controls.CaptionControlError, match='existing'):
        caption_controls.normalize_overrides(CUES, 3, speakers={})
    with pytest.raises(caption_controls.CaptionControlError, match='valid speaker color'):
        caption_controls.normalize_speakers({"1": {"name": "Guest", "color": "#FFF"}})
    _, moved = caption_controls.recut_caption_state(WORDS, CUES, [{"start": .8, "end": 1.43},
                                                                 {"start": .2, "end": .8}])
    assert [(cue['startMs'], cue['endMs'], cue['speaker']) for cue in moved] == [(0, 630, '2'), (630, 1230, '1')]
    assert caption_controls.normalize_overrides(moved, 1.23, speakers=SPEAKERS)[1]['group']


def test_unclear_or_cross_talk_cues_stay_unassigned():
    activity = [[8, .1], [8, .1], [.1, 8], [1, 1], [.1, 8], [.1, 8], [8, .1]]
    windows = speaker_captions.confident_windows(activity, [1, 1, 1, 1, 1, 1, 0])
    assert windows == [0, 0, None, None, 1, 1, None]
    cues = [{"startMs": 50, "endMs": 790}, {"startMs": 600, "endMs": 1840}, {"startMs": 1730, "endMs": 2250}]
    assert speaker_captions.cue_suggestions(windows, cues) == [{"index": 0, "side": "left"}, {"index": 2, "side": "right"}]
    assert speaker_captions.cue_suggestions([0, 0, None], cues) == []
    assert speaker_captions.confident_windows(activity, []) == []


def test_pair_requires_two_stable_faces():
    def face(x, y=70):
        return {"box": [x, y, 90, 100], "score": 9000}

    stable = [[face(45 + i), face(375 - i)] for i in range(8)]
    pair = speaker_captions.steady_pair(stable + [[], [face(50)]], 560)
    assert pair and pair[0][0] < pair[1][0]
    assert speaker_captions.steady_pair(stable[:5] + [[face(110, 190), face(420, 172)]] * 5, 560) is None
    assert speaker_captions.steady_pair([sample + [face(230)] for sample in stable], 560) is None


@pytest.fixture
def clip_api(tmp_path, monkeypatch):
    import app

    ident = str(uuid4())
    folder = tmp_path / ident
    folder.mkdir()
    body = 'sample_clip_1.mp4'
    delivered = folder / body
    delivered.write_bytes(b'clip fixture')
    data = {"shorts": [{"start": 0, "end": 3, "video_url": f"/videos/{ident}/{body}"}],
            "transcript": {"language": "en", "segments": [{"words": WORDS}]}}
    metadata = folder / 'sample_metadata.json'
    metadata.write_text(json.dumps(data))
    job = {"status": "completed", "result": {"clips": data['shorts']}}
    monkeypatch.setattr(app, 'jobs', {ident: job})
    monkeypatch.setattr(app, 'OUTPUT_DIR', str(tmp_path))
    monkeypatch.setattr(app, 'BILLING_ENABLED', False)

    def burn(_source, out, ass, transcript, start, end, *_):
        assert transcript['caption_speakers'] == SPEAKERS
        assert subtitles.generate_ass(transcript, start, end, ass, karaoke=False)
        Path(out).touch()
        return True

    monkeypatch.setattr(app, '_burn_caption_style', burn)
    client = TestClient(app.app, base_url='http://localhost', client=('127.0.0.1', 12345))
    try:
        yield client, ident, metadata
    finally:
        client.close()


def test_settings_persist_through_reopening_restyle_and_caption_export(clip_api):
    client, ident, metadata = clip_api
    payload = {"job_id": ident, "clip_index": 0, "caption_speakers": SPEAKERS, "caption_overrides": CUES}
    invalid = client.post('/api/subtitle', json={**payload, 'caption_speakers': {}})
    assert invalid.status_code == 400 and 'existing caption speaker' in invalid.json()['detail']
    first = client.post('/api/subtitle', json=payload)
    assert first.status_code == 200, first.text
    restyled = client.post('/api/subtitle', json={"job_id": ident, "clip_index": 0, "font_size": 22})
    assert restyled.status_code == 200, restyled.text
    clip = json.loads(metadata.read_text())['shorts'][0]
    assert clip['caption_speakers'] == SPEAKERS
    endpoint = f'/api/clip/{ident}/0'
    reopened = client.get(endpoint + '/transcript').json()
    assert reopened['captionSpeakers'] == SPEAKERS
    assert [cue['speaker'] for cue in reopened['captionOverrides']] == ['1', '2']
    srt = client.get(endpoint + '/captions')
    assert '00:00:00,200 --> 00:00:00,800\nWatch this' in srt.text
    assert '00:00:00,800 --> 00:00:01,430\nHere now' in srt.text


def test_local_suggestions_do_not_change_the_current_clip(clip_api, monkeypatch):
    client, ident, metadata = clip_api
    previous = metadata.read_bytes()
    expected = [{"index": 0, "side": "left"}]

    def suggest(path, duration, cues):
        assert Path(path).name == 'sample_clip_1.mp4' and duration == 3
        assert cues == [{"startMs": 200, "endMs": 800}]
        return expected, ''

    monkeypatch.setattr(speaker_captions, 'analyze', suggest)
    url = f'/api/clip/{ident}/0/caption-speakers/suggest'
    assert client.post(url, json={"cues": [{"startMs": 200, "endMs": 3700}]}).status_code == 400
    payload = {"cues": [{"startMs": 200, "endMs": 800}]}
    assert client.post(url, json=payload, headers={"origin": "https://other.example"}).status_code == 403
    response = client.post(url, json=payload)
    assert response.status_code == 200, response.text
    assert response.json() == {"assignments": expected, "message": ""}
    assert metadata.read_bytes() == previous
