import json
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient
from PIL import Image

import contextual_graphics as graphics


def spoken(*phrases):
    return {'language': 'en', 'segments': [{'words': [
        {'word': ' ' + word, 'start': round(start + i * .24, 3), 'end': round(start + i * .24 + .22, 3)}
        for start, phrase in phrases for i, word in enumerate(phrase.split())]}]}


def test_suggests_spoken_figures_and_milestones_with_room_to_read():
    transcript = spoken((2, 'the final score was three to two.'), (7, 'we have ten seconds left.'),
                        (12, 'one hundred and twenty-five viewers.'), (19, 'that is a new personal best!'))
    rows, message = graphics.suggest({}, [{'start': 30, 'end': 55}], transcript)
    assert not message
    assert [(row['kind'], row['value']) for row in rows] == [
        ('score', '3–2'), ('timer', '10 sec'), ('stat', '125'), ('milestone', 'New personal best')]
    assert rows[2]['label'] == 'Viewers'
    assert 'three to two' in rows[0]['quote']
    for row in rows:
        assert row['earliest'] <= row['start'] <= row['latest_start']
        assert row['earliest_end'] <= round(row['start'] + row['duration'], 3) <= row['latest_end']


def test_ambiguous_numbers_hypotheticals_and_cuts_do_not_create_claims():
    transcript = spoken((1, 'close to the exit at 11.'), (3, 'if we win 3 to 2.'),
                        (6, 'we already lost -5 points.'), (8, 'look at the new record in the database.'),
                        (11.5, 'the score is 3 to 2.'))
    rows, message = graphics.suggest({}, [{'start': 9, 'end': 21}, {'start': 40, 'end': 44}], transcript)
    assert rows == [] and 'No clear' in message


def test_protects_existing_picture_layers_opening_titles_and_caption_position():
    transcript = spoken((1, 'we got 5 kills.'), (4, 'we got 6 kills.'), (7, '25 percent.'),
                        (11, '75%.'), (14, 'got my first win.'))
    clip = {'caption_style': {'position': 'top'}, 'auto_hook': {'text': 'Title', 'duration_seconds': 3,
             'cta': {'duration_seconds': 2}}, 'broll': [{'start': 3.5, 'duration': 2.5, 'source_time': None}],
            'graphics': [{'kind': 'stat', 'label': 'Percent', 'value': '25%', 'start': 7, 'duration': 2}]}
    rows, _ = graphics.suggest(clip, [{'start': 0, 'end': 16}], transcript)
    row, = rows
    assert (row['value'], row['progress'], row['position']) == ('75%', 75, 'middle-left')
    image = Image.open(BytesIO(graphics.artwork(row['kind'], row['label'], row['value'], row['progress'])))
    assert image.mode == 'RGBA' and image.getpixel((0, 0))[-1] == 0
    assert image.getpixel((100, 168)) != image.getpixel((644, 168))


def test_retime_reuses_the_chosen_occurrence_and_retains_graphics_on_extension():
    old = [{'start': 5, 'end': 11}, {'start': 20, 'end': 25}]
    graphic = {'kind': 'stat', 'label': 'Points', 'value': '5', 'start': 2, 'duration': 2, 'position': 'upper-left'}
    assert graphics.for_cut([graphic], old, old) == [graphic]
    assert graphics.for_cut([graphic], old, [{'start': 20, 'end': 25}, {'start': 6, 'end': 10}]) == [
        {**graphic, 'start': 6.0}]
    assert graphics.for_cut([graphic], old, [{'start': 2, 'end': 8}]) == [
        {**graphic, 'start': 5.0, 'duration': 1.0}]
    assert graphics.retime([graphic], [{'start': 3, 'end': 6}]) == [{**graphic, 'start': 0.0, 'duration': 1.0}]


def test_api_previews_and_atomically_applies_and_undoes_a_saved_graphic(tmp_path, monkeypatch):
    import app

    ident = str(uuid4())
    folder = tmp_path / ident
    folder.mkdir()
    original = folder / 'clip_clip_1.mp4'
    original.write_bytes(b'original video')
    clip = {'start': 0, 'end': 16, 'video_url': f'/videos/{ident}/{original.name}'}
    metadata = folder / 'clip_metadata.json'
    metadata.write_text(json.dumps({'shorts': [clip], 'transcript': spoken((4, 'the score was 3 to 2.'))}))
    monkeypatch.setattr(app, 'OUTPUT_DIR', str(tmp_path))
    monkeypatch.setattr(app, 'BILLING_ENABLED', False)
    monkeypatch.setattr(app, 'jobs', {ident: {'status': 'completed', 'result': {'clips': [dict(clip)]}}})
    monkeypatch.setattr(app.export_quality, 'inspect', lambda _: {'streams': [{
        'codec_type': 'video', 'width': 720, 'height': 1280}]})

    placed = []

    def render(path, graphics):
        placed.extend(graphics)
        Path(path).write_bytes(b'changed picture')

    async def quality(*_args, **_kwargs):
        return {'valid': True}

    monkeypatch.setattr(graphics, 'render', render)
    monkeypatch.setattr(app, '_check_edited_export', quality)
    client = TestClient(app.app, base_url='http://localhost', client=('127.0.0.1', 12345))
    endpoint = f'/api/clip/{ident}/0/graphics/suggestions'
    try:
        assert client.post(endpoint, headers={'origin': 'https://elsewhere.invalid'}).status_code == 403
        response = client.post(endpoint)
        assert response.status_code == 200, response.text
        plan = response.json()
        choice, = plan['suggestions']
        assert choice['artwork'].startswith('data:image/png;base64,') and plan['frame']['width'] == .69
        body = {'revision': plan['revision'], 'suggestion_id': choice['id'], 'start': choice['start'],
                'duration': choice['duration'], 'position': 'upper-right'}
        assert client.post(endpoint + '/apply', json={**body, 'start': 1}).status_code == 422
        assert not placed
        applied = client.post(endpoint + '/apply', json=body)
        assert applied.status_code == 200, applied.text
        changed = applied.json()
        assert changed['graphics'] == placed and changed['can_undo_contextual_graphics']
        assert placed[0]['value'] == '3–2' and placed[0]['position'] == 'upper-right'
        assert client.post(endpoint + '/apply', json=body).status_code == 409
        assert original.read_bytes() == b'original video'
        undone = client.post(endpoint + '/undo', json={'current_file': changed['new_video_url'].split('/')[-1]})
        assert undone.status_code == 200, undone.text
        assert undone.json()['new_video_url'] == clip['video_url'] and not undone.json()['graphics']
    finally:
        client.close()
