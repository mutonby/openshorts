"""What kind of video this is, so the moment picker knows what a good clip is.

A standalone short means different things per genre. A lesson is worth
clipping when one idea is explained from the claim to the example; a comedy
set when the setup lands its punchline; an opinion piece when a take comes
with its reasoning; a review when a verdict comes with the why. The default
prompt reads for "viral" in general and tends to favour loud claims, which in
a lesson cuts the hook off from the explanation and in a stand-up set cuts
before the laugh.

``CLIP_CONTENT_TYPE`` (``content_type`` on /api/process, the dashboard's
"Video type") adds a short paragraph of genre criteria to both passes of
``main.get_viral_clips`` and to the vision pass. Empty means "auto": the
prompts are exactly as before. The names are a closed list
(``normalize``), so a job option never carries free text into a prompt.
"""
OPTION = "CLIP_CONTENT_TYPE"

TYPES = {
    "podcast": (
        "Podcast / interview",
        "A podcast or interview. Prefer a complete exchange: a question and the answer that "
        "pays it off, a story told start to finish, a surprising admission, or a disagreement "
        "with both sides heard. Start on the line that sets it up, not mid-answer; end once "
        "the point lands, before the conversation drifts to the next topic."),
    "education": (
        "Education / lesson",
        "An educational video or lesson. Prefer one idea explained completely: the claim or "
        "question, the explanation, and the example or result that makes it click. A "
        "definition with no example, or a list cut halfway, is not a clip. Counter-intuitive "
        "facts and clear mental models score higher than recaps or housekeeping."),
    "howto": (
        "How-to / tips",
        "A how-to, tutorial or tips video. Prefer one tip or step that a viewer can apply on "
        "its own: what to do, how, and why it works or what it fixes. Keep every step of a "
        "short procedure together; skip intros, tool lists and 'in this video' preambles."),
    "business": (
        "Business / finance",
        "A business, marketing or finance video. Prefer a concrete insight with its reasoning: "
        "a strategy and the result it produced, a number that changes how a decision looks, a "
        "mistake and its cost, a framework applied to a real case. Vague motivation and "
        "sponsor reads are weak; keep the figures and the conclusion in the same clip."),
    "commentary": (
        "Opinion / commentary",
        "An opinion or commentary video. Prefer a clear take with the argument that supports "
        "it: start on the claim (or the provocation that leads to it) and keep the reasoning "
        "through to the conclusion. A strong claim without its reasoning reads as rage bait; "
        "do not cut a rebuttal off from what it answers."),
    "comedy": (
        "Comedy / entertainment",
        "A comedy or entertainment video. Prefer a complete bit: the setup, the escalation and "
        "the punchline or reaction, ending just after the laugh lands. Never end before the "
        "payoff; banter that needs earlier context to be funny is weak."),
    "talk": (
        "Talk / speech / sermon",
        "A talk, keynote, speech or sermon. Prefer a passage that stands on its own: a story "
        "with its lesson, a memorable line with the build-up that earns it, a call to action "
        "with its reason. Start at the beginning of the thought, not at the applause line, "
        "and end on the resolution rather than mid-transition."),
    "review": (
        "Review / reaction",
        "A product, film, game or media review or reaction. Prefer a verdict with its reason: "
        "the moment a flaw or a standout feature is shown or explained, a comparison with a "
        "clear winner, a genuine reaction to something on screen. Spoilers of a story's ending "
        "are weak; specs read off a sheet are weak."),
}


def labels():
    """``[{"id", "label"}]`` for the dashboard and API docs, in display order."""
    return [{"id": key, "label": label} for key, (label, _) in TYPES.items()]


def normalize(value) -> str:
    """The canonical type id, "" for auto. ValueError for anything else."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("Choose an available video type.")
    key = value.strip().lower()
    if key in ("", "auto"):
        return ""
    if key not in TYPES:
        raise ValueError("Choose an available video type.")
    return key


def prompt_hint(value) -> str:
    """The genre paragraph for a prompt, or "" (auto, unknown, empty)."""
    try:
        key = normalize(value)
    except ValueError:
        return ""
    if not key:
        return ""
    return "\nVideo type: " + TYPES[key][1]
