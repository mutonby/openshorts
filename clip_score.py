"""An explainable ranking score for a clip.

A weighted sum of the picker's ratings, plus small adjustments this machine
measured itself (a loud moment at the payoff, a length inside the request). It
ranks the moments of ONE video against each other. It is a heuristic, not a
prediction of views: nothing here was fitted to published results.
"""

# (rating, label, weight). Weights add up to 100.
CRITERIA = (
    ("hook", "Opening hook", 20),
    ("payoff_strength", "Payoff", 22),
    ("action", "Visual action", 18),
    ("emotion", "Emotion", 15),
    ("clarity", "Clear on a phone", 13),
    ("pacing", "Pacing", 12),
)
AUDIO_BONUS = 4
PAYOFF_AUDIO_WINDOW = 2.5


def _rating(value):
    try:
        return max(0, min(10, int(value)))
    except (TypeError, ValueError, OverflowError):
        return 0


def score(ratings, *, payoff=None, peaks=()):
    """{"total": 0-100, "parts": [{"key", "label", "value", "max", "source"}]}"""
    parts = [{"key": key, "label": label, "value": round(_rating(ratings.get(key)) * weight / 10, 1),
              "max": weight, "source": "ai"} for key, label, weight in CRITERIA]
    if payoff is not None and any(
            abs(float(point["time"]) - payoff) <= PAYOFF_AUDIO_WINDOW for point in peaks):
        parts.append({"key": "audio", "label": "Loud moment at the payoff", "value": AUDIO_BONUS,
                      "max": AUDIO_BONUS, "source": "measured"})
    return {"total": int(round(min(100, sum(part["value"] for part in parts)))), "parts": parts}
