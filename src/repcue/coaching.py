"""Turn a counterfactual feature change into a relative coaching sentence (no cm-level claims)."""
from __future__ import annotations

# (feature, direction) -> exercise -> sentence.  direction: +1 increase, -1 decrease.
_DEEPER = {"squat": "Increase your range of motion — squat deeper.",
           "lunge": "Increase your range of motion — lunge deeper.",
           "jumping_jack": "Jump your legs out wider."}
LINES = {
    ("range_of_motion", +1): _DEEPER,
    ("range_of_motion", -1): "Don't overreach — a slightly smaller range is enough.",
    ("descent_duration", +1): "Lower yourself more slowly — count to two on the way down.",
    ("descent_duration", -1): "You can lower yourself a little faster.",
    ("ascent_duration", -1): "Drive up a little more decisively.",
    ("ascent_duration", +1): "Come up a little more slowly and under control.",
    ("peak_velocity", -1): "You're dropping too fast — control the descent.",
    ("peak_velocity", +1): "Move with a bit more intent on the way down.",
    ("mean_jerk", -1): "Smooth it out — avoid bouncing at the bottom.",
    ("mean_jerk", +1): None,
    ("bottom_pause", +1): "Hold briefly at the bottom before coming up.",
    ("bottom_pause", -1): "Don't linger at the bottom — keep the rep flowing.",
    ("tempo_ratio", +1): "Even out your down and up phases.",
    ("tempo_ratio", -1): "Even out your down and up phases.",
}


def sentence(feature: str, direction: int, exercise: str = "squat") -> str | None:
    line = LINES.get((feature, 1 if direction > 0 else -1))
    if isinstance(line, dict):
        line = line.get(exercise, line["squat"])
    return line


def coach(changes: list[dict], exercise: str = "squat", max_lines: int = 2) -> list[str]:
    """``changes``: dicts with feature, old, new, z (normalised size). Biggest change first."""
    out = []
    for c in sorted(changes, key=lambda c: -abs(c.get("z", 0))):
        s = sentence(c["feature"], 1 if c["new"] > c["old"] else -1, exercise)
        if s and s not in out:
            out.append(s)
        if len(out) >= max_lines:
            break
    return out
