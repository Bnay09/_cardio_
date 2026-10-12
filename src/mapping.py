
"""Explicit AAMI beat-symbol mapping for CARDIO."""

# AAMI EC57 beat classes used in this project:
# N: normal and bundle-branch block beats
# S: supraventricular ectopic beats
# V: ventricular ectopic beats
# F: fusion beats
# Q: unknown or paced beats

AAMI_MAPPING = {
    # N class
    "N": "N",
    "L": "N",
    "R": "N",
    "e": "N",
    "j": "N",

    # S class
    "A": "S",
    "a": "S",
    "J": "S",
    "S": "S",

    # V class
    "V": "V",
    "E": "V",

    # F class
    "F": "F",

    # Q class
    "/": "Q",
    "f": "Q",
    "Q": "Q",
}

# These symbols are intentionally NOT mapped to beat classes.
# Examples include rhythm changes, signal-quality markers,
# waveform boundaries, and other non-beat annotations.
NON_BEAT_SYMBOLS = {
    "+", "~", "!", '"', "x", "|", "[", "]",
}