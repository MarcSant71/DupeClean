"""
Playful loading phrases: one is drawn for each start of DupeClean and shown on the splash.

They must fit the splash text width (tests/test_splash_phrases.py measures them) and never joke about
deleting files: in an app that really deletes them, that would only scare people.
"""

import random
from pathlib import Path
from typing import Optional

LAST_PHRASE_FILE = "last_phrase.txt"  # in data/, so the same phrase never comes up twice in a row

PHRASES = (
    # Duplicates
    "Looking for your evil twins...",
    "Seeing double...",
    "Déjà vu... Déjà vu...",
    "Copy of Copy of Loading (2)...",
    "final_v2_FINAL_really_final.jpg...",
    "There can be only one...",
    "Same photo, different excuse...",
    "Untangling IMG_0001 from IMG_0001...",
    "New Folder (37) says hello...",
    "Ctrl+C, Ctrl+V, Ctrl+Regret...",
    "Your screenshots have screenshots...",
    # Photos and videos
    "Judging your 47 sunset photos...",
    "Yes, you blinked in all of them...",
    "Counting cat pictures...",
    "Say cheese! Again. And again...",
    "Zooming in. Enhance! Enhance!",
    "Finding Waldo. All 12 of him...",
    "Hiding your selfies from the GPU...",
    "Asking the pixels for their ID...",
    "Dusting off the year 2009...",
    # GPU
    "Waking up the GPU...",
    "Bribing the GPU with electricity...",
    "Teaching pixels to behave...",
    "Yes, it can also run games...",
    # Tidying up
    "Sweeping under the folders...",
    "Your disk called. It wants space...",
    "Marie Kondo-ing your hard drive...",
    "Blaming the previous backup...",
    # References and nostalgia
    "One does not simply sort photos...",
    "These are not the files you seek...",
    "Reticulating duplicates...",
    "Are we there yet? Are we there yet?",
    "Convincing Thumbs.db to move out...",
    "Herding megabytes...",
)


def pick_phrase(data_dir: Optional[Path] = None) -> str:
    """A random phrase, different from the previous start's. A missing or read-only data folder is fine."""
    last = ""
    path = Path(data_dir) / LAST_PHRASE_FILE if data_dir else None
    if path:
        try:
            last = path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError):
            pass
    phrase = random.choice([p for p in PHRASES if p != last])
    if path:
        try:
            path.write_text(phrase, encoding="utf-8")
        except OSError:
            pass
    return phrase
