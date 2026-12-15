"""Cut a raw model continuation down to the function body being asked for."""
from __future__ import annotations

# Base (non-chat) models keep writing after the function ends. These markers
# start something new at the top level, so everything from them on is dropped.
STOP_SEQUENCES = ("\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\n#", "\nassert ", '\n"""', "\n```")


def truncate_completion(text: str, stop_sequences: tuple[str, ...] = STOP_SEQUENCES) -> str:
    cut = len(text)
    for stop in stop_sequences:
        i = text.find(stop)
        if i != -1:
            cut = min(cut, i)
    return text[:cut].rstrip()
