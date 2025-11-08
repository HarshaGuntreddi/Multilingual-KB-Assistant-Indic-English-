# very small wrapper
# tries to behave like indictrans2 style cleanup
# without forcing heavy wiring

from typing import Optional
import re

try:
    # if you install real library, hook here
    # from indictrans2 import IndicNormalizer
    IndicNormalizer = None
except Exception:  # pragma: no cover
    IndicNormalizer = None

_whitespace_re = re.compile(r"\s+")

def normalize(text: str, lang: Optional[str] = None) -> str:
    if not text:
        return ""

    t = text.strip()

    # generic cleanup
    t = _whitespace_re.sub(" ", t)

    # placeholder for language specific hooks
    # you can plug real indictrans2 here
    # for now keep it simple to stay portable

    return t
