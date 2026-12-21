"""Turkish-aware text helpers and the lexicon post-correction used by the OCR stage.

Python's ``str.upper``/``str.lower`` follow the default Unicode rules, which are wrong for
Turkish (``"i".upper()`` gives ``"I"`` instead of ``"İ"``). OCR engines also tend to drop
the diacritics of ç ğ ı İ ö ş ü. The post-correction repairs exactly that failure: when the
*ASCII skeleton* of a recognised word matches one unambiguous lexicon word, the lexicon
spelling is restored.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import resources

_UPPER = str.maketrans({"i": "İ", "ı": "I"})
_LOWER = str.maketrans({"İ": "i", "I": "ı"})
_FOLD = str.maketrans(
    {
        "ç": "c", "Ç": "c", "ğ": "g", "Ğ": "g", "ı": "i", "I": "i", "İ": "i", "ö": "o",
        "Ö": "o", "ş": "s", "Ş": "s", "ü": "u", "Ü": "u", "â": "a", "Â": "a", "î": "i",
        "Î": "i", "û": "u", "Û": "u",
    }
)  # fmt: skip


def tr_upper(text: str) -> str:
    """Upper-case with Turkish dotted/dotless i rules."""
    return text.translate(_UPPER).upper()


def tr_lower(text: str) -> str:
    """Lower-case with Turkish dotted/dotless i rules."""
    return text.translate(_LOWER).lower().replace("i̇", "i")


def skeleton(text: str) -> str:
    """ASCII skeleton: diacritics removed, both i variants merged, lower-cased."""
    return text.translate(_FOLD).lower().replace("i̇", "i")


def _match_case(template: str, word: str) -> str:
    """Give ``word`` (a lexicon entry) the casing style of ``template`` (the OCR token)."""
    letters = [ch for ch in template if ch.isalpha()]
    if letters and all(ch.isupper() for ch in letters):
        return tr_upper(word)
    if letters and letters[0].isupper():
        lowered = tr_lower(word)
        return tr_upper(lowered[0]) + lowered[1:]
    return tr_lower(word)


class TurkishCorrector:
    """Restore Turkish spellings using a word list.

    Two rules, applied per token of three or more letters:

    1. *Skeleton match*: the token's ASCII skeleton equals the skeleton of exactly one
       lexicon word -> use the lexicon spelling.
    2. *One edit away* (only with ``fuzzy=True``, tokens of ``min_fuzzy_len`` letters or
       more): exactly one lexicon word has a skeleton within edit distance 1 -> use it.
       This rule rewrites correct out-of-lexicon words that happen to sit next to a
       lexicon word ("SUCUK" -> "KÜÇÜK"), so it is off in the pipeline.

    Ambiguous cases are left alone; a wrong "correction" is worse than a missing one.
    """

    def __init__(
        self, words: list[str] | set[str], fuzzy: bool = True, min_fuzzy_len: int = 5
    ) -> None:
        self.fuzzy = fuzzy
        self.min_fuzzy_len = min_fuzzy_len
        self._lexicon = {tr_lower(w) for w in words if w.strip()}
        self._by_skeleton: dict[str, set[str]] = {}
        for word in self._lexicon:
            self._by_skeleton.setdefault(skeleton(word), set()).add(word)
        self._by_length: dict[int, list[str]] = {}
        for key in self._by_skeleton:
            self._by_length.setdefault(len(key), []).append(key)

    def __len__(self) -> int:
        return len(self._lexicon)

    def correct_token(self, token: str) -> str:
        if len(token) < 3 or not token.isalpha():
            return token
        if tr_lower(token) in self._lexicon:
            return token
        key = skeleton(token)
        exact = self._by_skeleton.get(key)
        if exact is not None:
            return _match_case(token, next(iter(exact))) if len(exact) == 1 else token
        if not self.fuzzy or len(key) < self.min_fuzzy_len:
            return token
        near = [
            other
            for length in (len(key) - 1, len(key), len(key) + 1)
            for other in self._by_length.get(length, [])
            if _within_one_edit(key, other)
        ]
        if len(near) == 1 and len(self._by_skeleton[near[0]]) == 1:
            return _match_case(token, next(iter(self._by_skeleton[near[0]])))
        return token

    def correct(self, text: str) -> str:
        """Correct purely alphabetic tokens; everything else is passed through unchanged.

        Tokens are maximal runs of letters and digits, so a word glued to a digit
        ("CADDES1") is treated as an identifier and left alone.
        """
        out: list[str] = []
        token: list[str] = []
        for ch in [*text, ""]:
            if ch.isalnum():
                token.append(ch)
                continue
            if token:
                out.append(self.correct_token("".join(token)))
                token = []
            out.append(ch)
        return "".join(out)


def _within_one_edit(a: str, b: str) -> bool:
    """True when the edit distance between ``a`` and ``b`` is at most one."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    if len(a) == len(b):
        return a[i + 1 :] == b[i + 1 :]
    return a[i:] == b[i + 1 :]


@lru_cache(maxsize=2)
def default_corrector(fuzzy: bool = False) -> TurkishCorrector:
    """Corrector built from the bundled sign lexicon."""
    text = resources.files("street_scene").joinpath("data/tr_sign_lexicon.txt").read_text("utf-8")
    words = [line.strip() for line in text.splitlines() if line.strip() and line[0] != "#"]
    return TurkishCorrector(words, fuzzy=fuzzy)
