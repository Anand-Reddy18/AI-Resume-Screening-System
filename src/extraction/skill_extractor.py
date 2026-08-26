"""
Skill Extractor
---------------
Taxonomy-driven skill extraction. This is deliberately NOT pure NER or
pure embedding similarity — those tend to either miss domain-specific
terms or hallucinate loosely-related ones. A curated skill taxonomy with
aliases gives predictable, explainable results: every extracted skill
can be traced back to the exact phrase that triggered it.

Semantic matching (Sentence-BERT) is layered on top of this in
matching/semantic_matcher.py for cases where the JD and resume use
genuinely different vocabulary for the same underlying skill.
"""
import json
import re
from pathlib import Path

DEFAULT_TAXONOMY_PATH = Path(__file__).resolve().parents[2] / "data" / "skill_taxonomy" / "skills.json"


class SkillExtractor:
    def __init__(self, taxonomy_path: str = None):
        path = taxonomy_path or DEFAULT_TAXONOMY_PATH
        with open(path, "r") as f:
            self.taxonomy: dict[str, list[str]] = json.load(f)

        # Build alias -> canonical-skill lookup, sorted longest-first so
        # multi-word aliases (e.g. "machine learning") match before
        # shorter substrings could interfere.
        self._alias_to_skill = {}
        for canonical, aliases in self.taxonomy.items():
            for alias in aliases + [canonical]:
                self._alias_to_skill[alias.lower().strip()] = canonical
        self._sorted_aliases = sorted(self._alias_to_skill.keys(), key=len, reverse=True)

    def extract(self, text: str) -> dict[str, list[str]]:
        """
        Returns {canonical_skill: [matched phrases found in text]}.
        Matching is whole-word/phrase based (word-boundary regex) to avoid
        false positives like matching "r" inside "director".
        """
        text_lower = text.lower()
        found: dict[str, list[str]] = {}

        for alias in self._sorted_aliases:
            pattern = r"(?<![a-zA-Z0-9])" + re.escape(alias) + r"(?![a-zA-Z0-9])"
            if re.search(pattern, text_lower):
                canonical = self._alias_to_skill[alias]
                found.setdefault(canonical, [])
                if alias not in found[canonical]:
                    found[canonical].append(alias)

        return found

    def extract_skill_set(self, text: str) -> set[str]:
        return set(self.extract(text).keys())
