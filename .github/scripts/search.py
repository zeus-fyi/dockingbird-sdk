#!/usr/bin/env python3
"""Search the Dockingbird docs from a clone, offline, with the standard library only.

    python3 search/search.py "seats full" [--audience first-day] [--top 10] [--format list|full|json] [--index PATH]
    python3 search/search.py --section docs/guides/reliable-messages.md#1-mark-a-message [--format full|json]

It reads search/index.json.gz (BM25 term counts) and search/chunks.jsonl (or chunks.jsonl.gz, the sections' text),
written by .github/scripts/build_index.py, and prints the best sections. Python 3.9 or later, zero regexes.
The ranking rules, in the order they apply:

1. Spelling. A query word missing from the index becomes the nearest index word within two edits (one edit for a
   word of three to five characters; none for a shorter word or a word with a digit), and the output says so.
2. Phrase first. A query of three words or more that a section holds whole puts that section above every section
   that does not. The test folds case, drops Markdown marks and lets a {placeholder} of a message match any one word
   ({n:noun|nouns} matches a number with its noun). Among such sections the catalogue's entries come first, so a line
   copied from the screen lands on its entry.
3. The catalogue. When the query names a message id, the catalogue's entries rank over the other pages; otherwise
   under them. A query names an id when one of its words is an id, or when two or more of its words joined by "_"
   spell an id whole or without its first part: "seats full" names LICENSE_SEATS_FULL.
4. BM25 per field, each field's score multiplied by its boost and summed: ids, commands, flags and tools 5, headings 2,
   the text 1. "-" and "_" stay inside a word, and ids and tool names are also indexed split at "_". Flags and
   commands count where a bash block shows them; a mention in the text is plain text. A command is indexed whole
   and by its subcommand, the word after "dockingbird", so "sync" matches "dockingbird sync" and "install" does not
   match "dockingbird mcp install". Natural-language question stop words are down-weighted (0.35) when content words
   are present, morphological siblings (reply/replies/replied, requires/required) match at reduced weight, and compound
   flags or tool names whose parts all appear in the query (e.g. "requires" + "reply" -> "--reply-required",
   "reply_required") are automatically expanded from the index vocabulary. --audience doubles the score of sections for
   that reader.
5. Ties go to page order in docs/manifest.json, then to the section's place on its page. A long section cut into
   several chunks is listed once, at its best chunk.

It exits 0 when it prints a result, 1 when nothing matches and 2 when the arguments or the index files are wrong.
The workflow copies this file to search/search.py on every run; build_index.py imports its tokenizer from here.
"""
from __future__ import annotations

import json
import math
import sys
import types
import zlib
from pathlib import Path

AUDIENCES = ("first-day", "daily", "integrator", "team-admin")
FORMATS = ("list", "full", "json")
BOOSTS = {"body": 1.0, "heading": 2.0, "ids": 5.0, "commands": 5.0, "flags": 5.0, "tools": 5.0}
AUDIENCE_BOOST = 2.0
GUIDE_BOOST = 1.12
STABLE_NOTES_DECAY = 0.5
EXACT_WEIGHT = 1.0
STOP_WEIGHT = 0.35
STEM_WEIGHT = 0.5
COMPOUND_WEIGHT = 0.6
ALIAS_WEIGHT = 0.5
K1, B = 1.2, 0.75
BM25_IDF_SMOOTHING = 0.5
PHRASE_MIN_WORDS = 3
PLACEHOLDER_MIN_LITERALS = 2
ID_MIN_WORDS = 2
COMMAND_GRAM_MIN_WORDS = 2
COMMAND_GRAM_MAX_WORDS = 4
STEM_MIN_LEN = 4
STEM_LONG_SUFFIX_LEN = 5
STEM_ING_MIN_LEN = 6
STEM_DOUBLE_MIN_LEN = 3
COMPOUND_MIN_PART_LEN = 2
COMPOUND_MIN_PARTS = 2
SPELL_ONE_EDIT = 1
SPELL_TWO_EDITS = 2
SPELL_SKIP_MAX_LEN = 3
SPELL_SHORT_MAX_LEN = 5
SPELL_TWO_EDIT_MAX_LEN_DIFF = 1
DEFAULT_TOP = 10
MIN_TOP = 1
MAX_TOP = 100
MAX_TOP_DIGITS = 4
FIRST_LINE_CHARS = 160
SCHEMA = 1
GZIP_WBITS = 31
READ_BLOCK_BYTES = 65536
MAX_INDEX_DECOMPRESSED_BYTES = 32 * 1024 * 1024
MAX_CHUNKS_DECOMPRESSED_BYTES = 64 * 1024 * 1024
USAGE = (
    'usage: search.py "words" [--audience first-day|daily|integrator|team-admin] '
    '[--top N] [--format list|full|json] [--section PATH#ANCHOR] [--index PATH]'
)

STOP_WORDS = frozenset({
    "a", "about", "across", "after", "also", "an", "and", "another", "are", "as",
    "at", "be", "before", "between", "by", "can", "check", "difference", "do",
    "does", "find", "fix", "for", "from", "get", "give", "giving", "have", "how",
    "i", "if", "in", "inside", "instead", "is", "it", "its", "let", "make", "me",
    "my", "myself", "of", "on", "or", "other", "see", "should", "show", "so",
    "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "to", "use", "using", "view", "vs", "want", "was", "we", "what", "when",
    "where", "which", "who", "why", "will", "with", "without", "would", "you",
    "your",
})

# Small cross-stem synonym table for terms that do not share a morphological stem.
QUERY_ALIASES = types.MappingProxyType({
    "ack": ("acknowledge",),
    "acknowledg": ("ack",),
    "wipe": ("clean",),
    "quota": ("limit",),
    "proxi": ("gateway",),
    "auth": ("login",),
    "localhost": ("internal", "host"),
    "loopback": ("localhost", "internal"),
    "machin": ("host", "computer"),
    "laptop": ("computer", "host"),
    "script": ("program", "service"),
    "migrat": ("move", "sync"),
    "transcript": ("log", "logs"),
    "gpu": ("metal", "local_model"),
    "mlx": ("metal", "gpu"),
    "oom": ("memory", "crashed"),
    "ndjson": ("json",),
})

_VOWELS = frozenset("aeiou")


def _join_section_parts(parts: list[str]) -> str:
    """Rejoin section chunks without splitting Markdown tables across chunks."""
    if not parts:
        return ""
    out = [parts[0]]
    for nxt in parts[1:]:
        prev_last = out[-1].rstrip().splitlines()[-1].lstrip() if out[-1].strip() else ""
        next_first = nxt.lstrip().splitlines()[0].lstrip() if nxt.strip() else ""
        sep = "\n" if prev_last.startswith("|") and next_first.startswith("|") else "\n\n"
        out.append(sep + nxt)
    return "".join(out)


def _is_alnum_ascii(ch: str) -> bool:
    """True when ch is a lower-case ASCII letter or ASCII digit."""
    return ("a" <= ch <= "z") or ("0" <= ch <= "9")


def tokenize(text: str) -> list[str]:
    """Lower-case words. '-' and '_' stay inside a word, and a leading '-' or '--' stays on a flag."""
    lower = text.lower()
    n = len(lower)
    out: list[str] = []
    i = 0
    while i < n:
        ch = lower[i]
        start = i
        if ch == "-":
            dashes = 1
            if i + 1 < n and lower[i + 1] == "-":
                dashes = 2
            if i + dashes < n and _is_alnum_ascii(lower[i + dashes]):
                i += dashes + 1
            else:
                i += 1
                continue
        elif _is_alnum_ascii(ch):
            i += 1
        else:
            i += 1
            continue
        while i < n and (_is_alnum_ascii(lower[i]) or lower[i] in ("-", "_")):
            i += 1
        token = lower[start:i].rstrip("-_")
        if token and token not in ("-", "--"):
            out.append(token)
    return out


def stem(word: str) -> str:
    """Lightweight deterministic English suffix normalizer for plain alphabetic words."""
    if not word or not word.isascii() or not word.isalpha() or len(word) < STEM_MIN_LEN:
        return word
    w = word
    if len(w) >= STEM_LONG_SUFFIX_LEN and w.endswith(("ies", "ied")):
        w = w[:-3] + "y"
    elif len(w) >= STEM_ING_MIN_LEN and w.endswith("ing"):
        w = w[:-3]
        if len(w) >= STEM_DOUBLE_MIN_LEN and w[-1] == w[-2] and w[-1] not in ("l", "s", "z"):
            w = w[:-1]
    elif len(w) >= STEM_LONG_SUFFIX_LEN and w.endswith("ed"):
        w = w[:-2]
        if len(w) >= STEM_DOUBLE_MIN_LEN and w[-1] == w[-2] and w[-1] not in ("l", "s", "z"):
            w = w[:-1]
    elif len(w) >= STEM_LONG_SUFFIX_LEN and w.endswith(("ches", "shes", "sses", "xes", "zes")):
        w = w[:-2]
    elif len(w) >= STEM_MIN_LEN and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    if len(w) >= STEM_LONG_SUFFIX_LEN and w.endswith("e") and w[-2] not in _VOWELS:
        w = w[:-1]
    if len(w) >= STEM_MIN_LEN and w.endswith("y") and w[-2] not in _VOWELS:
        w = w[:-1] + "i"
    return w


def split_name(name: str) -> list[str]:
    """An id or a tool name, whole and split at '_': license_seats_full, license, seats, full."""
    name = name.lower()
    return [name] + [part for part in name.split("_") if part]


def command_grams(words: list[str]) -> list[str]:
    """The whole commands a query spells: 'dockingbird license activations' adds two grams."""
    grams: list[str] = []
    for i, word in enumerate(words):
        if word == "dockingbird":
            grams.extend(
                " ".join(words[i:j])
                for j in range(i + COMMAND_GRAM_MIN_WORDS, min(i + COMMAND_GRAM_MAX_WORDS, len(words)) + 1)
            )
    return grams


def _strip_markdown_links(text: str) -> str:
    """Replace [label](target) and ![label](target) with label, without regexes."""
    out: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        img = ch == "!" and i + 1 < n and text[i + 1] == "["
        if ch == "[" or img:
            open_b = i + 1 if img else i
            close_b = text.find("]", open_b + 1)
            if close_b != -1 and close_b + 1 < n and text[close_b + 1] == "(":
                nested_b = text.find("[", open_b + 1, close_b)
                close_p = text.find(")", close_b + 2)
                if nested_b == -1 and close_p != -1:
                    out.append(text[open_b + 1 : close_b])
                    i = close_p + 1
                    continue
        out.append(ch)
        i += 1
    return "".join(out)


def fold(text: str) -> str:
    """Text as the phrase test reads it: case folded, link targets, backticks and asterisks dropped."""
    cleaned = _strip_markdown_links(text).replace("`", "").replace("*", "").replace("’", "'")
    return " ".join(cleaned.lower().split())


def _parse_placeholder_word(word: str) -> list[tuple]:
    """Parse a folded word containing '{...}' into pure-string match patterns."""
    open_idx = word.find("{")
    close_idx = word.find("}", open_idx + 1) if open_idx != -1 else -1
    if open_idx == -1 or close_idx == -1:
        return [("lit", word)]
    inner = word[open_idx + 1 : close_idx]
    if ":" in inner and "|" in inner.split(":", 1)[1]:
        prefix = word[:open_idx]
        suffix = word[close_idx + 1 :]
        nouns = tuple(part for part in inner.split(":", 1)[1].split("|") if part)
        if nouns:
            return [("count_num", prefix), ("count_noun", nouns, suffix)]
    parts: list[str] = []
    pos = 0
    while True:
        o = word.find("{", pos)
        if o == -1:
            parts.append(word[pos:])
            break
        c = word.find("}", o + 1)
        if c == -1:
            parts.append(word[pos:])
            break
        parts.append(word[pos:o])
        pos = c + 1
    return [("parts", tuple(parts))]


def _match_parts(parts: tuple[str, ...], candidate: str) -> bool:
    """True when candidate matches literal parts separated by non-empty placeholder gaps."""
    if not candidate.startswith(parts[0]) or not candidate.endswith(parts[-1]):
        return False
    pos = len(parts[0])
    limit = len(candidate) - len(parts[-1])
    if pos >= limit:
        return False
    for middle in parts[1:-1]:
        if not middle:
            pos += 1
            if pos >= limit:
                return False
            continue
        found = candidate.find(middle, pos + 1, limit)
        if found == -1:
            return False
        pos = found + len(middle)
    return pos < limit


def pattern_words(text: str) -> list[tuple]:
    """A folded section as words; a word holding a {placeholder} becomes a pure-string matcher."""
    out: list[tuple] = []
    for word in text.split():
        if "{" in word and "}" in word:
            out.extend(_parse_placeholder_word(word))
        else:
            out.append(("lit", word))
    return out


def distance(a: str, b: str, limit: int) -> int:
    """Levenshtein distance, or limit + 1 as soon as it must exceed the limit."""
    if abs(len(a) - len(b)) > limit or len(set(a) ^ set(b)) > 2 * limit:
        return limit + 1
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_a != char_b)))
        if min(current) > limit:
            return limit + 1
        previous = current
    return previous[-1]


def _compound_parts(term: str) -> frozenset[str]:
    """Stemmed sub-parts of a hyphen/underscore compound term (flag, MCP tool, kebab slug)."""
    core = term.lstrip("-")
    if "-" not in core and "_" not in core:
        return frozenset()
    raw_parts = core.replace("_", "-").split("-")
    parts = [stem(p) for p in raw_parts if len(p) >= COMPOUND_MIN_PART_LEN and p not in STOP_WORDS]
    return frozenset(parts) if len(parts) >= COMPOUND_MIN_PARTS else frozenset()


class Index:
    """The BM25 index of build_index.py joined with its chunks, with postings built at load."""

    def __init__(self, data: dict, chunks: list[dict]):
        if not isinstance(data, dict) or not isinstance(chunks, list):
            raise ValueError("index.json.gz and chunks.jsonl must contain JSON objects")
        schema = data.get("schema")
        if type(schema) is not int or schema != SCHEMA:
            raise ValueError(f"index schema {schema!r}; this search.py reads schema {SCHEMA}")
        if not all(isinstance(c, dict) for c in data["chunks"]) or not all(isinstance(c, dict) for c in chunks):
            raise ValueError("each index and chunk record must be a JSON object")
        if [c["chunk_id"] for c in data["chunks"]] != [c["chunk_id"] for c in chunks]:
            raise ValueError("index.json.gz and chunks.jsonl come from different builds; run build_index.py again")
        self.chunks = [chunk | entry for chunk, entry in zip(chunks, data["chunks"])]
        self.sections: dict[tuple[str, str], list[int]] = {}
        for idx, chunk in enumerate(self.chunks):
            chunk["first"] = next((line.strip() for line in chunk["text"].split("\n")
                                   if line.strip() and not line.lstrip().startswith(("```", "~~~"))), "")
            self.sections.setdefault((chunk["path"], chunk["anchor"]), []).append(idx)
        self.vocab: list[str] = data["vocab"]
        self.df: list[int] = data["df"]
        self.boosts: dict[str, float] = data["boosts"]
        self.k1: float = data["k1"]
        self.b: float = data["b"]
        self.term: dict[str, int] = {term: n for n, term in enumerate(self.vocab)}
        self.ids: set[str] = set(data["ids"])
        self.id_forms = self.ids | {name.split("_", 1)[1] for name in self.ids if "_" in name}
        self.by_stem: dict[str, list[str]] = {}
        for term in self.vocab:
            if " " in term:
                continue
            if term.isascii() and term.isalpha() and len(term) >= STEM_MIN_LEN:
                self.by_stem.setdefault(stem(term), []).append(term)
        self.postings: dict[int, list[tuple[int, str, int]]] = {}
        self.lengths: list[dict[str, int]] = []
        totals: dict[str, list[int]] = {}
        structured_ids: set[int] = set()
        for c, chunk in enumerate(self.chunks):
            self.lengths.append({field: sum(flat[1::2]) for field, flat in chunk["tf"].items()})
            for field, flat in chunk["tf"].items():
                totals.setdefault(field, []).append(self.lengths[c][field])
                is_structured = field == "flags"
                for k in range(0, len(flat), 2):
                    tid = flat[k]
                    self.postings.setdefault(tid, []).append((c, field, flat[k + 1]))
                    if is_structured:
                        structured_ids.add(tid)
        self.compounds: list[tuple[frozenset[str], str]] = []
        for tid in sorted(structured_ids):
            term = self.vocab[tid]
            if " " in term:
                continue
            cparts = _compound_parts(term)
            if cparts:
                self.compounds.append((cparts, term))
        self.average = {field: sum(lengths) / len(lengths) for field, lengths in totals.items()}
        self.folded: list[str | None] = [None] * len(self.chunks)
        self.patterns: dict[int, list[tuple]] = {}

    def pages(self):
        """Every (path, anchor) the index holds, and every path."""
        pairs = {(chunk["path"], chunk["anchor"]) for chunk in self.chunks}
        return pairs, {path for path, _ in pairs}

    def section(self, path: str, anchor: str = "") -> dict | None:
        """Full rejoined text and metadata for one (path, anchor) section, or None if missing."""
        indices = self.sections.get((path, anchor))
        if not indices:
            return None
        first_chunk = self.chunks[indices[0]]
        parts = [self.chunks[i]["text"] for i in indices]
        return {
            "path": first_chunk["path"],
            "anchor": first_chunk["anchor"],
            "heading": first_chunk["heading"],
            "audience": first_chunk.get("audience", ""),
            "first": first_chunk["first"],
            "text": _join_section_parts(parts),
            "commands": sorted({v for i in indices for v in self.chunks[i].get("commands", ())}),
            "flags": sorted({v for i in indices for v in self.chunks[i].get("flags", ())}),
            "ids": sorted({v for i in indices for v in self.chunks[i].get("ids", ())}),
            "tools": sorted({v for i in indices for v in self.chunks[i].get("tools", ())}),
        }

    def correct(self, words: list[str]) -> tuple[list[str], list[str]]:
        """Each word missing from the index, replaced by its nearest index word, with a note per change."""
        out, notes = [], []
        for word in words:
            core = word.lstrip("-")
            if word in self.term or len(core) <= SPELL_SKIP_MAX_LEN or any(char.isdigit() for char in word):
                out.append(word)
                continue
            if word.isascii() and word.isalpha():
                siblings = self.by_stem.get(stem(word))
                if siblings:
                    close = None
                    for sib in siblings:
                        d = distance(word, sib, SPELL_ONE_EDIT)
                        if d <= SPELL_ONE_EDIT:
                            n = self.term[sib]
                            if close is None or (d, -self.df[n], sib) < close:
                                close = (d, -self.df[n], sib)
                    if close:
                        out.append(close[2])
                        notes.append(f'spelling: "{word}" -> "{close[2]}"')
                    else:
                        out.append(word)
                    continue
            limit = SPELL_ONE_EDIT if len(core) <= SPELL_SHORT_MAX_LEN else SPELL_TWO_EDITS
            best = None
            for n, term in enumerate(self.vocab):
                if " " not in term:
                    if limit == SPELL_TWO_EDITS and (
                        term[:1] != word[:1] or abs(len(term) - len(word)) > SPELL_TWO_EDIT_MAX_LEN_DIFF
                    ):
                        continue
                    d = distance(word, term, limit)
                    if d <= limit and (best is None or (d, -self.df[n], term) < best):
                        best = (d, -self.df[n], term)
            if best:
                out.append(best[2])
                notes.append(f'spelling: "{word}" -> "{best[2]}"')
            else:
                out.append(word)
                notes.append(f'spelling: no index word within {limit} edit{"s" if limit > 1 else ""} of "{word}"')
        return out, notes

    def names_id(self, words: list[str], raw_query: str = "") -> bool:
        """True when a word is an id, or two or more words joined by '_' spell an id whole or without its prefix.

        Single-word ids without '_' (e.g. STOPPED, EXPECTED, SENT) only trigger catalogue-first when typed in
        uppercase in the raw query or passed as a single-word query, so plain English prose does not bury guides.
        """
        raw_upper = {piece.strip(".,:;?!`'\"()[]{}") for piece in raw_query.split()} if raw_query else set()
        for word in words:
            if word in self.ids:
                if "_" in word or len(words) == 1 or word.upper() in raw_upper:
                    return True
        return len(words) >= ID_MIN_WORDS and "_".join(words) in self.id_forms

    def _score_term(self, term: str, *, prose_only: bool = False) -> dict[int, float]:
        """Field-boosted BM25 contributions for one vocabulary term across matching chunks."""
        n = self.term.get(term)
        if n is None:
            return {}
        idf = math.log(1 + (len(self.chunks) - self.df[n] + BM25_IDF_SMOOTHING) / (self.df[n] + BM25_IDF_SMOOTHING))
        out: dict[int, float] = {}
        for c, field, tf in self.postings.get(n, ()):
            if prose_only and field not in ("body", "heading"):
                continue
            norm = self.k1 * (1 - self.b + self.b * self.lengths[c][field] / self.average[field])
            out[c] = out.get(c, 0.0) + idf * self.boosts[field] * tf * (self.k1 + 1) / (tf + norm)
        return out

    def bm25(self, words: list[str], *, suppress_compounds: bool = False) -> dict[int, float]:
        """BM25 over content terms, down-weighted stop words, command grams, stems, compounds, and aliases."""
        content = [w for w in words if w not in STOP_WORDS]
        active = content if content else words
        base_terms = list(dict.fromkeys(active + command_grams(words)))

        scores: dict[int, float] = {}
        # Group exact words + morphological siblings by stem so variants never double-count in one chunk.
        # Stem siblings and aliases score prose (body/heading) only so they do not misfire on split error IDs.
        stem_groups: dict[str, list[tuple[str, float, bool]]] = {}
        seen_exact = set(base_terms)
        for term in base_terms:
            key = stem(term) if (term.isascii() and term.isalpha() and len(term) >= STEM_MIN_LEN) else f"={term}"
            group = stem_groups.setdefault(key, [])
            group.append((term, EXACT_WEIGHT, False))
            if not key.startswith("="):
                for sibling in self.by_stem.get(key, ()):
                    if sibling not in seen_exact:
                        group.append((sibling, STEM_WEIGHT, True))
                for alias in QUERY_ALIASES.get(key, ()):
                    for target in self.by_stem.get(stem(alias), [alias]):
                        if target not in seen_exact:
                            group.append((target, ALIAS_WEIGHT, True))

        for group in stem_groups.values():
            best_for_group: dict[int, float] = {}
            for term, weight, prose_only in group:
                for c, val in self._score_term(term, prose_only=prose_only).items():
                    weighted = val * weight
                    if weighted > best_for_group.get(c, 0.0):
                        best_for_group[c] = weighted
            for c, val in best_for_group.items():
                scores[c] = scores.get(c, 0.0) + val

        # Keep stop words at low weight when content words exist so exact question phrasing still breaks ties.
        if content:
            for stop_word in dict.fromkeys(w for w in words if w in STOP_WORDS):
                for c, val in self._score_term(stop_word, prose_only=True).items():
                    scores[c] = scores.get(c, 0.0) + val * STOP_WEIGHT

        # Automatic vocabulary-driven expansion for flags / tools whose parts all appear in the query.
        if not suppress_compounds:
            query_stems = {stem(w) for w in active if len(w) >= COMPOUND_MIN_PART_LEN}
            for s in list(query_stems):
                query_stems.update(stem(a) for a in QUERY_ALIASES.get(s, ()))
            if len(query_stems) >= COMPOUND_MIN_PARTS:
                for cparts, cterm in self.compounds:
                    if cterm not in seen_exact and cparts <= query_stems:
                        for c, val in self._score_term(cterm).items():
                            scores[c] = scores.get(c, 0.0) + val * COMPOUND_WEIGHT
        return scores

    def holds(self, c: int, phrase: str) -> bool:
        """True when section c holds the folded phrase whole, placeholders matching one word each."""
        if self.folded[c] is None:
            chunk = self.chunks[c]
            self.folded[c] = fold(chunk["heading"].split(" > ")[-1] + "\n" + chunk["text"])
        hay = self.folded[c]
        if phrase in hay:
            return True
        query = phrase.split()
        if "{" not in hay or sum(1 for word in query if word in hay) < PLACEHOLDER_MIN_LITERALS:
            return False
        if c not in self.patterns:
            self.patterns[c] = pattern_words(hay)
        words, last = self.patterns[c], len(query) - 1
        for start in range(len(words) - last):
            literal = 0
            for i, q in enumerate(query):
                entry = words[start + i]
                kind = entry[0]
                if kind == "lit":
                    p = entry[1]
                    ok = p.endswith(q) if i == 0 else p.startswith(q) if i == last else p == q
                    literal += int(ok)
                elif kind == "count_num":
                    prefix = entry[1]
                    ok = q.startswith(prefix) and len(q) > len(prefix)
                elif kind == "count_noun":
                    nouns, suffix = entry[1], entry[2]
                    ok = any(q == noun + suffix for noun in nouns)
                else:
                    ok = _match_parts(entry[1], q)
                if not ok:
                    break
            else:
                if literal >= PLACEHOLDER_MIN_LITERALS:
                    return True
        return False

    def search(
        self,
        query: str,
        audience: str | None = None,
        top: int = DEFAULT_TOP,
        *,
        include_text: bool = False,
    ) -> tuple[list[dict], list[str]]:
        """The top sections for a query, as dicts, and the spelling notes."""
        if top <= 0:
            return [], []
        tokens = tokenize(query)
        if not tokens:
            return [], []
        words, notes = self.correct(tokens)
        catalogue_first = self.names_id(words, query)
        scores = self.bm25(words, suppress_compounds=catalogue_first)
        phrases = []
        if len(query.split()) >= PHRASE_MIN_WORDS:
            phrases = [
                p
                for p in dict.fromkeys([fold(query), " ".join(words)])
                if len(p.split()) >= PHRASE_MIN_WORDS
            ]
        phrase_hits = {c for c in range(len(self.chunks)) for p in phrases if self.holds(c, p)}
        ranked = []
        for c in set(scores) | phrase_hits:
            chunk = self.chunks[c]
            score = scores.get(c, 0.0) * (AUDIENCE_BOOST if audience and chunk["audience"] == audience else 1.0)
            if chunk["path"].startswith(("docs/stable-notes/", "docs/release-notes/")):
                score *= STABLE_NOTES_DECAY
            elif (
                chunk["path"].startswith(("docs/guides/", "docs/concepts/", "docs/reference/", "docs/getting-started/"))
                or chunk["path"] == "docs/faq.md"
            ):
                score *= GUIDE_BOOST
            phrase = c in phrase_hits
            catalogue_rank = 0 if chunk["catalogue"] == (phrase or catalogue_first) else 1
            ranked.append(((0 if phrase else 1, catalogue_rank, -score, chunk["order"][0], chunk["order"][1]),
                           c, score, phrase))
        ranked.sort()
        results, listed = [], set()
        for _, c, score, phrase in ranked:
            chunk = self.chunks[c]
            key = (chunk["path"], chunk["anchor"])
            if key in listed:
                continue  # a later chunk of a section already listed: one link per section
            listed.add(key)
            first_idx = self.sections[key][0]
            item = {
                "path": chunk["path"],
                "anchor": chunk["anchor"],
                "heading": chunk["heading"],
                "score": score,
                "phrase": phrase,
                "first": self.chunks[first_idx]["first"],
            }
            if include_text:
                full = self.section(chunk["path"], chunk["anchor"])
                if full is not None:
                    item["audience"] = full["audience"]
                    item["text"] = full["text"]
                    item["commands"] = full["commands"]
                    item["flags"] = full["flags"]
                    item["ids"] = full["ids"]
                    item["tools"] = full["tools"]
            results.append(item)
            if len(results) == top:
                break
        return results, notes


def _chunks_path_for(index_path: Path, chunks_path: Path | None) -> Path:
    """Resolve the chunks file beside index_path unless explicitly provided."""
    if chunks_path is not None:
        return Path(chunks_path)
    plain = index_path.with_name("chunks.jsonl")
    if plain.is_file():
        return plain
    gz = index_path.with_name("chunks.jsonl.gz")
    if gz.is_file():
        return gz
    return plain


def _read_gzip_bounded(path: Path, max_bytes: int) -> bytes:
    """Decompress a gzip file up to max_bytes, refusing truncated or oversized payloads."""
    raw = path.read_bytes()
    decompressor = zlib.decompressobj(GZIP_WBITS)
    pieces: list[bytes] = []
    total = 0
    pos = 0
    while pos < len(raw):
        remaining = max_bytes - total
        if remaining <= 0:
            raise ValueError(f"{path.name} exceeds {max_bytes}-byte decompressed limit")
        block = raw[pos : pos + READ_BLOCK_BYTES]
        pos += len(block)
        chunk = decompressor.decompress(block, remaining + 1)
        total += len(chunk)
        if total > max_bytes or decompressor.unconsumed_tail:
            raise ValueError(f"{path.name} exceeds {max_bytes}-byte decompressed limit")
        pieces.append(chunk)
        if decompressor.eof:
            if decompressor.unused_data or pos < len(raw):
                extra = decompressor.unused_data + raw[pos:]
                if extra.strip(b"\x00"):
                    decompressor = zlib.decompressobj(GZIP_WBITS)
                    raw = extra
                    pos = 0
                    continue
            break
    if not decompressor.eof:
        raise EOFError(f"{path.name} ended before gzip stream end")
    tail = decompressor.flush(max_bytes - total + 1)
    total += len(tail)
    if total > max_bytes:
        raise ValueError(f"{path.name} exceeds {max_bytes}-byte decompressed limit")
    pieces.append(tail)
    return b"".join(pieces)


def _read_plain_bounded(path: Path, max_bytes: int) -> bytes:
    """Read an uncompressed file up to max_bytes."""
    size = path.stat().st_size
    if size > max_bytes:
        raise ValueError(f"{path.name} exceeds {max_bytes}-byte limit")
    raw = path.read_bytes()
    if len(raw) > max_bytes:
        raise ValueError(f"{path.name} exceeds {max_bytes}-byte limit")
    return raw


def load(index_path: str | Path, chunks_path: str | Path | None = None) -> Index:
    """The index and its chunks; reads chunks.jsonl or chunks.jsonl.gz beside the index unless named."""
    index_path = Path(index_path)
    resolved_chunks = _chunks_path_for(index_path, Path(chunks_path) if chunks_path else None)
    index_bytes = _read_gzip_bounded(index_path, MAX_INDEX_DECOMPRESSED_BYTES)
    data = json.loads(index_bytes.decode("utf-8"))
    chunks_bytes = (
        _read_gzip_bounded(resolved_chunks, MAX_CHUNKS_DECOMPRESSED_BYTES)
        if resolved_chunks.suffix == ".gz"
        else _read_plain_bounded(resolved_chunks, MAX_CHUNKS_DECOMPRESSED_BYTES)
    )
    chunks_text = chunks_bytes.decode("utf-8")
    return Index(data, [json.loads(line) for line in chunks_text.split("\n") if line.strip()])


def usage_error(message: str) -> None:
    """The usage line and the problem on stderr, and exit status 2."""
    print(f"{USAGE}\nsearch.py: {message}", file=sys.stderr)
    raise SystemExit(2)


def parse_args(argv: list[str]) -> tuple[str, str | None, int, str, str | None, Path]:
    """Options anywhere; every other word is the query, so a query may start with '--' (search.py --release)."""
    options: dict[str, str | None] = {
        "--audience": None,
        "--top": str(DEFAULT_TOP),
        "--format": "list",
        "--section": None,
        "--index": str(Path(__file__).resolve().with_name("index.json.gz")),
    }
    given: set[str] = set()
    words: list[str] = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("-h", "--help"):
            print(__doc__)
            raise SystemExit(0)
        if arg in options:
            if i + 1 >= len(argv):
                usage_error(f"{arg} needs a value")
            options[arg] = argv[i + 1]
            given.add(arg)
            i += 2
            continue
        words.append(arg)
        i += 1
    if not words and not options["--section"]:
        usage_error("give the words to search for or --section PATH#ANCHOR")
    if options["--section"]:
        if words:
            usage_error("--section cannot be combined with query words")
        if "--audience" in given:
            usage_error("--section cannot be combined with --audience")
        if "--top" in given:
            usage_error("--section cannot be combined with --top")
        if "--format" not in given:
            options["--format"] = "full"
        elif options["--format"] == "list":
            usage_error("--section cannot be combined with --format list")
    if options["--audience"] is not None and options["--audience"] not in AUDIENCES:
        usage_error(f"--audience is one of {', '.join(AUDIENCES)}")
    fmt = options["--format"] or "list"
    if fmt not in FORMATS:
        usage_error(f"--format is one of {', '.join(FORMATS)}")
    raw_top = options["--top"] or ""
    if (
        not (raw_top.isascii() and raw_top.isdigit())
        or len(raw_top) > MAX_TOP_DIGITS
        or not (MIN_TOP <= int(raw_top) <= MAX_TOP)
    ):
        usage_error(f"--top is a whole number from {MIN_TOP} to {MAX_TOP}")
    return (
        " ".join(words),
        options["--audience"],
        int(raw_top),
        fmt,
        options["--section"],
        Path(options["--index"] or ""),
    )


def _format_where(item: dict) -> str:
    """Format a result or section's path and optional anchor."""
    return item["path"] + ("#" + item["anchor"] if item["anchor"] else "")


def _sanitize_terminal(text: str) -> str:
    """Strip ASCII and C1 control characters (except newline and tab) before printing."""
    return "".join(
        ch
        for ch in text
        if ch in ("\n", "\t") or (ord(ch) >= 0x20 and not (0x7F <= ord(ch) <= 0x9F))
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning 0 on match, 1 on no match, and 2 on invalid input or index."""
    query, audience, top, fmt, section_ref, index_path = parse_args(sys.argv[1:] if argv is None else argv)
    chunks_path = _chunks_path_for(index_path, None)
    for needed in (index_path, chunks_path):
        if not needed.is_file():
            print(f"search.py: no {needed}; build it with python3 .github/scripts/build_index.py", file=sys.stderr)
            return 2
    try:
        index = load(index_path, chunks_path)
    except (
        OSError,
        EOFError,
        zlib.error,
        UnicodeDecodeError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RecursionError,
    ) as error:
        print(f"search.py: {error}; build it again with python3 .github/scripts/build_index.py", file=sys.stderr)
        return 2

    if section_ref:
        path, _, anchor = section_ref.partition("#")
        sec = index.section(path, anchor)
        if sec is None:
            print(f"no section {_sanitize_terminal(section_ref)}", file=sys.stderr)
            return 1
        if fmt == "json":
            print(json.dumps(sec, indent=2))
        else:
            print(f"{_sanitize_terminal(sec['heading'])}  ({_sanitize_terminal(_format_where(sec))})\n")
            print(_sanitize_terminal(sec["text"]))
        return 0

    include_text = fmt in ("full", "json")
    results, notes = index.search(query, audience, top, include_text=include_text)
    if fmt == "json":
        print(json.dumps({"query": query, "notes": notes, "results": results}, indent=2))
        return 0 if results else 1
    for note in notes:
        print(_sanitize_terminal(note))
    if not results:
        print("no results")
        return 1
    if fmt == "full":
        best = results[0]
        print(f"{_sanitize_terminal(best['heading'])}  ({_sanitize_terminal(_format_where(best))}, score {best['score']:.2f})\n")
        print(_sanitize_terminal(best["text"]))
        if len(results) > 1:
            print("\nAlso relevant:")
            for n, result in enumerate(results[1:], 2):
                print(
                    f"  {n}. {_sanitize_terminal(_format_where(result))}"
                    f"  score {result['score']:.2f}  —  {_sanitize_terminal(result['heading'])}"
                )
        return 0
    for n, result in enumerate(results, 1):
        where = _sanitize_terminal(_format_where(result))
        first = _sanitize_terminal(result["first"])
        if len(first) > FIRST_LINE_CHARS:
            first = first[:FIRST_LINE_CHARS - 3].rstrip() + "..."
        print(f"{n}. {where}  score {result['score']:.2f}{' (phrase)' if result['phrase'] else ''}")
        print(f"   {_sanitize_terminal(result['heading'])}")
        if first:
            print(f"   {first}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
