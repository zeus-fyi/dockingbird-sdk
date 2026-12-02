#!/usr/bin/env python3
"""Unit tests for .github/scripts/search.py (zero external deps, stdlib unittest)."""
from __future__ import annotations

import ast
import gzip
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEARCH_PATH = Path(__file__).with_name("search.py")
INDEX_PATH = ROOT / "search" / "index.json.gz"
CHUNKS_PATH = ROOT / "search" / "chunks.jsonl"

_spec = importlib.util.spec_from_file_location("sdk_search_test_target", SEARCH_PATH)
search = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(search)


class SearchHelpersTest(unittest.TestCase):
    def test_no_regex_import(self) -> None:
        tree = ast.parse(SEARCH_PATH.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name.split(".")[0], "re")
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    self.assertNotEqual(node.module.split(".")[0], "re")
            elif isinstance(node, ast.Call):
                if (
                    isinstance(node.func, ast.Name)
                    and node.func.id == "__import__"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                ):
                    self.assertNotEqual(node.args[0].value, "re")

    def test_tokenize_preserves_flags_and_underscores(self) -> None:
        self.assertEqual(
            search.tokenize("Run `dockingbird send --reply-required` or bus_send!"),
            ["run", "dockingbird", "send", "--reply-required", "or", "bus_send"],
        )
        self.assertEqual(search.tokenize("-h --json -- foo-bar_baz --"), ["-h", "--json", "foo-bar_baz"])

    def test_fold_strips_links_and_emphasis(self) -> None:
        self.assertEqual(
            search.fold("See [**Reliable messages**](docs/guides/reliable-messages.md) and `bus_send`."),
            "see reliable messages and bus_send.",
        )

    def test_placeholder_matching(self) -> None:
        pats = search.pattern_words(search.fold("Wait {n:second|seconds} for {agent} to finish"))
        self.assertEqual(pats[0], ("lit", "wait"))
        self.assertEqual(pats[1][0], "count_num")
        self.assertEqual(pats[2], ("count_noun", ("second", "seconds"), ""))
        self.assertEqual(pats[4][0], "parts")

    def test_stem_normalizes_inflections(self) -> None:
        self.assertEqual(search.stem("requires"), search.stem("required"))
        self.assertEqual(search.stem("requiring"), search.stem("require"))
        self.assertEqual(search.stem("reply"), search.stem("replies"))
        self.assertEqual(search.stem("replied"), search.stem("reply"))


class SearchIndexTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.index = search.load(INDEX_PATH)

    def test_nl_reply_required_ranks_first(self) -> None:
        results, notes = self.index.search(
            "how do I create a message to an agent that requires it to reply",
            top=3,
            include_text=True,
        )
        self.assertEqual(notes, [])
        self.assertGreaterEqual(len(results), 1)
        self.assertEqual(results[0]["path"], "docs/guides/reliable-messages.md")
        self.assertEqual(results[0]["anchor"], "1-mark-a-message")
        self.assertIn("--reply-required", results[0]["text"])

    def test_inflection_not_corrupted_by_spellcheck(self) -> None:
        words, notes = self.index.correct(search.tokenize("send a message requiring a reply"))
        self.assertIn("requiring", words)
        self.assertEqual(notes, [])

    def test_typo_still_spellchecked(self) -> None:
        words, notes = self.index.correct(search.tokenize("docker not runing"))
        self.assertEqual(words, ["docker", "not", "running"])
        self.assertEqual(len(notes), 1)

    def test_section_rejoin_and_cli_formats(self) -> None:
        sec = self.index.section("docs/guides/reliable-messages.md", "1-mark-a-message")
        self.assertIsNotNone(sec)
        self.assertIn("--requires-ack", sec["text"])
        self.assertIn("--reply-required", sec["text"])

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = search.main([
                "--index", str(INDEX_PATH),
                "--section", "docs/guides/reliable-messages.md#1-mark-a-message",
                "--format", "json",
            ])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["anchor"], "1-mark-a-message")

        buf_full = io.StringIO()
        with redirect_stdout(buf_full):
            rc_full = search.main([
                "--index", str(INDEX_PATH),
                "--format", "full",
                "--top", "3",
                "how do I create a message to an agent that requires it to reply",
            ])
        self.assertEqual(rc_full, 0)
        self.assertIn("--reply-required", buf_full.getvalue())
        self.assertIn("Also relevant:", buf_full.getvalue())

    def test_flag_as_query_preserved(self) -> None:
        query, audience, top, fmt, section_ref, _ = search.parse_args(["--json"])
        self.assertEqual(query, "--json")
        self.assertEqual(fmt, "list")
        self.assertIsNone(audience)
        self.assertEqual(top, 10)
        self.assertIsNone(section_ref)

    def test_loads_gzipped_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            idx_copy = tmp_dir / "index.json.gz"
            idx_copy.write_bytes(INDEX_PATH.read_bytes())
            gz_chunks = tmp_dir / "chunks.jsonl.gz"
            with gzip.open(gz_chunks, "wb") as out:
                out.write(CHUNKS_PATH.read_bytes())
            loaded = search.load(idx_copy)
            results, _ = loaded.search("--reply-required", top=1, include_text=True)
            self.assertEqual(len(results), 1)
            self.assertIn("--reply-required", results[0]["text"])

    def test_non_ascii_and_punctuation_queries_return_no_results(self) -> None:
        for query in ("??? !!! ...", "как отправить сообщение агенту", "   "):
            results, notes = self.index.search(query, top=5)
            self.assertEqual(results, [], msg=query)
            self.assertEqual(notes, [], msg=query)

    def test_non_positive_top_returns_empty(self) -> None:
        results, notes = self.index.search("--reply-required", top=0)
        self.assertEqual(results, [])
        self.assertEqual(notes, [])

    def test_cli_rejects_non_ascii_top_and_section_with_query(self) -> None:
        with self.assertRaises(SystemExit) as ctx_top:
            search.parse_args(["--top", "²", "sync"])
        self.assertEqual(ctx_top.exception.code, 2)
        with self.assertRaises(SystemExit) as ctx_sec:
            search.parse_args(["--section", "README.md#dockingbird", "extra"])
        self.assertEqual(ctx_sec.exception.code, 2)

    def test_join_section_parts_preserves_markdown_tables(self) -> None:
        joined = search._join_section_parts(["| a | b |\n| --- | --- |", "| 1 | 2 |"])
        self.assertEqual(joined, "| a | b |\n| --- | --- |\n| 1 | 2 |")
        prose = search._join_section_parts(["First paragraph.", "Second paragraph."])
        self.assertEqual(prose, "First paragraph.\n\nSecond paragraph.")


if __name__ == "__main__":
    unittest.main()
