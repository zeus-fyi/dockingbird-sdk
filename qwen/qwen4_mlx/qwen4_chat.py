"""Qwen4's reference chat encoding for mlx_lm (recommended by the Qwen4 model card).

mlx_lm renders prompts with the Jinja compat template and tokenizes the rendered string,
so control-token strings inside data (file contents, tool results, user text such as
"<|im_end|>" or "<think>") become real control tokens: a coding agent reading such a
file injects chat structure into its own prompt. Qwen's reference encoder
(encoding_qwen4.Qwen4ChatEncoder + the tiktoken BPE) tokenizes scaffolding with control
tokens and data without them, matching the model's training.

`install(tokenizer_wrapper, ref_dir)` makes `apply_chat_template` use the reference
encoder; decoding/streaming keep using the HF tokenizer (same ids/vocabulary).
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import tiktoken
from tiktoken.load import load_tiktoken_bpe

PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
N_RESERVED = 276
VOCAB = 248320


class _TiktokenSegments:
    """TokenizerProtocol for Qwen4ChatEncoder, mirroring tokenization_qwen4.Qwen4Tokenizer."""

    def __init__(self, ref_dir: Path):
        cfg = json.loads((ref_dir / "tokenizer_config.json").read_text())
        known = {int(k): v["content"] for k, v in cfg.get("added_tokens_decoder", {}).items()}
        ranks = load_tiktoken_bpe(str(ref_dir / "tiktoken.model"))
        first = len(ranks)
        specials = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(first, first + N_RESERVED)}
        self.model = tiktoken.Encoding(name="qwen4", pat_str=PAT_STR, mergeable_ranks=ranks,
                                       special_tokens=specials)
        assert self.model.n_vocab == VOCAB, self.model.n_vocab

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if allow_special:
            return self.model.encode(text, allowed_special="all")
        return self.model.encode(text, disallowed_special=())

    def decode(self, token_ids, **kw) -> str:
        return self.model.decode([token_ids] if isinstance(token_ids, int) else list(token_ids))


def make_encoder(ref_dir: Path, encoding_dir: Path):
    sys.path.insert(0, str(encoding_dir))
    import encoding_qwen4

    enc = encoding_qwen4.Qwen4ChatEncoder(_TiktokenSegments(ref_dir))
    enc.strict_arguments = False  # keep unparseable tool arguments as text instead of raising
    return enc


def install(tokenizer_wrapper, ref_dir: Path, encoding_dir: Path) -> None:
    enc = make_encoder(ref_dir, encoding_dir)
    keys = ("enable_thinking", "reasoning_effort", "preserve_thinking")

    def apply_chat_template(messages, tools=None, *, add_generation_prompt=False, tokenize=True,
                            **kwargs):
        unknown = {k for k in kwargs if k not in keys}
        if unknown:
            logging.debug(f"reference Qwen4 encoder: ignoring template args {sorted(unknown)}")
        opts = {k: kwargs[k] for k in keys if k in kwargs}
        if tokenize:
            return enc.render_tokens(messages, tools, add_generation_prompt=add_generation_prompt, **opts)
        return enc.render_string(messages, tools, add_generation_prompt=add_generation_prompt, **opts)

    # TokenizerWrapper forwards attribute access to the HF tokenizer; set on the wrapper's
    # own dict so its apply_chat_template wins.
    object.__setattr__(tokenizer_wrapper, "apply_chat_template", apply_chat_template)
    object.__setattr__(tokenizer_wrapper, "_qwen4_reference_encoder", enc)
