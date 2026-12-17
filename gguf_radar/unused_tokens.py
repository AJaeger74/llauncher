"""Tokens of type UNUSED and the tokenizer.

Converters give the type UNUSED (5) in `tokenizer.ggml.token_type` to placeholder tokens that only
fill the embedding table. A BPE tokenizer builds tokens from single characters and the pairs listed
in `tokenizer.ggml.merges`. llama.cpp matches only control, user-defined and unknown tokens as
exact strings. For some pre-tokenizers, llama.cpp also takes a whole word from the vocabulary
without the merges, and it does not look at the type of the token.

This module lets a user extract the rows of the UNUSED tokens for inspection. It also finds a BPE
tokenizer that contradicts its own token types, because a merge or a whole word can give one of its
UNUSED tokens.
"""

from __future__ import annotations

import re
import struct
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .parser import GGUFForensicReport, _SafeReader

TOKENS_KEY = "tokenizer.ggml.tokens"
TOKEN_TYPES_KEY = "tokenizer.ggml.token_type"
MERGES_KEY = "tokenizer.ggml.merges"
TOKENIZER_MODEL_KEY = "tokenizer.ggml.model"
PRE_TOKENIZER_KEY = "tokenizer.ggml.pre"
PREPEND_SCHEME_KEY = "tokenizer.ggml.metaspace.prepend_scheme"
# llama.cpp names the byte-level BPE tokenizer "gpt2". The conflict check applies only to it.
BPE_TOKENIZER_MODEL = "gpt2"
# LLAMA_TOKEN_TYPE_UNUSED in llama.h.
UNUSED_TOKEN_TYPE = 5
EMBEDDING_TENSOR = "token_embd.weight"

# A crafted header can declare arrays of up to 10,000,000 entries. The check reads the token types
# and the merges in pieces and keeps only the texts of the UNUSED tokens, but its time grows with the
# arrays, and the texts it keeps grow with the number of UNUSED tokens. The real model files that
# were tested have up to 262,144 tokens, 280,147 merges and 1,136 UNUSED tokens with 11,360
# characters in total.
# A BPE file with UNUSED tokens beyond one of these limits is not checked, and the scan says so.
MAX_TOKENIZER_TOKENS = 1024 * 1024
MAX_TOKENIZER_MERGES = 1024 * 1024
MAX_UNUSED_TOKENS = 256 * 1024
MAX_UNUSED_TOKEN_CHARS = 4 * 1024 * 1024

# Values of `tokenizer.ggml.pre` for which llama.cpp sets `ignore_merges` (src/llama-vocab.cpp, commit
# 9c003a97). With it, a word of the pre-tokenizer that is in the vocabulary becomes that token
# without the merges, whatever the type of the token.
IGNORE_MERGES_PRE_TOKENIZERS = frozenset(
    {
        "minicpm5",
        "llama3",
        "llama-v3",
        "llama-bpe",
        "falcon3",
        "falcon-h1",
        "midm-2.0",
        "jina-v5-nano",
        "lfm2",
        "youtu",
        "glm4",
        "glm5",
        "tekken",
        "pixtral",
        "tekken-num3",
        "inkling2",
        "granite-embed-multi-97m",
        "nemotron-3.5-embed",
    }
)
# The split patterns of all these pre-tokenizers keep together a run of ASCII capital letters that is
# followed by a run of lowercase ASCII letters, so such a text is one word when it stands alone. The
# prepend scheme "always" puts a mark before each word, so then the rule does not apply.
WHOLE_WORD_TEXT = re.compile(r"[A-Z]*[a-z]+")
# For these values llama.cpp takes a word of only newlines from the vocabulary when it is there.
NEWLINE_WORD_PRE_TOKENIZERS = frozenset({"gemma4", "granite-embed-multi-311m", "mmbert"})
NEWLINE_WORD_TEXT = re.compile(r"\n{2,}")

# Integer element types of `tokenizer.ggml.token_type`, as GGUF value type to numpy type.
_INT_TYPES = {0: "<u1", 1: "<i1", 2: "<u2", 3: "<i2", 4: "<u4", 5: "<i4", 10: "<u8", 11: "<i8"}
_GGUF_STRING = 8
# The token types are read in pieces of this many entries.
_TYPES_PIECE = 64 * 1024


@dataclass
class UnusedTokenCheck:
    """What the parser found about the UNUSED tokens of a file."""

    # The number of entries of `tokenizer.ggml.token_type`.
    n_types: int
    # The number of UNUSED tokens.
    n_unused: int
    # Their ids in ascending order, or None when the file has more than MAX_TOKENIZER_TOKENS types.
    unused_ids: np.ndarray | None
    # The number of UNUSED texts that the tokenizer contradicts, and the one with the lowest id as
    # (token id, text, reason).
    n_conflicts: int = 0
    example: tuple[int, str, str] | None = None
    # Why the check was not done completely, or "" when it was done or did not apply.
    incomplete: str = ""


def unused_token_ids(token_types: Sequence[int]) -> list[int]:
    """The ids of the tokens of type UNUSED."""
    return [i for i, t in enumerate(token_types) if t == UNUSED_TOKEN_TYPE]


def _whole_word_reason(text: str, pre: str | None, prepend_scheme: str | None) -> str | None:
    if pre in IGNORE_MERGES_PRE_TOKENIZERS and prepend_scheme != "always" and WHOLE_WORD_TEXT.fullmatch(text):
        return f"is a whole word that llama.cpp takes from the vocabulary without the merges for the pre-tokenizer {pre!r}"
    if pre in NEWLINE_WORD_PRE_TOKENIZERS and NEWLINE_WORD_TEXT.fullmatch(text):
        return f"is a word of newlines that llama.cpp takes from the vocabulary for the pre-tokenizer {pre!r}"
    return None


def _find_conflicts(
    unused: dict[str, int], merges: Iterable[str], pre: str | None = None, prepend_scheme: str | None = None
) -> dict[int, str]:
    """The ids of the UNUSED texts that the tokenizer contradicts, each with the reason.

    `unused` maps each UNUSED text to its lowest token id. The merges are read once, one at a time.
    """
    found: dict[int, str] = {}
    for text, i in unused.items():
        if len(text) == 1:
            found[i] = "is a single character"
        else:
            reason = _whole_word_reason(text, pre, prepend_scheme)
            if reason:
                found[i] = reason
    for merge in merges:
        pos = merge.find(" ", 1)
        if pos < 0:
            continue
        left, right = merge[:pos], merge[pos + 1 :]
        produced = unused.get(left + right)
        if produced is not None:
            found.setdefault(produced, f"is produced by the merge {merge!r}")
        for piece in (left, right):
            used = unused.get(piece)
            if used is not None:
                found.setdefault(used, f"is a piece of the merge {merge!r}")
    return found


def unused_token_conflicts(
    tokens: Sequence[str],
    token_types: Sequence[int],
    merges: Sequence[str],
    pre: str | None = None,
    prepend_scheme: str | None = None,
) -> list[tuple[int, str]]:
    """UNUSED tokens that the BPE tokenizer contradicts, each with the reason.

    BPE starts from single characters and joins two pieces when a merge `a b` lists them, which
    gives the piece `ab`. An UNUSED token conflicts with the merges when its text is a single
    character, when a merge produces it or when a merge takes it as one of its two pieces. llama.cpp
    splits a merge at the first space after its first character, and so does this function.

    With `pre`, the value of `tokenizer.ggml.pre`, an UNUSED token also conflicts when llama.cpp can
    take it from the vocabulary as a whole word. See `IGNORE_MERGES_PRE_TOKENIZERS`.
    """
    unused: dict[str, int] = {}
    for i in unused_token_ids(token_types):
        if i < len(tokens):
            unused.setdefault(tokens[i], i)
    if not unused:
        return []
    return sorted(_find_conflicts(unused, merges, pre, prepend_scheme).items())


def _read_unused_ids(reader: _SafeReader, offset: int, dtype: str, n: int, keep: bool) -> tuple[int, np.ndarray | None]:
    """Counts the UNUSED entries of the token types in pieces, and returns their ids when `keep`."""
    item = np.dtype(dtype)
    reader.seek(offset)
    count = 0
    pieces: list[np.ndarray] = []
    for start in range(0, n, _TYPES_PIECE):
        piece = np.frombuffer(reader.read_exact(min(_TYPES_PIECE, n - start) * item.itemsize), dtype=item)
        hits = np.flatnonzero(piece == UNUSED_TOKEN_TYPE)
        count += int(hits.size)
        if keep and hits.size:
            pieces.append(hits.astype(np.int64) + start)
    if not keep:
        return count, None
    return count, np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int64)


_U64 = struct.Struct("<Q")


def _read_raw_strings(reader: _SafeReader, offset: int, n: int) -> Iterator[bytes]:
    """The raw entries of a string array. The parser has read the array once, so the lengths are valid."""
    stream = reader.stream
    stream.seek(offset)
    for _ in range(n):
        head = stream.read(8)
        length = _U64.unpack(head)[0] if len(head) == 8 else -1
        raw = stream.read(length) if length >= 0 else b""
        if len(raw) != length:
            raise ValueError(f"A tokenizer array that starts at {offset} ends early")
        yield raw


def _read_strings(reader: _SafeReader, offset: int, n: int) -> Iterator[str]:
    for raw in _read_raw_strings(reader, offset, n):
        yield raw.decode("utf-8", errors="replace")


def check_unused_tokens(
    reader: _SafeReader,
    arrays: dict[str, tuple[int, int, int]],
    model: Any,
    pre: Any,
    prepend_scheme: Any,
) -> UnusedTokenCheck | None:
    """Checks the UNUSED tokens of a header that the parser has read.

    `arrays` gives, for the three tokenizer arrays, the offset of the first entry, the element type
    and the number of entries. The arrays are read again from `reader`. Only the ids and the texts of
    the UNUSED tokens are kept, and the merges are read one at a time.
    """
    if TOKEN_TYPES_KEY not in arrays:
        return None
    types_at, elem_type, n_types = arrays[TOKEN_TYPES_KEY]
    dtype = _INT_TYPES.get(elem_type)
    if dtype is None:
        return None
    n_unused, ids = _read_unused_ids(reader, types_at, dtype, n_types, keep=n_types <= MAX_TOKENIZER_TOKENS)
    check = UnusedTokenCheck(n_types=n_types, n_unused=n_unused, unused_ids=ids)
    tokens = arrays.get(TOKENS_KEY)
    merges = arrays.get(MERGES_KEY)
    if model != BPE_TOKENIZER_MODEL or not n_unused or tokens is None or tokens[1] != _GGUF_STRING:
        return check
    if merges is not None and merges[1] != _GGUF_STRING:
        return check
    tokens_at, _, n_tokens = tokens
    merges_at, _, n_merges = merges if merges is not None else (0, _GGUF_STRING, 0)

    over = [
        (what, have, limit)
        for what, have, limit in (
            ("tokens", n_types, MAX_TOKENIZER_TOKENS),
            ("tokens", n_tokens, MAX_TOKENIZER_TOKENS),
            ("merges", n_merges, MAX_TOKENIZER_MERGES),
            ("tokens of type UNUSED", n_unused, MAX_UNUSED_TOKENS),
        )
        if have > limit
    ]
    unused: dict[str, int] = {}
    if not over and ids is not None and ids.size:
        wanted = iter(ids.tolist())
        next_id = next(wanted)
        chars = 0
        for i, raw in enumerate(_read_raw_strings(reader, tokens_at, n_tokens)):
            if i != next_id:
                continue
            text = raw.decode("utf-8", errors="replace")
            if text not in unused:
                unused[text] = i
                chars += len(text)
                if chars > MAX_UNUSED_TOKEN_CHARS:
                    over.append(("characters in the texts of the tokens of type UNUSED", chars, MAX_UNUSED_TOKEN_CHARS))
                    unused = {}
                    break
            next_id = next(wanted, -1)
            if next_id < 0:
                break
    if over:
        what, have, limit = over[0]
        more = "more than " if what.startswith("characters") else ""
        check.incomplete = (
            f"Tokenizer arrays not checked completely: the file has {more}{have:,} {what}, and the limit is {limit:,}. "
            "Its tokens of type UNUSED were not compared with the merges"
        )
        return check
    if not unused:
        return check
    found = _find_conflicts(unused, _read_strings(reader, merges_at, n_merges), pre, prepend_scheme)
    if found:
        texts = {i: text for text, i in unused.items()}
        first = min(found)
        check.n_conflicts = len(found)
        check.example = (first, texts[first], found[first])
    return check


def tokenizer_conflict(rep: GGUFForensicReport) -> str | None:
    """A one-line anomaly when the tokenizer of a BPE file contradicts one of its UNUSED tokens, else None."""
    check = rep.unused_tokens
    if check is None or check.example is None:
        return None
    token_id, text, reason = check.example
    return (
        f"Tokenizer conflict: {check.n_conflicts} token(s) of type UNUSED are inconsistent with the merges, "
        f"for example token {token_id} {text!r}, which {reason}"
    )


def tokenizer_anomalies(rep: GGUFForensicReport) -> list[str]:
    """The anomalies of the UNUSED token check: a conflict, or a note that the check was not done completely."""
    check = rep.unused_tokens
    if check is None:
        return []
    if check.incomplete:
        return [check.incomplete]
    conflict = tokenizer_conflict(rep)
    return [conflict] if conflict else []


def extract_unused_rows(path: str | Path) -> dict[int, bytes]:
    """The raw bytes of the `token_embd.weight` rows of the UNUSED tokens of a local GGUF file, by token id.

    The bytes are returned as they are stored, in the tensor's own format, so that they can be
    inspected or compared with other rows. Nothing is decoded or run. The result is empty when the
    file has no UNUSED tokens or no embedding table with one row per token. A file with more than
    `MAX_TOKENIZER_TOKENS` token types is refused with `ValueError`.
    """
    from .parser import open_regular_file, parse_gguf_stream

    f, size = open_regular_file(Path(path))
    with f:
        rep = parse_gguf_stream(f, source_name=str(path), total_file_size=size, inspect_slack=False)
        check = rep.unused_tokens
        if check is None or not check.n_unused:
            return {}
        if check.unused_ids is None:
            raise ValueError(f"The file has {check.n_types:,} token types, and the limit is {MAX_TOKENIZER_TOKENS:,}")
        embd = next((t for t in rep.tensors if t.name == EMBEDDING_TENSOR), None)
        if embd is None or len(embd.dims) != 2 or embd.dims[1] != check.n_types or embd.byte_size <= 0:
            return {}
        row_bytes = embd.byte_size // embd.dims[1]
        rows: dict[int, bytes] = {}
        for token_id in check.unused_ids.tolist():
            f.seek(embd.abs_offset + token_id * row_bytes)
            row = f.read(row_bytes)
            if len(row) != row_bytes:
                raise ValueError(f"The row of token {token_id} lies outside the file")
            rows[token_id] = row
        return rows
