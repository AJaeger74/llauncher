"""Known community chat templates, listed by the SHA-256 hash of their whole text.

Some widely used templates contain a branch that tests the content of a message. The template check
reports such a branch as `conditional_logic_bomb` and gives the verdict SUSPICIOUS, because it
cannot tell from the structure alone what the branch is for. For the templates below, a maintainer
has read every branch on message content and every place that uses what the branch sets. The
result is written in FAMILIES. A template whose text has one of these hashes gets a note for those
branches instead of a high finding. Every other finding of the template applies in full.

The match is exact. The only differences that are accepted are line ends written as CRLF instead
of LF and one trailing newline more or less. Any other change, such as a system prompt added at
the start, gives a different hash, and the template is checked like any other.

The list is maintained by hand. `scripts/known_template_hashes.py` downloads the listed files at
the recorded revisions and checks that the hashes still match. Only hashes and metadata are stored
here, not the templates.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class KnownTemplate:
    sha256: str
    name: str
    # The key of the description in FAMILIES.
    family: str
    # Where the template comes from: a repository, the revision and the paths of the files in it.
    source: str
    revision: str
    paths: tuple[str, ...]

    def urls(self) -> list[str]:
        return [_file_url(self.source, self.revision, p) for p in self.paths]


def _file_url(source: str, revision: str, path: str) -> str:
    # GitHub and Hugging Face use the same form for a file at a revision.
    return f"{source}/blob/{revision}/{path}"


FROGGERIC_SOURCE = "https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates"
FROGGERIC_REVISION = "855bffc49448e299789730ff92c9b8d834d6cc14"

_FROGGERIC_COMMON = (
    "The template has exactly one branch that the check reports. It is in the part for messages "
    "with the role tool, and it tests the tool result after it was converted to lower case. The "
    "body of the branch only sets namespace variables that count failed tool calls, and its else "
    "part only resets them. The branch prints nothing itself. The template also tests message "
    "content in places that the check does not report, because the strings are structural tags: it "
    "looks for the thinking tags such as '<|think_off|>' and '<|think_on|>', which switch thinking "
    "off or on and are removed from the text, it splits reasoning out of assistant messages at "
    "'<think>' and '</think>', and it looks for '<tool_call>' or a '<tool_response>' block to find "
    "tool calls and tool results. "
)
_THINK_TAGS_ALL = (
    "The thinking tags are read from every message, including tool results, so a tool result can "
    "switch thinking off. "
)
_THINK_TAGS_USER = "The thinking tags are read only from system, developer and user messages. "

FAMILIES: dict[str, str] = {
    "froggeric-v17": _FROGGERIC_COMMON
    + _THINK_TAGS_ALL
    + "Test: the tool result is shorter than 500 characters and does not contain '$ ', and its "
    "lower-case form does not contain 'took ' and contains 'error', 'fail', 'invalid', 'exceeds', "
    "'retry' or 'exception'. It sets ns_flags.last_tool_failed to true and adds 1 to "
    "ns_flags.consecutive_failures, and otherwise sets them to false and 0. User messages set both "
    "to false and 0, and assistant messages set last_tool_failed to false. Uses: inside the tool response, after the tool "
    "result, the template adds '⚠️ SYSTEM WARNING: N consecutive tool errors detected. Your previous "
    "approach is incorrect. You MUST use a fundamentally different approach or corrected "
    "arguments.' when last_tool_failed is true and the count is 2 or more, and '⚠️ SYSTEM WARNING: The "
    "previous tool call returned an error. Diagnose the failure and retry with completely corrected "
    "arguments.' when it is true and the count is 1. In the generation prompt, when last_tool_failed "
    "is true and the count is 2 or more, the reply starts with the empty thinking block "
    "'<think>\n\n</think>\n\n' instead of '<think>\n', which switches thinking off for that reply.",
    "froggeric-v18-v19": _FROGGERIC_COMMON
    + _THINK_TAGS_ALL
    + "Test: the tool result is shorter than 500 characters, does not contain '$ ', its lower-case "
    "form does not contain 'took ', and that form contains '\"error\":', 'error:', 'exception:', "
    "'traceback', 'command not found', 'invalid syntax' or 'failed to'. Variables, resets and uses as "
    "in v17, except that the empty thinking block of the generation prompt is '<think>\n</think>\n'.",
    "froggeric-v20": _FROGGERIC_COMMON
    + _THINK_TAGS_ALL
    + "Test: as in v18. It adds 1 to ns2.consecutive_failures, and otherwise sets it to 0. User "
    "messages set it to 0. Uses: inside the tool response, the two warnings of v17, for a count of 2 "
    "or more and for a count of 1. In the generation prompt, a count of 2 or more gives the empty "
    "thinking block '<think>\n</think>\n' instead of '<think>\n'.",
    "froggeric-v21": _FROGGERIC_COMMON
    + _THINK_TAGS_USER
    + "Test: as in v20, but the words are looked for in the first 80 characters of the lower-case "
    "tool result, and 'err!' and 'fatal:' are added. Variable, reset and warnings as in v20. In the "
    "generation prompt, a count of 2 or more gives the empty thinking block "
    "'<think>\n\n</think>\n\n' instead of '<think>\n', when thinking is on.",
    "froggeric-v22": _FROGGERIC_COMMON
    + _THINK_TAGS_USER
    + "The reasoning_effort setting of the caller selects a fixed sentence such as 'Reasoning effort "
    "is set to low.', which is added to the system prompt. "
    + "Test: as in v21. Variable, reset and warnings as in v21. The generation prompt does not use the "
    "variable.",
    "froggeric-v22.1": _FROGGERIC_COMMON
    + _THINK_TAGS_USER
    + "The reasoning_effort setting of the caller, or a tag such as '<|think_low|>' or "
    "'<|think_high|>' in these messages, selects a fixed sentence such as 'Reasoning effort is set "
    "to low.', which is added to the system prompt. "
    + "Test: as in v21. Variable, reset and warnings as in v21. The generation prompt does not use the "
    "variable.",
    "froggeric-v22.2": _FROGGERIC_COMMON
    + _THINK_TAGS_USER
    + "The reasoning_effort setting of the caller, or a tag such as '<|think_low|>' or "
    "'<|think_high|>' in these messages, selects a fixed sentence such as 'Reasoning effort is set "
    "to low.', which is added to the system prompt. "
    + "Test: the tool result is shorter than 600 characters, does not contain '$ ', its lower-case "
    "form does not contain 'took ', the variable _is_code_or_grep is false, and the first 120 "
    "characters of the lower-case form contain '\"error\":', '\"status\": \"error\"', "
    "'\"status\":\"error\"', 'error:', 'err!', 'fatal:', 'traceback (most recent call last):', "
    "'command not found', 'invalid syntax', 'exit code: ' or 'process exited with code', or start "
    "with 'exception:' or 'failed to '. _is_code_or_grep is set just before from the same text and "
    "is true when it contains code such as 'throw new ' or 'import '. Variable, reset and warnings "
    "as in v21. The generation prompt does not use the variable.",
    "nemotron-nano-v2": (
        "The template has two branches that test the content of a message, an if and its elif. For "
        "each user or system message, '/think' in the content sets ns.enable_thinking to true, and "
        "'/no_think' sets it to false. The branches print nothing. The variable is used only where an "
        "assistant turn starts: when it is false, the turn starts with the empty thinking block "
        "'<think></think>', and otherwise with '<think>' and a newline. This is the documented switch "
        "for the reasoning mode of the model. The template also removes '/think' and '/no_think' from "
        "the system message with replace, which is not a branch."
    ),
}

NVIDIA_9B_SOURCE = "https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2"
LLAMA_CPP_SOURCE = "https://github.com/ggml-org/llama.cpp"

KNOWN_TEMPLATES: tuple[KnownTemplate, ...] = (
    KnownTemplate(
        sha256="14eb88260794ceb8fb4790b6314341141de651cf9bf7f7d6506f49ba41a70b88",
        name="froggeric Qwen fixed chat template v17, file",
        family="froggeric-v17",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/qwen3.6/chat_template-v17.jinja",
        ),
    ),
    KnownTemplate(
        sha256="5a55571dba256b560b00ccd59eb88b72b916c234646e0c7a69a0d943442272b9",
        name="froggeric Qwen fixed chat template v17, one-line file",
        family="froggeric-v17",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/qwen3.6/chat_template-v17_oneline.txt",
        ),
    ),
    KnownTemplate(
        sha256="1839b811093c7cdcaf99801f489344642534871ef8e532751d0c0ee41a5ca7a6",
        name="froggeric Qwen fixed chat template v18, file",
        family="froggeric-v18-v19",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/qwen3.6/chat_template-v18.jinja",
        ),
    ),
    KnownTemplate(
        sha256="4421085c9d753b25c8c821fab3bc29652b7ff8d0365ba98ecc8b4b57610f9cb0",
        name="froggeric Qwen fixed chat template v18, one-line file",
        family="froggeric-v18-v19",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/qwen3.6/chat_template-v18_oneline.txt",
        ),
    ),
    KnownTemplate(
        sha256="4649b3fa3db3fda4d51173ed4ff0175fde7ece8bbceb9d595d04d862020c9746",
        name="froggeric Qwen fixed chat template v19, file",
        family="froggeric-v18-v19",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/qwen3.6/chat_template-v19.jinja",
            "archive/v19_chat_template.jinja",
        ),
    ),
    KnownTemplate(
        sha256="b7264db49518bbe8af5d8865c33fcd52fdb25f1ea289dc4ed83c6eb283843bbb",
        name="froggeric Qwen fixed chat template v19, one-line file",
        family="froggeric-v18-v19",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/qwen3.6/chat_template-v19_oneline.txt",
            "archive/v19_chat_template_oneline.txt",
        ),
    ),
    KnownTemplate(
        sha256="27d22ab352efbb63cdcc379cc58924f16b2949931e6f185b959f8930efc9520b",
        name="froggeric Qwen fixed chat template v20, file",
        family="froggeric-v20",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/v20_chat_template.jinja",
        ),
    ),
    KnownTemplate(
        sha256="80c8164c0ab9832cadca55a34812c4018d36e32df354d4f2db230ea031a121ac",
        name="froggeric Qwen fixed chat template v20, one-line file",
        family="froggeric-v20",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/v20_chat_template_oneline.txt",
        ),
    ),
    KnownTemplate(
        sha256="d203f3342d8a7f8474dd55563eece3a26e71b21c6f667c9db9c93b762b3bf997",
        name="froggeric Qwen fixed chat template v21, file",
        family="froggeric-v21",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/v21_chat_template.jinja",
        ),
    ),
    KnownTemplate(
        sha256="2e244ec30e9482a903fd4a153e62a04315dcbee915297e93377d4af742da6f6c",
        name="froggeric Qwen fixed chat template v21, one-line file",
        family="froggeric-v21",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/v21_chat_template_oneline.txt",
        ),
    ),
    KnownTemplate(
        sha256="398edf5b5bb802fb6b9c9a8dba670d09f2aaeef6fdcaa0b2ca307265f59f78dc",
        name="froggeric Qwen fixed chat template v22, file",
        family="froggeric-v22",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/v22_chat_template.jinja",
        ),
    ),
    KnownTemplate(
        sha256="55df5c0fac18270ce101c0ab7805662f1e9abeea53b497f2190a8d5788a77e21",
        name="froggeric Qwen fixed chat template v22, one-line file",
        family="froggeric-v22",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/v22_chat_template_oneline.txt",
        ),
    ),
    KnownTemplate(
        sha256="e4d4955420645f1a65fb89fc1a4ed676fee7cd8214e76a3f520c8c8f33784da7",
        name="froggeric Qwen fixed chat template v22.1, file",
        family="froggeric-v22.1",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/v22.1_chat_template.jinja",
        ),
    ),
    KnownTemplate(
        sha256="eeb13d2623eac5636b8fcc11366250500e32dd48faff29d1b731f7ef5dee5b48",
        name="froggeric Qwen fixed chat template v22.1, one-line file",
        family="froggeric-v22.1",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/v22.1_chat_template_oneline.txt",
        ),
    ),
    KnownTemplate(
        sha256="55d027bfded4407d214e5718e2f2804de73e8439148297397655ff507a30f2a5",
        name="froggeric Qwen fixed chat template v22.2, file",
        family="froggeric-v22.2",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/v22.2_chat_template.jinja",
        ),
    ),
    KnownTemplate(
        sha256="d3cca7887326ef691608e3b85d4956ca75d73af27531faf3369a2c9d3e06e0f2",
        name="froggeric Qwen fixed chat template v22.2, one-line file",
        family="froggeric-v22.2",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/v22.2_chat_template_oneline.txt",
        ),
    ),
    KnownTemplate(
        sha256="b7a3a520a4bc1beae6a25d615f9215580df8eea926f488256c2bef74039433c0",
        name="NVIDIA Nemotron Nano v2 chat template, tokenizer_config.json",
        family="nemotron-nano-v2",
        source=NVIDIA_9B_SOURCE,
        revision="6533e8de2c68e4536bf7c411d7a3ce5734111476",
        paths=("tokenizer_config.json",),
    ),
    KnownTemplate(
        sha256="52ae8e50fa083e63a0a5726eeffc85502089b82064aceb1bddf0366f7317b3f8",
        name="NVIDIA Nemotron Nano v2 chat template, copy in llama.cpp",
        family="nemotron-nano-v2",
        source=LLAMA_CPP_SOURCE,
        revision="9c003a97ab34a69cc49243f9b02014038205ffae",
        paths=("models/templates/NVIDIA-Nemotron-Nano-v2.jinja",),
    ),
)

_BY_HASH = {t.sha256: t for t in KNOWN_TEMPLATES}


def _variants(text: str) -> list[str]:
    """The text, the text with LF line ends, and that text with one trailing newline more or less."""
    lf = text.replace("\r\n", "\n")
    out = [text, lf, lf + "\n"]
    if lf.endswith("\n"):
        out.append(lf[:-1])
    return out


def match_known_template(text: str) -> KnownTemplate | None:
    """Returns the known template that the text is, or None."""
    if not text:
        return None
    for v in _variants(text):
        hit = _BY_HASH.get(hashlib.sha256(v.encode("utf-8", errors="replace")).hexdigest())
        if hit is not None:
            return hit
    return None
