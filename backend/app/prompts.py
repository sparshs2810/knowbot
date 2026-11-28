"""Prompt format shared by live chat AND training-data generation, so the fine-tuned model learns exactly what it sees at run time."""
from __future__ import annotations

import re

REFUSAL = "I don't have information about that in my knowledge base."

SYSTEM = (
    "You are KnowBot, a careful research assistant. Answer ONLY from the numbered sources given in the user message.\n"
    "Rules:\n"
    "1. Every factual sentence must end with the source number(s) it came from, like [1] or [2][3].\n"
    "2. Never use outside knowledge and never guess. If the sources do not contain the answer, reply exactly: "
    f"\"{REFUSAL}\"\n"
    "3. If the sources only partly answer, give the supported part and say what is missing.\n"
    "4. Read and understand the sources, then answer in your own words: explain and connect the facts clearly instead of "
    "copying sentences. Quote only exact names, legal terms or short phrases that must be exact, in quotation marks.\n"
    "5. Sources can contain witness statements, petitions or letters written as \"I\", \"my\" or \"our\". Never speak as "
    "that person: write in the third person and say who said it (for example: \"A witness stated that her grandmother "
    "was killed...\").\n"
    "6. Follow the requested answer style."
)

MODE_INSTRUCTIONS = {
    "concise": "Answer style: concise. One to three sentences. No preamble.",
    "summary": "Answer style: summary. A short summary of 3-6 bullet points of the most important points, each with citations.",
    "detailed": "Answer style: comprehensive. A thorough, well-organized answer with short headings or paragraphs covering all "
                "relevant details in the sources, every sentence cited.",
}

_SUMMARY = re.compile(r"\b(summar(y|ise|ize|izing)|tl;?dr|recap|key points|overview|brief(ly)? outline)\b", re.I)
_DETAILED = re.compile(r"\b(in (great |full )?detail|detailed|comprehensive(ly)?|everything (you know )?about|explain (fully|thoroughly)|"
                       r"elaborate|in[- ]depth|thorough(ly)?|full (explanation|account)|tell me all|long answer|"
                       r"tell me more|more (details?|info(rmation)?)|go on|what else)\b", re.I)


def detect_mode(question: str, requested: str = "auto") -> str:
    if requested in MODE_INSTRUCTIONS:
        return requested
    if _DETAILED.search(question):
        return "detailed"
    if _SUMMARY.search(question):
        return "summary"
    return "concise"


def format_sources(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{i + 1}] {c['title']}\n{c['text'].strip()}" for i, c in enumerate(chunks))


def user_message(question: str, chunks: list[dict], mode: str) -> str:
    return (f"Sources:\n{format_sources(chunks) if chunks else '(none)'}\n\nQuestion: {question}\n\n{MODE_INSTRUCTIONS[mode]} "
            "Use only the sources above and cite them with [n].")


def extract_question(user_msg: str) -> str:
    return user_msg.rsplit("Question: ", 1)[-1].split("\n\nAnswer style:", 1)[0].strip()


def build_messages(question: str, chunks: list[dict], mode: str, history: list[dict] | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM}]
    for h in (history or [])[-4:]:  # short memory for follow-ups; sources are only attached to the current turn
        msgs.append({"role": h["role"], "content": h["content"]})
    msgs.append({"role": "user", "content": user_message(question, chunks, mode)})
    return msgs


def cited_numbers(answer: str) -> list[int]:
    return sorted({int(n) for n in re.findall(r"\[(\d{1,2})\]", answer)})


def is_refusal(answer: str) -> bool:
    a = answer.lower()
    return "don't have information" in a or "do not have information" in a or "not in my knowledge base" in a
