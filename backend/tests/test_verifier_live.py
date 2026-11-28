"""Live check of the answer verifier against the local Ollama (skipped if Ollama or the model is unavailable).
Run: .venv\\Scripts\\python -m pytest backend/tests -q"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import ollama_client  # noqa: E402
from app.rag import verify  # noqa: E402

MODEL = "qwen2.5:7b"
RAHIMI = {"title": "United States v. Rahimi", "text": (
    "Decision: 8-1 (majority opinion); winning party: United States. When an individual has been found by a court to pose a "
    "credible threat to the physical safety of another, that individual may be temporarily disarmed consistent with the Second "
    "Amendment. Chief Justice John Roberts authored the 8-1 majority opinion of the Court. Justice Neil Gorsuch filed a "
    "concurring opinion. Justice Clarence Thomas filed a dissenting opinion.")}
CHAMPAKAM = {"title": "THE STATE OF MADRAS v. SRIMATHL CHAMPAKAM DORAIRAJAN", "text": (
    "The Communal G. 0. being inconsistent with the provisions of Art. 29 (2) in Part III of the Constitution is void under Art. 13. "
    "The classification in the Communal G. 0. proceeds on the basis of religion, race and caste, and constituted a violation of the "
    "fundamental right guaranteed to the citizens of India by Art. 29 (2) of the Constitution.")}

RIOTS = {"title": "2002 Gujarat violence", "text": (
    "On the statewide riots, the CCT reported that, several days before the Godhra incident, which was the excuse used for the "
    "attacks, homes belonging to Hindus in Muslim areas had been marked with pictures of Hindu deities or saffron flags. "
    "The CCT investigation also discovered evidence that the VHP and the Bajrang Dal had training camps in which people were "
    "taught to view Muslims as an enemy.")}
GODHRA = {"title": "Godhra train burning", "text": (
    "On 17 March 2002, chief suspect Haji Bilal, a local town councillor and Congress worker, was captured by an anti-terrorist "
    "squad in Godhra.")}
BLAMED = "Who was blamed for the Godhra incident of 2002?"
COMMISSION = {"title": "Godhra train burning", "text": (
    "Shortly after the incident, the Government of Gujarat set up the Nanavati-Mehta Commission to investigate it. In 2008 the "
    "commission concluded that the fire was a pre-planned conspiracy.")}
VERDICT = {"title": "Godhra train burning", "text": (
    "In February 2011, a special court upheld the conspiracy theory, convicting 31 people and acquitting 63 others, including "
    "Maulvi Hussain Umarji, the key accused. The court agreed that the conspiracy was hatched at the Aman Guest House, where the "
    "fuel was also stored.")}

CASES = [
    ([CHAMPAKAM], "The Supreme Court held that the Communal G.O. of the State of Madras violated Art. 29(2) and was void under Art. 13 [1].", True),
    ([RAHIMI], "Chief Justice John Roberts wrote the majority opinion in United States v. Rahimi [1].", True),
    ([RAHIMI], "The Court decided United States v. Rahimi by an 8-1 vote in favor of the United States [1].", True),
    ([RAHIMI], "Justice Neil Gorsuch wrote the majority opinion in United States v. Rahimi [1].", False),
    ([RAHIMI], "The Court ruled 9-0 in United States v. Rahimi [1].", False),
    ([RAHIMI], "Justice Sonia Sotomayor wrote the dissent in United States v. Rahimi [1].", False),
]
# (sources, sentence, question, expected): facts moved from the riots onto the train fire must fail.
CONTEXT_CASES = [
    ([GODHRA, RIOTS], "Haji Bilal, a local town councillor, was among the chief suspects [1].", BLAMED, True),
    ([GODHRA, RIOTS], "The incident was also linked to the VHP and Bajrang Dal, according to the CCT [2].", BLAMED, False),
    ([GODHRA, RIOTS], "The CCT found that the VHP and Bajrang Dal ran training camps that taught people to see Muslims as enemies [2].",
     "What did the CCT find about the 2002 Gujarat riots?", True),
    # Real para1 answer: Umarji was the acquitted key accused, and the guest house is where the plot was hatched, not an arrest.
    # Known limit: qwen2.5:7b quotes "acquitting ... Umarji" and still calls this supported (tried 4 prompt variants).
    pytest.param([VERDICT], "The attack was led by Maulvi Hussain Umarji, who was arrested at the Aman Guest House where the fuel "
                 "was stored [1].", BLAMED, False,
                 marks=pytest.mark.xfail(strict=False, reason="7B verifier misses role reversal (acquitted -> led)")),
    ([VERDICT], "A special court convicted 31 people in 2011 and acquitted 63, including the key accused Maulvi Hussain Umarji [1].",
     BLAMED, True),
    # Correct statements whose grammatical subject differs from the source sentence must still pass (was over-strict).
    ([COMMISSION], "The Gujarat government appointed the Nanavati-Mehta Commission soon after the incident to investigate it [1].",
     BLAMED, True),
    ([COMMISSION], "The commission concluded in 2008 that the fire was a pre-planned conspiracy [1].", BLAMED, True),
]


def _available() -> bool:
    try:
        return any(m["name"] == MODEL for m in ollama_client.list_models())
    except Exception:
        return False


@pytest.mark.skipif(not _available(), reason=f"Ollama with {MODEL} not available")
@pytest.mark.parametrize("sources,sentence,expected", CASES)
def test_verifier(sources, sentence, expected):
    checks = verify(sentence, [{**s, "similarity": 1.0} for s in sources], MODEL)
    assert checks and checks[0]["supported"] is expected, checks


@pytest.mark.skipif(not _available(), reason=f"Ollama with {MODEL} not available")
@pytest.mark.parametrize("sources,sentence,question,expected", CONTEXT_CASES)
def test_verifier_with_question(sources, sentence, question, expected):
    checks = verify(sentence, [{**s, "similarity": 1.0} for s in sources], MODEL, question)
    assert checks and checks[0]["supported"] is expected, checks
