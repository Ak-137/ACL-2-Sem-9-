"""Step 2.4 check: the LLM intent classifier (method 2) on the same validation questions as the rules (step 2.3):
the 44 examples (they are in the prompt: sanity only), the 6 paraphrases, the 22 stress questions, the 6 follow-ups
(expected: follow_up; asked after a previous question, as in a chat) and the 4 query-selector NONE questions.

Run from the Milestone3 folder:   .venv\\Scripts\\python scripts\\check_intent_llm.py [model]
Writes .export_run/intent_llm_<model>.json with every reply.
"""
import json
import sys
from pathlib import Path

M3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(M3))
sys.path.insert(0, str(M3 / "scripts"))

from dotenv import load_dotenv                                           # noqa: E402

from check_intent_rules import FOLLOW_UPS, STRESS                        # noqa: E402
from check_query_selector import NONE_CASES, PARAPHRASES                 # noqa: E402
from retrieval.intent_llm import FOLLOW_UP, build_system, classify_llm   # noqa: E402
from retrieval.intents import INTENTS                                    # noqa: E402
from retrieval.query_selector import make_llm                            # noqa: E402


FOLLOW_UP_AFTER = "How many wins did Leclerc get in 2022?"


def main():
    load_dotenv(M3 / ".env")
    model = sys.argv[1] if len(sys.argv) > 1 else "openai/gpt-oss-120b"
    llm, system = make_llm(model), build_system()
    print(f"model {model} | system prompt {len(system)} characters")
    sets = {"examples": [(intent, q) for intent, spec in INTENTS.items() for q, _ in spec["examples"]],
            "paraphrases": [(intent, q) for intent, q, _ in PARAPHRASES],
            "stress": STRESS,
            "follow-ups": [(FOLLOW_UP, q) for q in FOLLOW_UPS],
            "none (info)": [(intent, q) for intent, q, _ in NONE_CASES]}
    log, seconds, tokens = [], [], []
    for name, cases in sets.items():
        right = 0
        print(f"=== {name} ({len(cases)})")
        for truth, question in cases:
            previous = FOLLOW_UP_AFTER if name == "follow-ups" else None
            result = classify_llm(llm, question, system, previous=previous)
            log.append({"set": name, "question": question, "truth": truth, **result})
            seconds.append(result["seconds"])
            tokens.append(result["tokens_in"])
            right += result["intent"] == truth
            if result["intent"] != truth:
                print(f"  [WRONG] {question}\n          truth {truth} | got {result['intent'] or 'rephrase'} | reply {result['reply']!r}")
        print(f"  {right}/{len(cases)}")
    print(f"mean latency {sum(seconds) / len(seconds):.2f}s | mean tokens in {sum(tokens) / len(tokens):.0f}")
    out = M3 / ".export_run" / f"intent_llm_{model.replace('/', '_')}.json"
    out.write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
