"""Run the agent on the 30 test questions and print the score (requirements section 10).

An answer counts as correct when the expected value appears in the result table
(numbers may differ by up to 1%, or 0.2 for percentages).

Run:  python tests/run_eval.py            (all questions)
      python tests/run_eval.py q01 q07    (only some)
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.graph import run_agent  # noqa: E402
from agent.tools import DataStore  # noqa: E402


def is_close(value, expected):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return False
    return abs(value - expected) <= max(abs(expected) * 0.01, 0.2)


def is_correct(state, expected):
    result = state.get("result")
    if state.get("status") != "answered" or result is None or len(result) == 0:
        return False
    if isinstance(expected, str):
        # the expected name must be in the first row (the "top" answer)
        return any(str(v).strip().lower() == expected.lower() for v in result.iloc[0])
    return any(is_close(v, expected) for v in result.to_numpy().flatten())


def main():
    questions = json.loads((ROOT / "tests" / "questions.json").read_text(encoding="utf-8"))
    wanted = sys.argv[1:]
    if wanted:
        questions = [q for q in questions if any(q["id"].startswith(w) for w in wanted)]

    stores = {}
    score = {"en": [0, 0], "ka": [0, 0]}
    for q in questions:
        if q["file"] not in stores:
            stores[q["file"]] = DataStore()
            path = ROOT / "data" / "samples" / q["file"]
            stores[q["file"]].add_file(path.name, path.read_bytes())

        try:
            state = run_agent(q["question"], stores[q["file"]])
            ok = is_correct(state, q["expected"])
            shown = state.get("answer", "")[:90].replace("\n", " ")
        except Exception as error:
            ok, shown = False, f"CRASH: {error}"

        score[q["language"]][0] += ok
        score[q["language"]][1] += 1
        print(f"{'PASS' if ok else 'FAIL'}  {q['id']}  expected={q['expected']}  | {shown}")

    total_ok = score["en"][0] + score["ka"][0]
    total = score["en"][1] + score["ka"][1]
    print(f"\nEnglish:  {score['en'][0]}/{score['en'][1]}")
    print(f"Georgian: {score['ka'][0]}/{score['ka'][1]}")
    print(f"Total:    {total_ok}/{total} = {100 * total_ok / max(total, 1):.0f}%  (target 85%)")


if __name__ == "__main__":
    main()
