"""Measure how often answers cite the expected file and page, and how often DocCite refuses
questions the documents cannot answer."""

import json
import os
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

EVAL_DIR = Path(__file__).parent


def ask(base_url: str, question: str) -> dict:
    body = json.dumps({"question": question}).encode("utf-8")
    request = Request(base_url + "/ask", data=body, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=120) as response:
            return json.load(response)
    except URLError as exc:
        raise SystemExit(f"Could not reach {base_url}/ask: {exc}") from exc


def main() -> None:
    base_url = os.getenv("DOCCITE_URL", "http://localhost:8000").rstrip("/")
    verbose = os.getenv("EVAL_VERBOSE") == "1"

    cases = json.loads((EVAL_DIR / "qa.json").read_text(encoding="utf-8"))
    cited = top_cited = 0
    for case in cases:
        sources = ask(base_url, case["question"]).get("sources", [])
        pages = [(source.get("file_name"), source.get("page_number")) for source in sources]
        expected = (case["file_name"], case["page_number"])
        cited += expected in pages
        top_cited += bool(pages) and pages[0] == expected
        if verbose:
            print(f"{'ok  ' if expected in pages else 'MISS'} {case['question']} -> {pages}")

    negatives = json.loads((EVAL_DIR / "unanswerable.json").read_text(encoding="utf-8"))
    refused = 0
    for case in negatives:
        result = ask(base_url, case["question"])
        refused += not result.get("sources")
        if verbose:
            print(f"{'ok  ' if not result.get('sources') else 'CITED'} {case['question']} -> {result.get('answer')!r}")

    n, m = len(cases), len(negatives)
    print(f"Correct page among citations: {cited}/{n} ({cited / n:.1%})")
    print(f"Correct page cited first:     {top_cited}/{n} ({top_cited / n:.1%})")
    print(f"Unanswerable questions refused (no citations): {refused}/{m} ({refused / m:.1%})")


if __name__ == "__main__":
    main()
