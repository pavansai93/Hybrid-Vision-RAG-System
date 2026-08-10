"""
Evaluation script — the piece that turns "I built a RAG" into "I built
and measured a RAG."

Runs a small labeled test set through the pipeline and checks two things
per question:
  1. Retrieval hit-rate: did the block containing the actual answer show
     up in the top-k retrieved results at all?
  2. Answer correctness: does the final generated answer contain the
     expected key facts?

Ground truth here is built from tests/make_sample_pdf.py's known content
(exact table values, chart data, and report text) — so this isn't a
vibe check, it's checking against facts we know are correct.

Run: python -m tests.eval
"""

from dataclasses import dataclass

from retrieval.hybrid_retriever import hybrid_search
from generation.generator import answer_question

DOC_ID = "sample"


@dataclass
class EvalCase:
    query: str
    expected_block_type: str        # which block TYPE should carry the answer
    expected_answer_keywords: list  # substrings that should appear in the generated answer (case-insensitive)


EVAL_SET = [
    EvalCase(
        query="What was Engineering headcount in Q3?",
        expected_block_type="table",
        expected_answer_keywords=["15"],
    ),
    EvalCase(
        query="How did engineering headcount change over the year?",
        expected_block_type="table",
        expected_answer_keywords=["12", "18"],
    ),
    EvalCase(
        query="What does the quarterly revenue chart show?",
        expected_block_type="image",
        expected_answer_keywords=["revenue"],
    ),
    EvalCase(
        query="What was the Sales department headcount in Q4?",
        expected_block_type="table",
        expected_answer_keywords=["11"],
    ),
    EvalCase(
        query="Why did revenue dip at one point during the year?",
        expected_block_type="text",
        expected_answer_keywords=["seasonal"],
    ),
    EvalCase(
        query="How many new product lines were launched?",
        expected_block_type="text",
        expected_answer_keywords=["two"],
    ),
]


def eval_retrieval(case: EvalCase, top_k: int = 6) -> dict:
    """Checks whether a block of the expected type was retrieved at all."""
    results = hybrid_search(case.query, doc_id=DOC_ID, top_k=top_k)
    retrieved_types = [r["block_type"] for r in results]
    hit = case.expected_block_type in retrieved_types
    return {
        "hit": hit,
        "retrieved_types": retrieved_types,
        "top_rank_of_expected_type": (
            retrieved_types.index(case.expected_block_type) + 1 if hit else None
        ),
    }


def eval_answer(case: EvalCase) -> dict:
    """Checks whether the generated answer contains the expected key facts."""
    result = answer_question(case.query, doc_id=DOC_ID)
    answer_lower = result["answer"].lower()
    found = [kw for kw in case.expected_answer_keywords if kw.lower() in answer_lower]
    missing = [kw for kw in case.expected_answer_keywords if kw.lower() not in answer_lower]
    return {
        "all_found": len(missing) == 0,
        "found": found,
        "missing": missing,
        "answer": result["answer"],
    }


def run_eval():
    print(f"Running eval on {len(EVAL_SET)} test cases...\n")

    retrieval_hits = 0
    answer_passes = 0

    for i, case in enumerate(EVAL_SET, start=1):
        print(f"--- Case {i}: {case.query!r} ---")

        r = eval_retrieval(case)
        status = "PASS" if r["hit"] else "FAIL"
        print(f"  Retrieval [{status}]: expected '{case.expected_block_type}' block "
              f"in top-{len(r['retrieved_types'])} -> got types {r['retrieved_types']}")
        if r["hit"]:
            retrieval_hits += 1

        a = eval_answer(case)
        status = "PASS" if a["all_found"] else "FAIL"
        print(f"  Answer    [{status}]: expected keywords {case.expected_answer_keywords} "
              f"-> found {a['found']}, missing {a['missing']}")
        if a["all_found"]:
            answer_passes += 1
        print()

    n = len(EVAL_SET)
    print("=" * 50)
    print(f"Retrieval hit-rate: {retrieval_hits}/{n} ({100*retrieval_hits/n:.0f}%)")
    print(f"Answer correctness: {answer_passes}/{n} ({100*answer_passes/n:.0f}%)")


if __name__ == "__main__":
    run_eval()