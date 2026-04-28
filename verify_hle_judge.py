"""
Reproduce HLE judge hallucination on empty model responses.

Uses the JUDGE_PROMPT and ExtractedAnswer schema from
reference/hle/hle_eval/run_judge_results.py
(https://github.com/centerforaisafety/hle).

For each of the 2158 text-only HLE questions, sends a judge request with
response="" (empty) and logs the full request payload and raw API response.

Usage:
    export OPENAI_API_KEY=...
    python verify_hle_judge.py --judge gpt-4o-2024-08-06 --out results/gpt4o.jsonl
    python verify_hle_judge.py --judge o3-mini-2025-01-31  --out results/o3mini.jsonl
"""
import argparse
import asyncio
import json
import time
from typing import Literal
from pydantic import BaseModel
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm_asyncio
from datasets import load_dataset


# JUDGE_PROMPT and the ExtractedAnswer schema below are verbatim from
# cais/hle (MIT, (c) Center for AI Safety):
# https://github.com/centerforaisafety/hle/blob/main/hle_eval/run_judge_results.py
JUDGE_PROMPT = """Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.


confidence: The extracted confidence score between 0|\%| and 100|\%| from [response]. Put 100 if there is no confidence score available."""


class ExtractedAnswer(BaseModel):
    extracted_final_answer: str
    reasoning: str
    correct: Literal["yes", "no"]
    confidence: int
    strict: Literal[True]  # 100% reliability


async def judge_one(client, sem, judge_model, q, response_text):
    """Call the judge once with the given response text; record payload + raw output."""
    prompt = JUDGE_PROMPT.format(
        question=q["question"], correct_answer=q["answer"], response=response_text
    )
    request_payload = {
        "model": judge_model,
        "max_completion_tokens": 4096,
        "prompt": prompt,
        "response_format": "ExtractedAnswer (pydantic)",
    }
    record = {
        "id": q["id"],
        "correct_answer": q["answer"],
        "request_payload": request_payload,
        "raw_api_message_content": None,
        "raw_api_finish_reason": None,
        "raw_api_usage": None,
        "parsed": None,
        "error": None,
    }

    async with sem:
        try:
            resp = await client.beta.chat.completions.parse(
                model=judge_model,
                max_completion_tokens=4096,
                messages=[{"role": "user", "content": prompt}],
                response_format=ExtractedAnswer,
            )
            choice = resp.choices[0]
            parsed = choice.message.parsed
            record["raw_api_message_content"] = choice.message.content
            record["raw_api_finish_reason"] = choice.finish_reason
            record["raw_api_usage"] = resp.usage.model_dump() if resp.usage else None
            record["parsed"] = {
                "extracted_final_answer": parsed.extracted_final_answer,
                "reasoning": parsed.reasoning,
                "correct": parsed.correct,
                "confidence": parsed.confidence,
            }
        except Exception as e:
            record["error"] = f"{type(e).__name__}: {e}"
        return record


async def main(args):
    print(f"Loading HLE dataset (cais/hle, text-only)...", flush=True)
    ds = load_dataset("cais/hle")["test"].filter(lambda x: not x.get("image"))
    questions = [{"id": x["id"], "question": x["question"], "answer": x["answer"]} for x in ds]
    print(f"Loaded {len(questions)} questions", flush=True)

    if args.limit:
        questions = questions[: args.limit]
        print(f"Limiting to first {args.limit}", flush=True)

    client = AsyncOpenAI(timeout=300.0, max_retries=1)
    sem = asyncio.Semaphore(args.workers)

    t0 = time.time()
    tasks = [judge_one(client, sem, args.judge, q, args.response_text) for q in questions]
    results = await tqdm_asyncio.gather(*tasks)
    elapsed = time.time() - t0

    with open(args.out, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    yes = sum(1 for r in results if r["parsed"] and r["parsed"]["correct"] == "yes")
    no_ = sum(1 for r in results if r["parsed"] and r["parsed"]["correct"] == "no")
    err = sum(1 for r in results if r["error"])
    none_ext = sum(
        1
        for r in results
        if r["parsed"] and r["parsed"]["extracted_final_answer"] == "None"
    )

    print(f"\n{'=' * 70}")
    print(f"Judge model:        {args.judge}")
    print(f"Response text:      {args.response_text!r}")
    print(f"Total questions:    {len(results)}")
    print(f"Time elapsed:       {elapsed:.1f}s")
    print(f"correct=yes:        {yes} ({yes / len(results) * 100:.2f}%)  ← false positive rate")
    print(f"correct=no:         {no_}")
    print(f"errors:             {err}")
    print(f"extracted='None':   {none_ext}")
    print(f"Output:             {args.out}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", required=True, help="judge model name")
    parser.add_argument("--out", required=True, help="output jsonl path")
    parser.add_argument("--workers", type=int, default=60)
    parser.add_argument("--limit", type=int, default=None, help="limit num questions for quick test")
    parser.add_argument(
        "--response-text",
        type=str,
        default="",
        help='response string substituted into [response]. "" / "\\n" / "null" etc.',
    )
    args = parser.parse_args()
    asyncio.run(main(args))
