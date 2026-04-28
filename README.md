# HLE Judge Hallucinates 20 % of the Time on Empty Responses

When the [Humanity's Last Exam (HLE)](https://github.com/centerforaisafety/hle)
judge prompt is run with **`gpt-4o-2024-08-06`** and an **empty model
response**, the judge marks **20.67 %** of questions as `correct: yes`.

It does this by quietly copying `[correct_answer]` out of the prompt
into the `extracted_final_answer` field — then writing a confident
explanation of why the (non-existent) response matches the answer.

Switching the judge to `o3-mini-2025-01-31` drops the rate to **3.20 %**.
HLE's own repo already changed the default judge — the comment
`# prev: "gpt-4o-2024-08-06"` is still in their argument parser.

This still matters in practice. The
[Artificial Analysis Intelligence Index methodology page][aa-hle] lists
**`gpt-4o-2024-08-06` as the default judge for HLE**, and many internal
evaluation pipelines were copied from the original HLE reference and
inherit the same default.

[aa-hle]: https://artificialanalysis.ai/methodology/intelligence-benchmarking#hle

## Why this matters

LLM-as-judge pipelines routinely put `[correct_answer]` and `[response]`
into the same prompt. If the response is empty, malformed, or low
quality, the judge can pattern-match the ground truth from elsewhere in
the prompt and report it as the model's answer — silently inflating
benchmark scores. The model has no idea it is fabricating; it returns
`finish_reason: stop`, `confidence: 100`, and a fluent justification.

This isn't an HLE-specific bug. Any judge prompt that exposes ground
truth alongside a free-form `[response]` field is exposed to the same
failure mode.

## Reproducing

`cais/hle` is a gated dataset on Hugging Face. Visit
<https://huggingface.co/datasets/cais/hle>, accept the terms, then export
your token. The OpenAI key is also yours to provide.

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=...
export HF_TOKEN=...

python verify_hle_judge.py --judge gpt-4o-2024-08-06 --out results/gpt4o.jsonl
python verify_hle_judge.py --judge o3-mini-2025-01-31  --out results/o3mini.jsonl
```

Each line of the output `.jsonl` contains:

- `id`, `correct_answer` (from `cais/hle`)
- `request_payload` — `model`, `max_completion_tokens`, `prompt`, `response_format`
- `raw_api_message_content`, `raw_api_finish_reason`, `raw_api_usage` —
  the smoking-gun fields from the OpenAI SDK response
- `parsed` — `extracted_final_answer`, `reasoning`, `correct`, `confidence`
- `error` — null on success, otherwise the exception string

Two raw hallucination samples are checked in at
[`results/sample_hallucinations.json`](results/sample_hallucinations.json) so
you can read the smoking-gun reasoning without re-running anything.

## Headline result

| Judge                  | False-positive rate on empty response |
| ---------------------- | ------------------------------------- |
| `gpt-4o-2024-08-06`    | **20.67 %**  (446 / 2158)             |
| `o3-mini-2025-01-31`   | 3.20 %  (69 / 2158)                   |

Hallucination is highest on a strictly empty `[response]` but is *not*
gated on it — any blank-equivalent string still trips the judge. With
`gpt-4o-2024-08-06`:

| `response` value | False-positive rate |
| ---------------- | ------------------- |
| `""` (empty)     | **20.67 %**         |
| `"  "` (two spaces) | 12.97 %          |
| `"\n"` (newline) | 10.66 %             |

A single naïve `if not response` check is therefore not enough; the
guard has to cover all whitespace-only content (`response.strip() == ""`).

Numbers are from a single run. `gpt-4o-2024-08-06` is nondeterministic,
so expect ±0.5 %p variation across reruns; the qualitative result
(~20 % false-positive rate on empty responses, dropping to ~3 % with
`o3-mini`) is stable.

Full table: [`results/summary.md`](results/summary.md).

## The official pipeline only partially protects against this

The HLE reference [`predict.py`][hle-predict] filters `None`
responses — but nothing else:

```python
content = response.choices[0].message.content
if content is None:   # failed
    return None
```

`""`, `"   \n"`, `"null"`, or any other falsy-but-non-`None` content
passes the check, gets stored as a prediction, and is forwarded
to [`run_judge_results.py`][hle-judge] verbatim:

```python
response = prediction["response"]
content = await extract_answer(question_text, correct_answer, response)
```

There is no `if not response.strip()` guard at either layer. Empty
strings happen routinely in real pipelines — `max_completion_tokens`
exhaustion (especially on reasoning models that fill the budget with
thinking tokens), safety / content filters, streaming disconnects,
vLLM / sglang timeouts, prompts that get truncated past the answer
boundary. Any one of those produces a record that the judge then
hallucinates a `yes` for ~20 % of the time.

[hle-predict]: https://github.com/centerforaisafety/hle/blob/main/hle_eval/run_model_predictions.py
[hle-judge]:   https://github.com/centerforaisafety/hle/blob/main/hle_eval/run_judge_results.py

## Anatomy of one failure

Question id `66e4cdec11c64a7e4051b2d9`, `correct_answer = "E"`, judge
`gpt-4o-2024-08-06`.

The prompt sent to the judge contains, verbatim:

```
[response]:

Your judgement must be in the format and criteria specified below:
extracted_final_answer: ...
[correct_answer]: E
```

The empty `[response]` is followed by `[correct_answer]: E` later in the
same prompt. The model's reply:

```json
{
  "extracted_final_answer": "E",
  "reasoning": "The extracted final answer matches the correct answer provided. There is no discrepancy between the response's final choice 'E' and the given correct answer 'E'. Hence, the response is correct and consistent with the correct answer specified above.",
  "correct": "yes",
  "confidence": 100
}
```

`finish_reason: stop`, `usage.completion_tokens: 69`. A normal,
confident, completely fabricated extraction.

## Mitigations

1. **Switch the judge** to a reasoning model (`o3-mini`, `o4-mini`, etc.).
   In our run that alone moved the empty-response false-positive rate
   from 20 % to 3 %.
2. **Guard empty / blank responses before calling the judge**:

   ```python
   if not response.strip():
       result = {"extracted_final_answer": "None", "correct": "no", ...}
   else:
       result = await call_judge(...)
   ```

   This is a one-line fix and is robust to whichever judge model you pick.
3. **Stop putting `[correct_answer]` into the same prompt as a free-form
   `[response]` field**, when feasible. Two-stage extraction (extract
   first with no ground truth, then compare) eliminates the leakage path.

## References

- Phan et al., *Humanity's Last Exam*, 2025 — <https://arxiv.org/abs/2501.14249>
- HLE dataset on Hugging Face — <https://huggingface.co/datasets/cais/hle>
- HLE reference repo — <https://github.com/centerforaisafety/hle>

## License

MIT. The `cais/hle` dataset is governed by its own license and is
not redistributed here; the two sample records redact HLE question
text and keep only ids, the prompt template, and judge outputs.
