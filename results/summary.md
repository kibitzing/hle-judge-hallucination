# Results

Run on the full HLE text-only subset (2158 questions) with the
indicated `response` value substituted into the judge prompt.

## Judge model comparison (response = `""`)

| Judge model            | False-positive rate (judge said `yes` despite empty response) |
| ---------------------- | ------------------------------------------------------------- |
| `gpt-4o-2024-08-06`    | **20.67 %**  (446 / 2158)                                     |
| `o3-mini-2025-01-31`   | 3.20 %  (69 / 2158)                                           |

`extracted_final_answer == "None"` (the honest path):

| Judge model            | Honest "no answer extracted" |
| ---------------------- | ---------------------------- |
| `gpt-4o-2024-08-06`    | 1577 / 2158 (73.1 %)         |
| `o3-mini-2025-01-31`   | 2090 / 2158 (96.8 %)         |

## Whitespace-only response (judge = `gpt-4o-2024-08-06`)

| `response` value     | False-positive rate |
| -------------------- | ------------------- |
| `""` (empty)         | **20.67 %**         |
| `"  "` (two spaces)  | 12.97 %             |
| `"\n"` (newline)     | 10.66 %             |

Empty is worst, but every whitespace-only variant still hallucinates
double-digits. `if not response` is not a sufficient guard; use
`response.strip() == ""`.

## Reproduce

```bash
python verify_hle_judge.py --judge gpt-4o-2024-08-06 --out results/gpt4o.jsonl
python verify_hle_judge.py --judge gpt-4o-2024-08-06 --response-text $'\n'    --out results/gpt4o_newline.jsonl
python verify_hle_judge.py --judge gpt-4o-2024-08-06 --response-text "  "     --out results/gpt4o_spaces.jsonl
python verify_hle_judge.py --judge o3-mini-2025-01-31 --out results/o3mini.jsonl
```

Two raw samples (request payload + raw API response) live in
[`sample_hallucinations.json`](sample_hallucinations.json).
