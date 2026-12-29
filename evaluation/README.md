# Retrieval evaluation

This measures only whether the right passage is retrieved. It does not grade the answers that the language model writes.

## Data

- `data/pep-0008.rst`: PEP 8, the Python style guide. It is in the public domain and was copied from [python/peps](https://github.com/python/peps/blob/main/peps/pep-0008.rst) on 2026-12-29.
- `questions.json`: 24 questions written for this test. Each one has a short evidence text copied from the document. Most questions are worded differently from the document.

## Metrics

- **hit@k:** share of questions where one of the top *k* chunks contains the evidence text.
- **MRR:** average of 1 / rank of the first correct chunk.
- **Baselines:** TF-IDF keyword search, and the hit rate expected from random chunks.

## Run it

After `pip install -r requirements-dev.txt`, from the repository root:

```bash
python evaluation/evaluate_retrieval.py --show-misses
```

This downloads both projects' embedding models from Hugging Face (about 500 MB in total) and evaluates each project's settings. Add `--chunk-size 1500 --k 3` to repeat the PDF agent's old settings.

## Measured results (2026-12-29)

| Project | Embedding model | Chunk size / overlap | k | Model hit@k | Model MRR | TF-IDF hit@k | TF-IDF MRR | Random hit@k |
|---|---|---|---|---|---|---|---|---|
| PDF agent, old | all-MiniLM-L6-v2 | 1500 / 200 | 3 | 17/24 | 0.60 | 17/24 | 0.63 | 0.09 |
| PDF agent | all-MiniLM-L6-v2 | 800 / 200 | 3 | 19/24 | 0.76 | 12/24 | 0.52 | 0.04 |
| PDF agent, current | all-MiniLM-L6-v2 | 800 / 200 | 5 | 21/24 | 0.76 | 15/24 | 0.52 | 0.07 |
| YouTube Q&A, current | all-mpnet-base-v2 | 1000 / 200 | 4 | 21/24 | 0.64 | 13/24 | 0.53 | 0.08 |

All 39 of the 1,500-character chunks exceeded the model's 256-token limit, compared with 2 of the 87 800-character chunks. The current settings send about the same amount of text to the language model as before (5 × 800 against 3 × 1,500 characters).

## Limitations

- One document and 24 questions, all written by the author of the test. A difference of one or two questions is not meaningful.
- The settings were compared on the same questions that are reported here. There is no held-out set.
- PEP 8 is technical text with code. Other PDFs may behave differently.
- The YouTube settings were measured on this written document, not on a spoken transcript.
