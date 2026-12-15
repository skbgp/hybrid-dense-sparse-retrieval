# Hybrid Dense-Sparse Retrieval for Open-Domain Question Answering

I built this project to see what happens when you combine a lexical retriever and a dense retriever. The sparse path implements BM25 from scratch with an inverted index, smoothed IDF, term-frequency saturation, and document-length normalization. The dense path uses all-MiniLM-L6-v2 embeddings and a FAISS FlatIP index over normalized passage vectors.

Reciprocal Rank Fusion (RRF) combines both ranked lists by adding `1 / (60 + rank)` for each hit, with ranks starting at 1. The pipeline fetches twice the requested number of hits from each retriever before fusing them. `src/generation.py` can format the top passages into a prompt for a separate language model.

## Benchmark

The corpus is the set of unique answer passages from the first 5,000 pairs in the Natural Questions training split. For each of five seeds (42–46), the benchmark samples 1,000 queries without replacement and checks whether each query's paired passage appears in the top results. Those samples can overlap. MiniLM's training data includes Natural Questions, so the numbers describe this retrieval setup and may benefit from training overlap. [Dataset](https://huggingface.co/datasets/sentence-transformers/natural-questions) · [MiniLM training data](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2#training-data)

| Retriever | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: |
| Dense | 87.24% | 98.74% | 99.48% |
| BM25 | 72.70% | 89.60% | 92.70% |
| Hybrid | 83.40% | 96.72% | 98.92% |

The BM25 sweep varied `k1` and `b` over five settings. BM25 Recall@5 ranged from 86.30% to 89.60%. Hybrid Recall@5 ranged from 96.60% to 96.98%. RRF improved on BM25 alone, while dense retrieval had the highest recall at every measured cutoff.

## Extended benchmark: in-domain vs out-of-domain, with confidence intervals

Script: [`src/hybrid_extended.py`](src/hybrid_extended.py). It reuses the same retrievers (BM25 from scratch with k1 = 1.5 and b = 0.75; all-MiniLM-L6-v2 with an exact FAISS inner-product index; RRF with k = 60 over the top 20 hits from each) and adds:

- **Out-of-domain data:** the SciFact test split from BEIR (300 scientific claims searched over 5,183 abstracts), next to Natural Questions.
- **Uncertainty:** 95% confidence intervals from 2,000 bootstrap resamples of the questions, including a paired interval for the hybrid − dense difference.
- **Answer generation:** `google/flan-t5-base` answers 100 NQ questions from the top three hybrid passages.

Recall@K is the share of questions with at least one relevant passage in the top K. SciFact claims can have several relevant abstracts, so there it is a hit rate.

### Natural Questions (in-domain)

Five random samples of 5,000 question–passage pairs; each sample's own 5,000 passages form the corpus. Mean ± SD across the five samples.

| Retriever | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: |
| Dense | 87.0 ± 0.4 | 98.6 ± 0.1 | 99.3 ± 0.1 |
| BM25 | 71.4 ± 0.2 | 89.7 ± 0.6 | 92.9 ± 0.3 |
| Hybrid (RRF) | 82.1 ± 0.3 | 97.0 ± 0.3 | 99.0 ± 0.1 |

Hybrid − dense on the seed-42 sample, in percentage points with 95% CIs: Recall@1 −5.0 [−5.8, −4.2], Recall@5 −1.5 [−1.9, −1.1], Recall@10 −0.3 [−0.6, −0.1]. On NQ, fusion hurts at every cutoff.

### SciFact (out-of-domain)

| Retriever | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: |
| Dense | 50.3 [44.7, 56.0] | 75.3 [70.3, 80.3] | 79.3 [74.3, 84.0] |
| BM25 | 54.3 [48.7, 60.0] | 74.3 [69.0, 79.3] | 80.0 [75.3, 84.3] |
| Hybrid (RRF) | 52.7 [47.0, 58.3] | 78.3 [73.7, 83.0] | 85.3 [81.3, 89.3] |

Hybrid − dense, in percentage points with 95% CIs: Recall@1 +2.3 [−1.3, +6.0], Recall@5 +3.0 [−0.3, +6.7], **Recall@10 +6.0 [+2.3, +9.7]**. Only the Recall@10 gain has an interval that excludes zero.

### What it shows

- On NQ, the data MiniLM was trained on, dense retrieval is already near the ceiling and fusion only adds BM25's mistakes.
- On scientific claims, BM25 alone beats dense at Recall@1, and fusing the two lifts Recall@10 by 6 points. Keyword matching helps when the text is unlike the encoder's training data.

### Answer generation

With the top three hybrid passages as context, the gold passage was among them for 92% of the 100 questions, and the generated answer appeared word-for-word in the gold passage for 78%. That second number is a rough grounding check, not an accuracy score: this NQ version has no short gold answers.

### Run the extended benchmark

It took 36 minutes on a Kaggle CPU session.

```bash
python -m pip install -r requirements.txt
python src/hybrid_extended.py
```

It writes the tables to `hybrid_results.md` and sample answers to `generation_examples.md`.

## Run it

Use Python 3.10 or newer and run the commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m src.benchmark
```

For a quick run, pass `--examples 128 --sample-size 32`. The first run downloads the model and dataset. On macOS the benchmark uses one OpenMP thread to avoid a conflict between the PyTorch and FAISS wheels. When using the retrieval classes directly on macOS, start a fresh Python process with `OMP_NUM_THREADS=1` and import the retrieval module before running PyTorch operations. [Upstream issue](https://github.com/pytorch/pytorch/issues/149201)
