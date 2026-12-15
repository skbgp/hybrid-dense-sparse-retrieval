"""
Hybrid retrieval, extended: in-domain (Natural Questions) vs out-of-domain (SciFact),
with bootstrap confidence intervals and FLAN-T5 answer generation.

Retrievers: dense (all-MiniLM-L6-v2 + FAISS exact inner product), BM25 (from scratch),
hybrid (Reciprocal Rank Fusion, k=60).

Metric: Recall@K = share of questions with at least one relevant passage in the top K.
Confidence intervals: 2,000 bootstrap resamples of the questions; the 95% interval of
(hybrid - dense) tells whether the difference is real.

Outputs: hybrid_results.md, generation_examples.md
"""

import subprocess
import sys

# Kaggle's default image does not ship FAISS; install it only if it is missing
try:
    import faiss  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faiss-cpu", "sentence-transformers"], check=True)

import math
import random
import re
import time
from collections import Counter, defaultdict

import faiss
import numpy as np
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

DENSE_MODEL = "all-MiniLM-L6-v2"
GEN_MODEL = "google/flan-t5-base"
NQ_SIZE = 5000
NQ_SEEDS = [42, 43, 44, 45, 46]
K_VALUES = [1, 5, 10]
DEPTH = 20
RRF_K = 60
N_BOOT = 2000
N_GEN = 100
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE)


# ------------------------------------------------------------------ retrievers

class BM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        toks = [self.tokenize(d) for d in corpus]
        self.n = len(toks)
        self.dl = np.array([len(t) for t in toks], dtype=np.float32)
        self.avgdl = float(self.dl.mean())
        self.index = defaultdict(list)
        df = Counter()
        for i, t in enumerate(toks):
            for term, tf in Counter(t).items():
                self.index[term].append((i, tf))
                df[term] += 1
        self.idf = {t: math.log((self.n - d + 0.5) / (d + 0.5) + 1) for t, d in df.items()}

    @staticmethod
    def tokenize(text):
        return re.sub(r"[^\w\s]", " ", text.lower()).split()

    def search(self, query, k):
        s = np.zeros(self.n, dtype=np.float32)
        for term in self.tokenize(query):
            for i, tf in self.index.get(term, []):
                s[i] += self.idf[term] * tf * (self.k1 + 1) / (
                    tf + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl))
        top = np.argpartition(-s, k - 1)[:k]
        return list(top[np.argsort(-s[top], kind="stable")])


def dense_search(model, corpus, queries, k):
    d = model.encode(corpus, batch_size=128, show_progress_bar=False, convert_to_numpy=True).astype("float32")
    q = model.encode(queries, batch_size=128, show_progress_bar=False, convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(d); faiss.normalize_L2(q)
    index = faiss.IndexFlatIP(d.shape[1]); index.add(d)
    return [list(r) for r in index.search(q, k)[1]]


def rrf(lists, k=RRF_K, depth=DEPTH):
    scores = defaultdict(float)
    for ranked in lists:
        for rank, doc in enumerate(ranked):
            scores[doc] += 1.0 / (k + rank + 1)
    return [d for d, _ in sorted(scores.items(), key=lambda x: -x[1])[:depth]]


def run_retrievers(model, corpus, queries):
    dense = dense_search(model, corpus, queries, DEPTH)
    bm25 = BM25(corpus)
    sparse = [bm25.search(q, DEPTH) for q in queries]
    hybrid = [rrf([d, s]) for d, s in zip(dense, sparse)]
    return {"Dense": dense, "BM25": sparse, "Hybrid (RRF)": hybrid}


# ------------------------------------------------------------------ metrics

def hits(ranked, relevant, k):
    """1/0 per question: is any relevant doc in the top k?"""
    return np.array([any(d in rel for d in r[:k]) for r, rel in zip(ranked, relevant)], dtype=np.float32)


def bootstrap_diff(a, b, seed=0):
    """95% bootstrap CI of mean(a) - mean(b) over paired questions, in percentage points."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(N_BOOT, len(a)))
    diffs = (a[idx].mean(1) - b[idx].mean(1)) * 100
    return float((a.mean() - b.mean()) * 100), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def bootstrap_ci(a, seed=0):
    rng = np.random.default_rng(seed)
    m = a[rng.integers(0, len(a), size=(N_BOOT, len(a)))].mean(1) * 100
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ------------------------------------------------------------------ datasets

def load_nq():
    ds = load_dataset("sentence-transformers/natural-questions", split="train")
    return list(ds["query"]), list(ds["answer"])


def sample_nq(questions, passages, seed):
    rng = random.Random(seed)
    order = list(range(len(questions))); rng.shuffle(order)
    qs, corpus, seen = [], [], set()
    for i in order:
        if passages[i] in seen:
            continue
        seen.add(passages[i]); qs.append(questions[i]); corpus.append(passages[i])
        if len(corpus) == NQ_SIZE:
            break
    return qs, corpus, [{i} for i in range(len(qs))]


def load_scifact():
    corpus_ds = load_dataset("BeIR/scifact", "corpus", split="corpus")
    queries_ds = load_dataset("BeIR/scifact", "queries", split="queries")
    qrels = load_dataset("BeIR/scifact-qrels", split="test")
    doc_ids = [str(x) for x in corpus_ds["_id"]]
    pos = {d: i for i, d in enumerate(doc_ids)}
    corpus = [(t + " " + x).strip() for t, x in zip(corpus_ds["title"], corpus_ds["text"])]
    rel = defaultdict(set)
    for r in qrels:
        if r["score"] > 0 and str(r["corpus-id"]) in pos:
            rel[str(r["query-id"])].add(pos[str(r["corpus-id"])])
    qtext = {str(i): t for i, t in zip(queries_ds["_id"], queries_ds["text"])}
    qids = [q for q in rel if q in qtext]
    return [qtext[q] for q in qids], corpus, [rel[q] for q in qids]


# ------------------------------------------------------------------ generation

def generate_answers(questions, corpus, ranked, gold):
    tok = AutoTokenizer.from_pretrained(GEN_MODEL)
    gen = AutoModelForSeq2SeqLM.from_pretrained(GEN_MODEL).to(DEVICE).eval()
    rows, supported = [], 0
    for i in range(min(N_GEN, len(questions))):
        ctx = "\n".join(f"Passage {j + 1}: {corpus[d][:600]}" for j, d in enumerate(ranked[i][:3]))
        prompt = f"Answer the question using only the passages.\n\n{ctx}\n\nQuestion: {questions[i]}\nAnswer:"
        enc = tok(prompt, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)
        with torch.no_grad():
            out = gen.generate(**enc, max_new_tokens=32)
        ans = tok.decode(out[0], skip_special_tokens=True).strip()
        gold_text = corpus[next(iter(gold[i]))].lower()
        ok = len(ans) > 0 and ans.lower() in gold_text
        supported += ok
        rows.append((questions[i], ans, ok, gold[i] & set(ranked[i][:3]) != set()))
    return rows, 100.0 * supported / len(rows)


# ------------------------------------------------------------------ main

def fmt_ci(lo, hi):
    return f"[{lo:+.1f}, {hi:+.1f}]"


def main():
    t0 = time.time()
    model = SentenceTransformer(DENSE_MODEL, device=DEVICE)
    L = ["## Hybrid retrieval results", "",
         f"Dense: {DENSE_MODEL}. BM25 from scratch (k1=1.5, b=0.75). Hybrid: RRF (k={RRF_K}), top {DEPTH} from each.",
         "Recall@K = share of questions with a relevant passage in the top K. "
         f"95% confidence intervals from {N_BOOT:,} bootstrap resamples of the questions.", ""]

    # ---- Natural Questions (in-domain for MiniLM, which lists NQ in its training data)
    questions, passages = load_nq()
    per_seed = defaultdict(lambda: defaultdict(list))
    first = None
    for seed in NQ_SEEDS:
        qs, corpus, gold = sample_nq(questions, passages, seed)
        ranked = run_retrievers(model, corpus, qs)
        for name, r in ranked.items():
            for k in K_VALUES:
                per_seed[name][k].append(hits(r, gold, k).mean() * 100)
        if first is None:
            first = (qs, corpus, gold, ranked)
        print(f"[{(time.time() - t0) / 60:.1f} min] NQ seed {seed} done")

    qs, corpus, gold, ranked = first
    L += ["### Natural Questions (in-domain), 5,000 questions per sample, 5 samples (mean ± std)", "",
          "| Retriever | R@1 | R@5 | R@10 |", "|---|---|---|---|"]
    for name in ranked:
        L.append("| " + name + " | " + " | ".join(
            f"{np.mean(per_seed[name][k]):.1f} ± {np.std(per_seed[name][k]):.1f}" for k in K_VALUES) + " |")
    L += ["", f"Hybrid − Dense on NQ (seed {NQ_SEEDS[0]}), percentage points with 95% CI:", ""]
    for k in K_VALUES:
        d, lo, hi = bootstrap_diff(hits(ranked["Hybrid (RRF)"], gold, k), hits(ranked["Dense"], gold, k))
        L.append(f"- R@{k}: {d:+.1f} pp, CI {fmt_ci(lo, hi)}")

    # ---- SciFact (out-of-domain)
    sq, scorpus, sgold = load_scifact()
    sranked = run_retrievers(model, scorpus, sq)
    L += ["", f"### SciFact (out-of-domain): {len(sq)} test claims, {len(scorpus):,} abstracts", "",
          "| Retriever | R@1 | R@5 | R@10 |", "|---|---|---|---|"]
    for name, r in sranked.items():
        cells = []
        for k in K_VALUES:
            h = hits(r, sgold, k); lo, hi = bootstrap_ci(h)
            cells.append(f"{h.mean() * 100:.1f} [{lo:.1f}, {hi:.1f}]")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += ["", "Hybrid − Dense on SciFact, percentage points with 95% CI:", ""]
    for k in K_VALUES:
        d, lo, hi = bootstrap_diff(hits(sranked["Hybrid (RRF)"], sgold, k), hits(sranked["Dense"], sgold, k))
        L.append(f"- R@{k}: {d:+.1f} pp, CI {fmt_ci(lo, hi)}" + ("  (CI excludes 0)" if lo > 0 or hi < 0 else ""))
    print(f"[{(time.time() - t0) / 60:.1f} min] SciFact done")

    # ---- FLAN-T5 generation on NQ (hybrid top-3 as context)
    rows, supported = generate_answers(qs, corpus, ranked["Hybrid (RRF)"], gold)
    L += ["", f"### Answer generation ({GEN_MODEL}, top-3 hybrid passages, {len(rows)} NQ questions)", "",
          f"- Gold passage among the 3 passages given to the model: {100 * np.mean([r[3] for r in rows]):.0f}%",
          f"- Generated answer appears word-for-word in the gold passage (a rough grounding check): {supported:.0f}%",
          "", "Examples are in generation_examples.md.",
          "", f"Total runtime: {(time.time() - t0) / 60:.0f} min"]
    E = ["# FLAN-T5 answers (hybrid top-3 context)", ""]
    for q, a, ok, inctx in rows[:30]:
        E.append(f"- **Q:** {q}  \n  **A:** {a}  \n  gold passage in context: {inctx}; answer found in gold passage: {ok}")
    open("generation_examples.md", "w").write("\n".join(E) + "\n")
    open("hybrid_results.md", "w").write("\n".join(L) + "\n")
    print("\n" + "\n".join(L))


if __name__ == "__main__":
    main()
