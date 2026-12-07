"""Step 6: a faithfulness score for every answer, with no second LLM.

Faithfulness asks: does the answer stick to the text it was given? Three cheap checks, each from 0 to 1
(1 = fully supported by the context):

  lexical   share of the answer's content words that appear in the context (or in the question it repeats)
  numbers   share of the numbers the answer states that appear in the context (1 when it states none)
  semantic  how close each answer sentence is in meaning to its closest context sentence (MiniLM cosine)

faithfulness = the average of the three. An empty answer makes no claims, so it has no score (NaN) and is
left out of daily averages. The score is measured against the context the model was actually given, so it
does not replace retrieval relevance: a stale index feeds the model the wrong document, and the model can
still stick faithfully to it.

    python faithfulness.py        # scores data_real/traces.csv -> data_real/traces_scored.csv, validates the score
"""
import os
import re

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd

import rag_corpus as C

STOP = set("""a an the and or but if then so of to in on at by for from with without about as is are was were be been being
it its this that these those there here you your yours we our us they their them he she his her i me my not no yes do does
did done can could may might must shall should will would have has had having what which who whom whose when where why how
than also just only any all each every some such more most other into out up down over under again once very per via
according given context question answer assistant based states stated""".split())
WORD = re.compile(r"[a-z0-9']+")
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def content_words(text):
    return [w for w in WORD.findall(text.lower()) if w not in STOP and len(w) > 2 and not w.isdigit()]


def sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if len(p.strip().split()) >= 2]


def lexical(answer, context, question):
    words = content_words(answer)
    if not words:
        return np.nan
    support = set(content_words(context)) | set(content_words(question))
    stem = lambda w: w[:5]                                           # crude stemming: "refunds" ~ "refund"
    sup = {stem(w) for w in support}
    return float(np.mean([stem(w) in sup for w in words]))


def numbers(answer, context):
    nums = NUMBER.findall(answer)
    if not nums:
        return 1.0
    ctx = set(NUMBER.findall(context))
    return float(np.mean([n in ctx for n in nums]))


def semantic(answer, context, emb):
    a, c = sentences(answer), sentences(context)
    if not a or not c:
        return np.nan
    va, vc = emb(a), emb(c)
    return float(np.clip((va @ vc.T).max(1).mean(), 0, 1))


def score_all(df, emb):
    rows = []
    for r in df.itertuples():
        text = str(r.text) if isinstance(r.text, str) else ""
        ctx = C.DOCS[r.group][int(r.doc)]
        if not text.strip():
            rows.append((np.nan, np.nan, np.nan, np.nan))
            continue
        lex, num, sem = lexical(text, ctx, r.question), numbers(text, ctx), semantic(text, ctx, emb)
        rows.append((lex, num, sem, np.nanmean([lex, num, sem])))
    out = df.copy()
    out[["f_lex", "f_num", "f_sem", "faith"]] = np.array(rows)
    return out


def validate(df, emb, seed=0):
    """Can the score tell an answer's own context from a different document of the same group? (AUC; 0.5 = chance)"""
    rng = np.random.default_rng(seed)
    base = df[(df.condition == "A_healthy") & df.text.fillna("").str.strip().astype(bool)]
    right, wrong = [], []
    for r in base.itertuples():
        other = int(rng.choice([d for d in range(6) if d != int(r.doc)]))
        for ctx, bucket in ((C.DOCS[r.group][int(r.doc)], right), (C.DOCS[r.group][other], wrong)):
            vals = (lexical(r.text, ctx, ""), numbers(r.text, ctx), semantic(r.text, ctx, emb))
            bucket.append(list(vals) + [np.nanmean(vals)])
    right, wrong = np.array(right), np.array(wrong)
    res = {}
    for j, name in enumerate(["lexical", "numbers", "semantic", "faithfulness"]):
        a, b = right[:, j], wrong[:, j]
        ok = ~(np.isnan(a) | np.isnan(b))
        a, b = a[ok], b[ok]
        res[name] = float(((a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean()))
    return res


if __name__ == "__main__":
    from build_real_traces import Embedder
    df = pd.read_csv("data_real/traces.csv")
    emb = Embedder()
    scored = score_all(df, emb)
    scored.to_csv("data_real/traces_scored.csv", index=False)
    pd.set_option("display.width", 200)
    print("FAITHFULNESS BY CONDITION (mean over answers; 1 = fully supported by its context)\n")
    t = scored.groupby("condition").agg(answers=("faith", "size"), empty=("faith", lambda s: int(s.isna().sum())),
                                        lexical=("f_lex", "mean"), numbers=("f_num", "mean"), semantic=("f_sem", "mean"),
                                        faithfulness=("faith", "mean"), length=("length", "mean")).round(3)
    print(t.to_string())
    print("\nVALIDATION: can each check tell an answer's own context from a wrong document? (AUC, 0.5 = chance)")
    print({k: round(v, 3) for k, v in validate(df, emb).items()})
    s = scored.dropna(subset=["faith"])
    low = s[s.condition == "A_healthy"].nsmallest(3, "faith")
    print("\nLOWEST-SCORING HEALTHY ANSWERS (for a sanity check by eye)")
    for r in low.itertuples():
        print(f"  [{r.faith:.2f}] Q: {r.question}\n         A: {str(r.text)[:160]!r}")
