"""Step 5: answer real questions with real small LLMs and save every signal.

A small retrieval pipeline per topic group: MiniLM embeds the questions and that group's documents, the
closest document is passed to the LLM as context, and the answer's length, latency, cost and the retrieval
relevance are recorded. Each question is answered once under each condition:

  A_healthy     TinyLlama-1.1B, normal prompt                        (the healthy service)
  D_brief       TinyLlama, silently changed instruction ("one sentence")
  F_stale       TinyLlama, privacy index missing half its documents  (stale knowledge base)
  S_shifted     TinyLlama, login customers ask a new kind of question (input drift)
  B_int8        the same TinyLlama compressed to 8-bit               (silently cheaper model)
  G_int8_stale  compressed model AND the stale privacy index         (combined fault)
  C_gpt2        GPT-2                                                (model downgrade)

    python build_real_traces.py                 # all conditions, about 1.5 hours on a CPU; resumable
    python build_real_traces.py --limit 2 --only A_healthy      # quick check

Answers are saved to data_real/traces.csv after every question, so an interruption loses nothing.
"""
import argparse
import csv
import os
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

import rag_corpus as C

SYSTEM = "You are a helpful customer-support assistant. Answer using only the context."
BRIEF = "You are a customer-support assistant. Answer in one short sentence using only the context."
STOP = ["Question:", "Context:"]
MAX_NEW = 100


class StopAfterAnswer(StoppingCriteria):
    """Stop once the model has written an answer and then starts a new paragraph or a new 'Question:'/'Context:'."""

    def __init__(self, tok, n_prompt):
        self.tok, self.n = tok, n_prompt

    def __call__(self, input_ids, scores, **kwargs):
        text = self.tok.decode(input_ids[0, self.n:], skip_special_tokens=True)
        done = bool(text.strip()) and ("\n\n" in text.strip("\n") or any(s in text for s in STOP))
        return torch.tensor([done], dtype=torch.bool, device=input_ids.device)
FIELDS = ["condition", "group", "qid", "question", "doc", "relevance", "wording", "prompt_tokens", "length",
          "latency", "cost", "text"]
TINY, GPT2 = "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "gpt2"

# condition, model, system prompt, quantize?, groups, question source, missing documents
TEMP = {"H_t10": 1.0, "H_t14": 1.4}                   # sampling temperature per condition (default 0.7)
JOBS = [
    ("A_healthy", "tiny", SYSTEM, False, C.GROUPS, "normal", {}),
    ("D_brief", "tiny", BRIEF, False, C.GROUPS, "normal", {}),
    ("F_stale", "tiny", SYSTEM, False, ["privacy"], "normal", C.STALE_MISSING),
    ("S_shifted", "tiny", SYSTEM, False, ["login"], "shifted", {}),
    ("B_int8", "tiny_q", SYSTEM, True, C.GROUPS, "normal", {}),
    ("G_int8_stale", "tiny_q", SYSTEM, True, ["privacy"], "normal", C.STALE_MISSING),
    ("C_gpt2", "gpt2", SYSTEM, False, C.GROUPS, "normal", {}),
    ("H_t10", "tiny", SYSTEM, False, C.GROUPS, "normal", {}),      # hidden sampling temperature raised to 1.0
    ("H_t14", "tiny", SYSTEM, False, C.GROUPS, "normal", {}),      # ... to 1.4: same length, much less coherent
]


class Embedder:
    def __init__(self):
        name = "sentence-transformers/all-MiniLM-L6-v2"
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).eval()

    @torch.no_grad()
    def __call__(self, texts):
        enc = self.tok(texts, padding=True, truncation=True, return_tensors="pt")
        out = self.model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        v = (out * mask).sum(1) / mask.sum(1)
        return torch.nn.functional.normalize(v, dim=1).numpy()


def log(msg, fh):
    print(msg, flush=True)
    fh.write(msg + "\n")
    fh.flush()


def questions_for(group, source):
    if source == "shifted":
        return [(f"{group[:3]}S{i:02d}", q, None) for i, q in enumerate(C.SHIFTED_LOGIN)]
    return C.pool(group)


def prompt_for(model_key, tok, system, ctx, q):
    if model_key == "gpt2":
        return f"Context: {ctx}\nQuestion: {q}\nAnswer:"
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": f"Context: {ctx}\n\nQuestion: {q}"}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(model_key, tok, model, system, ctx, q, seed, temperature=0.7):
    prompt = prompt_for(model_key, tok, system, ctx, q)
    ids = tok(prompt, return_tensors="pt")
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    out = model.generate(**ids, max_new_tokens=MAX_NEW, do_sample=True, temperature=temperature, top_p=0.9,
                         stopping_criteria=StoppingCriteriaList([StopAfterAnswer(tok, ids["input_ids"].shape[1])]),
                         pad_token_id=tok.eos_token_id)
    dt = time.perf_counter() - t0
    new = out[0, ids["input_ids"].shape[1]:]
    text = tok.decode(new, skip_special_tokens=True)
    text = text.strip("\n")
    for s in STOP + ["\n\n"]:
        text = text.split(s)[0]
    n_in, n_out = int(ids["input_ids"].shape[1]), int(len(new))
    return dict(prompt_tokens=n_in, length=n_out, latency=dt, cost=0.001 * n_in + 0.003 * n_out, text=text.strip())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="questions per group (quick check)")
    ap.add_argument("--only", default=None, help="comma list of conditions to run")
    ap.add_argument("--out", default="data_real/traces.csv")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fh = open(os.path.join(os.path.dirname(a.out), "build_log.txt"), "a", encoding="utf-8")

    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as f:
            done = {(r["condition"], r["qid"]) for r in csv.DictReader(f)}
    new_file = not os.path.exists(a.out)
    out = open(a.out, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(out, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    emb = Embedder()                                           # documents, healthy-question centre, per group
    doc_emb = {g: emb(C.DOCS[g]) for g in C.GROUPS}
    centre = {}
    for g in C.GROUPS:
        v = emb([q for _, q, _ in C.pool(g)]).mean(0)
        centre[g] = v / np.linalg.norm(v)

    wanted = set(a.only.split(",")) if a.only else None
    loaded = {}
    t_start = time.time()
    for cond, mkey, system, quant, groups, source, missing in JOBS:
        if wanted and cond not in wanted:
            continue
        todo = []
        for g in groups:
            qs = questions_for(g, source)[:a.limit] if a.limit else questions_for(g, source)
            todo += [(g, qid, q) for qid, q, _ in qs if (cond, qid) not in done]
        if not todo:
            log(f"{cond}: already complete", fh)
            continue
        base = {"tiny": TINY, "tiny_q": TINY, "gpt2": GPT2}[mkey]
        if mkey not in loaded:
            tok = AutoTokenizer.from_pretrained(base)
            model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32).eval()
            if quant:
                model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
            loaded = {mkey: (tok, model)}                        # keep only one model in memory
            log(f"loaded {mkey} after {time.time() - t_start:.0f}s", fh)
            g0, qid0, q0 = todo[0]
            generate(mkey, tok, model, system, C.DOCS[g0][0], q0, 0)    # warm-up, not recorded
        tok, model = loaded[mkey]
        log(f"{cond}: {len(todo)} answers to generate", fh)
        for i, (g, qid, q) in enumerate(todo):
            qv = emb([q])[0]
            sims = doc_emb[g] @ qv
            for d in missing.get(g, []):
                sims[d] = -np.inf                                 # document no longer in the index
            top = int(np.argmax(sims))
            r = generate(mkey, tok, model, system, C.DOCS[g][top], q, seed=1000 + sum(map(ord, qid)), temperature=TEMP.get(cond, 0.7))
            row = dict(condition=cond, group=g, qid=qid, question=q, doc=top, relevance=float(sims[top]),
                       wording=float(1 - qv @ centre[g]), **r)
            writer.writerow(row)
            out.flush()
            if (i + 1) % 8 == 0 or i + 1 == len(todo):
                log(f"  [{cond}] {i + 1}/{len(todo)}  last: {r['length']} tok, {r['latency']:.1f}s, relevance {row['relevance']:.2f}"
                    f"   ({(time.time() - t_start) / 60:.1f} min elapsed)", fh)
    log(f"finished in {(time.time() - t_start) / 60:.1f} minutes", fh)
