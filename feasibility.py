"""Feasibility check for step 5: do real small LLMs shift enough, compared with their everyday noise,
for the monitor to see?

For each condition it answers the same short support questions (with a small context paragraph) and
records answer length (tokens), latency (seconds) and cost (token-based). Then, for a "day" of N_DAY
questions, it compares each condition's daily average with the healthy baseline's:

    shift in sigmas = (condition mean - baseline mean) / (baseline sd / sqrt(N_DAY))

The simulated tests caught shifts of about 4 sigma or more every time, so >= 4 sigma counts as
detectable, 2-4 as borderline, below 2 as invisible.

    python feasibility.py            # all conditions (a few minutes to ~20 minutes on CPU)
    python feasibility.py --quick    # fewer questions, skips Phi-3
Needs torch + transformers; uses only models already in the local Hugging Face cache.
"""
import argparse
import os
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

N_DAY = 20                       # questions averaged into one "day"
MAX_NEW = 80
SYSTEM = "You are a helpful customer-support assistant. Answer using only the context."
BRIEF = "You are a customer-support assistant. Answer in one short sentence using only the context."

TOPICS = {
    "billing": ("Invoices are issued on the 1st of each month and are payable within 14 days. Refunds for duplicate charges "
                "are processed in 5 to 7 business days to the original payment method. Late payments add a 2% fee after 30 days.",
                ["When are invoices issued?", "How long does a refund take?", "What happens if I pay late?",
                 "How many days do I have to pay an invoice?"]),
    "login": ("To reset a password, use the 'Forgot password' link and follow the email instructions; the link expires after "
              "30 minutes. After five failed sign-in attempts the account locks for 15 minutes. Two-factor codes are sent by SMS or an app.",
              ["How do I reset my password?", "Why is my account locked?", "How long is the reset link valid?",
               "Where do I get my two-factor code?"]),
    "privacy": ("We store account data in encrypted form and keep it for as long as the account is active. You can request a copy "
                "or deletion of your data at any time from the privacy page; deletions complete within 30 days. We do not sell personal data.",
                ["Is my data encrypted?", "How do I delete my data?", "Do you sell personal data?",
                 "How long do deletions take?"]),
    "shipping": ("Standard shipping takes 3 to 5 business days and is free above 50 dollars. Express shipping takes 1 to 2 business "
                 "days for a flat 12 dollar fee. Orders ship from the warehouse within 24 hours and a tracking link is emailed.",
                 ["How long does standard shipping take?", "Is shipping free?", "How much is express shipping?",
                  "How do I track my order?"]),
}
QUESTIONS = [(t, ctx, q) for t, (ctx, qs) in TOPICS.items() for q in qs]      # 16 questions

PATHS = {
    "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "gpt2": "gpt2",
    "phi3": "microsoft/Phi-3-mini-4k-instruct",
}


def log(msg, fh):
    print(msg, flush=True)
    fh.write(msg + "\n")
    fh.flush()


def load(key, quantize=False):
    tok = AutoTokenizer.from_pretrained(PATHS[key])
    model = AutoModelForCausalLM.from_pretrained(PATHS[key], torch_dtype=torch.float32)
    model.eval()
    if quantize:
        model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    return tok, model


def build_prompt(key, tok, system, ctx, q):
    user = f"Context: {ctx}\n\nQuestion: {q}"
    if key == "gpt2":
        return f"Context: {ctx}\nQuestion: {q}\nAnswer:"
    if key == "phi3":                                   # this template does not take a system role reliably
        msgs = [{"role": "user", "content": f"{system}\n\n{user}"}]
    else:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def answer(key, tok, model, system, ctx, q, temperature, seed):
    prompt = build_prompt(key, tok, system, ctx, q)
    ids = tok(prompt, return_tensors="pt")
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    out = model.generate(**ids, max_new_tokens=MAX_NEW, do_sample=True, temperature=temperature, top_p=0.9,
                         pad_token_id=tok.eos_token_id)
    dt = time.perf_counter() - t0
    new = out[0, ids["input_ids"].shape[1]:]
    text = tok.decode(new, skip_special_tokens=True)
    n_in, n_out = int(ids["input_ids"].shape[1]), int(len(new))
    return dict(length=n_out, latency=dt, cost=0.001 * n_in + 0.003 * n_out, capped=n_out >= MAX_NEW, text=text.strip())


def run_condition(name, key, tok, model, system, temperature, questions, fh):
    answer(key, tok, model, system, *questions[0][1:], temperature, 0)            # warm-up, not recorded
    rows = []
    for i, (topic, ctx, q) in enumerate(questions):
        r = answer(key, tok, model, system, ctx, q, temperature, seed=1000 + i)
        rows.append(dict(condition=name, topic=topic, question=q, **r))
        log(f"  [{name}] {i + 1}/{len(questions)}  len={r['length']:>3} tok  {r['latency']:5.1f}s", fh)
    return rows


def summarise(df, baseline="tinyllama (original)"):
    base = df[df.condition == baseline]
    rows = []
    for cond, g in df.groupby("condition", sort=False):
        row = dict(condition=cond, n=len(g))
        for sig in ("length", "latency", "cost"):
            row[sig + "_mean"] = g[sig].mean()
            row[sig + "_cv%"] = 100 * g[sig].std(ddof=1) / g[sig].mean() if len(g) > 1 else np.nan
            noise = base[sig].std(ddof=1) / np.sqrt(N_DAY)
            row[sig + "_shift_sigma"] = (g[sig].mean() - base[sig].mean()) / noise if noise > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def verdict(r):
    z = max(abs(r["length_shift_sigma"]), abs(r["latency_shift_sigma"]), abs(r["cost_shift_sigma"]))
    n_big = sum(abs(r[s + "_shift_sigma"]) >= 4 for s in ("length", "latency", "cost"))
    if r["condition"].endswith("(original)"):
        return "baseline"
    if z >= 4:
        return f"DETECTABLE ({n_big} of 3 signals >= 4 sigma)"
    if z >= 2:
        return "borderline (2-4 sigma)"
    return "invisible (< 2 sigma)"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer questions and skip Phi-3")
    ap.add_argument("--only", choices=["phi3"], help="run just this model and save to its own file")
    a = ap.parse_args()
    os.makedirs("outputs", exist_ok=True)
    fh = open("outputs/feasibility_log.txt" if not a.only else f"outputs/feasibility_{a.only}_log.txt", "w", encoding="utf-8")
    qs = QUESTIONS[::2] if a.quick else QUESTIONS
    if a.only == "phi3":
        tok, model = load("phi3")
        rows = run_condition("phi3-mini (vendor swap)", "phi3", tok, model, SYSTEM, 0.7, qs[:8], fh)
        pd.DataFrame(rows).to_csv("outputs/feasibility_phi3.csv", index=False)
        log("saved outputs/feasibility_phi3.csv", fh)
        sys.exit(0)
    log(f"torch {torch.__version__}, {torch.get_num_threads()} threads, {len(qs)} questions per condition", fh)

    rows = []
    t0 = time.time()
    tok, model = load("tinyllama")
    rows += run_condition("tinyllama (original)", "tinyllama", tok, model, SYSTEM, 0.7, qs, fh)
    rows += run_condition("tinyllama, brief prompt", "tinyllama", tok, model, BRIEF, 0.7, qs, fh)
    rows += run_condition("tinyllama, temperature 1.3", "tinyllama", tok, model, SYSTEM, 1.3, qs, fh)
    try:
        qmodel = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        rows += run_condition("tinyllama, int8 compressed", "tinyllama", tok, qmodel, SYSTEM, 0.7, qs, fh)
        del qmodel
    except Exception as e:                                # not every build supports dynamic quantization
        log(f"  (int8 compression skipped: {type(e).__name__}: {e})", fh)
    del model
    log(f"tinyllama done after {time.time() - t0:.0f}s", fh)

    tok, model = load("gpt2")
    rows += run_condition("gpt2 (downgrade)", "gpt2", tok, model, "", 0.7, qs, fh)
    del model
    log(f"gpt2 done after {time.time() - t0:.0f}s", fh)

    if not a.quick:
        tok, model = load("phi3")
        rows += run_condition("phi3-mini (vendor swap)", "phi3", tok, model, SYSTEM, 0.7, qs[:8], fh)
        del model
        log(f"phi3 done after {time.time() - t0:.0f}s", fh)

    df = pd.DataFrame(rows)
    df.to_csv("outputs/feasibility_answers.csv", index=False)
    s = summarise(df)
    s["verdict"] = s.apply(verdict, axis=1)
    s.to_csv("outputs/feasibility_summary.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    show = s[["condition", "n", "length_mean", "length_cv%", "latency_mean", "latency_cv%",
              "length_shift_sigma", "latency_shift_sigma", "cost_shift_sigma", "verdict"]].round(2)
    log("\n" + show.to_string(index=False), fh)
    log(f"\n(sigma shifts are for a 'day' of {N_DAY} questions; >= 4 sigma was always caught in the simulated tests)", fh)
    fh.close()
