"""
evaluate.py
Measured evaluation of the ChatEase answer engine.
Run from the project root:  python evaluate.py
Every number printed is computed from the engine's real output.

Two separate query sets
  data/eval_set.json : development set. Used to design the engine and choose thresholds.
  data/test_set.json : final test set. Written and frozen before engine v2 was built and
                       never used for tuning, so its numbers are the ones to report.

Definitions
  correct answer : status == 'answer' AND the matched FAQ is the expected one
  precision      : correct answers / all queries the bot answered
                   (an answer to an out-of-scope query counts as wrong)
  recall         : correct answers / in-scope queries
  top-1 / top-3  : expected FAQ is the best / among the best 3 by score
                   (ignores thresholds, so it isolates retrieval quality)
  helpful        : correct answer, or 'Did you mean' list containing the right FAQ
  oos rejected   : out-of-scope queries that got the fallback reply
"""
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from nlp.baseline import BaselineEngine
from nlp.engine import FAQEngine, HIGH_THRESHOLD, LOW_THRESHOLD, MIN_MARGIN
from nlp.preprocessing import clean_text

DATA = Path(__file__).parent / "data"
DEV_PATH = DATA / "eval_set.json"
TEST_PATH = DATA / "test_set.json"
OOS = "OUT_OF_SCOPE"
TYPE_ORDER = ["exact", "paraphrase", "typo", "short", "long", "natural", "out-of-scope"]


def pct(x):
    return f"{100 * x:5.1f}%"


def ratio(n, d):
    return n / d if d else 0.0


def load_items(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["queries"]


def check_eval_set(engine, items):
    """Sanity checks: expected ids exist, and non-'exact' queries are held out."""
    known = {faq["id"] for faq in engine.faqs}
    seen = {clean_text(t) for faq in engine.faqs
            for t in [faq["question"]] + faq["variants"]}
    problems = 0
    for it in items:
        if it["expect"] != OOS and it["expect"] not in known:
            print("  PROBLEM: unknown FAQ id", it["expect"], "for", repr(it["q"]))
            problems += 1
        if it["type"] != "exact" and clean_text(it["q"]) in seen:
            print("  PROBLEM: not held out (copy of an FAQ phrasing):", repr(it["q"]))
            problems += 1
    print(f"Eval set: {len(items)} queries, {problems} problems")


# ------------------------------------------------------------ running + scoring
def run(engine, items):
    rows = []
    for it in items:
        start = time.perf_counter()
        r = engine.match(it["q"])
        ms = (time.perf_counter() - start) * 1000
        scores = engine._faq_scores(it["q"], None)
        top3 = [engine.faqs[i]["id"] for i in np.argsort(scores)[::-1][:3]]
        rows.append({"it": it, "r": r, "ms": ms, "top3": top3})
    return rows


def is_correct(x):
    r = x["r"]
    return r["status"] == "answer" and r["matched"]["id"] == x["it"]["expect"]


def metrics(rows):
    ins = [x for x in rows if x["it"]["expect"] != OOS]
    oos = [x for x in rows if x["it"]["expect"] == OOS]
    tp = sum(is_correct(x) for x in ins)
    answered = sum(x["r"]["status"] == "answer" for x in rows)
    precision, recall = ratio(tp, answered), ratio(tp, len(ins))
    helpful = sum(
        is_correct(x) or (x["r"]["status"] == "suggest" and
                          x["it"]["expect"] in [s["id"] for s in x["r"]["suggestions"]])
        for x in ins)
    return {
        "n_in": len(ins), "n_oos": len(oos),
        "precision": precision, "recall": recall,
        "f1": ratio(2 * precision * recall, precision + recall),
        "hit1": ratio(sum(x["top3"][0] == x["it"]["expect"] for x in ins), len(ins)),
        "hit3": ratio(sum(x["it"]["expect"] in x["top3"] for x in ins), len(ins)),
        "helpful": ratio(helpful, len(ins)),
        "oos_reject": ratio(sum(x["r"]["status"] == "fallback" for x in oos), len(oos)),
        "wrong_answers": answered - tp,
    }


# ------------------------------------------------------------ reporting
def print_summary(title, m):
    print(title)
    print(f"  Top-1 / Top-3 retrieval accuracy : {pct(m['hit1'])} / {pct(m['hit3'])}   (in-scope n={m['n_in']})")
    print(f"  Answer precision / recall / F1   : {pct(m['precision'])} / {pct(m['recall'])} / {pct(m['f1'])}")
    print(f"  Helpful (right answer or right suggestion): {pct(m['helpful'])}")
    print(f"  Out-of-scope rejected            : {pct(m['oos_reject'])}   (n={m['n_oos']})")
    print(f"  Wrong answers given              : {m['wrong_answers']}")


def print_by_type(rows):
    groups = defaultdict(list)
    for x in rows:
        groups[x["it"]["type"]].append(x)
    print(f"  {'type':14}{'n':>4}  {'answered ok':>12}  {'top-1':>7}")
    for t in TYPE_ORDER:
        g = groups.get(t)
        if not g:
            continue
        if t == "out-of-scope":
            ok = sum(x["r"]["status"] == "fallback" for x in g)
            print(f"  {t:14}{len(g):4}  {pct(ratio(ok, len(g))):>12}  {'(rejected)':>7}")
        else:
            ok = sum(is_correct(x) for x in g)
            top1 = sum(x["top3"][0] == x["it"]["expect"] for x in g)
            print(f"  {t:14}{len(g):4}  {pct(ratio(ok, len(g))):>12}  {pct(ratio(top1, len(g))):>7}")


def print_failures(rows):
    bad = [x for x in rows
           if (x["it"]["expect"] != OOS and not is_correct(x))
           or (x["it"]["expect"] == OOS and x["r"]["status"] == "answer")]
    print(f"\nMisses and wrong answers ({len(bad)}):")
    for x in bad:
        r, it = x["r"], x["it"]
        best = r["matched"]["id"] if r["matched"] else "-"
        print(f"  [{it['type']}] {it['q']!r}")
        print(f"      expected {it['expect']} | got status={r['status']}, "
              f"best={best}, conf={r['confidence']}")


def print_timing(rows):
    ms = sorted(x["ms"] for x in rows)
    p95 = ms[int(0.95 * (len(ms) - 1))]
    print(f"  Response time per query: mean {statistics.mean(ms):.1f} ms, "
          f"median {statistics.median(ms):.1f} ms, p95 {p95:.1f} ms, max {ms[-1]:.1f} ms")


def edge_cases(engine):
    print("\n== Edge cases (must not crash) ==")
    cases = ["", "   ", "???", "a", "!!!!!!", "x" * 500, "asdkjh qwezxc",
             "12345", "\U0001F600\U0001F600", "<script>alert(1)</script>"]
    for q in cases:
        try:
            r = engine.match(q)
            print(f"  {ascii(q[:30]):34} -> status={r['status']}, conf={r['confidence']}")
        except Exception as exc:                      # report, never hide
            print(f"  {ascii(q[:30]):34} -> CRASH: {exc!r}")


# ------------------------------------------------------------ experiments
def print_table(title, engines, items):
    print(f"\n{title}")
    print(f"  {'':34}{'top-1':>7}{'top-3':>7}{'prec.':>7}{'recall':>7}{'F1':>7}{'helpful':>8}{'oos rej.':>9}{'wrong':>6}")
    for label, engine in engines:
        m = metrics(run(engine, items))
        print(f"  {label:34}{pct(m['hit1']):>7}{pct(m['hit3']):>7}{pct(m['precision']):>7}"
              f"{pct(m['recall']):>7}{pct(m['f1']):>7}{pct(m['helpful']):>8}"
              f"{pct(m['oos_reject']):>9}{m['wrong_answers']:>6}")


def tune(items):
    """Threshold grid on the DEVELOPMENT set only."""
    engine = FAQEngine()
    cache = {it["q"]: engine._faq_scores(it["q"]) for it in items}
    engine._faq_scores = lambda q, context_id=None: cache[q]
    grid = []
    for high in [round(0.20 + 0.02 * i, 2) for i in range(16)]:
        for margin in [0.0, 0.02, 0.05, 0.08, 0.10]:
            engine.high, engine.low, engine.margin = high, LOW_THRESHOLD, margin
            grid.append((metrics(run(engine, items)), high, margin))
    print("\n== Threshold grid on the development set (precision must be at least 88%) ==")
    ok = [g for g in grid if g[0]["precision"] >= 0.88]
    for m, high, margin in sorted(ok, key=lambda g: -g[0]["f1"])[:6]:
        print(f"    high={high:.2f} margin={margin:.2f}  F1={pct(m['f1'])} "
              f"precision={pct(m['precision'])} recall={pct(m['recall'])}")
    print("  LOW threshold (at the chosen HIGH and MARGIN):")
    engine.high, engine.margin = HIGH_THRESHOLD, MIN_MARGIN
    for low in (0.13, 0.15, 0.17, 0.19, 0.21, 0.23):
        engine.low = low
        m = metrics(run(engine, items))
        print(f"    low={low:.2f}  helpful={pct(m['helpful'])}  out-of-scope rejected={pct(m['oos_reject'])}")


def report(title, engine, items):
    print(f"\n== {title} ==")
    check_eval_set(engine, items)
    rows = run(engine, items)
    print_summary("Current engine", metrics(rows))
    print_timing(rows)
    print("\nBy query type:")
    print_by_type(rows)
    print_failures(rows)


def main():
    dev, test = load_items(DEV_PATH), load_items(TEST_PATH)
    engine, baseline = FAQEngine(), BaselineEngine()
    print(f"Loaded {len(engine.faqs)} FAQs, {len(engine.owner)} phrasings")
    print(f"Thresholds: high={HIGH_THRESHOLD}, low={LOW_THRESHOLD}, margin={MIN_MARGIN}")
    engine.match("warm up")                      # first call loads NLTK data; don't time it

    versions = [("v1 baseline (TF-IDF only)", baseline), ("v2 hybrid (current)", engine)]
    if "--dev" not in sys.argv:
        report(f"FINAL TEST SET ({len(test)} queries)", engine, test)
        print_table("Old engine vs new engine, final test set:", versions, test)
    report(f"Development set ({len(dev)} queries)", engine, dev)
    print_table("Old engine vs new engine, development set:", versions, dev)

    print_table("Ablation, development set (what each part contributes):", [
        ("full engine", engine),
        ("without spelling correction", FAQEngine(spelling=False)),
        ("without word vectors", FAQEngine(semantics=False)),
        ("without classifier (retrieval only)", FAQEngine(classifier_weight=0.0)),
        ("classifier only", FAQEngine(classifier_weight=1.0)),
        ("stemming instead of lemmatization", FAQEngine(mode="stem")),
    ], dev)
    tune(dev)
    edge_cases(engine)


if __name__ == "__main__":
    main()
