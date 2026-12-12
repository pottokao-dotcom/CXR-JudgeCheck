#!/usr/bin/env python3
"""Score blind_judge.py answers against the radiologist boxes (CPU, standard library).

Pass criteria, written down on 2026-12-10 before any result was seen, evaluated on
held-out halves: sensitivity >= 0.70 AND false-alarm rate on normal films <= 0.10
AND AUROC >= 0.90 AND (for findings with a side) side correct >= 0.90.
"""
import argparse, collections, json, os, random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # repository root
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--answers", default="answers.jsonl")
ap.add_argument("--exam", default=os.path.join(ROOT, "exam", "exam.jsonl"))
a = ap.parse_args()

ex = {r["id"]: r for r in map(json.loads, open(a.exam))}
A = collections.defaultdict(dict); lead = collections.defaultdict(list)
for l in open(a.answers):
    r = json.loads(l); k = r["key"]
    if k[0] == "lead": lead[k[2]].append(r["score"])
    elif k[0] == "exam": A[(k[0], k[1], k[2], k[3])][(k[4], k[5])] = r["p"]


def mean(d): return {k: sum(p[k] for p in d.values()) / len(d) for k in next(iter(d.values()))}
def auc(a, b): return sum((x > y) + .5 * (x == y) for x in a for y in b) / (len(a) * len(b))


if lead:
    print("Leading-prompt control (normal films, old prompt that names the target):",
          {k: {"scored_4_or_more": sum((s or 0) >= 4 for s in v), "n": len(v)} for k, v in lead.items()})
for size in sorted({k[3] for k in A}, key=int):
    for f in ("effusion", "pneumothorax", "cardiomegaly", "nodule"):
        # only image/finding pairs with all three askings; score = mean over askings
        S = {i: mean(A[("exam", i, f, size)]) for i in ex if len(A.get(("exam", i, f, size), {})) == 3}
        pos = sorted(i for i in S if f in ex[i]["boxed"]); neg = sorted(i for i in S if ex[i]["labels"] == "No Finding")
        if not pos or not neg: continue
        pr = lambda i: 1 - S[i]["none"]
        # split into two halves; threshold = 95th percentile of normals in one half, tested on the other
        rng = random.Random(1); rng.shuffle(pos); rng.shuffle(neg); H = [(pos[::2], neg[::2]), (pos[1::2], neg[1::2])]
        tp = fp = 0
        for x, y in ((0, 1), (1, 0)):
            n = sorted(map(pr, H[x][1])); th = n[min(len(n) - 1, int(.95 * len(n)))]
            tp += sum(pr(i) > th for i in H[y][0]); fp += sum(pr(i) > th for i in H[y][1])
        n = sorted(map(pr, neg)); th = n[min(len(n) - 1, int(.95 * len(n)))]  # full-set threshold, for later use
        sd = [i for i in pos if ex[i]["boxed"][f] in ("left", "right") and pr(i) > th]
        so = sum((S[i]["left"] > S[i]["right"]) == (ex[i]["boxed"][f] == "left") for i in sd)
        raw = sum(max(S[i], key=S[i].get) != "none" for i in pos)
        au = auc(list(map(pr, pos)), list(map(pr, neg))); sens = tp / len(pos); fa = fp / len(neg); sa = so / len(sd) if sd else None
        ok = au >= .9 and sens >= .7 and fa <= .1 and (f == "cardiomegaly" or (sa or 0) >= .9)
        print(f"{size} {f}: caught {tp}/{len(pos)} false_alarm {fp}/{len(neg)} side_correct {so}/{len(sd)} "
              f"AUROC {au:.3f} top_choice_positive {raw}/{len(pos)} threshold {th:.4f} -> {'PASS' if ok else 'NOT_ALLOWED_TO_JUDGE'}")
