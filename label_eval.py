#!/usr/bin/env python3
"""
label_eval.py — a small hand-labelled check of the ranking. Standard library only.

There are no relevance labels in the bundle, so this builds a blind sheet for a
person to label and then scores the ranker against those labels.

    python label_eval.py sample --candidates candidates.jsonl
        writes label_sheet.csv  (candidate_id, profile_text, label)  <- fill in label
        and    label_key.csv    (candidate_id, rank, score, stratum)  <- do not open

    python label_eval.py score
        joins the two and prints the agreement figures

The sheet is blind in two ways: rows are shuffled, and profile_text is built from
the raw record only (titles, role descriptions, skills, activity). It contains
none of the ranker's own output, so the labeller cannot be led by it.

Label scale: 3 = strong fit for the JD, 2 = good fit with a real gap,
1 = weak / adjacent, 0 = not a fit.
"""

from __future__ import annotations

import argparse
import csv
import math
import random

import rank as R

SEED = 20261114
# (name, first rank, last rank, how many to draw). Ranks are 1-based, pre-honeypot-gate.
STRATA = [
    ("top 100", 1, 100, 20),
    ("101-1,000", 101, 1000, 15),
    ("1,001-10,000", 1001, 10000, 15),
    ("below 10,000", 10001, None, 10),
]
SHEET, KEY = "label_sheet.csv", "label_key.csv"


def profile_text(c: dict) -> str:
    """Raw facts only, laid out for reading in a spreadsheet cell."""
    p = c.get("profile") or {}
    s = c.get("redrob_signals") or {}
    lines = [
        f"{p.get('current_title')} at {p.get('current_company')} "
        f"({p.get('current_industry')}), {p.get('years_of_experience')} yrs experience",
        f"Headline: {p.get('headline')}",
        "CAREER:",
    ]
    for h in c.get("career_history") or []:
        lines.append(
            f"- {h.get('title')}, {h.get('company')} ({h.get('industry')}), "
            f"{h.get('start_date')} to {h.get('end_date') or 'present'}, "
            f"{h.get('duration_months')} mo: {h.get('description')}"
        )
    lines.append("SKILLS (proficiency, months used, endorsements):")
    lines.append("; ".join(
        f"{k.get('name')} ({k.get('proficiency')}, {k.get('duration_months')}mo, {k.get('endorsements')})"
        for k in c.get("skills") or []
    ))
    lines.append("EDUCATION: " + "; ".join(
        f"{e.get('degree')} {e.get('field_of_study')}, {e.get('institution')} "
        f"({e.get('start_year')}-{e.get('end_year')})"
        for e in c.get("education") or []
    ))
    lines.append("CERTIFICATIONS: " + "; ".join(
        f"{x.get('name')} ({x.get('year')})" for x in c.get("certifications") or []
    ))
    lines.append(
        f"ACTIVITY: last active {s.get('last_active_date')}, "
        f"recruiter response rate {s.get('recruiter_response_rate')}, "
        f"open to work {s.get('open_to_work_flag')}"
    )
    return "\n".join(lines)


def sample(path: str, seed: int = SEED) -> None:
    records = R.load_candidates(path)
    ref_date = R.compute_ref_date(records)
    scored = sorted(
        ((round(R.score_candidate(c, ref_date), R.SCORE_DECIMALS), c["candidate_id"], c) for c in records),
        key=lambda t: (-t[0], t[1]),
    )
    rng = random.Random(seed)
    picked = []
    for name, lo, hi, n in STRATA:
        ranks = range(lo, (hi or len(scored)) + 1)
        for r in sorted(rng.sample(ranks, min(n, len(ranks)))):
            score, cid, c = scored[r - 1]
            picked.append((cid, r, score, name, c))
    rng.shuffle(picked)

    with open(SHEET, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["candidate_id", "profile_text", "label"])
        for cid, _, _, _, c in picked:
            w.writerow([cid, profile_text(c), ""])
    with open(KEY, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["candidate_id", "rank", "score", "stratum"])
        for cid, r, score, name, _ in picked:
            w.writerow([cid, r, f"{score:.{R.SCORE_DECIMALS}f}", name])
    print(f"Wrote {len(picked)} rows -> {SHEET} (label this) and {KEY} (keep closed until done)")


def read_csv(path: str) -> list[dict]:
    with open(path, "rb") as f:
        if f.read(2) == b"PK":
            raise SystemExit(f"{path} is a spreadsheet document, not a CSV. Export it as CSV first.")
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    # Numbers exports put the table name on a line of its own above the header.
    while rows and "candidate_id" not in rows[0]:
        rows.pop(0)
    if not rows:
        raise SystemExit(f"{path} has no candidate_id header row.")
    return [dict(zip(rows[0], r)) for r in rows[1:]]


def avg_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x: list[float], y: list[float]) -> float:
    rx, ry = avg_ranks(x), avg_ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def dcg(labels: list[int]) -> float:
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(labels))


def score(sheet: str, key: str) -> None:
    labels = {r["candidate_id"]: r["label"].strip() for r in read_csv(sheet)}
    rows = []
    for k in read_csv(key):
        lab = labels.get(k["candidate_id"], "")
        if lab in ("0", "1", "2", "3"):
            rows.append((int(k["rank"]), float(k["score"]), k.get("stratum") or "all", int(lab)))
    if not rows:
        raise SystemExit("No labelled rows found (label must be 0, 1, 2 or 3).")
    rows.sort()

    print(f"Labelled rows: {len(rows)}\n")
    print("| Stratum (ranker's rank) | n | mean label | labelled fit (>=2) |")
    print("|---|---|---|---|")
    for name in dict.fromkeys(r[2] for r in rows):
        labs = [r[3] for r in rows if r[2] == name]
        fit = sum(1 for g in labs if g >= 2)
        print(f"| {name} | {len(labs)} | {sum(labs) / len(labs):.2f} | {fit}/{len(labs)} |")

    by_rank = [r[3] for r in rows]
    ideal = dcg(sorted(by_rank, reverse=True))
    print(f"\nSpearman (score vs label): {spearman([r[1] for r in rows], [float(g) for g in by_rank]):.3f}")
    print(f"NDCG over the sample, in ranker order: {dcg(by_rank) / ideal if ideal else float('nan'):.3f}")
    print("These are figures for this sample and one labeller, not the hidden leaderboard score.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--in", "--candidates", dest="inp", default="candidates.jsonl")
    s.add_argument("--seed", type=int, default=SEED, help="draw a different sample")
    sc = sub.add_parser("score")
    sc.add_argument("--sheet", default=SHEET)
    sc.add_argument("--key", default=KEY)
    args = ap.parse_args()
    if args.cmd == "sample":
        sample(args.inp, args.seed)
    else:
        score(args.sheet, args.key)


if __name__ == "__main__":
    main()
