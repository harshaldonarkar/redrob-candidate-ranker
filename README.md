# Redrob Candidate Ranker

Ranks the top 100 candidates from `candidates.jsonl` for the **Senior AI Engineer —
Founding Team** job description (NLP/IR/retrieval, product-company, 5–9 yrs).

## Reproduce the submission

The ranking step uses the **Python 3 standard library only** — no dependencies, CPU-only,
no network.

```bash
# place the released candidates.jsonl in the repo root first (it is gitignored: 487 MB)
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
python validate_submission.py submission.csv          # format check
```

`--in` is accepted as an alias for `--candidates`. On the full 100K pool the run takes
**~26 s** and peaks at **~1.8 GB RAM** (well inside the 5 min / 16 GB budget).
Output is **deterministic** — the same input produces a byte-identical CSV.

> **Data note:** `candidates.jsonl` is not committed (it exceeds GitHub's 100 MB limit).
> Drop the released file into the repo root before running.

## Sandbox: self-contained Docker recipe

Satisfies the spec's §10.5 sandbox requirement without a hosted account. The image is
just Python + the scripts (the ranker has no third-party dependencies); it **builds and
runs unmodified**.

```bash
# 1. Build
docker build -t redrob-ranker .

# 2. Quick <=100-row sample run (the spec's sandbox check). Make a sample without
#    committing any data, mount the current dir, rank it:
head -100 candidates.jsonl > sample.jsonl
docker run --rm -v "$PWD:/data" redrob-ranker \
    --candidates /data/sample.jsonl --out /data/submission.csv

# 3. Full 100K pool (same image)
docker run --rm -v "$PWD:/data" redrob-ranker \
    --candidates /data/candidates.jsonl --out /data/submission.csv

# 4. Validate the output (same image, different entrypoint).
#    NOTE: validate_submission.py requires exactly 100 rows, so validate the FULL
#    run (step 3). A <=100-row sample legitimately yields fewer than 100 ranked rows.
docker run --rm -v "$PWD:/data" --entrypoint python redrob-ranker \
    validate_submission.py /data/submission.csv
```

The mounted `/data` directory must contain the input JSONL; the ranked CSV is written
back to it. Runs CPU-only, no network, well within the 5 min / 16 GB budget.

## Approach (unsupervised, hand-encoded)

There are no relevance labels in the data — the ground-truth tiers sit with the graders.
`rank.py` is therefore **not a trained model**; it is a deliberate encoding of the JD's
definition of fit, validated by inspecting the ranking. Each candidate gets a score:

```
score = ( 0.40·career + 0.22·role + 0.16·ai + 0.14·exp + 0.08·behavioral )
        × hard_negative_gates
```

**Positive signals** (normalized to [0,1], blended additively so each weight is tunable):

| Signal | Wt | What it reads |
|---|----|---|
| **career-history relevance** | 0.40 | real IR/recsys/ranking/NLP work in `career_history[].description`, scaled by build-vs-mention language + eval rigor, recency-decayed, half-life aggregated. Saturating `x/(x+13)` normalization. The JD's decisive, hard-to-game signal. |
| **role-relevance tier** | 0.22 | `current_title` → core / adjacent / off-target (CV/speech/robotics titles → off-target). |
| **AI skill depth** | 0.16 | proficiency × years-used over **endorsed-and-used** skills only (not keyword count). Saturating `x/(x+7)` — the gameable axis, so down-weighted + corroborated. |
| **experience band** | 0.14 | soft preference flat across 5–9 yrs, gentle falloff outside (not a hard cut). |
| **behavioral** | 0.08 | recency + recruiter response + open-to-work. A missing or `-1` response rate → neutral 0.44, not 0; a missing last-active date gives recency 0. |

**Hard-negative gates** (multiplicative, applied *outside* the additive blend so strong
positives can't average them away; they stack):

| Gate | × | Fires on |
|---|----|---|
| keyword-stuffer | 0.05 | non-technical title + dense AI keywords + no corroborated depth + no career evidence |
| services-only | 0.10 | every role at a services firm / "IT Services" (any product stint exempts) |
| CV/speech-primary | 0.05 | vision/speech terms present **and** no IR/NLP evidence anywhere |
| recent-LLM-only | 0.25 | technical title, only <12-mo LLM-era skill tags, no classic ML (JD hedges → softer) |

*pure-research-only is intentionally not gated: tightened to academic-lab markers it
matches 0 candidates in this job-platform pool; the loose version false-positived real
product engineers.*

## Pipeline

```
load → compute features → score → sort (score desc, candidate_id asc)
     → honeypot end-gate over the top ranks → top 100 → reasoning → CSV
```

The **honeypot gate** runs high-precision impossibility checks (experience vs. history,
career/education date integrity, expert-skills-with-zero-duration, future-dated
certifications) on the top of the
ranking and drops any impossible profile before taking 100. Current run: **0 honeypots,
0 gated candidates in the top 100** (nearest gated candidate sits 0.61 below the cutoff).

The **reasoning column** is generated per-candidate from the matched features (role tier,
years, the quoted relevant career line, endorsed skills, honest concerns) — deterministic,
no LLM, every claim grounded in the candidate's record.

## Validation and limitations

There are no ground-truth relevance labels in the bundle, and the hidden score
(NDCG@10 / NDCG@50 / MAP / P@10) is computed by the organizers after close. So
ranking quality is **not measured** here. What follows is what was checked and what
was not.

**What was checked** (full 100K pool, `REF_DATE = 2026-05-27`):

- **Format:** `validate_submission.py` passes on the output.
- **Determinism:** repeated runs produce a byte-identical CSV (compared by SHA-256).
- **Honeypot gate:** the impossibility checks flag 89 profiles in the pool, in four
  families: stated experience that the career history cannot support (25), a single
  tenure longer than the whole stated career (20), three or more "expert" skills with
  zero months of use (21), and a certification dated 2030 (23). One flagged profile
  scores into the top 150 (rank 112 before gating) and is dropped; none are in the
  final top 100, and 10 are in the top 1,000.
- **Hard-negative gates:** they fire on 22 (keyword-stuffer), 9,745 (services-only),
  54 (CV/speech-primary) and 262 (recent-LLM-only) candidates. No gated candidate is
  in the top 100: the best gated score is 0.117 against a rank-100 score of 0.731.
- **Inspection:** `candidate.ipynb` lists the keyword-stuffer candidates and the
  honeypot-flagged profiles, including 15 impossible profiles that otherwise look like
  strong AI fits, and has a helper for reading any full record. The notebook does not
  record a review of the final top ranks or of the services-only, CV/speech-primary
  and recent-LLM-only gate hits.
- **Unit tests:** `python -m unittest test_rank -v` runs 11 standard-library tests on
  synthetic candidates (keyword-stuffer gets the ×0.05 gate, services-only gets ×0.10,
  honeypot checks fire, `-1` sentinels stay neutral, two runs are byte-identical).
  They run on every push via GitHub Actions.

**Sensitivity** (`python sensitivity.py`, full pool). Each weight and each saturation
constant is changed by ±20%, and each gate is switched off, one at a time. The table
counts how many of the baseline top 10, top 100 and top 1,000 survive. This measures
stability, not accuracy.

| Variant | Top 10 kept | Top 100 kept | Top 1,000 kept |
|---|---|---|---|
| career weight −20% / +20% | 9 / 10 | 96 / 98 | 989 / 983 |
| role weight −20% / +20% | 10 / 10 | 99 / 99 | 985 / 993 |
| ai weight −20% / +20% | 9 / 10 | 97 / 97 | 989 / 986 |
| exp weight −20% / +20% | 9 / 10 | 99 / 99 | 993 / 998 |
| behavioral weight −20% / +20% | 10 / 9 | 100 / 98 | 986 / 992 |
| career saturation K −20% / +20% | 9 / 10 | 100 / 99 | 985 / 995 |
| ai saturation K −20% / +20% | 9 / 10 | 100 / 99 | 1000 / 998 |
| keyword-stuffer gate off | 10 | 100 | 1000 |
| services-only gate off | 10 | 100 | 974 |
| CV/speech-primary gate off | 10 | 100 | 984 |
| recent-LLM-only gate off | 10 | 100 | 997 |
| all four gates off | 10 | 100 | 957 |
| honeypot gate off | 10 | 100 | 990 |

Rank 1 is the same candidate in every variant. Two readings:

- **The top 100 is stable to the hand-set numbers.** A ±20% change to any one weight
  or saturation constant moves at most 4 of 100 candidates.
- **The gates do not decide the submitted top 100.** Switching any or all of them off
  leaves it unchanged, because the positive signals already keep those candidates out
  (a keyword-stuffer has an off-target title and no career evidence; services roles
  count at 0.3× inside the career signal). The gates act further down: with all four
  off, 43 of the top 1,000 change, mostly through the services-only gate (26). The
  keyword-stuffer gate changes nothing even in the top 1,000.

**What could not be measured:**

- NDCG, MAP and precision, or any other accuracy figure, since there are no labels.
- Honeypot recall. The organizers describe about 80 honeypots and the detector flags
  89, which is consistent but proves nothing without labels: some flags may be
  ordinary data noise and some honeypots may use a pattern not checked for. Other
  inconsistencies were tried and rejected as noise because they hit thousands of
  profiles (salary minimum above maximum: 18,865; signup after last activity: 7,496).
- False-positive rates of the gates beyond manual spot checks. The services-only gate
  is the coarsest: it covers 9.7% of the pool on company name and industry alone.

**Limitations:**

- **Hand-tuned weights.** The five weights, the gate multipliers and the saturation
  constants were set by judgment and inspection, not fitted. The sensitivity check
  above covers the weights, saturation constants and gate on/off, not the gate
  thresholds or the term lists.
- **Keyword and regex matching.** Career relevance comes from fixed term lists. Work
  described in other words is under-credited, and a description that uses the right
  terms without the substance is over-credited. There are no embeddings or semantic
  matching.
- **English only.** The patterns assume English titles and descriptions.
- **No learned component.** Nothing is trained, so the ranker cannot pick up signals
  that were not written into it by hand.
- **Tuned to one job description.** The term lists, title tiers and the services-firm
  list are specific to this role and this candidate pool.

## Files

| File | What |
|---|---|
| `rank.py` | the ranker (stdlib only) |
| `sensitivity.py` | weight / saturation-constant ±20% and gate-off sweep (stdlib only) |
| `label_eval.py` | builds a blind 60-candidate labelling sheet and scores the ranker against the labels (stdlib only) |
| `test_rank.py` | unit tests on synthetic candidates (stdlib `unittest`) |
| `validate_submission.py` | format validator (organizer-provided) |
| `candidate.ipynb` | EDA notebook (distributions, sentinel handling, honeypot design) |
| `candidate_schema.json` | candidate record schema (reference) |
| `requirements.txt` | ranker deps (none) |
| `requirements-eda.txt` | EDA-notebook deps (pandas/numpy/matplotlib) |
| `submission_metadata.yaml` | submission metadata mirroring the portal |

## Determinism & compute

Time-based math is anchored to a data-derived `REF_DATE` (max `last_active_date`), never
the wall clock. Sort ties break on `candidate_id`. Two runs produce byte-identical output.
Verified: ~26 s, ~1.8 GB, CPU-only, no network on the full 100K pool.
