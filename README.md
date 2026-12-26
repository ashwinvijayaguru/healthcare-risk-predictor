# Healthcare Risk Predictor

Predicts whether a patient is likely to become a high healthcare utilizer in the
next 6–12 months, explains why in terms a care manager can act on, and writes a
summary the patient can actually read.

Ships **two trained models**: one on a real public hospital dataset, one on a
synthetic cohort. **No PHI anywhere in this repository**, structurally rather
than by policy. Patient summaries are written by **OpenAI**, with a
deterministic template fallback.

```bash
pip install -r requirements.txt
make train-all                       # both models (~3 min; downloads the UCI file)
cd web && npm install && npm run build && cd ..
uvicorn api.main:app --port 8000     # → http://localhost:8000
```

## What it does

| | |
|---|---|
| **Output** | Calibrated probability + risk tier, Shapley attribution, clinical red flags, patient-facing summary |
| **Model** | Isotonic-calibrated classifier, selected between LightGBM and logistic regression by paired bootstrap |
| **Narrative** | OpenAI (`gpt-4o-mini` by default) → validated → deterministic template fallback |
| **Latency** | 36–42 ms warm, end to end (template narrator) |

### The two models

| | `public_clinical` (default) | `full` |
|---|---|---|
| **Data** | **Real.** UCI Diabetes 130-US Hospitals, 101,766 encounters | Synthetic, calibrated to published statistics |
| **Features** | 28 clinical / utilisation / medication | 36, **including social drivers** |
| **Social determinants** | **None — the dataset has none** | Yes |
| **Holdout AUROC** | **0.618** | 0.883 |
| **Recall @ top 5%** | 8.3% | 46.7% |
| **Selected estimator** | LightGBM | Logistic regression |

That AUROC gap is the most useful thing in this repository. 0.883 is what a
generator scores against its own assumptions; **0.618 is what real hospital data
supports**, and it matches the published literature for this dataset (0.64–0.70).
Quote the real number to a client.

## Documentation

| Document | Covers |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | System design and the five decisions behind it |
| [`docs/MODEL_CARD_PUBLIC.md`](docs/MODEL_CARD_PUBLIC.md) | **Real-data model** — performance, the leak found and fixed, limits |
| [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) | Synthetic model — performance, calibration, subgroups |
| [`docs/DATASETS.md`](docs/DATASETS.md) | What trained it, what to swap in, the PHI position |
| [`docs/DEPLOY_VERCEL.md`](docs/DEPLOY_VERCEL.md) | **Deploying** — Vercel frontend + container API, step by step |
| [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) | Running it locally, and the production checklist |
| [`db/schema.sql`](db/schema.sql) | Canonical PostgreSQL DDL with views |

## Project structure

```
superutilizer/
├── ml/                          Training — offline, never in the request path
│   ├── config.py                Feature contract, label definition, risk tiers.
│   │                            Single source of truth; everything imports it.
│   ├── generate_cohort.py       PHI-free cohort calibrated to published statistics
│   ├── features.py              The ONE feature builder, shared by training and serving
│   ├── train.py                 Candidate selection, calibration, evaluation, bundling
│   ├── explain.py               Shapley attribution + 13 model-independent red-flag rules
│   └── ingest/                  Adapters for real public datasets
│       ├── uci_diabetes.py      **USED** — real 101,766-encounter hospital dataset
│       ├── cms_desynpuf.py      CMS synthetic Medicare claims (untested)
│       ├── meps.py              MEPS — individual-level SDOH (untested)
│       └── sdoh_ahrq.py         AHRQ area-level social measures (untested)
│
├── api/                         Serving
│   ├── main.py                  App, middleware, rate limiting, SPA mount
│   ├── config.py                Environment-driven settings
│   ├── schemas.py               Pydantic contracts + import-time drift assertion
│   ├── scoring.py               Model bundle, prediction, clinician summary
│   ├── narrative.py             Patient summary: OpenAI → validated → template fallback
│   ├── models_orm.py            SQLAlchemy models (no PHI columns exist)
│   ├── db.py                    Engine, sessions, SQLite pragmas
│   └── routers/
│       ├── assessments.py       POST /assessments, GET /assessments[/{id}]
│       └── meta.py              /health, /model, /metrics, /form-schema
│
├── web/                         React 18 + TypeScript (Vite)
│   └── src/
│       ├── App.tsx              Layout and state
│       ├── styles.css           Design tokens and components
│       ├── components/
│       │   ├── IntakeForm.tsx   Rendered from the server's form schema
│       │   ├── RiskBand.tsx     Continuous band with tier cut points as ticks
│       │   ├── DotMatrix.tsx    100 squares — frequency, not just a percentage
│       │   ├── Attribution.tsx  Driver bars + clinical/social split
│       │   ├── RedFlags.tsx     Severity-ranked, with the action to take
│       │   └── PatientLetter.tsx  Serif, warmer stock — a letter, not a chart
│       └── lib/                 API client, types, demo presets
│
├── db/schema.sql                PostgreSQL DDL, constraints, triggers, views
├── tests/test_system.py         32 tests
├── docs/                        Architecture, model card, datasets, deployment
├── Dockerfile                   3 stages: SPA build → training → slim runtime
└── docker-compose.yml           API + PostgreSQL
```

## API

```
GET  /api/v1/health          liveness, model status, narrative provider
GET  /api/v1/model           version, tier cuts, holdout metrics
GET  /api/v1/metrics         full evaluation report incl. subgroups
GET  /api/v1/form-schema     field definitions — the UI renders from this
POST /api/v1/assessments     score a member
GET  /api/v1/assessments     list, filterable by member or tier
GET  /api/v1/assessments/id  full stored assessment
```

Interactive docs at `/docs`.

## Design decisions worth knowing before you read the code

**Red flags never consult the model score.** Thirteen deterministic clinical
rules run against the raw record. A low score cannot suppress a safety signal,
because models drift and are sometimes just wrong.

**The template narrator is the floor, not a stub.** If the OpenAI key is missing,
the call times out, returns a truncated response, or fails validation, the
patient still gets a complete correct summary. A patient-facing health feature
that can go blank because a third-party API had a bad minute is not a production
feature. The model only ever receives computed facts — never the raw record.

**A model that cannot see something says so.** The public model has no social
data, so eleven of the thirteen red-flag rules cannot run. They are reported as
`rules_not_assessed`, never as "clear". "We checked and it is fine" and "nobody
asked" are different answers, and conflating them is how a tool quietly tells a
care manager a patient is safe.

**Probabilities are bounded to what the data supports.** Isotonic calibration
saturates; an early build returned 100% risk and told a patient "about 100 out of
100 people need urgent hospital care." Bounds are now derived from observed event
rates in the calibration tails.

**The model-selection prediction was tested and held.** On the synthetic cohort
LightGBM lost to logistic regression (paired bootstrap −0.004, CI spanning zero),
and the earlier model card predicted the booster would win on real claims data.
It does: on the UCI dataset the harness selects LightGBM, with no code change.

**The database has nowhere to put PHI.** No name, DOB, MRN, phone, email or
address column exists; ages above 89 are capped; a test walks every column in the
metadata and fails if one is named after an identifier.

## Tests

```bash
pytest tests/ -v     # 44 passing
```

The ones that matter most: training/serving skew (per profile), profile
isolation (no social feature can reach the public model), the label-leak guard,
probability bounds, red-flag independence, and the structural PHI assertion.

## Status

This is a demo build, complete and working end to end, but not clinically
validated. `docs/DEPLOYMENT.md` has the production checklist — the short version
is that it needs real authentication, a real dataset, and clinical sign-off on
the rules before it goes anywhere near a patient.
