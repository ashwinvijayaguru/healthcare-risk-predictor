# Deploying: Vercel frontend + container API

The React app goes on Vercel. The Python API goes on a container host, because it
imports numpy, pandas, scikit-learn, LightGBM and SHAP and loads two model
bundles — roughly 400–500 MB resident and several seconds to import cold.

Vercel *can* now run this (the Python bundle limit is 500 MB, or 5 GB with
Fluid compute's large-functions beta), but every cold invocation would pay that
import cost, and there is no persistent filesystem for SQLite. The split keeps
the demo responsive and reuses the Dockerfile that already exists.

```
browser ──▶ Vercel (static SPA)
               │  /api/* rewritten, same origin, so no CORS
               ▼
          container host (FastAPI + model)  ──▶ OpenAI (patient summaries)
```

---

## Before you start

You run these commands — they need your own credentials, which this session
does not have.

Two decisions are already made in the committed config:

- **Models are trained during the image build.** The build needs network access
  and takes 3–5 minutes. Fine for a demo; for anything real, pull a pinned model
  from a registry instead.
- **The database is ephemeral SQLite.** Stored assessments reset on redeploy.
  To keep them, set `SURISK_DATABASE_URL` to a managed Postgres URL
  (`postgresql+psycopg://…`); the schema is in `db/schema.sql`.

---

## Step 1 — Deploy the API container

Pick one. All three build the repo's `Dockerfile` unchanged.

**Memory is the thing that bites.** One worker needs ~1 GB. A 512 MB instance
will OOM-loop on startup, and the logs make it look like a crash rather than a
memory limit. Give it 2 GB.

### Google Cloud Run

```bash
gcloud run deploy superutilizer-api \
  --source . \
  --region us-west1 \
  --memory 2Gi \
  --cpu 1 \
  --timeout 120 \
  --min-instances 1 \
  --allow-unauthenticated \
  --set-env-vars "SURISK_ENVIRONMENT=production,SURISK_DEFAULT_PROFILE=public_clinical"
```

`--min-instances 1` costs roughly $15–25/month and is the difference between an
instant demo and a 15–30 second wait on the first click, because the container
has to import the whole ML stack before it can answer. For a client demo, pay it.
Set it to 0 only while nobody is watching.

### Render

New → Web Service → connect the repo → Docker runtime. Choose an instance with
**at least 2 GB** (the free and Starter tiers are too small). Render injects
`PORT`, which the Dockerfile now honours.

### Railway

`railway up` from the repo root; set the service memory to 2 GB in settings.

### Set the API's environment variables

On the **API host**, not on Vercel:

| Variable | Value |
|---|---|
| `SURISK_OPENAI_API_KEY` | your OpenAI key |
| `SURISK_OPENAI_MODEL` | `gpt-4o-mini` (default) |
| `SURISK_DEFAULT_PROFILE` | `public_clinical` (real UCI data) or `full` (synthetic) |
| `SURISK_DATABASE_URL` | only if you want persistence |

> **The OpenAI key belongs only here.** It is read server-side by
> `api/narrative.py`. Never put it in the Vercel project, and never name it with
> a `VITE_` prefix anywhere — Vite inlines every `VITE_*` variable into the
> JavaScript bundle, so the key would ship to every visitor's browser in
> plain text. Without a key the app still works; summaries fall back to the
> deterministic template.

Confirm the API is up:

```bash
curl -s https://YOUR-API-HOST/api/v1/health
# {"status":"ok","model_loaded":true,"database":true,
#  "narrative_provider":"openai:gpt-4o-mini","version":"1.2.0"}
```

If `narrative_provider` still says `template`, the key did not reach the process.

---

## Step 2 — Point the frontend at it

Edit one line in `web/vercel.json` and replace `API_HOST` with the host from
step 1 (no scheme duplication, no trailing slash):

```json
"destination": "https://superutilizer-api-xxxx.a.run.app/api/:path*"
```

The rewrite means the browser only ever talks to your Vercel domain, so there is
no CORS to configure and preview deployments work without whitelisting their
generated URLs.

---

## Step 3 — Deploy to Vercel

```bash
npm i -g vercel
cd web
vercel        # first run: link the project
vercel --prod
```

Or connect the Git repo in the Vercel dashboard and set **Root Directory** to
`web`. Vercel auto-detects Vite; `web/vercel.json` supplies the rewrite,
security headers and `noindex`.

Leave the Vercel project's environment variables empty. The frontend needs none.

---

## Step 4 — Verify

```bash
curl -s https://YOUR-SITE.vercel.app/api/v1/health     # proxied through Vercel
curl -s https://YOUR-SITE.vercel.app/api/v1/model | python3 -m json.tool | head -20
```

Then open the site and score the "Complex, long stay" preset. You should see a
risk band, SHAP drivers, red flags, and "11 checks could not be run" — which is
the public model honestly reporting the social rules it has no data for.

---

## What is deliberately not here

The deployment is **public and ungated**, as chosen. Mitigations in place:

- A banner states, before anything else, that this is a demonstration, is not
  clinically validated, and that real patient information must not be entered.
- `robots.txt` and an `X-Robots-Tag` header keep it out of search results.
- The schema has nowhere to store PHI, so a visitor who ignores the banner still
  cannot create a record with a name, DOB or MRN in it.

If you later want it closed off, Vercel's Deployment Protection (Pro plan) adds
a shared password over the whole site in two clicks and needs no code change.

## Troubleshooting

| Symptom | Cause |
|---|---|
| Container restarts repeatedly, no clear error | Out of memory. Raise to 2 GB. |
| `/api/*` returns Vercel's 404 page | `API_HOST` still a placeholder in `web/vercel.json`. |
| Health shows `narrative_provider: template` | The OpenAI key is not set on the API host. |
| First request takes 20+ seconds, later ones are fast | Cold start. Set `--min-instances 1`. |
| Health shows `model_loaded: false` | The training stage failed during the image build — check build logs for the UCI download. |
| Build fails fetching the dataset | The UCI file comes from a GitHub mirror. If it moved: commit `data/raw/diabetic_data.csv`, drop the ingest step from the Dockerfile, **and remove `data/` from `.dockerignore`** — otherwise the committed file is stripped from the build context and the build fails the same way. |
