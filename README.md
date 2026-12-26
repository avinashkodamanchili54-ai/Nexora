# Krishi Sakhi AI

**A voice assistant for Indian farmers. They can call it from any keypad phone, or use it on the web.**

A farmer asks a question in their own language and hears a clear answer about their crop, weather, field or medicine. When Krishi Sakhi is not sure, it says so and passes the farmer to a real expert.

- **No smartphone needed.** An ordinary phone call is enough.
- **5 languages** on the web: Telugu, Hindi, Tamil, Kannada and English. The phone line speaks Telugu, Hindi and English.
- **Free for the farmer, always.** We take no commission on any pesticide or fertiliser sale.

Built by team Nexora for Avishkaar Season 4. It is a working prototype, not yet tested with real farmers in the field.

## Contents

[What it does](#what-it-does) · [How it works](#how-it-works) · [Safety](#safety) · [Results](#results) · [Run it](#run-it) · [Phone calls](#phone-calls) · [Project map](#project-map) · [Business model](#business-model) · [Limits](#limits) · [Documents](#documents)

## What it does

| Feature | Phone | Web |
|---|:---:|:---:|
| Ask anything about farming and hear the answer | ✓ | ✓ |
| Weather for the farmer's own land | ✓ | ✓ |
| Approved medicine and dose, from the national pesticide register | ✓ | ✓ |
| Register a farm by village and survey number | ✓ | ✓ |
| Field greenness and moisture from satellite | ✓ | ✓ |
| **Spray diary**, with a warning when a medicine may get the crop refused for export | ✓ | ✓ |
| **Sell crop waste**: list it, hear offers, accept a price | ✓ | ✓ |
| Send a problem to an expert and hear the reply by case number | ✓ | ✓ |
| Leaf photo diagnosis | | ✓ |
| Nearest Krishi Vigyan Kendra (KVK) | ✓ | ✓ |
| Control the app by voice | | ✓ |
| Buyer page: farmers' spray records, crop waste offers | | ✓ |

### Crop waste into cash

1. The farmer lists straw, stalks or husk, free.
2. Buyers see the crop, amount and village, but not the farmer's name or number.
3. A buyer offers a price for a tonne. The farmer says yes or no.
4. The buyer weighs the load and pays the farmer directly, in full.
5. The buyer owes us 5% on top. The app works it out, but moves no money.

## How it works

```mermaid
flowchart LR
    P["Farmer's phone"] --> X["Exotel phone line"] --> PS["Phone server :8100"]
    W["Web app (React)"] --> MS["Main server :8000"]
    PS --> A["Agent and its tools"]
    MS --> A
    MS --> V["Leaf photo models"]
    A --> K[("Farming guide\n38,838 passages")]
    A --> D[("PostgreSQL\n(Supabase)")]
    A --> O["Weather and satellite data"]
    A --> C{"Safety check"}
    C --> R["Spoken answer"]
```

The agent is plain Python, with no LangChain or LangGraph. The AI model chooses a tool and words the answer. **Code decides what may be said:** doses, sums, warnings, prices and anything saved come from code, not from the model.

| Part | Built with |
|---|---|
| Web app | React 19, Vite, Leaflet maps, i18next |
| Servers | Python 3.11, FastAPI |
| AI on the phone | Sarvam: speech to text, and the answers |
| AI on the web | Google Gemini first, Sarvam as backup |
| Voice | edge-tts |
| Phone line | Exotel |
| Leaf models | ConvNeXt-Tiny for paddy; two models that must agree for other crops |
| Farming guide | SQLite, `sqlite-vec` and keyword search, `multilingual-e5-small` |
| Database | PostgreSQL on Supabase |
| Weather and satellite | Open-Meteo, NASA POWER, Sentinel-2, Landsat |

## Safety

- **Medicine doses** are quoted from the CIB&RC register, never written by the AI from memory.
- **Poisoning or self-harm** gets a fixed emergency reply. The AI does not write it.
- **Nothing is saved** until the farmer hears it read back and says yes.
- **Poor photos** are sent back for a retake instead of guessed at.
- **Not sure?** The farmer gets the Kisan Call Centre number, 1800-180-1551, or an expert.

## Results

| What we measured | Result |
|---|---|
| Paddy leaf disease | 95.3% correct on 602 test photos, with near-copies removed |
| Other crops, when both models agree and are at least 70% sure | 78% correct. This covers 45% of field photos; the rest are marked low confidence |
| Satellite greenness against Landsat | 0.950 correlation, 631 image pairs, 20 places |

**What we tested and chose not to offer:** a rice yield forecast. A simple 3-year average did as well as our models, so we did not ship one. [Details](docs/CROP_YIELD_MODEL.md)

## Run it

You need Python 3.11, Node.js, `ffmpeg` and a PostgreSQL database (a free Supabase project works).

**1. Install**

```bash
git clone https://github.com/avinashkodamanchili54-ai/Nexora.git
cd Nexora
python3.11 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
cp backend/.env.example backend/.env
cd frontend && npm install
```

**2. Add your keys** in `backend/.env`. The file explains each one. Never commit it.

**3. Create the tables.** Run the files in `backend/db/` in number order, in the Supabase SQL editor.

**4. Build the farming guide.** It is too large for GitHub. See [KNOWLEDGE_BASE.md](docs/KNOWLEDGE_BASE.md). Some trained leaf models are also not in the repo.

**5. Start the main server**

```bash
cd backend && ../.venv/bin/python -m uvicorn app.main:app --port 8000
```

**6. Start the web app**, then open http://localhost:5173

```bash
cd frontend && npm run dev
```

**Run the tests**

```bash
cd backend && ../.venv/bin/python -m pytest -q
```

```bash
cd frontend && npm test
```

## Phone calls

Start the phone server and a tunnel, so that Exotel can reach your computer:

```bash
cd backend && ../.venv/bin/python -m uvicorn app.phone_main:app --port 8100
```

```bash
cloudflared tunnel --url http://localhost:8100
```

Then put the new address in `backend/.env` and in Exotel. All the steps are in [HOW_TO_START.md](docs/HOW_TO_START.md).

> **Only open port 8100 to the internet, never 8000.** Port 8000 has logins and farmer records.

During a call, Krishi Sakhi waits 3 seconds after the farmer stops talking, ticks softly while it thinks, and beeps when it is the farmer's turn. Pressing `#` changes the language and `0` gives help.

## Project map

```text
backend/
  app/main.py          main server: web app, logins, records
  app/phone_main.py    phone server: calls only
  app/routers/         web addresses for each feature
  app/services/        the agent, its tools, safety, voice, models
  app/data/            reading and writing the database
  db/                  database tables, in number order
  scripts/             setup, data building and measurements
  tests/               automated tests
frontend/
  src/                 pages, voice control and translations setup
  public/locales/      text in 5 languages
training/              model training scripts
models/                trained models and their reports
docs/                  plans, reports and slides
```

## Business model

| Who pays | When | How much |
|---|---|---|
| Grant or CSR | Year 1 only, to start | ₹5 lakh, once |
| Exporters | From season 1 | ₹300 per farmer each season, plus ₹15,000 set-up |
| Crop waste buyers | From year 2 | 5% on top of the farmer's price |

These are our estimates. No customer has signed yet. Read the plan in [English](docs/BUSINESS_PLAN.md) or [Telugu](docs/BUSINESS_PLAN_TELUGU.md).

## Limits

- No field trial yet, so we cannot say how much it changes what farmers spray.
- Translations still need checking by native speakers.
- Fertiliser amounts are missing for some crops and states.
- The phone line runs from one computer through a temporary tunnel. It needs a hosted server for real use.
- Open-Meteo's free plan is for non-commercial use only.
- The farmer must ask for new crop waste offers. The app does not alert them yet.

## Documents

| Read this | For |
|---|---|
| [HOW_TO_START.md](docs/HOW_TO_START.md) | Starting every server and the phone line |
| [USER_GUIDE.md](USER_GUIDE.md) | Using the web app (older screens in places) |
| [PROBLEM_STATEMENT.md](docs/PROBLEM_STATEMENT.md) | Why we built it |
| [AGENT.md](docs/AGENT.md) | How the agent works |
| [KNOWLEDGE_BASE.md](docs/KNOWLEDGE_BASE.md) | Where the answers come from |
| [FIELD_MONITORING_PLAN.md](docs/FIELD_MONITORING_PLAN.md) | Satellite field checks |
| [PRODUCTION_GAP.md](docs/PRODUCTION_GAP.md) | What is left before real use |
