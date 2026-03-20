# PromptELO

**Generate, upload, and review TikTok-style creatives with human feedback.**

PromptELO is a showcase application for the [Rapidata](https://rapidata.ai) Python SDK. It now supports three workflows:

- `generate`: create prompts with Grok, render images, and evolve them with human feedback
- `upload`: review your own image or video creatives with Rapidata
- `hybrid`: mix uploaded creatives with generated ones in the same tournament

The default evaluation goal is `scroll_stop`, so the crowd focuses on which creative is most likely to make someone pause while scrolling TikTok.

For video review runs, you can upload local video files or paste public TikTok / Instagram / YouTube URLs and PromptELO will import them into the run. Video generation is not implemented yet; video support is for review workflows.

## How It Works

```
Generated path: concept -> prompts -> images
Uploaded path:  image/video files or public video URLs -> creative records
Hybrid path:    generated + uploaded creatives
                      │
                      ▼
       Rapidata compare -> survivors -> optional mutation
                      │
                      ▼
       Final rating (1-5) -> free-text feedback
```

**Default config:** 6 generated variants, 3 rounds, top-3 survivors, 1 mutation per generated survivor. Each round uses a round-robin compare order plus a final rating and feedback pass.

## Quick Start

### Prerequisites

- Python 3.10+
- An [xAI API key](https://console.x.ai) for generated runs, and hybrid runs that actually generate new creatives
- A [Rapidata](https://rapidata.ai) account (authenticates via browser on first use)

### Installation

```bash
git clone https://github.com/your-org/promptelo.git
cd promptelo
pip install -r requirements.txt
```

### Configuration

```bash
cp .env.example .env
```

Edit `.env` and add your xAI API key:

```
XAI_API_KEY=xai-...
```

No Rapidata API key needed — the SDK authenticates via browser login on first use.

### Run

```bash
# Full 3-round generated run
python -m src.main

# Single round test
python -m src.main --rounds 1

# Dry run: skip Rapidata orders
python -m src.main --dry-run

# Resume a crashed or stopped run with saved Rapidata order IDs
python -m src.main --resume <run_id>
```

### Dashboard

The dashboard now uses a 3-screen flow:

1. **Home** — Active runs first, recent completed runs below
2. **New Evaluation** — Guided 4-step setup wizard
3. **Run** — Live status while queued/running, then narrative results when complete

```bash
streamlit run dashboard/app.py
```

For the new queued workflow, start the worker in a second terminal:

```bash
python -m src.worker
```

## Architecture

```
src/
  main.py          CLI entrypoint + evolution loop orchestration
  rapidata_ops.py  Shared Rapidata filters, selections, preview, and resume logic
  state.py         Dataclasses + JSON state persistence
  ingest.py        Uploaded-file and social-link ingestion helpers
  scoring.py       Win rate computation + survivor selection
  promptgen.py     Prompt generation + mutation via Grok reasoning
  imagegen.py      Image rendering via Grok Imagine
  validation.py    Rapidata validation set creation
  tournament.py    Round-robin compare orders + result parsing
  rating.py        Likert classification orders
  feedback.py      Free-text feedback collection
  utils.py         Config loading, logging, image download

dashboard/
  app.py           Streamlit dashboard for home, setup, status, and results
  view_model.py    Pure dashboard helpers for presets, workload, and themes

tests/             Automated test suite
config.yaml        Default configuration
```

### Hybrid Review Loop (per round)

| Step | What happens | API used |
|------|-------------|----------|
| Register inputs | Load uploaded creatives and/or generated prompts | Local |
| Generate prompts | Grok creates prompt variants when generation is enabled | xAI Chat API |
| Render images | Grok Imagine renders generated prompts | xAI Images API |
| Create validation | Good/bad image pairs for quality control | Rapidata Validation |
| Tournament | Round-robin compare order (all pairs) | Rapidata Compare |
| Score & select | Compute win rates, pick top-K survivors | Local |
| Mutate | Grok evolves surviving generated prompts | xAI Chat API |

After all rounds: **final rating** (1-5 classification) and **free-text feedback** on finalists.

### State & Crash Recovery

All state is persisted to `runs/{run_id}/state.json` after every step. If the process crashes mid-run, resume with:

```bash
python -m src.main --resume <run_id>
```

It will skip completed steps, reuse saved Rapidata order IDs when possible, and continue from where it left off.

### Dashboard Panels

| Panel | Description |
|-------|-------------|
| **Leaderboard** | Ranked creatives with win rates, final scores, and source info |
| **Evolution** | Line chart showing win rate trends across rounds by generation |
| **Lineage** | Treemap visualizing parent-child mutation relationships |
| **Matches** | Side-by-side matchup explorer with vote distribution bars |
| **Feedback** | Word clouds and individual free-text responses per finalist |

## Configuration

All parameters are in `config.yaml`:

```yaml
project:
  review_mode: "generate"
  creative_type: "image"
  evaluation_goal: "scroll_stop"
  review_context: ""
  audience:
    language_filter: ["en"]
    country_filter: []
    user_score_min: null
    user_score_max: null

inputs:
  uploaded_creatives: []
  source_urls: []

seed:
  concept: "a cozy coffee shop in winter"
  num_initial_variants: 6

evolution:
  num_rounds: 3
  top_k: 3
  mutations_per_survivor: 1
  mutation_temperature: 0.9

tournament:
  responses_per_matchup: 25
  instruction: "Which creative is more likely to make someone stop scrolling on TikTok?"

final_rating:
  responses_per_image: 25
  instruction: "How strong is this creative at making someone stop scrolling?"
  scale: ["1: Poor", "2: Below average", "3: Average", "4: Good", "5: Excellent"]
  language_filter: ["en"]

feedback:
  top_n: 3
  responses_per_image: 15
  instruction: "What makes this creative likely or unlikely to stop someone while scrolling TikTok?"
  min_characters: 20
  language_filter: ["en"]
```

## Rapidata SDK Features Exercised

This project now demonstrates a wider hybrid-review setup on top of the Rapidata SDK:

| Feature | Where |
|---------|-------|
| `create_compare_order` | `tournament.py` |
| `create_classification_order` | `rating.py` |
| `create_free_text_order` | `feedback.py` |
| `create_compare_set` (validation) | `validation.py` |
| `create_classification_set` (validation) | `validation.py` |
| `LanguageFilter` | `tournament.py`, `rating.py`, `feedback.py` |
| `CountryFilter` | `tournament.py`, `rating.py`, `feedback.py` |
| `UserScoreFilter` | `tournament.py`, `rating.py`, `feedback.py` |
| `ValidationSelection` + `LabelingSelection` | `tournament.py`, `rating.py` |
| `PlayVideoUntilTheEndSetting` | `tournament.py`, `rating.py`, `feedback.py` |
| `NoShuffle` | `rating.py` |
| `FreeTextMinimumCharacters` | `feedback.py` |
| `responses_per_datapoint` | All orders |
| `private_metadata` | `tournament.py`, `rating.py`, `feedback.py` |
| `preview()` | `rapidata_ops.py` |
| `get_order_by_id()` | `rapidata_ops.py` |
| `display_progress_bar()` | All orders |
| `get_results()` | All orders |
| Result parsing (`summedUserScoresRatios`, `detailedResults`) | `tournament.py`, `rating.py`, `feedback.py` |

## Response Budget

## Docker Deployment

PromptELO now includes a Docker setup for a private hosted deployment:

- `web`: Streamlit UI
- `worker`: queued-run processor
- `caddy`: HTTPS + basic auth

See [DEPLOYMENT.md](/Users/JulianPechler/CODE/rapidata_image_eval/DEPLOYMENT.md) for the bootstrap steps.

| Phase | Responses per run |
|-------|-------------------|
| Round 1: 15 pairs x 25 responses | 375 |
| Round 2: 15 pairs x 25 responses | 375 |
| Round 3: 15 pairs x 25 responses | 375 |
| Likert rating: 3 images x 25 responses | 75 |
| Free-text feedback: 3 images x 15 responses | 45 |
| Validation overhead | ~150 |
| **Total** | **~1,400** |

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific module tests
pytest tests/test_scoring.py -v
pytest tests/test_tournament.py -v
pytest tests/test_smoke.py -v
```

Test coverage includes:
- **Unit tests** — Scoring math, state serialization, JSON parsing, result parsing for all order types
- **Integration tests** — Image generation with mocked API, partial failure recovery, metadata mapping
- **Ingestion tests** — Social-video import flow with mocked `yt-dlp`
- **Smoke tests** — Imports, config validation, CLI help, end-to-end simulation, hybrid state recovery

## License

MIT
