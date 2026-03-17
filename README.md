# PromptELO

**Evolve the perfect image prompt through human feedback.**

PromptELO is a showcase application for the [Rapidata](https://rapidata.ai) Python SDK. It runs an evolutionary loop that generates image prompts, renders them with [Grok Imagine](https://x.ai), has real humans judge the results on Rapidata, selects winners, mutates prompts, and repeats — producing increasingly appealing images over multiple rounds.

## How It Works

```
Seed concept ("a cozy coffee shop in winter")
    │
    ▼
┌─────────────────────────────────────────────┐
│  1. Grok generates N diverse prompt variants │
│  2. Grok Imagine renders each prompt         │
│  3. Humans compare all pairs on Rapidata     │
│  4. Top-K survivors selected by win rate     │
│  5. Grok mutates winners into new variants   │
│  6. Repeat from step 2                       │
└─────────────────────────────────────────────┘
    │
    ▼
Finals: Likert rating (1-5 stars) → Free-text feedback
```

**Default config:** 6 initial variants, 3 rounds, top-3 survivors, 1 mutation per survivor. Each round generates 15 round-robin pairs. A full run uses ~1,400 Rapidata responses out of a 25,000 budget.

## Quick Start

### Prerequisites

- Python 3.10+
- An [xAI API key](https://console.x.ai) (for Grok text + image generation)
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
# Full 3-round evolutionary run (~1,400 Rapidata responses)
python -m src.main

# Single round end-to-end test (~470 responses)
python -m src.main --rounds 1

# Dry run — generates prompts and images, skips Rapidata (no cost)
python -m src.main --dry-run

# Resume a crashed or stopped run
python -m src.main --resume <run_id>

# Override number of rounds
python -m src.main --rounds 5
```

### Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard has two views:

1. **Start page** — Enter an image concept, configure rounds/variants/survivors, and launch a run directly from the browser
2. **Results page** — Explore completed or in-progress runs with 5 interactive panels

## Architecture

```
src/
  main.py          CLI entrypoint + evolution loop orchestration
  state.py         Dataclasses + JSON state persistence
  scoring.py       Win rate computation + survivor selection
  promptgen.py     Prompt generation + mutation via Grok reasoning
  imagegen.py      Image rendering via Grok Imagine
  validation.py    Rapidata validation set creation
  tournament.py    Round-robin compare orders + result parsing
  rating.py        Likert classification orders
  feedback.py      Free-text feedback collection
  utils.py         Config loading, logging, image download

dashboard/
  app.py           Streamlit dashboard (start page + results explorer)

tests/             119 tests across 10 test files
config.yaml        Default configuration
```

### Evolution Loop (per round)

| Step | What happens | API used |
|------|-------------|----------|
| Generate prompts | Grok creates diverse image prompts from concept | xAI Chat API |
| Render images | Grok Imagine generates an image per prompt | xAI Images API |
| Create validation | Good/bad image pairs for quality control | Rapidata Validation |
| Tournament | Round-robin compare order (all pairs) | Rapidata Compare |
| Score & select | Compute win rates, pick top-K survivors | Local |
| Mutate | Grok evolves winners into new variants | xAI Chat API |

After all rounds: **Likert rating** (1-5 star classification) and **free-text feedback** on finalists.

### State & Crash Recovery

All state is persisted to `runs/{run_id}/state.json` after every step. If the process crashes mid-run, resume with:

```bash
python -m src.main --resume <run_id>
```

It will skip completed steps (generated images, finished orders) and continue from where it left off.

### Dashboard Panels

| Panel | Description |
|-------|-------------|
| **Leaderboard** | Ranked images with win rates, Likert scores, and generation info |
| **Evolution** | Line chart showing win rate trends across rounds by generation |
| **Lineage** | Treemap visualizing prompt parent-child mutation relationships |
| **Matches** | Side-by-side matchup explorer with vote distribution bars |
| **Feedback** | Word clouds and individual free-text responses per finalist |

## Configuration

All parameters are in `config.yaml`:

```yaml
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
  instruction: "Which image is more visually appealing and better captures the mood?"

final_rating:
  responses_per_image: 25
  scale: ["1: Poor", "2: Below average", "3: Average", "4: Good", "5: Excellent"]
  language_filter: ["en"]

feedback:
  top_n: 3
  responses_per_image: 15
  min_characters: 20
  language_filter: ["en"]
```

## Rapidata SDK Features Exercised

This project demonstrates 14 features of the Rapidata SDK:

| Feature | Where |
|---------|-------|
| `create_compare_order` | `tournament.py` |
| `create_classification_order` | `rating.py` |
| `create_free_text_order` | `feedback.py` |
| `create_compare_set` (validation) | `validation.py` |
| `create_classification_set` (validation) | `validation.py` |
| `LanguageFilter` | `rating.py`, `feedback.py` |
| `NoShuffle` | `rating.py` |
| `FreeTextMinimumCharacters` | `feedback.py` |
| `responses_per_datapoint` | All orders |
| `validation_set_id` | `tournament.py`, `rating.py` |
| `display_progress_bar()` | All orders |
| `get_results()` | All orders |
| `order.view()` | All orders |
| Result parsing (`summedUserScoresRatios`, `detailedResults`) | `tournament.py`, `rating.py`, `feedback.py` |

## Response Budget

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
# Run all 119 tests
pytest tests/ -v

# Run specific module tests
pytest tests/test_scoring.py -v
pytest tests/test_tournament.py -v
pytest tests/test_smoke.py -v
```

Test coverage includes:
- **Unit tests** — Scoring math, state serialization, JSON parsing, result parsing for all order types
- **Integration tests** — Image generation with mocked API, partial failure recovery
- **Smoke tests** — All imports, config validation, CLI help, end-to-end simulation

## License

MIT
