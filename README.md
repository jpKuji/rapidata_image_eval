# PromptELO

Evolutionary prompt optimization with human evaluation via the [Rapidata](https://rapidata.ai) SDK.

**Flow:** Generate image prompts → render via Grok Imagine → humans judge on Rapidata → select winners → mutate prompts → repeat → Likert rate finalists → get free-text feedback.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# Fill in XAI_API_KEY and ANTHROPIC_API_KEY
```

## Usage

```bash
# Full 3-round run (~1,400 Rapidata responses)
python -m src.main

# Single round test (~470 responses)
python -m src.main --rounds 1

# Dry run (LLM + image gen only, no Rapidata spend)
python -m src.main --dry-run

# Resume a crashed/stopped run
python -m src.main --resume <run_id>
```

## Dashboard

```bash
streamlit run dashboard/app.py -- --run-id <run_id>
```

## Tests

```bash
pytest tests/
```

## SDK Features Exercised

- 3 order types: compare, classification, free-text
- 2 validation sets: compare, classification
- Settings: `NoShuffle`, `FreeTextMinimumCharacters`
- Filter: `LanguageFilter`
- Full result parsing: `summedUserScoresRatios`, `detailedResults`
- Progress tracking: `display_progress_bar()`, `view()`
