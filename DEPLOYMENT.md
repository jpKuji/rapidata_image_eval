# PromptELO Deployment

This project now runs best as two app processes plus a reverse proxy:

- `web`: the Streamlit UI
- `worker`: the background queue processor
- `caddy`: HTTPS and basic auth in front of the UI

## 1. Prepare secrets

Copy the example env file:

```bash
cp .env.example .env
```

Set these values:

- `XAI_API_KEY` for generated image runs
- `RAPIDATA_CLIENT_ID` and `RAPIDATA_CLIENT_SECRET` for hosted Rapidata access
- `PROMPTELO_DOMAIN`
- `PROMPTELO_BASIC_AUTH_USER`
- `PROMPTELO_BASIC_AUTH_PASSWORD_HASH`

Generate the Caddy password hash with:

```bash
docker run --rm caddy:2 caddy hash-password --plaintext "your-password"
```

## 2. Prefer explicit Rapidata credentials

For server deployments, use `RAPIDATA_CLIENT_ID` and `RAPIDATA_CLIENT_SECRET`.

That avoids depending on the Rapidata browser-login flow inside a container.

If you intentionally want to use saved Rapidata credentials instead, the compose file already mounts:

```text
/root/.config/rapidata
```

into both the web and worker containers.

## 3. Start the stack

```bash
docker compose up --build -d
```

The UI is served through Caddy. The worker watches for runs in the shared `PROMPTELO_RUNS_DIR` volume and processes them one at a time.

## 4. Operational notes

- Runs are stored on the shared Docker volume mounted at `/data/runs`.
- The web app only queues runs now. It does not launch subprocesses itself.
- The worker is single-concurrency on purpose, so Rapidata auth and filesystem state stay simple.
- If a run enters manual review on Rapidata, the UI will show that it needs attention instead of hanging forever.
