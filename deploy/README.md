# Deploying the educational bot

This is a checklist for a small cloud VM (2 vCPU, 4–8 GB RAM is enough
for the demo agents). It is **not** a licence to trade live.

1. Clone the repo, create a venv, `pip install -r requirements.txt`.
   For CPU-only machines install torch from the CPU wheel index first
   (see the project README).
2. Copy `.env.example` to `.env`. Leave `BROKER_DRY_RUN=true`.
   Fill Kite or Fyers keys only if you want to inspect dry-run payloads.
3. `python scripts/run_demo.py` once, so models and `results/demo/` exist.
4. Either:
   - `docker compose -f deploy/docker-compose.yml up --build`
   - or install `deploy/crontab.example` with `TZ=Asia/Kolkata`.
5. Dashboard: `python scripts/run_dashboard.py` (port 8501).
6. Logs and alerts land under `results/` and, if you set
   `ALERT_WEBHOOK_URL`, at that webhook.

Do not expose API keys in compose files, images, or Git.
The adapters will refuse to send a live order even if dry-run is flipped
off — write a separate live client only after you have reviewed the risk
controls and your broker's terms.
