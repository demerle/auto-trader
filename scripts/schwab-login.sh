#!/usr/bin/env bash
# Renew the Schwab login (every 7 days) where the options engine actually runs.
# Open the printed URL in your browser, log in, then paste back the https://127.0.0.1:8182/?code=...
# address the browser lands on (the page itself fails to load; that's expected).
# The running engine picks the new token up on its next quote request.
set -euo pipefail
HOST="${AT_DEPLOY_HOST:-deeroot@home-server}"
exec ssh -t "$HOST" 'cd ~/auto-trader && docker compose exec options-engine autotrader options schwab-login'
