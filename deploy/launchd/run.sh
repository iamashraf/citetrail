#!/bin/bash
# citetrail live wrapper. exit 0 = permanent fault (launchd stops), non-zero = transient (launchd retries).
# Paths and port can be overridden through CITE_* for a scratch test. No secret value is printed.
set -uo pipefail; umask 077
BASE="${CITE_BASE:-$HOME/cite-live/citetrail}"
REL="$BASE/current"
PORT="${CITE_PORT:-8720}"
SYN="${CITE_SYNAPSE_ROOT:-$HOME/github_space/synapse}"  # where the PKI and token files live
PKI="${CITE_SERVER_PKI:-$SYN/.pki/live/ground-provider-server}"
CLIENT_PKI="${CITE_CLIENT_PKI:-$SYN/.pki/live/knowledge-client}"
TOK="${CITE_READ_TOKEN:-$SYN/.secrets/knowledge/ground_token}"
WTOK="${CITE_WRITE_TOKEN:-$SYN/.secrets/knowledge/ground_write_token}"
READ_SAN="${CITE_READ_SAN:-spiffe://synapse.internal/knowledge}"
INGEST_SAN="${CITE_INGEST_SAN:-spiffe://synapse.internal/knowledge-ingest}"
DATA="${CITE_DATA:-$HOME/citetrail-data}"
CONFIG="${CITE_CONFIG:-$BASE/config.yaml}"
LOGDIR="${CITE_LOGDIR:-$HOME/Library/Logs/cite}"
LOG="$LOGDIR/citetrail.log"
RESTARTS="$LOGDIR/restarts.log"
READY_SECONDS="${CITE_READY_SECONDS:-240}"

mkdir -p "$LOGDIR"
for i in 4 3 2 1; do [ -f "$LOG.$i" ] && mv "$LOG.$i" "$LOG.$((i+1))"; done
[ -f "$LOG" ] && mv "$LOG" "$LOG.1"
exec >>"$LOG" 2>&1

[ -x "$REL/.venv/bin/citetrail" ] || { echo "no release at $REL"; exit 0; }
for f in "$TOK" "$WTOK" "$PKI/tls.key"; do
  [ -f "$f" ] || { echo "missing secret file: $f"; exit 0; }
  [ "$(stat -L -f %Lp "$f")" = 600 ] || { echo "bad mode (want 600): $f"; exit 0; }
done
cmp -s "$TOK" "$WTOK" && { echo "read and write token files hold the same value"; exit 0; }
lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null && { echo "port $PORT busy"; exit 1; }

# Ollama up, and the model and embed model pulled (loaded is not needed: they load on first use)
for _ in $(seq 30); do curl -fsS -m 2 http://127.0.0.1:11434/api/version >/dev/null && break; sleep 2; done
curl -fsS -m 2 http://127.0.0.1:11434/api/version >/dev/null || { echo "ollama not ready"; exit 1; }
TAGS=$(curl -fsS -m 5 http://127.0.0.1:11434/api/tags) || { echo "ollama tags failed"; exit 1; }
for m in gpt-oss:20b nomic-embed-text; do echo "$TAGS" | grep -q "\"$m" || { echo "$m is not pulled"; exit 0; }; done

REV=$(basename "$(readlink "$REL")")
cd "$REL" || exit 0
CITETRAIL_TOKEN="$(cat "$TOK")" CITETRAIL_WRITE_TOKEN="$(cat "$WTOK")" \
"$REL/.venv/bin/citetrail" serve --config "$CONFIG" --host 127.0.0.1 --port "$PORT" \
  --tls-cert "$PKI/tls.crt" --tls-key "$PKI/tls.key" --tls-client-ca "$PKI/ca.crt" \
  --tls-client-san "$READ_SAN" --tls-ingest-san "$INGEST_SAN" --source "$DATA/ingest-source" &
SERVER=$!
trap 'kill -TERM "$SERVER" 2>/dev/null; wait "$SERVER"; exit $?' TERM INT

# ready gate: /readyz over mTLS with the read identity, then the index_version goes to restarts.log
ready=""
for _ in $(seq $((READY_SECONDS / 2))); do
  kill -0 "$SERVER" 2>/dev/null || { wait "$SERVER"; echo "server exited before ready"; exit 1; }
  if curl -fsS -m 3 --cacert "$PKI/ca.crt" --cert "$CLIENT_PKI/tls.crt" --key "$CLIENT_PKI/tls.key" "https://127.0.0.1:$PORT/readyz" >/dev/null 2>&1; then ready=1; break; fi
  sleep 2
done
IV=$(curl -fsS -m 5 --cacert "$PKI/ca.crt" --cert "$CLIENT_PKI/tls.crt" --key "$CLIENT_PKI/tls.key" -H "Authorization: Bearer $(cat "$TOK")" "https://127.0.0.1:$PORT/v1/capabilities" 2>/dev/null | grep -o '"index_version": *"[^"]*"' | head -1)
echo "$(date -u +%FT%TZ) $([ -n "$ready" ] && echo ready || echo NOT-READY) citetrail build=$REV port=$PORT $IV" | tee -a "$RESTARTS"
wait "$SERVER"
