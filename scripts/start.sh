#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SERVER_DIR="$SCRIPT_DIR/../server"
PORT=${PORT:-8765}

echo ""
echo "╔══════════════════════════════════════╗"
echo "║       Monitor AI — Starting Up       ║"
echo "╚══════════════════════════════════════╝"
echo ""

# Kill anything on the port
fuser -k ${PORT}/tcp 2>/dev/null || true

# Start FastAPI server in background
echo "▶ Starting server on port $PORT..."
cd "$SERVER_DIR"
uvicorn main:app --host 0.0.0.0 --port $PORT --log-level warning &
SERVER_PID=$!
echo "  Server PID: $SERVER_PID"
sleep 2

# Start cloudflared tunnel
echo "▶ Starting tunnel..."
cloudflared tunnel --url http://localhost:$PORT --no-autoupdate 2>&1 | \
  tee /tmp/monitor_tunnel.log | \
  grep -E "trycloudflare|https://" --line-buffered | \
  while IFS= read -r line; do
    URL=$(echo "$line" | grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' | head -1)
    if [ -n "$URL" ]; then
      echo ""
      echo "╔══════════════════════════════════════════════════════╗"
      echo "║  TUNNEL READY                                        ║"
      echo "║  WebSocket URL: ${URL}/ws"
      echo "║  Status page:   ${URL}/api/status"
      echo "╚══════════════════════════════════════════════════════╝"
      echo ""
      echo "  Paste this WebSocket URL into the Monitor AI web app:"
      echo "  ${URL/https/wss}/ws"
      echo ""
    fi
  done &

echo "  Press Ctrl+C to stop"
echo ""

# Trap cleanup
cleanup() {
  echo ""
  echo "Stopping..."
  kill $SERVER_PID 2>/dev/null || true
  pkill cloudflared 2>/dev/null || true
  exit 0
}
trap cleanup INT TERM

wait $SERVER_PID
