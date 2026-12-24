#!/bin/bash
# Starts the dashboard and opens it. Closing this window stops it.
cd "$(dirname "$0")" || exit 1
URL="http://localhost:8530"

running() { curl -sf -m 2 "$URL/api/results" 2>/dev/null | grep -q '"ready"'; }

if running; then
  echo "The dashboard is already running. Opening it."
  open "$URL"
  exit 0
fi
if [ ! -x .venv/bin/python ]; then
  echo "The project's Python packages are missing. See 'Set up again' in README.md."
  read -r -p "Press Return to close."
  exit 1
fi

echo "Starting the dashboard..."
.venv/bin/python app.py &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT
trap 'exit' HUP INT TERM

for _ in $(seq 60); do
  running && break
  if ! kill -0 $SERVER 2>/dev/null; then
    echo "The dashboard could not start. The message above says why."
    read -r -p "Press Return to close."
    exit 1
  fi
  sleep 0.5
done
open "$URL"
echo "Running at $URL. Close this window to stop it."
wait $SERVER
