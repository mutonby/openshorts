#!/usr/bin/env bash
# Load the built dashboard in headless Chrome and fail if a page renders
# nothing or throws while starting.
#
# Lint and build do not run the app: a dependency that only breaks when its
# module is evaluated (two copies of Remotion, 17-dec-2026) passes both and
# leaves #/app blank in production. Run after `npm run build`, from dashboard/.
#
#   CHROME=/path/to/chrome scripts/smoke-app.sh
set -euo pipefail

PORT="${SMOKE_PORT:-4173}"
BASE="http://127.0.0.1:${PORT}"
CHROME="${CHROME:-$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)}"
if [ -z "$CHROME" ]; then
  echo "smoke: no Chrome found (set CHROME)" >&2
  exit 2
fi
WORK="$(mktemp -d)"
cleanup() {
  if [ -n "${SERVER:-}" ]; then kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true; fi
  rm -rf "$WORK"
}
trap cleanup EXIT

serve() {
  npx vite preview --host 127.0.0.1 --port "$PORT" --strictPort "$@" > "$WORK/server.log" 2>&1 &
  SERVER=$!
  for _ in $(seq 1 60); do
    curl -fs -o /dev/null "$BASE/" && break
    sleep 0.5
  done
  curl -fs -o /dev/null "$BASE/" || { echo "smoke: preview server did not start" >&2; cat "$WORK/server.log" >&2; exit 2; }
}
serve

# route | text the rendered page must contain (case-insensitive)
CHECKS=(
  "#/app|clip generator"
  "#/login|sign in to openshorts"
  "#/|openshorts"
)

failed=0
for check in "${CHECKS[@]}"; do
  route="${check%%|*}"
  expect="${check#*|}"
  "$CHROME" --headless=new --no-sandbox --disable-gpu --no-first-run \
    --user-data-dir="$WORK/profile" --virtual-time-budget=20000 \
    --enable-logging=stderr --v=0 --dump-dom "$BASE/$route" \
    > "$WORK/dom.html" 2> "$WORK/chrome.log" || true
  # What the app rendered into #root, as plain text.
  text="$(python3 - "$WORK/dom.html" <<'PY'
import re, sys
html = open(sys.argv[1], encoding="utf-8", errors="replace").read()
m = re.search(r'<div id="root"[^>]*>(.*)', html, re.S)
body = re.sub(r"<script.*?</script>|<style.*?</style>", " ", m.group(1), flags=re.S) if m else ""
print(" ".join(re.sub(r"<[^>]+>", " ", body).split()))
PY
)"
  # Uncaught errors from the page itself (network failures to the real API
  # from CI are expected and are not "Uncaught").
  uncaught="$(grep -E 'CONSOLE.*Uncaught' "$WORK/chrome.log" | grep -F "$BASE" | head -5 || true)"
  bad=0
  if [ -z "$text" ]; then
    echo "smoke: $route rendered nothing"; bad=1
  elif ! grep -qiF "$expect" <<< "$text"; then
    echo "smoke: $route does not show \"$expect\""; bad=1
  fi
  if [ -n "$uncaught" ]; then
    echo "smoke: $route threw:"; echo "$uncaught" | cut -c1-400; bad=1
  fi
  if [ "$bad" = 0 ]; then echo "smoke: $route ok (${#text} chars)"; else failed=1; fi
done

# A page whose code cannot load must end on the error screen, not blank and not
# reloading for ever.
# Another port and profile: stopping npx can leave its server alive on the first one.
kill "$SERVER"; wait "$SERVER" 2>/dev/null || true
PORT=$((PORT + 1))
BASE="http://127.0.0.1:${PORT}"
cp -R dist "$WORK/broken"
rm "$WORK"/broken/assets/App-*.js
serve --outDir "$WORK/broken"
"$CHROME" --headless=new --no-sandbox --disable-gpu --no-first-run \
  --user-data-dir="$WORK/profile-broken" --virtual-time-budget=20000 \
  --dump-dom "$BASE/#/app" > "$WORK/dom.html" 2>/dev/null || true
if grep -qF 'Something went wrong' "$WORK/dom.html"; then
  echo "smoke: error screen ok"
else
  echo "smoke: a missing chunk does not show the error screen"; failed=1
fi
exit "$failed"
