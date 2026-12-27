#!/bin/sh
# Tells IndexNow (Bing, Yandex, Seznam, Naver...) which pages changed, once per
# container start, i.e. once per deploy of this image. The URL list and the key
# are written by the build (vite-plugin-seo.js -> /indexnow.json; the key file
# is public/<key>.txt). Runs in the background and never fails nginx's start.
# Disable with INDEXNOW=off (local runs, self-hosted copies).
[ "${INDEXNOW:-on}" = "off" ] && exit 0
BODY=/usr/share/nginx/html/indexnow.json
[ -f "$BODY" ] || exit 0
command -v curl >/dev/null 2>&1 || exit 0
(
  # Give the new container time to take the traffic, so the key file and the
  # new pages are what the engines fetch.
  sleep 120
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 30 \
    -H 'Content-Type: application/json; charset=utf-8' \
    --data-binary "@$BODY" https://api.indexnow.org/indexnow)
  # urlList entries only: keyLocation is an https URL too.
  n=$(($(grep -o '"https://' "$BODY" | wc -l) - 1))
  echo "[indexnow] submitted $n URLs, HTTP $code"
) >/proc/1/fd/1 2>&1 &
exit 0
