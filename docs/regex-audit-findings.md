# OpenShorts regex audit findings

**December 5, 2026**

The scanner ran ten passes over every supported file in the tracked and unignored repository tree. The same rules ran against Git baseline `5ad1c26`. The index includes each matched file and line, language coverage, recursive folder coverage, and counts for every pass. [Full ten-pass index](regex-code-audit-10-pass.md)

Two independent subagents reviewed the backend and native renderer, and the dashboard and deployment tooling. Both supplied checks and findings before their sessions reached the usage limit. The final pass includes their rules. The findings below come from tracing the relevant call sites. Local fixtures exercised selected failure paths.

## Verified findings

| # | Finding | What the code does |
| ---: | --- | --- |
| 1 | Highlight decoding can block before its timeout | `voice_features` reads the FFmpeg pipe before it calls `wait(timeout=...)`. A blocked read prevents the code from reaching that wait. Staged scans call `voice_features` without its optional timeout. [Pipe read and process wait](../hype_engine.py#L201) · [Staged scan caller](../hype_engine.py#L560) |
| 2 | Thumbnail extraction turns one failure into repeated empty results | The handler logs the extraction error, caches an empty list in the session, and responds successfully. The cache branch returns the same empty list on retry. In a local fixture, two requests called the failing extractor once. A missing video after background analysis also returns an empty list to this endpoint. [Thumbnail handler](../app.py#L14463) · [Background error state](../app.py#L14097) |
| 3 | Highlight audio analysis allocates memory in proportion to recording length | The chunked decoder retains per-frame arrays and the envelope. Fancy indexing then copies overlapping envelope samples for the whole recording. For six hours, the copied float64 window alone is about 33 MiB before FFT temporaries. A local NumPy check verified the copy. [Accumulation and window allocation](../hype_engine.py#L213) · [Window and FFT](../hype_engine.py#L246) |
| 4 | The browser vertical converter retains previous preview blobs | Each completed conversion creates an object URL and replaces the preview source. Earlier URLs have no release path in this workflow and retain their blobs until the document unloads. A local conversion fixture recorded two created URLs and zero revocations. [Preview replacement](../dashboard/tools/vertical.js#L179) |
| 5 | Two browser conversions can start during input inspection | The converter awaits track inspection before it assigns `running`. Dropping another file re-enables the button during that interval, so a second invocation can begin with the first input still active. The local fixture observed two inputs starting. [File selection](../dashboard/tools/vertical.js#L40) · [Async inspection](../dashboard/tools/vertical.js#L108) · [Late running assignment](../dashboard/tools/vertical.js#L178) |
| 6 | SaaShorts status polling can overlap and hide provider errors | The two-second interval starts an async fetch without waiting for the previous poll. Non-404 HTTP failures leave the job spinning, and outstanding responses can arrive after a terminal response clears the interval. Cleanup clears the timer without cancelling an in-flight fetch. [SaaShorts poller](../dashboard/src/components/SaaShortsTab.jsx#L164) |
| 7 | A transient account refresh failure signs the user out | Any rejection from the account refresh clears authentication and media credentials. It takes the same branch for an unavailable server and invalid credentials. [Account refresh](../dashboard/src/contexts/AuthContext.jsx#L44) · [HTTP error handling](../dashboard/src/lib/api.js#L70) |
| 8 | SaaShorts can lose the original HTTP error | Two error branches parse the response as JSON and then try to read its consumed body as text. A synthetic text HTTP 502 raised `SyntaxError` on the JSON parse and `TypeError` on the second read. [Analysis error handling](../dashboard/src/components/SaaShortsTab.jsx#L238) · [Retry error handling](../dashboard/src/components/SaaShortsTab.jsx#L392) |
| 9 | One failed media-token renewal can end automatic refresh | The one-shot timer calls the renewal function. An HTTP error or rejection exits before it schedules another attempt, leaving the previous token in place until another caller refreshes it. A local fixture observed zero retry timers after a failed renewal. [Renewal timer](../dashboard/src/lib/mediaToken.js#L25) · [Renewal failure paths](../dashboard/src/lib/mediaToken.js#L44) |
| 10 | The CLI can keep watching jobs that need user action | `--watch` handles `completed` and `failed`. It keeps polling `review` and `paused`, the statuses the API uses for candidate review and saved discovery. A bounded fixture with each status reached another sleep instead of reporting the action. [CLI watcher](../cli/openshorts_cli.py#L186) · [Review status](../app.py#L5756) · [Paused status](../app.py#L8041) |
| 11 | Public caption tools read entire provider responses into memory | The standalone YouTube and TikTok caption fetches read the response to exhaustion before parsing. Those calls have no byte count. The staged caption code already reads through a context manager with a byte limit. [YouTube captions](../free_tools.py#L397) · [TikTok captions](../free_tools.py#L662) · [Staged caption limit](../highlight_context.py#L115) |
| 12 | OBS bridge status writes can fail without a local diagnostic | The Lua bridge discards the success result from saving the status JSON and advances its publication timestamp anyway. A failed write leaves the Python bridge with stale status. The Python reader can then time out or report OBS unavailable. [Lua status publisher](../integrations/obs/openshorts-replay.lua#L25) · [Python status checks](../obs_replay_control.py#L73) |
| 13 | Native FFmpeg demux loops combine input errors with EOF | Both Rust render loops treat every negative `av_read_frame` result as end of input and discard the flush call's return value. This loses the local read error. Downstream export validation can still reject incomplete media. [Native renderer](../osrender/src/main.rs#L479) · [Native caption burn](../osrender/src/burn.rs#L569) |
| 14 | SaaShorts actor-gallery failures look like an empty gallery | Non-success responses become an empty images array and rejected requests are discarded. The loading state ends in either case, so the user sees no request error. [Actor-gallery load](../dashboard/src/components/SaaShortsTab.jsx#L123) |
| 15 | API-key list failures look like an empty account | A failed list request sets the keys to an empty array, replacing any existing display and hiding the key actions until a successful fetch. [API-key list](../dashboard/src/components/ApiKeysCard.jsx#L15) |

## Candidates cleared by call-site review

- The browser render helper returns the object URL to its caller. The result card revokes it on replacement and cleanup. [URL ownership transfer](../dashboard/src/lib/renderInBrowser.js#L67) · [Result card cleanup](../dashboard/src/components/ResultCard.jsx#L136)
- The renderer limits in-flight work and prunes terminal entries from its process-local job map. [Renderer job limits](../render-service/src/server.ts#L60)
- The FFmpeg shell wrapper ignores a write failure for optional encoder-wait telemetry. Encoding proceeds through the existing executable path. [Wait telemetry](../bin/ffmpeg#L64)
- The dashboard's main clip-generation poller serializes requests and cancels them at cleanup. [Main polling loop](../dashboard/src/App.jsx#L1020)

## Reproduce

```sh
python3 scripts/regex_audit.py --baseline 5ad1c26 --details --output docs/regex-code-audit-10-pass.md
python3 -m pytest -q tests/test_regex_audit.py
```

The scanner uses regex over language-specific views of the source. It masks comments and string contents where a rule needs executable code. Rules for SQL embedded in source, diagnostic directives, and configuration values use the relevant text view. Cross-reference checks look for literal import paths and names. Runtime reachability, dynamic registration, and resource ownership across files require call-site review. [Rule catalog](../scripts/regex_audit_rules.py)
