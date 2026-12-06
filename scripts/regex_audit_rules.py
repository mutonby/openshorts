"""Language-specific rules ordered by audit pass."""

import re
from dataclasses import dataclass


PASSES = (
    "Swallowed exceptions and failed operations",
    "Explicit suppression and ignored results",
    "Risky control flow and defaults",
    "Growing collections, caches, and queue limits",
    "Whole payloads, media buffers, and native memory",
    "Resource ownership and cleanup",
    "Async work, cancellation, and time limits",
    "Database, filesystem, HTTP, and process reliability",
    "Wiring, quality gates, and deployment",
    "Independent review and missed patterns",
)

WEB = ("JavaScript", "TypeScript")
PYTHON = ("Python", "Mako")
COMMANDS = ("Shell", "Dockerfile", "YAML")


@dataclass(frozen=True)
class Rule:
    pass_number: int
    label: str
    languages: tuple[str, ...]
    pattern: re.Pattern[str]
    view: str
    inventory: bool


def rule(pass_number, label, languages, expression, *, view="code", inventory=False):
    if isinstance(languages, str):
        languages = (languages,)
    return Rule(pass_number, label, languages, re.compile(expression, re.M), view, inventory)


RULES = (
    rule(1, "Python handler discards failure or returns an empty result", PYTHON,
         r"^[ \t]*except(?!\w)(?:\*[ \t]*|[ \t]+)?(?:\([^:\n]*(?:\n[^:\n]*){0,8}\)|[^:\n]*)?"
         r":[ \t]*(?:\n(?:[ \t]*\n)*[ \t]+)?"
         r"(?:pass|continue|break|return(?:[ \t]+(?:None|False|True|0|\[\]|\{\}|\(\)))?)[ \t]*$"),
    rule(1, "Python bare or broad exception handler", PYTHON,
         r"^[ \t]*except(?:[ \t]+(?:Exception|BaseException)(?:[ \t]+as[ \t]+\w+)?)?[ \t]*:",
         inventory=True),
    rule(1, "Web catch block is empty or returns an empty value", WEB,
         r"\bcatch(?:\s*\([^()]*\))?\s*\{[ \t\n]*"
         r"(?:return(?:\s+(?:null|undefined|false|\[\s*\]|\{\s*\}))?[ \t]*;?[ \t\n]*)?\}"),
    rule(1, "Web promise rejection is replaced with an empty value", WEB,
         r"\.catch\(\s*(?:\([^()]*\)|[$\w]+)\s*=>\s*"
         r"(?:\{\s*(?:return(?:\s+(?:null|undefined|false))?\s*;?)?\s*\}|null\b|undefined\b|"
         r"false\b|\[\s*\]|\(\s*\{\s*\}\s*\))\s*\)"),
    rule(1, "Rust result becomes an option or default", "Rust",
         r"\.(?:ok|unwrap_or_default)\(\s*\)|\bif\s+let\s+Ok\s*\(", inventory=True),
    rule(1, "Lua protected call discards the success flag", "Lua",
         r"^[ \t]*(?:(?:local\s+)?_\s*(?:,[^=\n]+)?[ \t]*=[ \t]*)?(?:x?pcall)\s*\("),

    rule(2, "Python context manager explicitly suppresses an error", PYTHON,
         r"\b(?:contextlib\.)?suppress\s*\(", inventory=True),
    rule(2, "Python subprocess check or filesystem errors explicitly disabled", PYTHON,
         r"\b(?:check\s*=\s*False|ignore_errors\s*=\s*True|(?:stderr|stdout)\s*=\s*subprocess\.DEVNULL)\b"),
    rule(2, "Python warnings explicitly hidden", PYTHON,
         r"\b(?:warnings\.)?(?:filterwarnings|simplefilter)\s*\(\s*['\"]ignore['\"]", view="literals"),
    rule(2, "Python lint, type, or coverage suppression", PYTHON,
         r"#[ \t]*(?:noqa\b|type:[ \t]*ignore\b|pylint:[ \t]*disable\b|pragma:[ \t]*no[ \t]+cover\b)",
         view="comments", inventory=True),
    rule(2, "Web type-check or lint suppression", WEB,
         r"(?:\b(?:eslint-disable(?:-next-line|-line)?|biome-ignore|prettier-ignore)\b|"
         r"@ts-(?:ignore|nocheck|expect-error)\b)", view="comments", inventory=True),
    rule(2, "Rust ignored result from a resource operation", "Rust",
         r"\blet[ \t]+_[ \t]*=[^;\n]*\b(?:send|try_send|write_all|flush|wait|kill|join|remove_file|"
         r"remove_dir_all|synchronize|synchronise|destroy|unsubscribe)\s*\("),
    rule(2, "Shell command status explicitly ignored", COMMANDS,
         r"\|\|[ \t]*(?:true\b|:(?=[ \t;&)\n]|$))|(?:^|[;|&])[ \t]*(?:RUN[ \t]+)?set[ \t]+\+e\b"),
    rule(2, "Workflow step allowed to fail", "YAML",
         r"^[ \t]*continue-on-error:[ \t]*(?:true|yes|\$\{\{[^\n]*\}\})", view="literals"),
    rule(2, "TypeScript configuration weakens compiler checks", "JSON",
         r'"(?:skipLibCheck|suppressImplicitAnyIndexErrors|allowUnreachableCode)"\s*:\s*true\b|'
         r'"(?:strict|strictNullChecks|noEmitOnError)"\s*:\s*false\b', view="literals", inventory=True),

    rule(3, "Python control flow inside finally can discard an earlier failure", PYTHON,
         r"^(?P<indent>[ \t]*)finally:[ \t]*(?:(?P<hit>return|break|continue)\b|\n"
         r"(?:[ \t]*\n|(?P=indent)[ \t]+\S[^\n]*\n){0,40}?(?P=indent)[ \t]+(?P<cleanup>return|break|continue)\b)"),
    rule(3, "Python function default may share mutable state", PYTHON,
         r"^[ \t]*(?:async[ \t]+)?def[ \t]+\w+\([^\n]*?\b\w+\s*=\s*(?:\[\s*\]|\{\s*\}|set\(\s*\))"),
    rule(3, "Python assertion or exception placeholder in runtime logic", PYTHON,
         r"^[ \t]*(?:assert\b|raise[ \t]+NotImplementedError\b)", inventory=True),
    rule(3, "Web lossy or unchecked value coercion", WEB,
         r"\b(?:parseInt\([^,()\n]+\)|Number\([^()\n]+\)\s*\|\|)|\bas\s+unknown\s+as\b|\bas\s+any\b",
         inventory=True),
    rule(3, "Web assignment in a conditional or loose comparison", WEB,
         r"\b(?:if|while)\s*\([^()\n]*?\b\w+\s*=(?!=|>)|(?<![=!])(?:==|!=)(?!=)", inventory=True),
    rule(3, "Rust panic-producing convenience call", "Rust",
         r"\.(?:unwrap|expect)\s*\(|\b(?:panic|unreachable|todo|unimplemented)!\s*\(", inventory=True),
    rule(3, "Shell tests a variable without quoting it", "Shell",
         r"(?:^|[;&|])[ \t]*(?:if[ \t]+|elif[ \t]+)?(?:test[ \t]+|\[[ \t]+)"
         r"(?:-[nz][ \t]+)?\$(?:\{[^}\n]+\}|[A-Za-z_]\w*)[ \t]+", view="literals"),

    rule(4, "Python collection kept at module level", PYTHON,
         r"^[A-Za-z_]\w*(?:[ \t]*:[^=\n]+)?[ \t]*=[ \t]*(?:\{\}|\[\]|set\(\)|"
         r"(?:[A-Za-z_]\w*\.)?(?:OrderedDict|defaultdict|WeakValueDictionary|(?:Priority)?Queue)\s*\()",
         inventory=True),
    rule(4, "Python queue, deque, or cache with no explicit bound", PYTHON,
         r"\b(?:Queue|PriorityQueue|LifoQueue|SimpleQueue|deque)\(\s*(?:maxsize\s*=\s*0\s*)?\)|"
         r"@(?:functools\.)?cache\b|\blru_cache\(\s*(?:maxsize\s*=\s*)?None\s*\)"),
    rule(4, "Python retention or resource limit setting", PYTHON + ("Dotenv", "YAML", "INI"),
         r"\b(?:maxsize|pool_size|cache_size|max_connections|retention_days|retention_seconds|"
         r"max_bytes|cache_limit)\s*[:=]", view="literals", inventory=True),
    rule(4, "Web module collection or unlimited in-flight fan-out", WEB,
         r"^(?:export\s+)?(?:const|let|var)\s+[$\w]+\s*=\s*(?:new\s+(?:Map|Set)\s*\(|\[\s*\])|"
         r"\bPromise\.all(?:Settled)?\(\s*[\w$.]+\.map\(", inventory=True),
    rule(4, "Rust unbounded channels, streams, or caches", "Rust",
         r"\b(?:unbounded(?:_channel)?|buffer_unordered|FuturesUnordered)\s*(?:::<[^>\n]+>)?\s*\(|"
         r"\b(?:std::sync::mpsc::|mpsc::)channel\(\s*\)", inventory=True),

    rule(5, "Python materializes a file, response, or process output", PYTHON,
         r"\.(?:read_bytes|read_text|readall|readlines|communicate)\s*\(|"
         r"\b(?:await\s+\w+\.(?:read|body)\(\s*\)|(?:f|fp|file|handle|reader|response|stream|body)\.read\(\s*\))"),
    rule(5, "Python memory-backed media and array operations", PYTHON,
         r"\b(?:io\.BytesIO|SpooledTemporaryFile|np\.(?:stack|concatenate|tile|repeat|zeros|ones|empty)|"
         r"numpy\.(?:stack|concatenate))\s*\(", inventory=True),
    rule(5, "Web copies an entire payload or creates an in-memory media buffer", WEB,
         r"\.(?:arrayBuffer|blob|readFileSync|readFile|readAsDataURL|toDataURL|concat)\s*\(|"
         r"\bnew[ \t]+(?:Blob|ArrayBuffer)\s*\(", inventory=True),
    rule(5, "Rust whole-payload read or materialization", "Rust",
         r"\b(?:read_to_end|read_to_string|to_vec)\s*\(|\b(?:std::)?fs::read\s*\(|"
         r"\.collect\s*::\s*<\s*Vec\b", inventory=True),
    rule(5, "Rust transfers ownership of native memory", "Rust",
         r"\b(?:Box|Vec|CString|Arc)::(?:into_raw|from_raw|from_raw_parts)\s*\(|"
         r"\b(?:set_len|forget|transmute|from_raw_parts_mut|assume_init)\s*\(", inventory=True),
    rule(5, "CUDA allocation, copy, or manual buffer access", "CUDA",
         r"\b(?:cudaMalloc\w*|cudaMemcpy\w*|cudaMemset\w*|malloc|new|memcpy|__shared__)\b", inventory=True),
    rule(5, "PTX local memory or global-memory access", "PTX",
         r"\b(?:ld|st)\.(?:local|global)\b|^[ \t]*\.local\b", inventory=True),

    rule(6, "Python manual file, socket, or media resource lifetime", PYTHON,
         r"^[ \t]*(?:[\w.]+\s*=\s*(?:open|[\w.]+\.open)\s*\(|"
         r"[\w.]+\s*=\s*(?:cv2\.(?:VideoCapture|VideoWriter)|socket\.socket|subprocess\.Popen)\s*\()",
         inventory=True),
    rule(6, "Python temporary resources and memory maps", PYTHON,
         r"\b(?:mkstemp|mkdtemp|TemporaryDirectory|NamedTemporaryFile|mmap\.mmap|ExitStack)\s*\(",
         inventory=True),
    rule(6, "Web object URL, listener, observer, or media lifecycle", WEB,
         r"\b(?:createObjectURL|revokeObjectURL|addEventListener|removeEventListener|getUserMedia|terminate|"
         r"requestAnimationFrame|cancelAnimationFrame)\s*\(|\bnew\s+(?:MutationObserver|ResizeObserver|"
         r"IntersectionObserver|WebSocket|EventSource|Worker)\s*\(", inventory=True),
    rule(6, "Web stream reader or response lifecycle", WEB,
         r"\.(?:getReader|releaseLock|createReadStream|createWriteStream|destroy|pipeTo)\s*\(", inventory=True),
    rule(6, "Rust scope and native cleanup operations", "Rust",
         r"\b(?:impl\s+Drop\s+for|ManuallyDrop|dealloc)\b|\.(?:unload|destroy|synchronize|"
         r"leak|join)\s*\(", inventory=True),
    rule(6, "Lua OBS reference and callback lifetime", "Lua",
         r"\b(?:obs_(?:source|scene|output|data)_(?:release|addref)|source_list_release|"
         r"timer_(?:add|remove)|obs_hotkey_(?:unregister|register_frontend)|"
         r"obs_frontend_(?:add|remove)_event_callback)\s*\(", inventory=True),
    rule(6, "Shell scratch path and cleanup trap", COMMANDS,
         r"\bmktemp\b|\btrap\b[^\n]*\b(?:EXIT|ERR|INT|TERM)\b", view="literals", inventory=True),
    rule(6, "CUDA manual resource release and device boundaries", "CUDA",
         r"\b(?:cudaFree\w*|cudaStreamDestroy|cudaEventDestroy|free|delete|__syncthreads)\b", inventory=True),

    rule(7, "Python detached task, thread, or executor work", PYTHON,
         r"^[ \t]*(?:(?:asyncio\.)?(?:create_task|ensure_future)|[\w.]+\.add_task|"
         r"[\w.]+\.submit|(?:threading\.)?Thread)\s*\("),
    rule(7, "Python blocking sleep, HTTP, or subprocess call", PYTHON,
         r"\b(?:time\.sleep|requests\.(?:get|post|put|patch|delete)|subprocess\.run)\s*\(", inventory=True),
    rule(7, "Python timeout, retry, and thread coordination", PYTHON,
         r"\b(?:deadline|retry_after|backoff|wait_for|CancelScope|CancelledError|executor\.shutdown)\b|"
         r"\b(?:timeout|daemon)\s*=", inventory=True),
    rule(7, "Web detached promise or interval scheduling", WEB,
         r"\b(?:setInterval|clearInterval|AbortController|AbortSignal)\b|^[ \t]*void\s+[$\w.]+\s*\(",
         inventory=True),
    rule(7, "Rust spawned asynchronous or threaded work", "Rust",
         r"\b(?:spawn|spawn_blocking|JoinHandle|JoinSet)\b", inventory=True),
    rule(7, "Shell or Dockerfile background job and bounded wait", COMMANDS,
         r"(?<![&>])[ \t]+&[ \t]*$|\b(?:timeout|wait)[ \t]+[^\n]+", inventory=True),

    rule(8, "SQL statement can materialize a large result or change many rows", ("SQL", *PYTHON, *WEB, "Rust"),
         r"(?i)\b(?:SELECT[ \t]+\*[ \t]+FROM|(?:DELETE[ \t]+FROM|UPDATE)[ \t]+[\w.]+[ \t]*(?:;|(?=['\"]\s*[),]))|"
         r"ORDER[ \t]+BY[ \t]+RANDOM\s*\(|OFFSET[ \t]+(?:\d+|\?))", view="literals", inventory=True),
    rule(8, "Database result materialization, transaction, or durability", (*PYTHON, *WEB, "Rust", "SQL"),
         r"(?i)\.(?:fetchall|executemany|all|commit|rollback)\s*\(|\b(?:BEGIN(?: IMMEDIATE)?|FOR UPDATE|"
         r"ROLLBACK|COMMIT|journal_mode|busy_timeout|CREATE INDEX|ALTER TABLE)\b", view="literals", inventory=True),
    rule(8, "Python subprocess results and filesystem durability", PYTHON,
         r"\b(?:subprocess\.(?:run|Popen)|returncode|write_json_atomic|os\.(?:replace|fsync)|"
         r"check_output|rmtree)\b", inventory=True),
    rule(8, "Python HTTP response and status handling", PYTHON,
         r"\b(?:raise_for_status|status_code|iter_bytes|aiter_raw|StreamingResponse|FileResponse)\b|"
         r"\b(?:response|resp|res)\.json\s*\(", inventory=True),
    rule(8, "Web network requests and response consumption", WEB,
         r"\b(?:apiFetch|apiJson|fetch|getReader)\s*\(|\b(?:statusCode|response\.ok|res\.ok)\b|"
         r"\.(?:json|text)\(\s*\)", inventory=True),
    rule(8, "Shell HTTP or script pipeline can obscure the first failure", COMMANDS,
         r"\b(?:curl|wget)[ \t]+[^|\n]*(?<!\|)\|(?!\|)[ \t]*(?:sh|bash|head|jq|tee)\b|"
         r"\b(?:pg_dump|ffmpeg|python[23]?)\b[^|\n]*\|(?!\|)[ \t]*(?:tee|head|gzip)\b", view="literals"),
    rule(8, "Nginx buffering, request limits, and proxy deadlines", "Nginx",
         r"^[ \t]*(?:proxy_buffering|proxy_request_buffering|proxy_read_timeout|proxy_connect_timeout|"
         r"client_max_body_size|send_timeout)\b", inventory=True),

    rule(9, "Commented-out imports or route wiring", (*PYTHON, *WEB),
         r"^[ \t]*(?://|#)[ \t]*(?:import\b|@(?:app|router)\.|"
         r"(?:app|router)\.(?:include_router|mount)\(|<\w+)", view="comments"),
    rule(9, "Route, callback, or renderer registration", (*PYTHON, *WEB, "Lua"),
         r"^[ \t]*@(?:app|router)\.(?:get|post|put|patch|delete|websocket)\(|"
         r"\b(?:include_router|registerRoot|add_middleware|app\.mount|setHandler)\s*\(", inventory=True),
    rule(9, "Code markers that indicate incomplete or deferred work", (),
         r"(?i)\b(?:TODO|FIXME|not implemented|not yet supported|reserved for future|legacy|feature flag|deprecated)\b",
         view="comments", inventory=True),
    rule(9, "Beads or database task tooling references", (),
         r"(?<![\w])(?:\.beads\b|BEADS_DIR\b|BEADS_DB\b|\bbeads\b|\bbd[ \t]+(?:init|list|sync|ready|doctor|show|create)\b)",
         view="raw", inventory=True),
    rule(9, "Web empty event handler or keyboard and dialog wiring", (*WEB, "HTML"),
         r"\bon[A-Z]\w*\s*=\s*\{\s*\([^)]*\)\s*=>\s*\{\s*\}\s*\}|"
         r"(?i:\b(?:aria-modal|aria-label(?:ledby)?|inert|showModal|tabIndex|onCancel)\b)", inventory=True),
    rule(9, "CSS override and previously tracked visual markers", (*WEB, "CSS", "HTML"),
         r"(?i)!important\b|\b(?:backdrop-blur(?:-[\w-]+)?|rounded-2xl|(?:linear|radial)-gradient)\b",
         view="literals", inventory=True),
    rule(9, "Deployment traffic boundaries and health configuration", ("Nginx", "Python", "YAML", "Dockerfile", "Dotenv"),
         r"(?i)\b(?:forwarded[-_]allow[-_]ips|x-forwarded-(?:for|proto)|strict-transport-security|"
         r"rate_limit_(?:enabled|auth|mcp|process)|hsts_header|healthcheck)\b", view="literals", inventory=True),
    rule(9, "Docker shell-form startup or disabled health check", "Dockerfile",
         r"^[ \t]*(?i:(?:CMD|ENTRYPOINT)[ \t]+(?!\[)\S|HEALTHCHECK[ \t]+NONE\b)", view="literals"),
    rule(9, "Workflow, Compose, or Cargo concurrency and failure settings", ("YAML", "TOML"),
         r"^[ \t]*(?:timeout-minutes|concurrency|cancel-in-progress|restart|mem_limit|panic|opt-level|debug)\s*[:=]",
         view="literals", inventory=True),
    rule(9, "Requirements and environment settings can loosen bounds or checks", ("Requirements", "Dotenv", "INI", "Config"),
         r"(?i)^\s*(?:--(?:trusted-host|extra-index-url)\b|(?:[\w.-]*debug|[\w.-]*(?:verify|fail_fast|timeout|"
         r"max_connections|buffer_size))\s*[:=]\s*(?:off|false|true|0)\b)", view="literals", inventory=True),
    rule(9, "Markup embeds resource references or inline handlers", ("HTML", "XML"),
         r"<script\b|\bon(?:load|error|click|submit|keydown)\s*=|\b(?:href|src|xlink:href)\s*=",
         view="literals", inventory=True),

    # Independent backend review.
    rule(10, "Python fallback from an exception is returned or written into state", PYTHON,
         r"^(?P<indent>[ \t]*)except[^:\n]*:[ \t]*\n"
         r"(?:[ \t]*\n|(?P=indent)[ \t]+\S[^\n]*\n){0,4}?(?P=indent)[ \t]+"
         r"(?P<hit>(?P<value>[A-Za-z_]\w*)[ \t]*=[ \t]*(?:None|False|\[\]|\{\}))[ \t]*\n"
         r"(?P=indent)(?:[A-Za-z_]\w*(?:\[[^\]\n]+\]|\.\w+)[ \t]*=[ \t]*(?P=value)\b|return[ \t]+(?P=value)\b)"),
    rule(10, "Python applies a process timeout after a blocking pipe read", PYTHON,
         r"\b(?P<process>[A-Za-z_]\w*)\.stdout\.read\([^\n]*\)(?:[^\n]*\n){0,35}?"
         r"[^\n]*\b(?P=process)\.wait\(\s*timeout\s*="),
    rule(10, "Python async wait, join, or drain has no local deadline", PYTHON,
         r"^[ \t]*await[ \t]+[A-Za-z_][\w.]*\.(?:wait|join|drain)\(\s*\)", inventory=True),
    rule(10, "Python fancy indexing materializes an overlapping NumPy window", PYTHON,
         r"\bsliding_window_view\s*\([^()\n]{1,180}\)\[[A-Za-z_]\w*\]"),
    rule(10, "Python reads an entire network response with no byte count", PYTHON,
         r"\b(?:urlopen|getresponse|open_url)\s*\([^()\n]{0,220}\)\.read\(\s*\)"),
    rule(10, "Python API polling loop has an unconditional sleep", PYTHON,
         r"^[ \t]*while[ \t]+True:[ \t]*\n(?:[^\n]*\n){0,16}?"
         r"(?P<hit>[ \t]*(?:\w+\s*,\s*)?\w+\s*=\s*(?:\w+\.)?_request\([^\n]*\))"
         r"(?:[^\n]*\n){0,28}?[ \t]*time\.sleep\([^\n]*\)", inventory=True),
    rule(10, "Rust discards the status from a native FFmpeg operation", "Rust",
         r"^[ \t]*ff::(?:avcodec_send_(?:frame|packet)|avio_closep|av_seek_frame|av_dict_set)"
         r"\([\w.,& *()\[\]\n]*\);[ \t]*$"),
    rule(10, "Rust demux loop combines read errors with end of input", "Rust",
         r"\b(?:if|while)\b[^\n]*ff::av_read_frame\([^;\n]*?\)\s*(?:<\s*0|>=\s*0)"),

    # Independent frontend and operations review.
    rule(10, "Web async interval can overlap an unfinished callback", WEB, r"\bsetInterval\(\s*async\b"),
    rule(10, "Web reads a response body again after JSON parsing fails", WEB,
         r"\btry\s*\{[^{}]{0,180}\b(?P<response>[\w$]+)\.json\(\s*\)[^{}]{0,180}\}"
         r"\s*catch(?:\s*\([^()\n]*\))?\s*\{[^{}]{0,180}\b(?P=response)\.text\(\s*\)"),
    rule(10, "Web file creates an object URL without a local revoke call", WEB,
         r"\A(?![\s\S]*\brevokeObjectURL\s*\()[\s\S]*?(?P<hit>\bcreateObjectURL\s*\()"),
    rule(10, "Web error handler resets authentication state", WEB,
         r"\bcatch(?:\s*\([^()]*\))?\s*\{(?=[^{}]{0,250}\bclearToken\s*\()", inventory=True),
    rule(10, "Web rejected request is displayed as empty state", WEB,
         r"\.catch\(\s*(?:\([^()]*\)|[A-Za-z_$][\w$]*)\s*=>\s*set[A-Z]\w*"
         r"\(\s*(?:\[\s*\]|\{\s*\}|null)\s*\)\s*\)"),
    rule(10, "Web failed HTTP response becomes empty data", WEB,
         r"\.then\(\s*\(?\s*(?P<response>[$\w]+)\s*\)?\s*=>\s*(?P=response)\.ok\s*\?\s*"
         r"(?P=response)\.json\(\s*\)\s*:\s*(?:\{\s*[$\w]+\s*:\s*\[\s*\]\s*\}|\[\s*\])"),
    rule(10, "Lua discards the OBS JSON write result", "Lua",
         r"^[ \t]*(?P<hit>obs\.obs_data_save_json(?:_safe)?\s*\()"),
    rule(10, "Workflow JSON continues after an operation fails", "JSON",
         r'"(?:continueOnFail|neverError)"\s*:\s*true\b|"onError"\s*:\s*"continue(?:RegularOutput|ErrorOutput)"',
         view="literals", inventory=True),
)
