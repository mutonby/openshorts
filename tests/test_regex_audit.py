from pathlib import Path
import subprocess

from scripts import regex_audit


def _repo(tmp_path):
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    return tmp_path


def _put(root, name, content):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_passes_cover_nested_languages_and_do_not_match_source_examples(tmp_path):
    root = _repo(tmp_path)
    _put(root, "server/deep/handlers.py", '''# except OSError: pass
"""except RuntimeError: pass"""
import warnings
try:
    open_local_file()
except OSError:  # missing file becomes an empty result
    pass
warnings.filterwarnings("ignore")
try:
    perform_job()
finally:
    if cancelled:
        return_result()
    return False
try:
    inspect_job()
except LookupError:
    return "checked error message"
''')
    _put(root, "ui/deep/worker.tsx", '''/* catch {} */
const demo = `setInterval(async () => {})`;
setInterval(async () => { await update(); }, 1000);
try { state = await reply.json(); } catch { state = await reply.text(); }
const url = URL.createObjectURL(output);
try { await update(); } catch { return "checked error message"; }
''')
    _put(root, "native/deep/decoder.rs", '''let demo = r##"todo!(\"sample\"); let _ = sender.send(message);"##;
let _ = sender.send(message);
if ff::av_read_frame(ctx, pkt) < 0 { break; }
''')
    _put(root, "integrations/obs/deep/bridge.lua", '''--[=[
obs.obs_data_save_json(payload, filename)
]=]
obs.obs_data_save_json(payload, filename)
''')
    _put(root, "native/deep/kernel.cu", 'const char *demo = "cudaMalloc";\ncudaMemcpy(dst, src, size, kind);\n')
    _put(root, "native/deep/kernel.ptx", '.local .align 8 .b8 local_mem[8];\nld.local.u32 %r1, [local_mem];\n')
    _put(root, "bin/deep/wrapper", "#!/usr/bin/env -S bash -eu\n# cmd || true\ncmd || :\n")
    _put(root, "db/deep/sample.sql", "-- SELECT * FROM sample;\nselect * from sample;\n")
    _put(root, ".github/workflows/build.yml", "jobs:\n  task:\n    continue-on-error: true\n")
    _put(root, "deploy/deep/Dockerfile.dev", "FROM local_fixture\nCMD python -m demo\n")
    _put(root, "deploy/deep/nginx.conf", "proxy_read_timeout 2s;\n")
    _put(root, "ui/deep/main.css", ".card { color: red !important; }\n")
    _put(root, "ui/deep/index.html", "<script src='main.js'></script>\n")

    report = regex_audit.scan(root=root)
    assert len(report.passes) == 10
    assert all(row.files_checked == 13 and row.rules > 0 for row in report.passes)
    assert report.inventory.folders["."] == [13, 13]
    assert report.inventory.folders["native/deep"] == [3, 3]
    checks = {
        "Python handler discards failure or returns an empty result": ("server/deep/handlers.py", [6]),
        "Python warnings explicitly hidden": ("server/deep/handlers.py", [8]),
        "Python control flow inside finally can discard an earlier failure": ("server/deep/handlers.py", [14]),
        "Web async interval can overlap an unfinished callback": ("ui/deep/worker.tsx", [3]),
        "Web reads a response body again after JSON parsing fails": ("ui/deep/worker.tsx", [4]),
        "Web file creates an object URL without a local revoke call": ("ui/deep/worker.tsx", [5]),
        "Rust ignored result from a resource operation": ("native/deep/decoder.rs", [2]),
        "Rust demux loop combines read errors with end of input": ("native/deep/decoder.rs", [3]),
        "Lua discards the OBS JSON write result": ("integrations/obs/deep/bridge.lua", [4]),
        "CUDA allocation, copy, or manual buffer access": ("native/deep/kernel.cu", [2]),
        "PTX local memory or global-memory access": ("native/deep/kernel.ptx", [1, 2]),
        "Shell command status explicitly ignored": ("bin/deep/wrapper", [3]),
        "SQL statement can materialize a large result or change many rows": ("db/deep/sample.sql", [2]),
        "Workflow step allowed to fail": (".github/workflows/build.yml", [3]),
        "Docker shell-form startup or disabled health check": ("deploy/deep/Dockerfile.dev", [2]),
        "Nginx buffering, request limits, and proxy deadlines": ("deploy/deep/nginx.conf", [1]),
        "CSS override and previously tracked visual markers": ("ui/deep/main.css", [1]),
        "Markup embeds resource references or inline handlers": ("ui/deep/index.html", [1]),
    }
    for rule, (name, lines) in checks.items():
        assert report.matches[rule] == {name: lines}, rule
    assert not report.matches["Web catch block is empty or returns an empty value"]


def test_scope_and_reference_resolution_cover_live_wiring(tmp_path):
    root = _repo(tmp_path)
    _put(root, ".env.example", "ENABLE_FEATURE=1\nMISSING_SETTING=1\n")
    _put(root, "server/feature.py", 'from os import getenv\nENABLED = getenv("ENABLE_FEATURE")\n')
    _put(root, "dashboard/src/main.tsx", 'export { Widget } from "./nested";\n')
    _put(root, "dashboard/src/nested/index.tsx", "export const Widget = true;\n")
    _put(root, "dashboard/src/feature.test.tsx", "// @ts-expect-error\nexport const test = false;\n")
    result = regex_audit.scan(root=root)
    assert result.matches[regex_audit.REFERENCE_RULES[1]] == {"dashboard/src/main.tsx": [1]}
    assert result.matches[regex_audit.REFERENCE_RULES[2]] == {".env.example": [2]}
    assert result.matches["Web type-check or lint suppression"] == {"dashboard/src/feature.test.tsx": [1]}
    assert next(file.scope for file in result.inventory.files if file.name.endswith(".test.tsx")) == "tests"


def test_revision_inventory_handles_odd_paths_and_index_keeps_source_private(tmp_path):
    root = _repo(tmp_path)
    shell = _put(root, "bin/fixture", "#!/bin/sh\nrun_job || true\n")
    shell.chmod(0o755)
    odd_path = "nested/odd [name]\ncase.py"
    _put(root, odd_path, 'private_marker = "value_should_not_leave_source"\ntry: task()\nexcept Exception: pass\n')
    _put(root, ".gitignore", "vendor/\n")
    _put(root, "vendor/use.py", "try: task()\nexcept Exception: pass\n")
    _put(root, ".env.local", "KEY=private_fixture\n")
    _put(root, "docs/audit.md", "prior report\n")
    (root / "link.py").symlink_to(Path(odd_path))
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(["git", "-c", "user.name=Audit Test", "-c", "user.email=audit@example.invalid",
                    "commit", "--quiet", "--message", "fixture"], cwd=root, check=True)
    _put(root, "nested/new.py", "try: task()\nexcept Exception: pass\n")
    shell.unlink()

    result = regex_audit.scan(root=root, outputs=("docs/audit.md",))
    baseline = regex_audit.scan("HEAD", root=root, outputs=("docs/audit.md",))
    assert result.inventory.excluded == {"absent from working tree": 1, "private environment file": 1,
                                         "audit report": 1, "symbolic link": 1}
    assert baseline.matches["Shell command status explicitly ignored"] == {"bin/fixture": [2]}
    assert result.matches["Python bare or broad exception handler"] == {"nested/new.py": [2], odd_path: [3]}
    assert baseline.matches["Python bare or broad exception handler"] == {odd_path: [3]}
    rendered = regex_audit.render(result, baseline, True)
    assert "odd%20%5Bname%5D%0Acase.py#L3" in rendered
    assert "private_fixture" not in rendered and "value_should_not_leave_source" not in rendered


def test_rule_catalog_has_distinct_labels_and_delivered_review_rules():
    labels = [rule.label for rule in regex_audit.RULES]
    assert len(labels) == len(set(labels))
    assert {rule.pass_number for rule in regex_audit.RULES} == set(range(1, 11))
    assert all(rule.view in {"code", "raw", "comments", "literals"} for rule in regex_audit.RULES)
