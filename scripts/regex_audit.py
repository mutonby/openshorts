#!/usr/bin/env python3
"""Run ten recursive, language-specific regex passes and index their locations."""

from __future__ import annotations

import argparse
import bisect
import io
import os
import posixpath
import re
import stat
import subprocess
import tokenize
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path, PurePosixPath
from urllib.parse import quote

if __package__:
    from .regex_audit_rules import PASSES, RULES, WEB
else:
    from regex_audit_rules import PASSES, RULES, WEB


ROOT = Path(__file__).resolve().parents[1]
SCOPES = ("runtime", "tests", "config", "docs")
WEB_EXTENSIONS = (".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts")
EXTENSIONS = {
    ".py": "Python", ".pyi": "Python", ".mako": "Mako", ".lua": "Lua", ".rs": "Rust",
    ".cu": "CUDA", ".cuh": "CUDA", ".ptx": "PTX", ".sh": "Shell", ".bash": "Shell", ".zsh": "Shell",
    ".css": "CSS", ".scss": "CSS", ".html": "HTML", ".svg": "XML", ".xml": "XML", ".sql": "SQL",
    ".yaml": "YAML", ".yml": "YAML", ".json": "JSON", ".jsonc": "JSON", ".toml": "TOML",
    ".ini": "INI", ".cfg": "INI", ".conf": "Config", ".md": "Markdown", ".txt": "Text",
    **{suffix: "TypeScript" if suffix in (".ts", ".tsx", ".mts", ".cts") else "JavaScript"
       for suffix in WEB_EXTENSIONS},
}
CODE = frozenset((*WEB, "Python", "Mako", "Lua", "Rust", "CUDA", "PTX", "Shell", "CSS", "HTML", "XML"))
REPORTS = {"docs/regex-code-audit.md", "docs/regex-code-audit-10-pass.md", "docs/regex-audit-findings.md"}
TEST_NAME = re.compile(r"(?:^|/)(?:tests?|__tests__)/|(?:\.test|\.spec)\.")
SHEBANG = re.compile(rb"^#![^\r\n]*\b(sh|bash|dash|zsh|ksh|python[\d.]*|node(?:js)?|lua[\d.]*)\b")
ENV_ASSIGNMENT = re.compile(r"^#?[ \t]*([A-Z][A-Z_0-9]+)=", re.M)
DEFINITION = re.compile(r"^(?:(?:async\s+)?def|class)\s+([A-Za-z_]\w*)\s*(?:\[|\(|:)", re.M)
EXPORT = re.compile(r"^export\s+(?:default\s+)?(?:async\s+)?(?:function|class|const|let|type|interface)\s+([\w$]+)", re.M)
RELATIVE_IMPORT = re.compile(r"""\b(?:from\s+|import\s*(?:\(\s*)?|require\(\s*)['\"](\.\.?/[^'\"\n]+)['\"]""")
WORD = re.compile(r"\b[A-Za-z_]\w*\b")
PY_STRING_TYPES = {getattr(tokenize, kind, -1) for kind in (
    "STRING", "FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END", "TSTRING_START", "TSTRING_MIDDLE", "TSTRING_END",
)}


QUOTES = r'''"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*' '''.rstrip()
C_COMMENT = r"//[^\n]*|/\*[\s\S]*?\*/"
HASH_COMMENT = r"(?<!\S)#[^\n]*"
PLAIN_COMMENT = {
    **{language: C_COMMENT for language in (*WEB, "Rust", "CUDA", "PTX", "JSON")},
    "CSS": r"/\*[\s\S]*?\*/", "Shell": HASH_COMMENT, "Dockerfile": HASH_COMMENT,
    "Nginx": HASH_COMMENT, "YAML": HASH_COMMENT, "TOML": HASH_COMMENT, "Dotenv": HASH_COMMENT,
    "Requirements": HASH_COMMENT, "INI": r"^[ \t]*[;#][^\n]*", "Config": HASH_COMMENT,
    "SQL": r"--[^\n]*|/\*[\s\S]*?\*/",
    "Lua": r"--\[(?P<comment_equals>=*)\[[\s\S]*?\](?P=comment_equals)\]|--[^\n]*",
    "HTML": r"<!--[\s\S]*?-->", "XML": r"<!--[\s\S]*?-->",
    "Mako": r"^[ \t]*##[^\n]*|<%doc>[\s\S]*?</%doc>|" + HASH_COMMENT,
}
STRING_TOKENS = {
    **{language: QUOTES + r"|`(?:\\[\s\S]|[^`\\])*`" for language in (*WEB, "Shell", "Dockerfile")},
    "Rust": (r'\b(?:br|r)(?P<hashes>#*)"[\s\S]*?"(?P=hashes)|"(?:\\[\s\S]|[^"\\])*"'
             r"|'(?:\\(?:u\{[a-fA-F0-9_]+\}|x[a-fA-F0-9]{2}|.)|[^'\\\n])'"),
    "Lua": QUOTES + r"|\[(?P<equals>=*)\[[\s\S]*?\](?P=equals)\]",
    "PTX": r'"(?:\\.|[^"\\\n])*"',
}
LEXERS = {
    language: re.compile(fr"(?P<comment>{comment})|(?P<string>{STRING_TOKENS.get(language, QUOTES)})", re.M)
    for language, comment in PLAIN_COMMENT.items()
}


def git(root, *args, input_data=None):
    return subprocess.run(["git", *args], cwd=root, input=input_data, stdout=subprocess.PIPE, check=True).stdout


def file_language(name, first_bytes=b""):
    path = PurePosixPath(name)
    if path.name.startswith(("Dockerfile", "Containerfile")):
        return "Dockerfile"
    if path.name == ".env.example":
        return "Dotenv"
    if path.name in (".gitignore", ".dockerignore"):
        return "Ignore"
    if path.name in ("LICENSE", "NOTICE", "YUNET-LICENSE"):
        return "Text"
    if path.name.startswith("requirements") and path.suffix in (".txt", ".lock"):
        return "Requirements"
    if path.name.startswith("nginx") and path.suffix == ".conf":
        return "Nginx"
    if path.name.endswith(".py.mako"):
        return "Mako"
    if path.suffix in EXTENSIONS:
        return EXTENSIONS[path.suffix]
    if not path.suffix and (shebang := SHEBANG.match(first_bytes)):
        interpreter = shebang[1]
        if interpreter.startswith(b"python"):
            return "Python"
        if interpreter.startswith(b"lua"):
            return "Lua"
        if interpreter.startswith(b"node"):
            return "JavaScript"
        return "Shell"
    return None


def file_scope(name, language):
    if TEST_NAME.search(name):
        return "tests"
    if language in ("Markdown", "Text"):
        return "docs"
    return "runtime" if language in CODE else "config"


def blank(text):
    return re.sub(r"[^\n]", " ", text)


def masked(text, spans, *, keep_spans=False, mark_strings=False):
    output = []
    left = 0
    for start, end, comment in spans:
        before, token = text[left:start], text[start:end]
        if keep_spans:
            output.extend((blank(before), token))
        else:
            replacement = blank(token)
            if mark_strings and not comment:
                # Retain a value without making `return "message"` look like a bare return.
                replacement = replacement.replace(" ", "\ufffc", 1)
            output.extend((before, replacement))
        left = end
    output.append(blank(text[left:]) if keep_spans else text[left:])
    return "".join(output)


def python_spans(text, line_starts):
    try:
        for item in tokenize.generate_tokens(io.StringIO(text).readline):
            if item.type == tokenize.COMMENT or item.type in PY_STRING_TYPES:
                start, end = (line_starts[line - 1] + column for line, column in (item.start, item.end))
                yield start, end, item.type == tokenize.COMMENT
    except (IndentationError, tokenize.TokenError):
        # Keep tokens gathered before malformed source interrupted tokenization.
        return


@dataclass
class Source:
    name: str
    language: str
    text: str

    @cached_property
    def scope(self):
        return file_scope(self.name, self.language)

    @cached_property
    def line_starts(self):
        return [0, *(match.end() for match in re.finditer("\n", self.text))]

    def line(self, offset):
        return bisect.bisect_right(self.line_starts, offset)

    @cached_property
    def spans(self):
        if self.language == "Python":
            return list(python_spans(self.text, self.line_starts))
        lexer = LEXERS.get(self.language)
        return [(match.start(), match.end(), match["comment"] is not None)
                for match in lexer.finditer(self.text)] if lexer else []

    @cached_property
    def code(self):
        return masked(self.text, self.spans, mark_strings=True) if self.spans else self.text

    @cached_property
    def literals(self):
        return masked(self.text, (span for span in self.spans if span[2]))

    @cached_property
    def comments(self):
        if self.language in ("Markdown", "Text", "Ignore"):
            return self.text
        return masked(self.text, (span for span in self.spans if span[2]), keep_spans=True)

    def view(self, name):
        return self.text if name == "raw" else getattr(self, name)


@dataclass
class Inventory:
    files: list[Source] = field(default_factory=list)
    excluded: Counter = field(default_factory=Counter)
    folders: dict[str, list[int]] = field(default_factory=lambda: defaultdict(lambda: [0, 0]))

    def record(self, name, *, source=None, excluded=None):
        for parent in PurePosixPath(name).parents:
            counts = self.folders[str(parent)]
            counts[0] += 1
            counts[1] += int(source is not None)
        if source is None:
            self.excluded[excluded] += 1
        else:
            self.files.append(source)


def excluded_file(name, outputs):
    path = PurePosixPath(name)
    if name in REPORTS or name in outputs:
        return "audit report"
    if any(part.endswith(".egg-info") for part in path.parts) or path.name.endswith("lock.json") or path.name == "Cargo.lock":
        return "dependency lock or build metadata"
    if path.name == ".env" or (path.name.startswith(".env.") and path.name != ".env.example"):
        return "private environment file"
    return None


def record_text(inventory, name, data, language):
    language = language or file_language(name, data[:256])
    if not language or b"\0" in data:
        inventory.record(name, excluded="asset, binary, or unsupported file type")
        return
    decoded = data.decode("utf-8-sig", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    inventory.record(name, source=Source(name, language, decoded))


def working_tree(root, outputs):
    inventory = Inventory()
    names = set(os.fsdecode(name) for name in git(root, "ls-files", "-z", "--cached", "--others",
                                                "--exclude-standard").split(b"\0") if name)
    for name in sorted(names):
        if excluded := excluded_file(name, outputs):
            inventory.record(name, excluded=excluded)
            continue
        path = root / name
        try:
            if path.resolve() != path:
                inventory.record(name, excluded="symbolic link")
                continue
            mode = path.stat().st_mode
            language = file_language(name)
            if not stat.S_ISREG(mode) or (not language and path.suffix):
                inventory.record(name, excluded="asset, binary, or unsupported file type")
                continue
            with path.open("rb") as source:
                header = source.read(256)
                if not (language := language or file_language(name, header)):
                    inventory.record(name, excluded="asset, binary, or unsupported file type")
                    continue
                record_text(inventory, name, header + source.read(), language)
        except FileNotFoundError:
            inventory.record(name, excluded="absent from working tree")
        except (OSError, RuntimeError):
            inventory.record(name, excluded="unreadable path")
    return inventory


def revision_tree(root, revision, outputs):
    inventory = Inventory()
    revision = git(root, "rev-parse", "--verify", "--end-of-options", revision + "^{commit}").strip().decode()
    objects = []
    for entry in git(root, "ls-tree", "-rz", revision).split(b"\0"):
        if not entry:
            continue
        metadata, path = entry.split(b"\t", 1)
        mode, kind, oid = metadata.split()
        name = os.fsdecode(path)
        language = file_language(name)
        if excluded := excluded_file(name, outputs):
            inventory.record(name, excluded=excluded)
        elif mode == b"120000":
            inventory.record(name, excluded="symbolic link")
        elif kind != b"blob" or (not language and (PurePosixPath(name).suffix or mode != b"100755")):
            inventory.record(name, excluded="asset, binary, or unsupported file type")
        else:
            objects.append((name, language, oid))
    objects.sort()
    if objects:
        data = io.BytesIO(git(root, "cat-file", "--batch", input_data=b"".join(oid + b"\n" for _, _, oid in objects)))
        for name, language, oid in objects:
            header = data.readline().split()
            if len(header) != 3 or header[:2] != [oid, b"blob"]:
                raise RuntimeError(f"Git did not return a blob for {name!r}")
            record_text(inventory, name, data.read(int(header[2])), language)
            if data.read(1) != b"\n":
                raise RuntimeError(f"Git returned a truncated blob for {name!r}")
    return inventory


REFERENCE_RULES = (
    "Definitions or exports with one runtime word hit",
    "Frontend or renderer modules without a relative runtime importer",
    "Sample settings without a literal runtime or configuration reference",
)


def reference_matches(sources):
    words = Counter()
    imports = set()
    matches = {label: defaultdict(set) for label in REFERENCE_RULES}
    for file in sources:
        if file.scope in ("runtime", "config") and file.name != ".env.example":
            words.update(WORD.findall(file.literals))
        if file.scope == "runtime" and file.language in WEB:
            for match in RELATIVE_IMPORT.finditer(file.literals):
                target = posixpath.normpath(posixpath.join(posixpath.dirname(file.name), match[1].split("?", 1)[0]))
                imports.update((target, *(target + ext for ext in WEB_EXTENSIONS),
                                *(target + "/index" + ext for ext in WEB_EXTENSIONS)))
                if target.endswith(".js"):
                    imports.update(target[:-3] + ext for ext in (".ts", ".tsx"))
    for file in sources:
        if file.name == ".env.example":
            matches[REFERENCE_RULES[2]][file.name].update(file.line(hit.start()) for hit in ENV_ASSIGNMENT.finditer(file.text)
                                                          if not words[hit[1]])
        if file.scope != "runtime":
            continue
        definition = DEFINITION if file.language == "Python" else EXPORT if file.language in WEB else None
        if definition:
            matches[REFERENCE_RULES[0]][file.name].update(file.line(hit.start()) for hit in definition.finditer(file.code)
                                                          if not hit[1].startswith("__") and words[hit[1]] == 1)
        if file.language in WEB and file.name.startswith(("dashboard/src/", "remotion/src/", "render-service/src/")):
            if file.name not in imports:
                matches[REFERENCE_RULES[1]][file.name].add(1)
    return matches


@dataclass(frozen=True)
class PassStats:
    files_checked: int
    rules: int
    matches: int
    new_locations: int


@dataclass
class Result:
    inventory: Inventory
    matches: dict
    passes: list[PassStats]


def scan(revision=None, *, root=ROOT, outputs=()):
    root = Path(root).resolve()
    inventory = revision_tree(root, revision, outputs) if revision else working_tree(root, outputs)
    index = {}
    passes = []
    seen = set()
    for number in range(1, len(PASSES) + 1):
        rules = [rule for rule in RULES if rule.pass_number == number]
        matches = {rule.label: defaultdict(set) for rule in rules}
        for file in inventory.files:
            for rule in rules:
                if rule.languages and file.language not in rule.languages:
                    continue
                for hit in rule.pattern.finditer(file.view(rule.view)):
                    groups = hit.groupdict()
                    location = next((hit.start(group) for group in ("hit", "cleanup") if groups.get(group)), hit.start())
                    matches[rule.label][file.name].add(file.line(location))
        if number == 9:
            matches.update(reference_matches(inventory.files))
        locations = {(path, line) for files in matches.values() for path, lines in files.items() for line in lines}
        passes.append(PassStats(len(inventory.files), len(matches),
                                sum(len(lines) for files in matches.values() for lines in files.values()),
                                len(locations - seen)))
        seen.update(locations)
        index.update({label: {path: sorted(lines) for path, lines in files.items() if lines}
                      for label, files in matches.items()})
    return Result(inventory, index, passes)


def file_label(name):
    return re.sub(r"([\\|\[\]`])", r"\\\1", name).replace("\r", " ").replace("\n", " ")


def render(current, baseline=None, details=False, *, link_prefix="../"):
    files = current.inventory.files
    scopes = Counter(file.scope for file in files)
    languages = defaultdict(Counter)
    for file in files:
        languages[file.language][file.scope] += 1
    lookup = {file.name: file for file in files}
    definitions = {rule.label: rule for rule in RULES}
    lines = ["# OpenShorts ten-pass regex audit", "",
             f"Scanned **{len(files)} files** across **{sum(checked > 0 for _, checked in current.inventory.folders.values())} "
             f"repository folders**, including the root. The Git inventory contained "
             f"**{current.inventory.folders.get('.', [0, 0])[0]} paths**.", "",
             "Each pass used a different rule group on the same recursive file inventory. "
             "Counts are unique file-and-line pairs within each rule. One line can match several rules. "
             "A candidate calls for control-flow review. Inventory rules provide surrounding context.", "",
             "## Coverage by language", "", "| Language | Runtime | Tests | Config | Docs | Total |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for language, counts in sorted(languages.items()):
        lines.append(f"| {language} | " + " | ".join(str(counts[scope]) for scope in SCOPES) + f" | {sum(counts.values())} |")
    lines.append("| **Total** | " + " | ".join(str(scopes[scope]) for scope in SCOPES) + f" | {len(files)} |")
    lines.extend(["", "## Ten passes", "", "| Pass | Focus | Files checked | Rules | Rule-line matches | New locations |",
                  "| ---: | --- | ---: | ---: | ---: | ---: |"])
    for number, (name, row) in enumerate(zip(PASSES, current.passes), 1):
        lines.append(f"| {number} | {name} | {row.files_checked} | {row.rules} | {row.matches} | {row.new_locations} |")
    lines.extend(["", "New locations are file-and-line pairs first seen in that pass.", "",
                  "## Coverage by folder", "", "| Folder | Git paths below folder | Files scanned below folder |",
                  "| --- | ---: | ---: |"])
    for folder, (paths, checked) in sorted(current.inventory.folders.items()):
        lines.append(f"| {file_label(folder)} | {paths} | {checked} |")
    lines.extend(["", "Git-ignored paths are outside this inventory, including dependencies, caches, build outputs and local media.", ""])
    if current.inventory.excluded:
        lines.extend(["| Excluded Git paths | Count |", "| --- | ---: |"])
        for description, total in sorted(current.inventory.excluded.items()):
            lines.append(f"| {description} | {total} |")
    lines.extend(["", "## Rules and counts", "",
                  "| Pass | Rule | Kind | Languages | Runtime | Tests | Config | Docs |" + (" Baseline |" if baseline else ""),
                  "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |" + (" ---: |" if baseline else "")])
    for label, matches in current.matches.items():
        rule = definitions.get(label)
        number = rule.pass_number if rule else 9
        kind = "Inventory" if rule is None or rule.inventory else "Candidate"
        rule_languages = ", ".join(rule.languages) if rule and rule.languages else "All"
        counts = Counter()
        for path, locations in matches.items():
            counts[lookup[path].scope] += len(locations)
        total = " | ".join(str(counts[scope]) for scope in SCOPES)
        prior = f" {sum(map(len, baseline.matches[label].values()))} |" if baseline else ""
        lines.append(f"| {number} | {label} | {kind} | {rule_languages} | {total} |" + prior)
    if details:
        lines.extend(["", "## File and line index", "", "The scanner reports locations without copying source text."])
        for label, matches in current.matches.items():
            if not matches:
                continue
            lines.extend(["", "<details>", f"<summary>{label}</summary>", "", "| File | Lines |", "| --- | --- |"])
            for path, locations in sorted(matches.items()):
                link = f"{link_prefix}{quote(path)}#L{locations[0]}"
                lines.append(f"| [{file_label(path)}]({link}) | {', '.join(map(str, locations))} |")
            lines.extend(["", "</details>"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", help="Git revision to compare against with the same rules")
    parser.add_argument("--details", action="store_true", help="Include the full path and line index")
    parser.add_argument("--output", type=Path, help="Write the Markdown report to this file")
    args = parser.parse_args()
    output = args.output.resolve() if args.output else None
    outputs = (output.relative_to(ROOT).as_posix(),) if output and output.is_relative_to(ROOT) else ()
    link_prefix = quote(os.path.relpath(ROOT, output.parent)) + "/" if output else "../"
    current = scan(outputs=outputs)
    baseline = scan(args.baseline, outputs=outputs) if args.baseline else None
    report = render(current, baseline, args.details, link_prefix=link_prefix)
    if output:
        output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
