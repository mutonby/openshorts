"""The dashboard's trailing-slash redirect stays on the site (dashboard/nginx.conf)."""
import os
import re

import pytest

CONF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "dashboard", "nginx.conf")


def _redirect(path):
    with open(CONF, encoding="utf-8") as f:
        rules = re.findall(r"^\s*rewrite (\S+) /\$1 permanent;", f.read(), re.M)
    assert len(rules) == 1
    m = re.search(rules[0], path)
    return f"/{m.group(1)}" if m else None


@pytest.mark.parametrize("path,target", [
    ("/alternatives/", "/alternatives"), ("/mcp/", "/mcp"),
    ("/platforms/youtube-shorts/", "/platforms/youtube-shorts"), ("/a b/c.html/", "/a b/c.html"),
])
def test_a_page_loses_its_trailing_slash(path, target):
    assert _redirect(path) == target


@pytest.mark.parametrize("path", ["/", "//x.example/", "/\\x.example/", "/\\/x.example/",
                                  "/a/\\x.example/", "/alternatives"])
def test_anything_else_is_not_redirected(path):
    assert _redirect(path) is None
