"""Every billing, API-key and account-deletion route refuses an API key (H-17).

test_session_only_billing checked the handlers' source text for the name of
the session check (a comment satisfied it) and its list missed pause and
unpause. Here each route the routers declare is called, with a body its own
model accepts, carrying an ``osk_`` key: it must answer 403 before touching
the database. A route added later is covered without editing this file.
"""
import importlib

import pytest

ROUTERS = ("cloud.cancellation", "cloud.api_keys", "cloud.account", "cloud.billing")
# Called by Stripe or by the browser before anyone signs in: no account, so
# no key question (the webhook checks Stripe's signature instead).
PUBLIC = {("POST", "/api/stripe/webhook"), ("GET", "/api/billing/plans"), ("GET", "/api/pricing")}
KEY = {"Authorization": "Bearer osk_" + "a" * 40}


def _value(schema, defs):
    if "$ref" in schema:
        return _value(defs[schema["$ref"].rsplit("/", 1)[-1]], defs)
    for key in ("anyOf", "oneOf", "allOf"):
        if key in schema:
            options = [s for s in schema[key] if s.get("type") != "null"]
            return _value(options[0], defs)
    if "enum" in schema:
        return schema["enum"][0]
    if "const" in schema:
        return schema["const"]
    kind = schema.get("type")
    if kind == "string":
        return "x" * max(1, schema.get("minLength", 12))
    if kind in ("integer", "number"):
        return max(1, schema.get("minimum", 1))
    if kind == "boolean":
        return True
    if kind == "array":
        return []
    if kind == "object":
        return _body(schema, defs)
    return None


def _body(schema, defs):
    props = schema.get("properties", {})
    return {name: _value(props[name], defs) for name in schema.get("required", [])}


def _valid_body(route):
    params = route.dependant.body_params
    if not params:
        return None
    model = params[0].field_info.annotation
    schema = model.model_json_schema()
    return _body(schema, schema.get("$defs", {}))


def _routes():
    found = []
    for name in ROUTERS:
        try:
            module = importlib.import_module(name)
        except ImportError as e:    # cloud.billing needs stripe (CI installs it)
            found.append(pytest.param(None, None, None, marks=pytest.mark.skip(
                reason=f"could not import {name!r}: {e}")))
            continue
        for route in module.router.routes:
            for method in sorted(route.methods - {"HEAD"}):
                if (method, route.path) in PUBLIC:
                    continue
                found.append(pytest.param(module, route, method, id=f"{method} {route.path}"))
    return found


@pytest.mark.parametrize("module,route,method", _routes())
def test_route_refuses_an_api_key(module, route, method):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    app = FastAPI()
    app.include_router(module.router)
    path = route.path
    for param in route.dependant.path_params:
        path = path.replace("{" + param.name + "}", "x")
    response = TestClient(app, raise_server_exceptions=False).request(
        method, path, headers=KEY, json=_valid_body(route))
    assert response.status_code == 403, f"{method} {route.path}: {response.status_code} {response.text[:200]}"


def test_pause_and_unpause_are_covered():
    paths = {p.id for p in _routes() if p.id}
    assert "POST /api/billing/pause" in paths and "POST /api/billing/unpause" in paths
    assert "DELETE /api/account" in paths and "POST /api/keys" in paths
