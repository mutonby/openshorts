"""Private durable records for a single-owner self-hosted installation."""
import ipaddress
import hashlib
import json
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import HTTPException


def require_local_admin(request):
    def loopback(name):
        try:
            return ipaddress.ip_address(name).is_loopback
        except ValueError:
            return name == "localhost"

    host = request.client.host if request.client else ""
    local = loopback(host)
    if not local and os.environ.get("LOCAL_ALLOW_REMOTE_ADMIN") != "1":
        raise HTTPException(403, "Local administration is only available on this computer.")
    try:
        authority = urlsplit("//" + request.headers.get("host", ""))
        trusted_host = authority.hostname or ""
        if (not trusted_host or authority.username or authority.password or authority.path or authority.query
                or authority.fragment or authority.port == 0):
            raise ValueError
    except ValueError:
        raise HTTPException(403, "Invalid local administration host.") from None
    allowed_hosts = {value.strip().lower() for value in os.environ.get("LOCAL_ADMIN_HOSTS", "").split(",") if value.strip()}
    if not loopback(trusted_host) and trusted_host.lower() not in allowed_hosts:
        raise HTTPException(403, "This host cannot administer the local installation.")
    origin = request.headers.get("origin")
    if origin:
        try:
            parsed = urlsplit(origin)
            name = parsed.hostname or ""
            if (parsed.scheme not in ("http", "https") or not name or parsed.username or parsed.password
                    or parsed.path not in ("", "/") or parsed.query or parsed.fragment or parsed.port == 0):
                raise ValueError
        except ValueError:
            raise HTTPException(403, "Invalid local administration origin.") from None
        trusted = loopback(name)
        allowed = {value.strip() for value in os.environ.get("LOCAL_ADMIN_ORIGINS", "").split(",") if value.strip()}
        if not trusted and origin not in allowed:
            raise HTTPException(403, "This origin cannot administer the local installation.")


class Store:
    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.directory = self._private_directory()
        self.path = self.directory / "state.sqlite3"

    def _private_directory(self):
        explicit = os.environ.get("LOCAL_STATE_DIR")
        ancestor = self.output_dir
        while not ancestor.exists() and ancestor != ancestor.parent:
            ancestor = ancestor.parent
        if explicit or not os.access(ancestor, os.W_OK):
            base = Path(explicit) if explicit else Path(os.environ.get("XDG_STATE_HOME", str(Path.home() / ".local" / "state"))) / "openshorts"
            identity = hashlib.sha256(str(self.output_dir.resolve()).encode()).hexdigest()[:20]
            return base / identity
        directory = self.output_dir / ".local-workflows"
        # A native CLI and a container can share project files while running
        # as different OS users. Their private provider settings must not be
        # opened or chmod'ed across that boundary.
        if hasattr(os, "getuid"):
            try:
                if directory.lstat().st_uid != os.getuid():
                    return directory.with_name(directory.name + "-" + str(os.getuid()))
            except FileNotFoundError:
                pass
        return directory

    @contextmanager
    def transaction(self):
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        selected = self._private_directory()
        if selected != self.directory:
            self.directory = selected
            self.path = self.directory / "state.sqlite3"
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self.directory.is_symlink() or self.path.is_symlink():
            raise ValueError("The local settings store cannot be a symbolic link")
        os.chmod(self.directory, 0o700)
        connection = sqlite3.connect(self.path, timeout=20)
        os.chmod(self.path, 0o600)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA busy_timeout=20000")
            connection.execute("CREATE TABLE IF NOT EXISTS records (collection TEXT NOT NULL, id TEXT NOT NULL, data TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL, PRIMARY KEY(collection,id))")
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def read(connection, collection, ident):
        row = connection.execute("SELECT data FROM records WHERE collection=? AND id=?", (collection, ident)).fetchone()
        return json.loads(row[0]) if row else None

    @staticmethod
    def write(connection, collection, ident, data):
        encoded = json.dumps(data, ensure_ascii=False, allow_nan=False)
        if len(encoded.encode()) > 1024 * 1024:
            raise ValueError("The record is too large.")
        now = time.time()
        connection.execute("INSERT INTO records(collection,id,data,created,updated) VALUES(?,?,?,?,?) ON CONFLICT(collection,id) DO UPDATE SET data=excluded.data,updated=excluded.updated", (collection, ident, encoded, now, now))
        return data

    def get(self, collection, ident):
        with self.transaction() as connection:
            return self.read(connection, collection, ident)

    def put(self, collection, ident, data):
        with self.transaction() as connection:
            return self.write(connection, collection, ident, data)

    def all(self, collection, limit=500):
        with self.transaction() as connection:
            if limit is None:
                rows = connection.execute("SELECT data FROM records WHERE collection=? ORDER BY updated DESC", (collection,))
            else:
                rows = connection.execute("SELECT data FROM records WHERE collection=? ORDER BY updated DESC LIMIT ?", (collection, min(limit, 5000)))
            return [json.loads(row[0]) for row in rows]

    def delete(self, collection, ident):
        with self.transaction() as connection:
            connection.execute("DELETE FROM records WHERE collection=? AND id=?", (collection, ident))
