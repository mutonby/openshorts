"""Private durable records for a single-owner self-hosted installation.

Who counts as "this computer" for the owner routes (``require_local_admin``):
a loopback peer with no forwarding header, or a peer listed in
``LOCAL_ADMIN_PEERS`` (comma separated addresses, networks or names resolved
through the local DNS, e.g. ``frontend``: the docker-compose dashboard
container whose dev proxy forwards the browser's requests). The Host must be
loopback or in ``LOCAL_ADMIN_HOSTS`` (``backend`` under compose), the browser
Origin loopback or in ``LOCAL_ADMIN_ORIGINS``. ``LOCAL_ALLOW_REMOTE_ADMIN=1``
still trusts every peer (a private deployment behind its own access control).

A damaged ``state.sqlite3`` never stops the API: it is moved aside as
``state.sqlite3.corrupt-<time>-<pid>`` (with its -wal/-shm), never deleted,
and a fresh store starts in its place (``Store.reader``).
"""
import fcntl
import ipaddress
import hashlib
import json
import os
import socket
import sqlite3
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import HTTPException

RECORD_STATUS = "json_extract(data, '$.status')"
WORKFLOW_ID = "json_extract(data, '$.workflow_id')"
QUEUE_ORDER = "COALESCE(json_extract(data, '$.order'), 0), json_extract(data, '$.created_at'), id"
METRICS_ORDER = (
    "COALESCE(json_extract(data, '$.metrics_attempted_at'), "
    "json_extract(data, '$.metrics_checked_at'), json_extract(data, '$.registered_at'))"
)
_INDEXES = (
    "CREATE INDEX IF NOT EXISTS records_recent ON records(collection, updated DESC, id)",
    f"CREATE INDEX IF NOT EXISTS records_status ON records(collection, {RECORD_STATUS})",
    f"CREATE INDEX IF NOT EXISTS records_workflow ON records(collection, {WORKFLOW_ID}, updated DESC, id)",
    f"CREATE INDEX IF NOT EXISTS records_queue ON records({RECORD_STATUS}, {QUEUE_ORDER}) WHERE collection='queue'",
    f"CREATE INDEX IF NOT EXISTS records_metrics ON records({METRICS_ORDER}, id) WHERE collection='campaign_native_posts'",
    "CREATE INDEX IF NOT EXISTS records_post_earnings ON records("
    "json_extract(data, '$.tracked_post_id'), json_extract(data, '$.status')) WHERE collection='earnings'",
)


_PEER_CACHE = {}          # name -> (resolved addresses, until)
_PEER_TTL = 30.0
_peer_lock = threading.Lock()
_warned = set()


def _warn_once(key, message):
    with _peer_lock:
        if key in _warned:
            return
        _warned.add(key)
    print(f"⚠️ {message}", flush=True)


def _loopback(name):
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return name == "localhost"


def _resolve(name):
    now = time.monotonic()
    with _peer_lock:
        hit = _PEER_CACHE.get(name)
        if hit and hit[1] > now:
            return hit[0]
    try:
        found = {info[4][0] for info in socket.getaddrinfo(name, None)}
    except (OSError, UnicodeError) as exc:
        _warn_once(("peer", name), f"LOCAL_ADMIN_PEERS: {name!r} does not resolve "
                   f"({type(exc).__name__}: {exc}); it is not trusted until it does.")
        found = set()
    with _peer_lock:
        _PEER_CACHE[name] = (found, now + _PEER_TTL)
    return found


def trusted_peer(address) -> bool:
    """Whether a peer address is one LOCAL_ADMIN_PEERS names."""
    try:
        peer = ipaddress.ip_address(address or "")
    except ValueError:
        return False
    for entry in (v.strip() for v in os.environ.get("LOCAL_ADMIN_PEERS", "").split(",")):
        if not entry:
            continue
        try:
            if peer in ipaddress.ip_network(entry, strict=False):
                return True
            continue
        except ValueError:
            pass
        if len(entry) <= 253 and str(peer) in _resolve(entry.lower()):
            return True
    return False


def local_peer(peer_host, headers) -> bool:
    """The request comes from this computer: a loopback peer (or one of
    LOCAL_ADMIN_PEERS) that did not go through any other proxy."""
    # The client address may come from X-Forwarded-For (uvicorn's proxy
    # headers trust the private network), so a computer on the LAN could send
    # "X-Forwarded-For: 127.0.0.1" and pass as this one. A request that went
    # through any proxy is not local administration, whatever it claims.
    forwarded = bool(headers.get("x-forwarded-for") or headers.get("forwarded"))
    return not forwarded and (_loopback(peer_host or "") or trusted_peer(peer_host))


def require_local_admin(request):
    host = request.client.host if request.client else ""
    local = local_peer(host, request.headers)
    if not local:
        if os.environ.get("LOCAL_ALLOW_REMOTE_ADMIN") != "1":
            raise HTTPException(403, "Local administration is only available on this computer.")
        _warn_once("remote-admin", "LOCAL_ALLOW_REMOTE_ADMIN=1 lets every computer that reaches this "
                   "API administer it; LOCAL_ADMIN_PEERS trusts only the peers it names.")
    try:
        authority = urlsplit("//" + request.headers.get("host", ""))
        trusted_host = authority.hostname or ""
        if (not trusted_host or authority.username or authority.password or authority.path or authority.query
                or authority.fragment or authority.port == 0):
            raise ValueError
    except ValueError:
        raise HTTPException(403, "Invalid local administration host.") from None
    allowed_hosts = {value.strip().lower() for value in os.environ.get("LOCAL_ADMIN_HOSTS", "").split(",") if value.strip()}
    if not _loopback(trusted_host) and trusted_host.lower() not in allowed_hosts:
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
        trusted = _loopback(name)
        allowed = {value.strip() for value in os.environ.get("LOCAL_ADMIN_ORIGINS", "").split(",") if value.strip()}
        if not trusted and origin not in allowed:
            raise HTTPException(403, "This origin cannot administer the local installation.")


@asynccontextmanager
async def admin_upload(request, limit, field="file"):
    """The one uploaded file of an owner route, read only after
    ``require_local_admin``: a ``File(...)`` parameter makes the framework
    spool the whole multipart body to disk before the route can refuse a
    computer that is not this one. A body announced larger than ``limit``
    (plus the form's own overhead) is refused before it is read."""
    require_local_admin(request)
    announced = request.headers.get("content-length")
    if announced is not None:
        try:
            size = int(announced)
        except ValueError:
            raise HTTPException(400, "Invalid upload length.") from None
        if size < 0:
            raise HTTPException(400, "Invalid upload length.")
        if size > limit + 1024 * 1024:
            raise HTTPException(413, f"This file can be up to {max(1, limit // 1024 ** 2)} MB.")
    form = await request.form(max_files=1, max_fields=10)
    try:
        upload = form.get(field)
        if upload is None or isinstance(upload, str) or not hasattr(upload, "read"):
            raise HTTPException(422, "Choose a file to upload.")
        yield upload
    finally:
        await form.close()


class StoreUnavailable(RuntimeError):
    """The private store is damaged and could not be set aside."""


# Store files already checked by this process (PRAGMA quick_check).
_verified = set()
_verify_lock = threading.Lock()


def _corrupt(exc) -> bool:
    # SQLITE_CORRUPT and SQLITE_NOTADB raise DatabaseError itself; its
    # subclasses (OperationalError: "database is locked", ...) are not damage.
    return type(exc) is sqlite3.DatabaseError


def _damage(path):
    """A description of the damage, or None for a sound (or busy) file."""
    try:
        connection = sqlite3.connect(path, timeout=20)
    except sqlite3.Error as exc:
        return f"{type(exc).__name__}: {exc}" if _corrupt(exc) else None
    try:
        rows = connection.execute("PRAGMA quick_check(1)").fetchall()
        result = str(rows[0][0]) if rows else "no answer"
        return None if result == "ok" else result[:200]
    except sqlite3.Error as exc:
        return f"{type(exc).__name__}: {exc}" if _corrupt(exc) else None
    finally:
        connection.close()


def _quarantine(path):
    """Move a damaged store aside (never delete it); True when it was moved
    or another process already did."""
    lock_path = path.with_name(path.name + ".recover-lock")
    with open(lock_path, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            return True
        reason = _damage(path)
        if reason is None:
            return True                      # another process already replaced it
        stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"
        target = path.with_name(f"{path.name}.corrupt-{stamp}")
        try:
            os.replace(path, target)
            for suffix in ("-wal", "-shm"):
                side = path.with_name(path.name + suffix)
                if side.exists():
                    os.replace(side, target.with_name(target.name + suffix))
        except OSError as exc:
            print(f"❌ The local settings store {path} is damaged ({reason}) and could not be moved "
                  f"aside: {type(exc).__name__}: {exc}. Move it away by hand to start a fresh one.", flush=True)
            raise StoreUnavailable(f"The local settings store is damaged and could not be moved aside: {exc}") from None
        print(f"❌ The local settings store was damaged ({reason}). It was kept as {target} for "
              f"recovery and a fresh store was started: local settings, provider keys, workflows and "
              f"campaign records saved there must be entered again or recovered from that copy.", flush=True)
        return True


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

    def _verify(self):
        """Once per process and file: a damaged store is set aside."""
        key = str(self.path)
        if key in _verified:
            return
        with _verify_lock:
            if key in _verified:
                return
            if self.path.exists() and _damage(self.path) is not None:
                _quarantine(self.path)
            _verified.add(key)

    def _open(self):
        connection = sqlite3.connect(self.path, timeout=20)
        try:
            os.chmod(self.path, 0o600)
            connection.row_factory = sqlite3.Row
            if connection.execute("PRAGMA user_version").fetchone()[0] < 1:
                self._initialize(connection)
            return connection
        except BaseException:
            connection.close()
            raise

    @contextmanager
    def reader(self):
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        selected = self._private_directory()
        if selected != self.directory:
            self.directory = selected
            self.path = self.directory / "state.sqlite3"
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self.directory.is_symlink() or self.path.is_symlink():
            raise ValueError("The local settings store cannot be a symbolic link")
        os.chmod(self.directory, 0o700)
        self._verify()
        try:
            connection = self._open()
        except sqlite3.DatabaseError as exc:
            if not _corrupt(exc):
                raise
            # Damaged since this process checked it: set aside, start fresh.
            _quarantine(self.path)
            connection = self._open()
        try:
            yield connection
        except sqlite3.DatabaseError as exc:
            if _corrupt(exc):
                # Found in a page the open did not read: check again next time.
                _verified.discard(str(self.path))
            raise
        finally:
            connection.close()

    @staticmethod
    def _initialize(connection):
        if connection.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
            connection.execute("PRAGMA journal_mode=WAL").fetchone()
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            if connection.execute("PRAGMA user_version").fetchone()[0] >= 1:
                return
            connection.execute(
                "CREATE TABLE IF NOT EXISTS records (collection TEXT NOT NULL, id TEXT NOT NULL, "
                "data TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL, PRIMARY KEY(collection,id))"
            )
            for statement in _INDEXES:
                connection.execute(statement)
            connection.execute("PRAGMA user_version=1")

    @contextmanager
    def transaction(self):
        with self.reader() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            yield connection

    @staticmethod
    def decode(row):
        return json.loads(row[0]) if row else None

    @staticmethod
    def read(connection, collection, ident):
        row = connection.execute("SELECT data FROM records WHERE collection=? AND id=?", (collection, ident)).fetchone()
        return Store.decode(row)

    @staticmethod
    def write(connection, collection, ident, data):
        encoded = json.dumps(data, ensure_ascii=False, allow_nan=False)
        if len(encoded.encode()) > 1024 * 1024:
            raise ValueError("The record is too large.")
        now = time.time()
        connection.execute("INSERT INTO records(collection,id,data,created,updated) VALUES(?,?,?,?,?) ON CONFLICT(collection,id) DO UPDATE SET data=excluded.data,updated=excluded.updated", (collection, ident, encoded, now, now))
        return data

    def get(self, collection, ident):
        with self.reader() as connection:
            return self.read(connection, collection, ident)

    def put(self, collection, ident, data):
        with self.transaction() as connection:
            return self.write(connection, collection, ident, data)

    def all(self, collection, limit=500, *, where=None, params=(), order="updated DESC, id", offset=0):
        """Filter and order in SQLite. SQL fragments come from application code."""
        query = "SELECT data FROM records WHERE collection=?"
        bindings = (collection, *params)
        if where:
            query += f" AND ({where})"
        if order:
            query += f" ORDER BY {order}"
        if limit is not None:
            query += " LIMIT ?"
            bindings += (min(limit, 5000),)
            if offset:
                query += " OFFSET ?"
                bindings += (max(0, int(offset)),)
        with self.reader() as connection:
            return [json.loads(row[0]) for row in connection.execute(query, bindings)]

    def count(self, collection, *, where=None, params=()):
        """How many records ``all`` would list without a limit."""
        query = "SELECT COUNT(*) FROM records WHERE collection=?"
        if where:
            query += f" AND ({where})"
        with self.reader() as connection:
            return int(connection.execute(query, (collection, *params)).fetchone()[0])

    def delete(self, collection, ident):
        with self.transaction() as connection:
            connection.execute("DELETE FROM records WHERE collection=? AND id=?", (collection, ident))
