"""Short-lived operation records shared by API instances on the output volume."""
import time

from local_store import Store

RENDER = "render_operations"
SOCIAL_POST = "social_post_operations"
THUMBNAIL_POST = "thumbnail_post_operations"
_RETENTION = {RENDER: 86400, SOCIAL_POST: 7 * 86400, THUMBNAIL_POST: 86400}


def save(output_dir, kind, operation_id, record):
    return Store(output_dir).put(kind, operation_id, record)


def read(output_dir, kind, operation_id):
    store = Store(output_dir)
    if not store.path.is_file():
        return None
    with store.reader() as connection:
        row = connection.execute(
            "SELECT data FROM records WHERE collection=? AND id=? AND updated>=?",
            (kind, operation_id, time.time() - _RETENTION[kind]),
        ).fetchone()
    return Store.decode(row)


def purge(output_dir, now):
    store = Store(output_dir)
    if not store.path.is_file():
        return []
    with store.transaction() as connection:
        for kind, ttl in _RETENTION.items():
            if kind != RENDER:
                connection.execute("DELETE FROM records WHERE collection=? AND updated<?", (kind, now - ttl))
        return [(row["id"], Store.decode((row["data"],))) for row in connection.execute(
            "SELECT id,data FROM records WHERE collection=? AND updated<? ORDER BY updated LIMIT 200",
            (RENDER, now - _RETENTION[RENDER]),
        )]


def remove(output_dir, kind, operation_id):
    Store(output_dir).delete(kind, operation_id)


def forget_owner(output_dir, user_id):
    store = Store(output_dir)
    if not store.path.is_file():
        return
    with store.transaction() as connection:
        for kind in _RETENTION:
            connection.execute(
                "DELETE FROM records WHERE collection=? AND json_extract(data, '$.user_id')=?",
                (kind, str(user_id)),
            )
