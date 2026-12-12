#!/usr/bin/env bash
# Produce a compressed, encrypted PostgreSQL dump and rotate this script's backups.
set -euo pipefail
umask 077

: "${DATABASE_URL:-${PGSERVICE:?Set DATABASE_URL or PGSERVICE for pg_dump}}"
: "${BACKUP_DEST:?Set BACKUP_DEST to an s3:// or gs:// prefix}"

retention="${RETENTION_DAYS:-30}"
if [[ ! "$retention" =~ ^[1-9][0-9]{0,3}$ ]]; then
    echo "RETENTION_DAYS must be a positive whole number of days." >&2
    exit 2
fi

destination="${BACKUP_DEST%/}"
case "$destination" in
    s3://?*|gs://?*) ;;
    *) echo "BACKUP_DEST must be an s3:// or gs:// prefix." >&2; exit 2 ;;
esac
case "$destination" in
    *$'\n'*|*$'\r'*|*\**|*\?*) echo "Invalid backup destination." >&2; exit 2 ;;
esac

if [[ -n "${BACKUP_AGE_RECIPIENT:-}" ]]; then
    extension=age
    encrypt=(age -r "$BACKUP_AGE_RECIPIENT")
elif [[ -n "${BACKUP_GPG_RECIPIENT:-}" ]]; then
    extension=gpg
    encrypt=(gpg --batch --trust-model always --recipient "$BACKUP_GPG_RECIPIENT" --encrypt)
else
    echo "Set BACKUP_AGE_RECIPIENT or BACKUP_GPG_RECIPIENT. No plaintext dump was written." >&2
    exit 2
fi

scratch="$(mktemp -d "${TMPDIR:-/tmp}/openshorts-backup.XXXXXXXX")"
passfile="$scratch/pgpass"
keep=0
cleanup() {
    rm -f -- "$passfile"
    if [[ "$keep" == 0 ]]; then
        rm -rf -- "$scratch"
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

connection=()
if [[ -n "${DATABASE_URL:-}" ]]; then
    # Preserve URI options and move the password to a private, single-run file.
    dbname="$(DATABASE_URL="$DATABASE_URL" python3 - "$passfile" <<'PY'
import os
from pathlib import Path
import sys
from urllib.parse import quote, unquote_to_bytes, urlsplit

try:
    uri = urlsplit(os.environ["DATABASE_URL"])
    if uri.scheme not in {"postgres", "postgresql"} or uri.fragment:
        raise ValueError
    options = []
    for raw in filter(None, uri.query.split("&")):
        key, separator, value = raw.partition("=")
        key = unquote_to_bytes(key).lower()
        if not separator or key in {b"sslpassword", b"oauth_client_secret"}:
            raise ValueError
        options.append((key, value, raw))
except ValueError:
    raise SystemExit("Use a PostgreSQL URI or configure a protected PGSERVICE connection.") from None

userinfo, separator, hosts = uri.netloc.rpartition("@")
user, _, embedded_password = userinfo.partition(":")
authority = f"{user}@{hosts}" if separator else hosts
password = unquote_to_bytes(embedded_password)
options_without_password = []
for key, value, raw in options:
    if key == b"password":
        password = unquote_to_bytes(value)
    else:
        options_without_password.append((key, raw))
if password:
    if any(char in password for char in (b"\n", b"\r", b"\x00")):
        raise SystemExit("Use a protected PGSERVICE connection for this credential.")
    escaped = password.replace(b"\\", b"\\\\").replace(b":", b"\\:")
    Path(sys.argv[1]).write_bytes(b"*:*:*:*:" + escaped + b"\n")
    options_without_password = [(key, raw) for key, raw in options_without_password if key != b"passfile"]
    options_without_password.append((b"passfile", "passfile=" + quote(sys.argv[1], safe="")))
query = "&".join(raw for _, raw in options_without_password)
print(f"{uri.scheme}://{authority}{uri.path}" + (f"?{query}" if query else ""))
PY
)"
    connection=(--dbname="$dbname")
    unset DATABASE_URL
    if [[ -f "$passfile" ]]; then
        unset PGPASSWORD
    fi
fi

stamp="$(date -u '+%Y%m%dT%H%M%SZ')"
cutoff="$(date -u -d "$retention days ago" '+%Y%m%dT%H%M%SZ')"
filename="openshorts-pg-$stamp-${scratch##*.}.sql.gz.$extension"
encrypted="$scratch/$filename"
pg_dump --no-owner --no-privileges "${connection[@]}" |
    gzip -c |
    "${encrypt[@]}" > "$encrypted"
rm -f -- "$passfile"
[[ -s "$encrypted" ]] || { echo "Encryption produced no output." >&2; exit 1; }

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    keep=1
    printf 'Encrypted backup available at %s\n' "$encrypted"
    exit 0
fi

aws_command=(aws)
if [[ -n "${BACKUP_S3_ENDPOINT:-}" ]]; then
    aws_command+=(--endpoint-url "$BACKUP_S3_ENDPOINT")
fi
objects="$scratch/objects"
case "$destination" in
    s3://*)
        "${aws_command[@]}" s3 cp --only-show-errors "$encrypted" "$destination/$filename"
        "${aws_command[@]}" s3 ls "$destination/" > "$objects"
        ;;
    gs://*)
        gsutil cp "$encrypted" "$destination/$filename"
        gsutil ls "$destination/" > "$objects"
        ;;
esac

while IFS= read -r row; do
    case "$destination" in
        s3://*) read -r _date _time _size name <<< "$row" ;;
        gs://*)
            [[ "$row" == "$destination/"* ]] || continue
            name="${row#"$destination/"}"
            ;;
    esac
    if [[ "$name" =~ ^openshorts-pg-([0-9]{8}T[0-9]{6}Z)(-[[:alnum:]]+)?\.sql\.gz\.(age|gpg)$ &&
          "${BASH_REMATCH[1]}" < "$cutoff" ]]; then
        case "$destination" in
            s3://*) "${aws_command[@]}" s3 rm --only-show-errors "$destination/$name" ;;
            gs://*) gsutil rm "$destination/$name" ;;
        esac
    fi
done < "$objects"

printf 'Encrypted backup uploaded to %s/%s\n' "$destination" "$filename"
