# ops/

Operational scripts for OpenShorts Cloud. Nothing here runs automatically:
each file is installed and scheduled on the host that needs it.

## `pg_backup.sh` — encrypted PostgreSQL backups, 30-day retention

Schedule this script to produce recoverable PostgreSQL backups and enforce
the 30-day retention period in the backup prefix.

### What it does

1. `pg_dump` the cloud database (plain SQL, `--no-owner --no-privileges`).
2. gzip and **encrypt** it, in the same pipeline, with `age` (recommended) or
   `gpg`. Only ciphertext ever touches the disk or the bucket. Without a
   recipient key configured the script exits with an error rather than writing a
   readable dump — a plaintext copy of `users` in an object store is the
   incident this file exists to prevent.
3. Upload to `s3://…` (works with Cloudflare R2 via `BACKUP_S3_ENDPOINT`) or
   `gs://…`.
4. Delete backups older than `RETENTION_DAYS` (default 30).

### Install

```bash
# On the database host (el servidor de la base de datos), as root:
apt-get install -y postgresql-client age awscli python3
install -m 0750 ops/pg_backup.sh /opt/openshorts/ops/pg_backup.sh
```

Generate a key pair **on your laptop, not on the server** — the server only
ever needs the public half, which is the whole point:

```bash
age-keygen -o openshorts-backup.key      # keep this file in a password manager
grep 'public key' openshorts-backup.key  # -> age1... goes on the server
```

Then create `/etc/openshorts-backup.env` (mode `0600`):

```sh
PGSERVICE=openshorts-backup
PGSERVICEFILE=/etc/openshorts-backup.pg_service.conf
PGPASSFILE=/etc/openshorts-backup.pgpass
BACKUP_AGE_RECIPIENT="age1................................................"
# For GnuPG, import the public key and set BACKUP_GPG_RECIPIENT instead.
BACKUP_DEST="s3://openshorts-backups/pg"
BACKUP_S3_ENDPOINT="https://<accountid>.r2.cloudflarestorage.com"
AWS_ACCESS_KEY_ID="..."          # an R2 token scoped to THIS bucket only
AWS_SECRET_ACCESS_KEY="..."
RETENTION_DAYS=30
```

Set the host, port, database, and user in the `openshorts-backup` service entry. Give the password file mode `0600` and make it readable by the backup user. Existing PostgreSQL URLs in `DATABASE_URL` also work. The script moves any URI password to a private password file and removes that file after the dump. [PostgreSQL service files](https://www.postgresql.org/docs/current/libpq-pgservice.html) · [PostgreSQL password files](https://www.postgresql.org/docs/current/libpq-pgpass.html)

Dry run first. The script prints the local path of the encrypted dump.

```bash
set -a; . /etc/openshorts-backup.env; set +a
DRY_RUN=1 /opt/openshorts/ops/pg_backup.sh
```

Schedule it:

```cron
15 3 * * * set -a; . /etc/openshorts-backup.env; set +a; /opt/openshorts/ops/pg_backup.sh >> /var/log/openshorts-backup.log 2>&1
```

### Restore (do this once, before you need it)

```bash
aws s3 cp --endpoint-url "$BACKUP_S3_ENDPOINT" \
  s3://openshorts-backups/pg/openshorts-pg-20260904T031500Z-a1b2c3d4.sql.gz.age .
age -d -i openshorts-backup.key openshorts-pg-*.sql.gz.age | gunzip \
  | psql "postgres://…/openshorts_restore_test"
psql "postgres://…/openshorts_restore_test" -c 'select count(*) from users;'
```

A backup nobody has restored is a hypothesis. Write down the date of the last
successful restore test somewhere a person will read.

### Things to keep true

- **The bucket is not public and not the same bucket as user clips.** Give the
  backup token write access to its own bucket and nothing else.
- **The private key is not on the server.** If it were, an attacker with the
  server has both the ciphertext and the key.
- **`RETENTION_DAYS` and the privacy policy move together.** The policy tells
  users a deletion disappears from backups within 30 days
  (`docs/compliance/retencion.md`, `dashboard/seo/legal.js` §5). Raising the
  retention without changing that text makes the policy false.
- **Object-lock / versioning on the bucket would defeat the retention.** If you
  enable it for ransomware protection, set the lock window to the same 30 days,
  not longer.
