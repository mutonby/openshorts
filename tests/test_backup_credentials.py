import json
import os
import shlex
from pathlib import Path
import subprocess
import sys
from urllib.parse import quote, parse_qs, urlsplit


SCRIPT = Path(__file__).resolve().parents[1] / "ops" / "pg_backup.sh"


def test_legacy_backup_uri_moves_password_out_of_the_command_and_dry_run_files(tmp_path):
    # A shebang cannot hold a path with spaces: a tiny sh wrapper runs this
    # interpreter (quoted) on the fixture script instead.
    dump = tmp_path / "pg_dump"
    fixture = tmp_path / "pg_dump_fixture.py"
    dump.write_text("#!/bin/sh\nexec " + shlex.quote(sys.executable) + " " + shlex.quote(str(fixture)) + ' "$@"\n')
    fixture.write_text("""
import json, os, stat, sys
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

uri = next(arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('--dbname='))
file = Path(parse_qs(urlsplit(uri).query)['passfile'][0])
Path(os.environ['DUMP_OBSERVATION']).write_text(json.dumps({
    'uri': uri, 'password_file': file.read_text(), 'mode': stat.S_IMODE(file.stat().st_mode),
    'database_url_in_env': 'DATABASE_URL' in os.environ, 'pgpassword_in_env': 'PGPASSWORD' in os.environ,
}))
print('fixture dump')
""")
    age = tmp_path / "age"
    age.write_text("#!/bin/sh\ncat\n")
    for command in (dump, age):
        command.chmod(0o755)

    password = "fixture:+\\Pass"
    observation = tmp_path / "observed.json"
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "TMPDIR": str(tmp_path),
           "DUMP_OBSERVATION": str(observation), "DRY_RUN": "1", "BACKUP_AGE_RECIPIENT": "fixture",
           "BACKUP_DEST": "s3://fixture/pg", "PGPASSWORD": "different-fixture", "DATABASE_URL":
               f"postgresql://fixture:{quote(password, safe='')}@localhost/fixture?sslmode=require"}
    result = subprocess.run(["bash", str(SCRIPT)], check=True, env=env, capture_output=True, text=True)
    observed = json.loads(observation.read_text())
    uri = urlsplit(observed["uri"])
    options = parse_qs(uri.query)
    assert uri.username == "fixture" and uri.password is None
    assert options["sslmode"] == ["require"]
    assert observed["password_file"] == "*:*:*:*:fixture\\:+\\\\Pass\n"
    assert observed["mode"] == 0o600
    assert not observed["database_url_in_env"] and not observed["pgpassword_in_env"]
    assert not Path(options["passfile"][0]).exists()
    assert password not in result.stdout and password not in result.stderr
