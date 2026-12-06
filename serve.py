"""Start the API: one process, or an engine plus N front processes.

The image runs this (Dockerfile CMD). API_FRONT_WORKERS=0 (the default) runs
the API as it always ran: one uvicorn process on port 8000. With N > 0
(docs/architecture/multiprocess-api.md):

* the engine (app.py, API_ROLE=engine) listens on ENGINE_SOCKET, a local
  socket: the queue, the jobs, the handover, everything stateful;
* N front processes (front.py, uvicorn --workers N) listen on port 8000,
  serve what needs no engine memory and pass the rest to the engine.

Stopping keeps the deploy handover as it was: SIGTERM goes to the engine
only, which drains (finishes its jobs, reports not-ready so the proxy stops
routing here) while the fronts keep carrying its requests; once the engine
has exited the fronts are stopped. If either side dies on its own, the other
is stopped too and the container exits, so the platform restarts it whole.
"""
import os
import signal
import subprocess
import sys
import time
import tempfile

from dotenv import load_dotenv

load_dotenv()

PORT = os.environ.get("PORT", "8000")
UVICORN_COMMON = ["--proxy-headers", "--timeout-graceful-shutdown", "15"]
DEFAULT_FORWARDED_IPS = "127.0.0.1,::1,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16"
FRONT_STOP_SECONDS = 20
# uvicorn's supervisor kills a worker that does not answer its ping within
# this many seconds and starts another one, dropping that worker's requests.
# Its default (5 s) killed healthy fronts on a host whose CPU other services
# had saturated (load ~200 on 20 cores, 18-nov-2026).
FRONT_HEALTHCHECK_SECONDS = os.environ.get("FRONT_HEALTHCHECK_SECONDS", "30")


def _workers() -> int:
    try:
        return max(0, int(os.environ.get("API_FRONT_WORKERS", "0") or 0))
    except ValueError:
        return 0


def _single():
    os.execvp(sys.executable, [sys.executable, "-m", "uvicorn", "app:app",
                               "--host", "0.0.0.0", "--port", PORT, *UVICORN_COMMON,
                               "--forwarded-allow-ips", os.getenv("FORWARDED_ALLOW_IPS", DEFAULT_FORWARDED_IPS)])


def main():
    workers = _workers()
    if workers == 0:
        _single()
        return
    configured_socket = os.environ.get("ENGINE_SOCKET")
    if configured_socket:
        _split(workers, configured_socket)
    else:
        with tempfile.TemporaryDirectory(prefix="openshorts-engine-") as directory:
            _split(workers, os.path.join(directory, "api.sock"))


def _split(workers, socket_path):
    os.environ["ENGINE_SOCKET"] = socket_path
    # Every process clears its user caches when another one forgets someone
    # (cloud/owner_cache.py): a file on the disk both containers share.
    os.environ.setdefault("CACHE_EPOCH_FILE", os.path.abspath(os.path.join("output", ".cache_epoch")))
    try:
        os.unlink(socket_path)
    except FileNotFoundError:
        pass

    engine = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--uds", socket_path,
         *UVICORN_COMMON, "--forwarded-allow-ips", "*"],
        env={**os.environ, "API_ROLE": "engine"})
    fronts = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "front:app", "--host", "0.0.0.0", "--port", PORT,
         "--workers", str(workers), "--timeout-worker-healthcheck", FRONT_HEALTHCHECK_SECONDS,
         *UVICORN_COMMON, "--forwarded-allow-ips", os.getenv("FORWARDED_ALLOW_IPS", DEFAULT_FORWARDED_IPS)],
        env={**os.environ, "API_ROLE": "front"})
    print(f"🚦 API split: engine pid {engine.pid} on {socket_path}, "
          f"{workers} front processes (pid {fronts.pid}) on :{PORT}", flush=True)

    stopping = {"at": None}

    def _stop(signum, _frame):
        if stopping["at"] is None:
            stopping["at"] = time.monotonic()
            print(f"🚦 Signal {signum}: the engine drains, the fronts keep serving it", flush=True)
            _signal(engine, signal.SIGTERM)

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    code = 0
    while True:
        engine_code, fronts_code = engine.poll(), fronts.poll()
        if engine_code is not None:
            code = engine_code if stopping["at"] is not None else (engine_code or 1)
            if stopping["at"] is None:
                print(f"⚠️ The engine exited on its own ({engine_code}): stopping the fronts",
                      flush=True)
            _stop_fronts(fronts)
            break
        if fronts_code is not None:
            print(f"⚠️ The front processes exited ({fronts_code}): stopping the engine",
                  flush=True)
            _stop(signal.SIGTERM, None)
            engine.wait()
            code = fronts_code or 1
            break
        time.sleep(0.5)
    sys.exit(code)


def _signal(proc, signum):
    try:
        proc.send_signal(signum)
    except ProcessLookupError:
        pass


def _stop_fronts(fronts):
    if fronts.poll() is not None:
        return
    _signal(fronts, signal.SIGTERM)
    try:
        fronts.wait(timeout=FRONT_STOP_SECONDS)
    except subprocess.TimeoutExpired:
        fronts.kill()
        fronts.wait()


if __name__ == "__main__":
    main()
