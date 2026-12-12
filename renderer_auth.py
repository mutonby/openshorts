"""Authentication for the API's internal requests to the renderer."""
import os
from pathlib import Path
import secrets
import tempfile


def headers(output_dir):
    token = os.environ.get("RENDER_SERVICE_TOKEN", "").strip()
    if not token:
        path = Path(output_dir, ".render-service-token")
        try:
            token = path.read_text(encoding="ascii").strip()
        except FileNotFoundError:
            with tempfile.NamedTemporaryFile(mode="w", encoding="ascii", dir=path.parent) as pending:
                pending.write(secrets.token_urlsafe(32))
                pending.flush()
                try:
                    os.link(pending.name, path)
                except FileExistsError:
                    # Another API process installed its token while we were writing.
                    pass
            token = path.read_text(encoding="ascii").strip()
    if not token or any(ord(char) < 33 or ord(char) > 126 for char in token):
        raise ValueError("Invalid renderer service token")
    return {"Authorization": f"Bearer {token}"}
