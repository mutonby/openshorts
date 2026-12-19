#!/usr/bin/env python3
"""Servidor da interface em português do OpenShorts (somente biblioteca padrão).

O que ele faz:
  1. Serve esta interface (index.html, style.css, app.js) em http://localhost:8080
  2. Repassa /api, /videos, /thumbnails e /health para o backend OpenShorts
     (padrão http://127.0.0.1:8000, configurável pela variável BACKEND_URL)
  3. Serve o vídeo de demonstração do repositório em /demo.mp4 (modo demonstração)

Uso:
    python3 interface-pt/server.py            # porta 8080
    PORT=9000 BACKEND_URL=http://localhost:8000 python3 interface-pt/server.py

Sem o backend rodando, a interface abre normalmente e mostra o aviso
"servidor não encontrado" — ative o modo demonstração no passo 1 para testar.
"""
import http.server
import os
import urllib.request
import urllib.error

PASTA = os.path.dirname(os.path.abspath(__file__))
RAIZ_REPO = os.path.dirname(PASTA)
PORTA = int(os.environ.get("PORT", "8080"))
BACKEND = os.environ.get("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

# Caminhos que são repassados ao backend OpenShorts (app.py)
PREFIXOS_BACKEND = ("/api", "/videos", "/thumbnails", "/health", "/gallery", "/video")

TIPOS = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json",
    ".mp4": "video/mp4",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".svg": "image/svg+xml",
}


class Manipulador(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=PASTA, **kwargs)

    def log_message(self, formato, *args):  # log enxuto no terminal
        print(f"  {self.address_string()} {formato % args}")

    # ---- repasse ao backend -------------------------------------------------
    def _repassar(self):
        url = BACKEND + self.path
        length = int(self.headers.get("Content-Length") or 0)
        corpo = self.rfile.read(length) if length else None
        req = urllib.request.Request(url, data=corpo, method=self.command)
        for chave, valor in self.headers.items():
            if chave.lower() not in ("host", "content-length"):
                req.add_header(chave, valor)
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                self.send_response(resp.status)
                for chave, valor in resp.headers.items():
                    if chave.lower() not in ("transfer-encoding", "connection"):
                        self.send_header(chave, valor)
                self.end_headers()
                while True:
                    bloco = resp.read(65536)
                    if not bloco:
                        break
                    self.wfile.write(bloco)
        except urllib.error.HTTPError as e:
            self.send_response(e.code)
            for chave, valor in e.headers.items():
                if chave.lower() not in ("transfer-encoding", "connection"):
                    self.send_header(chave, valor)
            self.end_headers()
            self.wfile.write(e.read())
        except Exception as e:
            self.send_response(502)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(
                ('{"detail": "Backend OpenShorts não respondeu em ' + BACKEND + ". "
                 'Suba o servidor com \\"docker compose up\\" ou use o modo demonstração. '
                 'Detalhe: ' + str(e) + '"}').encode("utf-8"))

    def _eh_backend(self):
        caminho = self.path.split("?", 1)[0]
        return any(caminho == p or caminho.startswith(p + "/") for p in PREFIXOS_BACKEND)

    def do_GET(self):
        if self.path == "/demo.mp4":
            return self._servir_demo()
        if self._eh_backend():
            return self._repassar()
        if self.path in ("/", ""):
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self):
        return self._repassar() if self._eh_backend() else self._nao_encontrado()

    def do_PUT(self):
        return self._repassar() if self._eh_backend() else self._nao_encontrado()

    def do_DELETE(self):
        return self._repassar() if self._eh_backend() else self._nao_encontrado()

    def do_OPTIONS(self):
        return self._repassar() if self._eh_backend() else self._nao_encontrado()

    def _nao_encontrado(self):
        self.send_response(404)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write("Não encontrado.\n".encode("utf-8"))

    # ---- vídeo de demonstração (modo demonstração) --------------------------
    def _servir_demo(self):
        caminho = os.path.join(RAIZ_REPO, "demo-openshorts.mp4")
        if not os.path.isfile(caminho):
            return self._nao_encontrado()
        tamanho = os.path.getsize(caminho)
        inicio, fim = 0, tamanho - 1
        faixa = self.headers.get("Range", "")
        if faixa.startswith("bytes="):
            try:
                partes = faixa[6:].split("-", 1)
                inicio = int(partes[0] or 0)
                fim = int(partes[1]) if partes[1] else tamanho - 1
            except ValueError:
                pass
        self.send_response(206 if faixa else 200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {inicio}-{fim}/{tamanho}")
        self.send_header("Content-Length", str(fim - inicio + 1))
        self.end_headers()
        with open(caminho, "rb") as f:
            f.seek(inicio)
            restante = fim - inicio + 1
            while restante > 0:
                bloco = f.read(min(65536, restante))
                if not bloco:
                    break
                self.wfile.write(bloco)
                restante -= len(bloco)


if __name__ == "__main__":
    print(f"OpenShorts em Português: http://localhost:{PORTA}")
    print(f"Backend OpenShorts esperado em: {BACKEND}")
    print("Ctrl+C para parar.\n")
    http.server.ThreadingHTTPServer(("0.0.0.0", PORTA), Manipulador).serve_forever()
