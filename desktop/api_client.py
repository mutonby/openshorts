# -*- coding: utf-8 -*-
"""Cliente da API do OpenShorts — somente biblioteca padrão do Python.

Este módulo NÃO depende de interface gráfica: pode ser testado e reutilizado
tanto pelo aplicativo de desktop (openshorts_desktop.py) quanto por scripts.

Contrato usado (app.py do repositório):
  GET  /health                         -> {"status": "ok"}
  GET  /api/config                     -> {"youtubeUrlEnabled": ..., "localLlm": ...}
  POST /api/process  (JSON ou multipart) -> {"job_id": ..., "status": "queued"}
  GET  /api/status/{job_id}            -> {"status": ..., "logs": [...],
                                           "result": {"clips": [...]}, "queue": ...}
  GET  /api/jobs/{job_id}/download-all -> ZIP com todos os clipes
  POST /api/social/post                -> publica em redes sociais
  GET  /videos/{job_id}/{arquivo}      -> arquivo de um clipe
"""
import json
import mimetypes
import os
import urllib.error
import urllib.request
import uuid


class ErroOpenShorts(Exception):
    """Erro legível exibido para o usuário (mensagem do servidor ou de rede)."""


def _ler_resposta(resp):
    corpo = resp.read()
    try:
        return json.loads(corpo.decode("utf-8") or "{}")
    except (ValueError, UnicodeDecodeError):
        return {}


def _mensagem_erro(corpo_bytes, status):
    try:
        dados = json.loads(corpo_bytes.decode("utf-8") or "{}")
        detalhe = dados.get("detail")
        if isinstance(detalhe, str) and detalhe:
            return detalhe
        if isinstance(detalhe, dict) and detalhe.get("message"):
            return detalhe["message"]
    except (ValueError, UnicodeDecodeError):
        pass
    return "Erro HTTP %s do servidor." % status


class ClienteOpenShorts:
    def __init__(self, api_base="", chave_gemini="", chave_upload_post="", timeout=120):
        self.api_base = (api_base or "").rstrip("/")
        self.chave_gemini = (chave_gemini or "").strip()
        self.chave_upload_post = (chave_upload_post or "").strip()
        self.timeout = timeout

    # -- internos ------------------------------------------------------------
    def _url(self, caminho):
        return self.api_base + caminho

    def _cabecalhos(self, extra=None):
        cab = dict(extra or {})
        if self.chave_gemini:
            cab["X-Gemini-Key"] = self.chave_gemini
        return cab

    def _pedir(self, caminho, metodo="GET", corpo=None, cabecalhos=None):
        req = urllib.request.Request(
            self._url(caminho), data=corpo, method=metodo,
            headers=self._cabecalhos(cabecalhos))
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.status, _ler_resposta(resp)
        except urllib.error.HTTPError as e:
            raise ErroOpenShorts(_mensagem_erro(e.read(), e.code))
        except urllib.error.URLError as e:
            raise ErroOpenShorts(
                "Não consegui falar com o servidor (%s). "
                "Suba o backend com \"docker compose up\" ou ative o modo demonstração."
                % (e.reason,))

    def _baixar_bytes(self, caminho_ou_url):
        url = caminho_ou_url if caminho_ou_url.startswith("http") else self._url(caminho_ou_url)
        req = urllib.request.Request(url, headers=self._cabecalhos())
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            raise ErroOpenShorts(_mensagem_erro(e.read(), e.code))
        except urllib.error.URLError as e:
            raise ErroOpenShorts("Não consegui baixar o arquivo (%s)." % (e.reason,))

    # -- API pública ---------------------------------------------------------
    def testar_conexao(self):
        """Retorna (ok, mensagem)."""
        try:
            self._pedir("/health")
            _, cfg = self._pedir("/api/config")
            extra = ""
            if cfg.get("localLlm"):
                extra = " (LLM local detectado — chave do Gemini opcional)"
            return True, "Servidor conectado!" + extra
        except ErroOpenShorts as e:
            return False, str(e)

    def processar_url(self, url, opcoes):
        corpo = json.dumps(dict(opcoes, url=url)).encode("utf-8")
        _, dados = self._pedir("/api/process", metodo="POST", corpo=corpo,
                               cabecalhos={"Content-Type": "application/json"})
        return self._job_id(dados)

    def processar_arquivo(self, caminho_arquivo, opcoes):
        campos = dict(opcoes)
        campos["file"] = ("__arquivo__", caminho_arquivo)
        corpo, tipo = _multipart(campos)
        _, dados = self._pedir("/api/process", metodo="POST", corpo=corpo,
                               cabecalhos={"Content-Type": tipo})
        return self._job_id(dados)

    @staticmethod
    def _job_id(dados):
        if dados.get("needs_confirmation"):
            qc = dados.get("quality_check") or {}
            raise ErroOpenShorts(
                "O vídeo está em baixa resolução (%sp). "
                "Use um vídeo de pelo menos 720p ou envie o arquivo original."
                % qc.get("max_height", "?"))
        job_id = dados.get("job_id") or dados.get("jobId")
        if not job_id:
            raise ErroOpenShorts("O servidor não devolveu o ID do trabalho. Resposta: %s" % dados)
        return job_id

    def status(self, job_id):
        _, dados = self._pedir("/api/status/" + job_id)
        return dados

    def baixar_zip(self, job_id, destino):
        dados = self._baixar_bytes("/api/jobs/%s/download-all" % job_id)
        with open(destino, "wb") as f:
            f.write(dados)
        return destino

    def baixar_clipe(self, clipe, destino):
        caminho = clipe.get("download_url") or clipe.get("video_url") or ""
        if not caminho:
            raise ErroOpenShorts("Este clipe não tem arquivo para baixar.")
        dados = self._baixar_bytes(caminho)
        with open(destino, "wb") as f:
            f.write(dados)
        return destino

    def publicar(self, job_id, indice_clipe, plataformas, titulo, descricao):
        if not self.chave_upload_post:
            raise ErroOpenShorts("Informe sua chave do Upload-Post na aba Configuração para publicar.")
        corpo = json.dumps({
            "job_id": job_id, "clip_index": indice_clipe,
            "platforms": list(plataformas),
            "title": titulo or "", "description": descricao or "",
        }).encode("utf-8")
        _, dados = self._pedir("/api/social/post", metodo="POST", corpo=corpo,
                               cabecalhos={"Content-Type": "application/json",
                                           "X-Upload-Post-Key": self.chave_upload_post})
        return dados


def _multipart(campos):
    """Monta um corpo multipart/form-data. campos: {nome: valor | ('__arquivo__', caminho)}."""
    limite = "----OpenShortsPT" + uuid.uuid4().hex
    partes = []
    for nome, valor in campos.items():
        if isinstance(valor, tuple) and valor and valor[0] == "__arquivo__":
            caminho = valor[1]
            tipo = mimetypes.guess_type(caminho)[0] or "application/octet-stream"
            with open(caminho, "rb") as f:
                conteudo = f.read()
            partes.append(
                ("--%s\r\n"
                 'Content-Disposition: form-data; name="%s"; filename="%s"\r\n'
                 "Content-Type: %s\r\n\r\n" % (limite, nome, os.path.basename(caminho), tipo))
                .encode("utf-8") + conteudo + b"\r\n")
        else:
            if isinstance(valor, (list, tuple)):
                valor = ",".join(str(v) for v in valor)
            partes.append(
                ("--%s\r\n"
                 'Content-Disposition: form-data; name="%s"\r\n\r\n%s\r\n'
                 % (limite, nome, valor)).encode("utf-8"))
    partes.append(("--%s--\r\n" % limite).encode("utf-8"))
    return b"".join(partes), "multipart/form-data; boundary=%s" % limite
