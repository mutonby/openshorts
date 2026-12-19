# -*- coding: utf-8 -*-
"""OpenShorts em Português — aplicativo de desktop (Windows, Mac e Linux).

Janela própria, sem navegador: basta abrir o programa e seguir as 6 abas.
Fala com o servidor OpenShorts (Docker, porta 8000) usando api_client.py.

Uso sem empacotar (para testar):
    python openshorts_desktop.py

Para virar um executável (.exe no Windows):
    veja build-windows.bat nesta pasta (duplo clique gera dist/OpenShortsPT.exe)
"""
import json
import os
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

# Permite rodar como script ou empacotado pelo PyInstaller.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from api_client import ClienteOpenShorts, ErroOpenShorts  # noqa: E402

TITULO = "OpenShorts em Português"
ARQUIVO_CONFIG = os.path.join(os.path.expanduser("~"), ".openshorts_pt.json")
PLATAFORMAS = [("tiktok", "TikTok"), ("instagram", "Instagram"), ("youtube", "YouTube"),
               ("facebook", "Facebook"), ("linkedin", "LinkedIn"),
               ("threads", "Threads"), ("bluesky", "Bluesky")]

PASSOS_DEMO = [
    "📥 Baixando o vídeo de demonstração…",
    "🎧 Transcrevendo o áudio…",
    "🧠 A IA (Gemini) está analisando os melhores momentos…",
    "✂️ Cortando os trechos virais…",
    "🎨 Reenquadrando para vertical 9:16…",
    "💬 Gerando legendas automáticas…",
    "🎯 Adicionando o texto de gancho…",
    "✅ Pronto!",
]

GUIA_TEXTO = """COMO USAR O OPENSHORTS EM PORTUGUÊS

Parte A — Preparar (uma única vez)
1. Suba o servidor OpenShorts com Docker, na pasta do repositório:
   docker compose up --build
2. Pegue sua chave grátis do Google Gemini em aistudio.google.com/app/apikey
3. (Opcional) Pegue a chave do Upload-Post em upload-post.com para publicar
   automaticamente nas redes sociais.

Parte B — Gerar seus primeiros Shorts
Passo 1 — Configuração: cole a chave do Gemini e clique em "Testar conexão".
Passo 2 — Vídeo: cole o link de um vídeo do YouTube ou escolha um arquivo
          (mínimo de 45 segundos) e confirme que tem direitos sobre o conteúdo.
Passo 3 — Opções: deixe o padrão (vertical 9:16, 5 clipes, 15-60 s, legendas
          e gancho ligados) ou ajuste como quiser.
Passo 4 — Processamento: clique em "Gerar Shorts agora" e acompanhe o registro.
Passo 5 — Resultados: baixe os clipes, copie título/descrição e abra no player.
Passo 6 — Publicar (opcional): envie direto para TikTok, Instagram, YouTube...

Problemas comuns
- "Servidor não encontrado": o Docker não está rodando. Rode
  "docker compose up" e aguarde o http://localhost:8000/health responder.
- "Chave inválida / Missing X-Gemini-Key": cole a chave do Gemini no passo 1.
- "Vídeo muito curto": o vídeo precisa de pelo menos 45 segundos.
- Sem servidor para testar? Ative o "Modo demonstração" no passo 1.
"""


def _demo_video_path():
    """Acha o demo-openshorts.mp4 ao lado do programa ou do código-fonte."""
    candidatos = []
    if getattr(sys, "frozen", False):  # empacotado pelo PyInstaller
        candidatos.append(os.path.join(sys._MEIPASS, "demo-openshorts.mp4"))
        candidatos.append(os.path.join(os.path.dirname(sys.executable), "demo-openshorts.mp4"))
    base = os.path.dirname(os.path.abspath(__file__))
    candidatos += [os.path.join(base, "demo-openshorts.mp4"),
                   os.path.join(base, "..", "demo-openshorts.mp4"),
                   os.path.join(os.getcwd(), "demo-openshorts.mp4")]
    for c in candidatos:
        if os.path.isfile(c):
            return c
    return None


class App:
    def __init__(self, raiz):
        self.raiz = raiz
        self.raiz.title(TITULO)
        self.raiz.geometry("980x720")
        self.raiz.minsize(860, 620)
        self.fila = queue.Queue()          # mensagens das threads -> interface
        self.job_id = None
        self.clipes = []
        self.arquivo = None
        self.parar_poll = False

        self._carregar_config()
        self._montar_janela()
        self.raiz.after(120, self._processar_fila)
        self.raiz.protocol("WM_DELETE_WINDOW", self._ao_fechar)

    # ------------------------------------------------------------------ config
    def _carregar_config(self):
        self.cfg = {"api_base": "", "chave_gemini": "", "chave_upload_post": "", "demo": False}
        try:
            with open(ARQUIVO_CONFIG, encoding="utf-8") as f:
                self.cfg.update(json.load(f))
        except (OSError, ValueError):
            pass

    def _salvar_config(self):
        self.cfg = {
            "api_base": self.api_base.get().strip(),
            "chave_gemini": self.chave_gemini.get().strip(),
            "chave_upload_post": self.chave_upload_post.get().strip(),
            "demo": self.demo_var.get(),
        }
        try:
            with open(ARQUIVO_CONFIG, "w", encoding="utf-8") as f:
                json.dump(self.cfg, f, ensure_ascii=False, indent=2)
        except OSError:
            pass

    def _cliente(self):
        return ClienteOpenShorts(self.api_base.get().strip(),
                                 self.chave_gemini.get().strip(),
                                 self.chave_upload_post.get().strip())

    def _demo_ativo(self):
        return self.demo_var.get()

    # ------------------------------------------------------------------ janela
    def _montar_janela(self):
        menu = tk.Menu(self.raiz)
        ajuda = tk.Menu(menu, tearoff=0)
        ajuda.add_command(label="Como usar (guia passo a passo)", command=self._abrir_ajuda)
        ajuda.add_command(label="Sobre", command=self._abrir_sobre)
        menu.add_cascade(label="Ajuda", menu=ajuda)
        self.raiz.config(menu=menu)

        topo = ttk.Frame(self.raiz, padding=(12, 10))
        topo.pack(fill="x")
        ttk.Label(topo, text="✂️ OpenShorts em Português", font=("Segoe UI", 16, "bold")).pack(side="left")
        self.status_servidor = ttk.Label(topo, text="● verificando servidor…")
        self.status_servidor.pack(side="right")

        self.abas = ttk.Notebook(self.raiz)
        self.abas.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        self.aba_config = ttk.Frame(self.abas)
        self.aba_video = ttk.Frame(self.abas)
        self.aba_opcoes = ttk.Frame(self.abas)
        self.aba_processar = ttk.Frame(self.abas)
        self.aba_resultados = ttk.Frame(self.abas)
        self.aba_publicar = ttk.Frame(self.abas)
        for aba, nome in [(self.aba_config, "1 · Configuração"), (self.aba_video, "2 · Vídeo"),
                          (self.aba_opcoes, "3 · Opções"), (self.aba_processar, "4 · Processamento"),
                          (self.aba_resultados, "5 · Resultados"), (self.aba_publicar, "6 · Publicar")]:
            self.abas.add(aba, text=nome)
        self._aba_configuracao()
        self._aba_video()
        self._aba_opcoes()
        self._aba_processar()
        self._aba_resultados()
        self._aba_publicar()

        rodape = ttk.Label(self.raiz, text="Vídeos longos → Shorts virais 9:16 · código aberto (MIT)",
                           foreground="gray", padding=(12, 4))
        rodape.pack(fill="x")

    # ---- aba 1: configuração -------------------------------------------------
    def _aba_configuracao(self):
        f = self.aba_config
        ttk.Label(f, text="Conecte ao servidor OpenShorts e informe suas chaves. "
                          "Só precisa fazer isso uma vez.", wraplength=900).pack(anchor="w", padx=12, pady=10)

        ttk.Label(f, text="Endereço do servidor (API)").pack(anchor="w", padx=12)
        self.api_base = ttk.Entry(f)
        self.api_base.insert(0, self.cfg["api_base"])
        self.api_base.pack(fill="x", padx=12, pady=(0, 4))
        ttk.Label(f, text="Deixe vazio para usar http://localhost:8000 (Docker na sua máquina).",
                  foreground="gray").pack(anchor="w", padx=12, pady=(0, 10))

        ttk.Label(f, text="Chave da API do Google Gemini *").pack(anchor="w", padx=12)
        linha = ttk.Frame(f); linha.pack(fill="x", padx=12, pady=(0, 4))
        self.chave_gemini = ttk.Entry(linha, show="•")
        self.chave_gemini.insert(0, self.cfg["chave_gemini"])
        self.chave_gemini.pack(side="left", fill="x", expand=True)
        ttk.Button(linha, text="👁️", width=3,
                   command=lambda: self.chave_gemini.config(
                       show="" if self.chave_gemini.cget("show") else "•")).pack(side="left", padx=(6, 0))
        ttk.Label(f, text="Grátis em aistudio.google.com/app/apikey — fica salva só no seu computador.",
                  foreground="gray").pack(anchor="w", padx=12, pady=(0, 10))

        ttk.Label(f, text="Chave do Upload-Post (opcional — para publicar nas redes)").pack(anchor="w", padx=12)
        self.chave_upload_post = ttk.Entry(f, show="•")
        self.chave_upload_post.insert(0, self.cfg["chave_upload_post"])
        self.chave_upload_post.pack(fill="x", padx=12, pady=(0, 4))
        ttk.Label(f, text="Grátis em upload-post.com (10 publicações/mês). Deixe vazio se não for publicar agora.",
                  foreground="gray").pack(anchor="w", padx=12, pady=(0, 10))

        linha = ttk.Frame(f); linha.pack(fill="x", padx=12, pady=(4, 0))
        ttk.Button(linha, text="Testar conexão", command=self._testar_conexao).pack(side="left")
        self.feedback_config = ttk.Label(linha, text="")
        self.feedback_config.pack(side="left", padx=(10, 0))

        self.demo_var = tk.BooleanVar(value=self.cfg["demo"])
        ttk.Checkbutton(f, text="🧪 Modo demonstração (testar sem servidor)",
                        variable=self.demo_var, command=self._ao_mudar_demo).pack(anchor="w", padx=12, pady=(14, 0))
        ttk.Label(f, text="Simula o processamento com o vídeo de demonstração do repositório.",
                  foreground="gray").pack(anchor="w", padx=12)

        for var in (self.api_base, self.chave_gemini, self.chave_upload_post):
            var.bind("<FocusOut>", lambda _e: self._salvar_config())

    def _ao_mudar_demo(self):
        self._salvar_config()
        if self._demo_ativo():
            self.status_servidor.config(text="● modo demonstração", foreground="orange")
            self.feedback_config.config(text="Modo demonstração ativo — nenhum servidor é necessário.")
        else:
            self._testar_conexao()

    def _testar_conexao(self):
        if self._demo_ativo():
            self._ao_mudar_demo()
            return
        self._salvar_config()
        self.feedback_config.config(text="Testando…")
        cliente = self._cliente()

        def trabalho():
            ok, msg = cliente.testar_conexao()
            self.fila.put(("conexao", ok, msg))
        threading.Thread(target=trabalho, daemon=True).start()

    # ---- aba 2: vídeo ---------------------------------------------------------
    def _aba_video(self):
        f = self.aba_video
        ttk.Label(f, text="Cole o link de um vídeo do YouTube OU escolha um arquivo do computador. "
                          "O vídeo precisa ter pelo menos 45 segundos.", wraplength=900).pack(anchor="w", padx=12, pady=10)

        ttk.Label(f, text="Link do YouTube").pack(anchor="w", padx=12)
        self.url_video = ttk.Entry(f)
        self.url_video.pack(fill="x", padx=12, pady=(0, 12))

        ttk.Label(f, text="Ou envie um arquivo").pack(anchor="w", padx=12)
        linha = ttk.Frame(f); linha.pack(fill="x", padx=12, pady=(0, 4))
        ttk.Button(linha, text="Escolher arquivo…", command=self._escolher_arquivo).pack(side="left")
        self.arquivo_label = ttk.Label(linha, text="Nenhum arquivo escolhido")
        self.arquivo_label.pack(side="left", padx=(10, 0))

        self.confirmar_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="Confirmo que tenho os direitos ou autorização para processar este conteúdo. *",
                        variable=self.confirmar_var).pack(anchor="w", padx=12, pady=(16, 0))

    def _escolher_arquivo(self):
        caminho = filedialog.askopenfilename(
            title="Escolha o vídeo",
            filetypes=[("Vídeos", "*.mp4 *.mov *.mkv *.webm *.avi"), ("Todos os arquivos", "*.*")])
        if caminho:
            self.arquivo = caminho
            mb = os.path.getsize(caminho) / 1024 / 1024
            self.arquivo_label.config(text="%s (%.1f MB)" % (os.path.basename(caminho), mb))

    # ---- aba 3: opções ---------------------------------------------------------
    def _aba_opcoes(self):
        f = self.aba_opcoes
        ttk.Label(f, text="Ajuste como você quer os clipes. Se não souber o que escolher, "
                          "deixe tudo como está.", wraplength=900).pack(anchor="w", padx=12, pady=10)

        grade = ttk.Frame(f); grade.pack(fill="x", padx=12)
        ttk.Label(grade, text="Formato").grid(row=0, column=0, sticky="w", pady=4)
        self.formato = ttk.Combobox(grade, values=["vertical", "square", "horizontal", "auto"],
                                    state="readonly", width=34)
        self.formato.set("vertical")
        self.formato.grid(row=0, column=1, sticky="w", padx=(8, 0), pady=4)
        ttk.Label(grade, text="(vertical 9:16 = Shorts, TikTok e Reels)").grid(row=0, column=2, sticky="w", padx=(8, 0))

        ttk.Label(grade, text="Quantos clipes? (1–15)").grid(row=1, column=0, sticky="w", pady=4)
        self.num_clipes = ttk.Spinbox(grade, from_=1, to=15, width=6)
        self.num_clipes.set(5)
        self.num_clipes.grid(row=1, column=1, sticky="w", padx=(8, 0), pady=4)

        ttk.Label(grade, text="Duração mínima (s)").grid(row=2, column=0, sticky="w", pady=4)
        self.dur_min = ttk.Spinbox(grade, from_=5, to=175, width=6)
        self.dur_min.set(15)
        self.dur_min.grid(row=2, column=1, sticky="w", padx=(8, 0), pady=4)

        ttk.Label(grade, text="Duração máxima (s)").grid(row=3, column=0, sticky="w", pady=4)
        self.dur_max = ttk.Spinbox(grade, from_=10, to=180, width=6)
        self.dur_max.set(60)
        self.dur_max.grid(row=3, column=1, sticky="w", padx=(8, 0), pady=4)

        self.legendas_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Legendas automáticas (texto na tela sincronizado com a fala)",
                        variable=self.legendas_var).pack(anchor="w", padx=12, pady=(10, 0))
        self.hook_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Texto de gancho (frase de impacto no começo do clipe)",
                        variable=self.hook_var).pack(anchor="w", padx=12, pady=(0, 0))

        ttk.Label(f, text="Layouts especiais (opcional — vídeos com 2 pessoas ou tela compartilhada):",
                  foreground="gray").pack(anchor="w", padx=12, pady=(14, 4))
        self.layouts_vars = {}
        for valor, rotulo in [("split", "Duas pessoas empilhadas"), ("screencast", "Tela compartilhada"),
                              ("speaker_cut", "Cortes por falante"), ("punch_in", "Zoom nos momentos-chave")]:
            var = tk.BooleanVar(value=False)
            self.layouts_vars[valor] = var
            ttk.Checkbutton(f, text=rotulo, variable=var).pack(anchor="w", padx=12)

    def _opcoes(self):
        return {
            "acknowledged": True,
            "output_format": self.formato.get(),
            "target_clipes": int(self.num_clipes.get()),
            "clip_min_seconds": int(self.dur_min.get()),
            "clip_max_seconds": int(self.dur_max.get()),
            "captions": "true" if self.legendas_var.get() else "false",
            "auto_hook": "true" if self.hook_var.get() else "false",
            "layouts": [k for k, v in self.layouts_vars.items() if v.get()],
        }

    def _validar(self):
        if not self.confirmar_var.get():
            return "Marque a confirmação de direitos na aba Vídeo."
        url = self.url_video.get().strip()
        if not url and not self.arquivo:
            return "Cole o link do YouTube ou escolha um arquivo na aba Vídeo."
        if url and not url.lower().startswith(("http://", "https://")):
            return "O link precisa começar com http:// ou https://"
        try:
            n, mn, mx = int(self.num_clipes.get()), int(self.dur_min.get()), int(self.dur_max.get())
        except ValueError:
            return "Informe números inteiros nas opções."
        if not (1 <= n <= 15):
            return "Número de clipes: informe entre 1 e 15."
        if not (5 <= mn <= 175 and 10 <= mx <= 180):
            return "Durações: mínima entre 5 e 175 s, máxima entre 10 e 180 s."
        if mx < mn + 5:
            return "A duração máxima precisa ser pelo menos 5 s maior que a mínima."
        return None

    # ---- aba 4: processamento ---------------------------------------------------
    def _aba_processar(self):
        f = self.aba_processar
        ttk.Label(f, text="Envie o vídeo e acompanhe o processamento ao vivo. "
                          "Sem placa de vídeo, um vídeo de 8 minutos leva de 5 a 8 minutos.",
                  wraplength=900).pack(anchor="w", padx=12, pady=10)
        linha = ttk.Frame(f); linha.pack(fill="x", padx=12)
        self.btn_gerar = ttk.Button(linha, text="✂️ Gerar Shorts agora", command=self._gerar)
        self.btn_gerar.pack(side="left")
        self.feedback_gerar = ttk.Label(linha, text="")
        self.feedback_gerar.pack(side="left", padx=(10, 0))

        self.barra = ttk.Progressbar(f, mode="determinate", maximum=100)
        self.barra.pack(fill="x", padx=12, pady=(14, 4))
        self.texto_progresso = ttk.Label(f, text="")
        self.texto_progresso.pack(anchor="w", padx=12)

        ttk.Label(f, text="Registro do processamento (logs):").pack(anchor="w", padx=12, pady=(10, 4))
        self.logs = tk.Text(f, height=16, wrap="word", state="disabled")
        self.logs.pack(fill="both", expand=True, padx=12, pady=(0, 12))

    def _log(self, texto):
        self.logs.config(state="normal")
        self.logs.insert("end", texto + "\n")
        self.logs.see("end")
        self.logs.config(state="disabled")

    def _gerar(self):
        erro = self._validar()
        if erro:
            messagebox.showwarning(TITULO, erro)
            return
        self._salvar_config()
        self.btn_gerar.config(state="disabled")
        self.feedback_gerar.config(text="")
        self.barra["value"] = 0
        self.logs.config(state="normal"); self.logs.delete("1.0", "end"); self.logs.config(state="disabled")
        self.abas.select(self.aba_processar)
        if self._demo_ativo():
            threading.Thread(target=self._demo_trabalho, daemon=True).start()
        else:
            threading.Thread(target=self._enviar_trabalho, daemon=True).start()

    def _enviar_trabalho(self):
        cliente = self._cliente()
        opcoes = self._opcoes()
        try:
            url = self.url_video.get().strip()
            if url:
                job_id = cliente.processar_url(url, opcoes)
            else:
                job_id = cliente.processar_arquivo(self.arquivo, opcoes)
            self.fila.put(("job", job_id))
        except ErroOpenShorts as e:
            self.fila.put(("erro_gerar", str(e)))

    def _poll_trabalho(self, job_id):
        cliente = self._cliente()
        while not self.parar_poll:
            try:
                dados = cliente.status(job_id)
            except ErroOpenShorts as e:
                self.fila.put(("erro_gerar", str(e)))
                return
            self.fila.put(("status", dados))
            if dados.get("status") in ("complete", "completed", "done", "failed", "error"):
                return
            time.sleep(2)

    def _demo_trabalho(self):
        for i, passo in enumerate(PASSOS_DEMO):
            if self.parar_poll:
                return
            self.fila.put(("demo_passo", i, passo))
            time.sleep(0.9)
        demo = _demo_video_path()
        clipes = [
            {"video_title_for_youtube_short": "O momento mais engraçado do vídeo 😂",
             "viral_hook_text": "Você não vai acreditar nisso! 😳",
             "video_description_for_tiktok": "Assista até o fim! #shorts #viral",
             "start": 0, "end": 15, "_demo_arquivo": demo},
            {"video_title_for_youtube_short": "A parte que todo mundo comenta 🤯",
             "viral_hook_text": "Pare de fazer isso! 🚫",
             "video_description_for_tiktok": "Comente o que achou! #shorts",
             "start": 15, "end": 30, "_demo_arquivo": demo},
            {"video_title_for_youtube_short": "O final surpreendente 🔥",
             "viral_hook_text": "Isso muda tudo! 👀",
             "video_description_for_tiktok": "Siga para mais! #shorts",
             "start": 30, "end": 45, "_demo_arquivo": demo},
        ]
        self.fila.put(("clipes", clipes))

    # ---- aba 5: resultados ---------------------------------------------------------
    def _aba_resultados(self):
        f = self.aba_resultados
        ttk.Label(f, text="Assista, baixe cada clipe ou baixe todos em ZIP. "
                          "O botão Abrir baixa e toca no player padrão do seu computador.",
                  wraplength=900).pack(anchor="w", padx=12, pady=10)
        linha = ttk.Frame(f); linha.pack(fill="x", padx=12, pady=(0, 8))
        ttk.Button(linha, text="⬇️ Baixar todos (ZIP)", command=self._baixar_tudo).pack(side="left")
        ttk.Button(linha, text="↺ Novo vídeo", command=self._novo).pack(side="left", padx=(8, 0))
        self.feedback_resultados = ttk.Label(linha, text="")
        self.feedback_resultados.pack(side="left", padx=(10, 0))

        self.lista_clipes = ttk.Treeview(f, columns=("titulo", "gancho", "trecho"),
                                         show="headings", selectmode="browse")
        for col, titulo, largura in [("titulo", "Título", 430), ("gancho", "Gancho", 300), ("trecho", "Trecho", 130)]:
            self.lista_clipes.heading(col, text=titulo)
            self.lista_clipes.column(col, width=largura)
        self.lista_clipes.pack(fill="both", expand=True, padx=12)

        linha = ttk.Frame(f); linha.pack(fill="x", padx=12, pady=(8, 12))
        ttk.Button(linha, text="▶️ Abrir clipe", command=self._abrir_clipe).pack(side="left")
        ttk.Button(linha, text="⬇️ Baixar clipe", command=self._baixar_clipe).pack(side="left", padx=(8, 0))
        ttk.Button(linha, text="📋 Copiar título", command=lambda: self._copiar("titulo")).pack(side="left", padx=(8, 0))
        ttk.Button(linha, text="📋 Copiar descrição", command=lambda: self._copiar("descricao")).pack(side="left", padx=(8, 0))

    def _mostrar_clipes(self, clipes):
        self.clipes = clipes
        self.lista_clipes.delete(*self.lista_clipes.get_children())
        for i, c in enumerate(clipes):
            titulo = c.get("video_title_for_youtube_short") or c.get("title") or ("Clipe %d" % (i + 1))
            gancho = c.get("viral_hook_text") or c.get("hook_text") or ""
            trecho = ""
            if c.get("start") is not None and c.get("end") is not None:
                trecho = "%ss → %ss" % (c["start"], c["end"])
            self.lista_clipes.insert("", "end", values=(titulo, gancho, trecho))
        self.combo_publicar["values"] = ["Clipe %d — %s" % (i + 1, (c.get("video_title_for_youtube_short") or "")[:50])
                                         for i, c in enumerate(clipes)]
        if clipes:
            self.combo_publicar.current(0)
            primeiro = clipes[0]
            self.titulo_publicar.delete(0, "end")
            self.titulo_publicar.insert(0, primeiro.get("video_title_for_youtube_short") or "")
            self.descricao_publicar.delete("1.0", "end")
            self.descricao_publicar.insert("1.0", primeiro.get("video_description_for_tiktok")
                                           or primeiro.get("video_description_for_instagram") or "")
        self.abas.select(self.aba_resultados)

    def _clipe_selecionado(self):
        sel = self.lista_clipes.selection()
        if not sel:
            messagebox.showinfo(TITULO, "Selecione um clipe na lista.")
            return None
        return self.clipes[self.lista_clipes.index(sel[0])]

    def _pasta_downloads(self):
        pasta = os.path.join(os.path.expanduser("~"), "Downloads", "OpenShorts")
        os.makedirs(pasta, exist_ok=True)
        return pasta

    def _baixar_clipe(self):
        clipe = self._clipe_selecionado()
        if clipe is None:
            return
        if self._demo_ativo():
            caminho = clipe.get("_demo_arquivo")
            if caminho and os.path.isfile(caminho):
                self._abrir_arquivo(caminho)
            else:
                messagebox.showinfo(TITULO, "No modo demonstração, o clipe é o vídeo de exemplo do repositório.")
            return
        destino = filedialog.asksaveasfilename(
            title="Salvar clipe", initialdir=self._pasta_downloads(),
            initialfile="clipe.mp4", defaultextension=".mp4",
            filetypes=[("Vídeo MP4", "*.mp4"), ("Todos os arquivos", "*.*")])
        if not destino:
            return
        cliente = self._cliente()
        try:
            cliente.baixar_clipe(clipe, destino)
            self.feedback_resultados.config(text="Salvo em %s" % destino)
        except ErroOpenShorts as e:
            messagebox.showerror(TITULO, str(e))

    def _abrir_clipe(self):
        clipe = self._clipe_selecionado()
        if clipe is None:
            return
        if self._demo_ativo():
            caminho = clipe.get("_demo_arquivo")
            if caminho and os.path.isfile(caminho):
                self._abrir_arquivo(caminho)
            else:
                messagebox.showinfo(TITULO, "Vídeo de demonstração não encontrado ao lado do programa.")
            return
        destino = os.path.join(self._pasta_downloads(), "clipe_aberto.mp4")
        try:
            self._cliente().baixar_clipe(clipe, destino)
            self._abrir_arquivo(destino)
        except ErroOpenShorts as e:
            messagebox.showerror(TITULO, str(e))

    @staticmethod
    def _abrir_arquivo(caminho):
        import webbrowser
        if sys.platform.startswith("win"):
            os.startfile(caminho)  # noqa: S606 - arquivo baixado pelo próprio usuário
        elif sys.platform == "darwin":
            import subprocess
            subprocess.Popen(["open", caminho])
        else:
            webbrowser.open("file://" + caminho)

    def _baixar_tudo(self):
        if self._demo_ativo():
            messagebox.showinfo(TITULO, "No modo demonstração não há arquivos para baixar em ZIP.")
            return
        if not self.job_id:
            messagebox.showinfo(TITULO, "Gere um clipe primeiro.")
            return
        destino = filedialog.asksaveasfilename(
            title="Salvar ZIP com todos os clipes", initialdir=self._pasta_downloads(),
            initialfile="openshorts_clipes.zip", defaultextension=".zip",
            filetypes=[("Arquivo ZIP", "*.zip")])
        if not destino:
            return
        try:
            self._cliente().baixar_zip(self.job_id, destino)
            self.feedback_resultados.config(text="ZIP salvo em %s" % destino)
        except ErroOpenShorts as e:
            messagebox.showerror(TITULO, str(e))

    def _copiar(self, campo):
        clipe = self._clipe_selecionado()
        if clipe is None:
            return
        if campo == "titulo":
            texto = clipe.get("video_title_for_youtube_short") or clipe.get("title") or ""
        else:
            texto = (clipe.get("video_description_for_tiktok")
                     or clipe.get("video_description_for_instagram") or clipe.get("description") or "")
        self.raiz.clipboard_clear()
        self.raiz.clipboard_append(texto)
        self.feedback_resultados.config(text="Copiado! Cole onde quiser.")

    def _novo(self):
        self.parar_poll = True
        self.job_id = None
        self.clipes = []
        self.lista_clipes.delete(*self.lista_clipes.get_children())
        self.barra["value"] = 0
        self.texto_progresso.config(text="")
        self.abas.select(self.aba_video)

    # ---- aba 6: publicar -------------------------------------------------------------
    def _aba_publicar(self):
        f = self.aba_publicar
        ttk.Label(f, text="Envie um clipe direto para as redes sociais usando sua chave do "
                          "Upload-Post (aba Configuração). Sem a chave, baixe o vídeo e publique manualmente.",
                  wraplength=900).pack(anchor="w", padx=12, pady=10)
        ttk.Label(f, text="Qual clipe publicar?").pack(anchor="w", padx=12)
        self.combo_publicar = ttk.Combobox(f, state="readonly")
        self.combo_publicar.pack(fill="x", padx=12, pady=(0, 10))

        ttk.Label(f, text="Redes sociais").pack(anchor="w", padx=12)
        self.redes_vars = {}
        grade = ttk.Frame(f); grade.pack(fill="x", padx=12, pady=(0, 10))
        for i, (valor, rotulo) in enumerate(PLATAFORMAS):
            var = tk.BooleanVar(value=valor in ("tiktok", "instagram", "youtube"))
            self.redes_vars[valor] = var
            ttk.Checkbutton(grade, text=rotulo, variable=var).grid(row=i // 4, column=i % 4, sticky="w", padx=(0, 16))

        ttk.Label(f, text="Título / legenda").pack(anchor="w", padx=12)
        self.titulo_publicar = ttk.Entry(f)
        self.titulo_publicar.pack(fill="x", padx=12, pady=(0, 10))
        ttk.Label(f, text="Descrição").pack(anchor="w", padx=12)
        self.descricao_publicar = tk.Text(f, height=4, wrap="word")
        self.descricao_publicar.pack(fill="x", padx=12, pady=(0, 12))

        linha = ttk.Frame(f); linha.pack(fill="x", padx=12)
        ttk.Button(linha, text="🚀 Publicar agora", command=self._publicar).pack(side="left")
        self.feedback_publicar = ttk.Label(linha, text="")
        self.feedback_publicar.pack(side="left", padx=(10, 0))

    def _publicar(self):
        if self._demo_ativo():
            messagebox.showinfo(TITULO, "Modo demonstração: a publicação é simulada e nada é enviado.")
            return
        if not self.job_id or not self.clipes:
            messagebox.showwarning(TITULO, "Gere um clipe primeiro (abas Vídeo, Opções e Processamento).")
            return
        indice = self.combo_publicar.current()
        if indice < 0:
            messagebox.showwarning(TITULO, "Escolha qual clipe publicar.")
            return
        redes = [k for k, v in self.redes_vars.items() if v.get()]
        if not redes:
            messagebox.showwarning(TITULO, "Marque pelo menos uma rede social.")
            return
        self._salvar_config()
        cliente = self._cliente()
        titulo = self.titulo_publicar.get().strip()
        descricao = self.descricao_publicar.get("1.0", "end").strip()
        self.feedback_publicar.config(text="Publicando…")

        def trabalho():
            try:
                cliente.publicar(self.job_id, indice, redes, titulo, descricao)
                self.fila.put(("publicado", ", ".join(redes)))
            except ErroOpenShorts as e:
                self.fila.put(("erro_publicar", str(e)))
        threading.Thread(target=trabalho, daemon=True).start()

    # ---- fila de mensagens (threads -> interface) ----------------------------------
    def _processar_fila(self):
        while True:
            try:
                msg = self.fila.get_nowait()
            except queue.Empty:
                break
            tipo = msg[0]
            if tipo == "conexao":
                _, ok, texto = msg
                self.feedback_config.config(text=texto)
                self.status_servidor.config(
                    text="● servidor conectado" if ok else "● servidor não encontrado",
                    foreground="green" if ok else "red")
            elif tipo == "job":
                self.job_id = msg[1]
                self.parar_poll = False
                self.texto_progresso.config(text="Trabalho criado! Aguardando na fila… (ID: %s)" % self.job_id)
                self._log("Trabalho %s criado." % self.job_id)
                threading.Thread(target=self._poll_trabalho, args=(self.job_id,), daemon=True).start()
            elif tipo == "status":
                dados = msg[1]
                for linha in dados.get("logs") or []:
                    self._log(linha)
                st = dados.get("status")
                if st == "queued":
                    pos = (dados.get("queue") or {}).get("position")
                    self.barra["value"] = 5
                    self.texto_progresso.config(text="Na fila…" + (" Posição: %s." % pos if pos else ""))
                elif st == "processing":
                    self.barra["value"] = 50
                    self.texto_progresso.config(text="Processando… transcrevendo, escolhendo trechos e renderizando.")
                elif st in ("complete", "completed", "done"):
                    self.barra["value"] = 100
                    clipes = ((dados.get("result") or {}).get("clipes")) or []
                    self.texto_progresso.config(text="Concluído! %d clipe(s) gerado(s)." % len(clipes))
                    self.btn_gerar.config(state="normal")
                    self._mostrar_clipes(clipes)
                elif st in ("failed", "error"):
                    self.barra["value"] = 100
                    self.texto_progresso.config(text="O processamento falhou. Veja o registro acima.")
                    self.btn_gerar.config(state="normal")
            elif tipo == "demo_passo":
                _, i, passo = msg
                self._log(passo)
                self.barra["value"] = round(((i + 1) / len(PASSOS_DEMO)) * 100)
                self.texto_progresso.config(text=passo)
            elif tipo == "clipes":
                self.btn_gerar.config(state="normal")
                self._mostrar_clipes(msg[1])
                self.feedback_gerar.config(text="Demonstração concluída! Para gerar de verdade, suba o servidor (Ajuda → Como usar).")
            elif tipo == "erro_gerar":
                self.btn_gerar.config(state="normal")
                self.feedback_gerar.config(text="Erro: %s" % msg[1])
                messagebox.showerror(TITULO, msg[1])
            elif tipo == "publicado":
                self.feedback_publicar.config(text="Publicação enviada para: %s! 🎉" % msg[1])
            elif tipo == "erro_publicar":
                self.feedback_publicar.config(text="Erro: %s" % msg[1])
        self.raiz.after(120, self._processar_fila)

    # ---- ajuda / sobre ---------------------------------------------------------------
    def _abrir_ajuda(self):
        janela = tk.Toplevel(self.raiz)
        janela.title("Como usar — OpenShorts em Português")
        janela.geometry("760x560")
        texto = tk.Text(janela, wrap="word")
        texto.insert("1.0", GUIA_TEXTO)
        texto.config(state="disabled")
        texto.pack(fill="both", expand=True, padx=10, pady=10)

    def _abrir_sobre(self):
        messagebox.showinfo(
            TITULO,
            "OpenShorts em Português\n\n"
            "Transforma vídeos longos em Shorts virais 9:16 com legendas automáticas.\n\n"
            "Projeto de código aberto (MIT): github.com/mutonby/openshorts\n"
            "Esta interface é uma camada em português sobre a API do projeto.")

    def _ao_fechar(self):
        self.parar_poll = True
        self._salvar_config()
        self.raiz.destroy()


def main():
    raiz = tk.Tk()
    try:
        estilo = ttk.Style(raiz)
        if "vista" in estilo.theme_names():
            estilo.theme_use("vista")
    except tk.TclError:
        pass
    App(raiz)
    # Verifica o servidor ao abrir (sem travar a janela).
    raiz.after(400, lambda: None)
    raiz.mainloop()


if __name__ == "__main__":
    main()
