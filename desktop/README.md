# OpenShorts em Português — Aplicativo de Desktop

Um **programa com janela própria** (sem navegador) para transformar vídeos
longos em Shorts virais. Funciona no **Windows, Mac e Linux**.

> A interface web em `../interface-pt/` continua existindo — esta pasta é a
> versão programa. As duas falam com o mesmo servidor OpenShorts.

---

## Como gerar o programa (`.exe` no Windows)

### Pré-requisito (uma única vez)

- **Python** instalado: [python.org/downloads](https://www.python.org/downloads)
  — na primeira tela do instalador, marque **"Add python.exe to PATH"**.
- **Docker Desktop** aberto (para o servidor OpenShorts — ver abaixo).

### Gerar com um duplo clique

1. Abra a pasta `desktop/` deste repositório no Explorador de Arquivos
2. Dê **duplo clique** em **`build-windows.bat`**
3. Aguarde 1–2 minutos. Quando terminar, a pasta `dist/` abre sozinha com o programa:
   ```
   dist\OpenShortsPT.exe
   ```
4. Copie o `OpenShortsPT.exe` para onde quiser (Área de Trabalho, por exemplo) e abra com duplo clique. **Não precisa de navegador!**

> No Mac/Linux, o equivalente é rodar `bash build.sh` na pasta `desktop/` —
> o programa sai em `dist/OpenShortsPT`.

### Só quer testar sem gerar o `.exe`?

Dê duplo clique em **`run-windows.bat`** (ou rode `python openshorts_desktop.py`
na pasta `desktop/`). O programa abre na hora, sem empacotar.

---

## Como usar o programa (passo a passo)

### Antes de abrir: suba o servidor (uma única vez por sessão)

No terminal, na pasta do repositório:

```bash
docker compose up --build
```

Deixe esse terminal aberto. O programa se conecta sozinho em
`http://localhost:8000`.

### Dentro do programa — 6 abas

| Aba | O que fazer |
|---|---|
| **1 · Configuração** | Cole a chave grátis do Gemini ([aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)), clique em **Testar conexão** e veja "Servidor conectado!". (Opcional) Cole a chave do Upload-Post para publicar nas redes. |
| **2 · Vídeo** | Cole o link de um vídeo do YouTube **ou** clique em *Escolher arquivo…*. Marque a confirmação de direitos. O vídeo precisa de **45+ segundos**. |
| **3 · Opções** | Deixe o padrão (vertical 9:16, 5 clipes, 15–60 s, legendas e gancho ligados) ou ajuste. |
| **4 · Processamento** | Clique em **Gerar Shorts agora** e acompanhe a barra e o registro. |
| **5 · Resultados** | Selecione um clipe e clique em **Abrir clipe** (toca no player do seu computador), **Baixar clipe**, **Copiar título/descrição** ou **Baixar todos (ZIP)**. |
| **6 · Publicar** | (Opcional) Escolha o clipe e as redes (TikTok, Instagram, YouTube…) e clique em **Publicar agora**. |

As chaves ficam salvas no seu computador (`~/.openshorts_pt.json`) — você só
digita uma vez.

### Sem servidor para testar?

Na aba **1 · Configuração**, marque **"Modo demonstração"**: o programa simula
o processamento com o vídeo de demonstração que já vem no repositório
(`demo-openshorts.mp4`, incluído no `.exe`).

---

## Arquivos desta pasta

| Arquivo | O que é |
|---|---|
| `openshorts_desktop.py` | O programa (janela, abas, botões) |
| `api_client.py` | A conversa com o servidor (testável, sem interface) |
| `build-windows.bat` | **Duplo clique → gera `dist\OpenShortsPT.exe`** |
| `build.sh` | Gera o programa no Mac/Linux |
| `run-windows.bat` | Abre o programa sem empacotar (teste rápido) |
| `requirements-build.txt` | Só o PyInstaller, usado na hora de gerar o `.exe` |

## Problemas comuns

| Sintoma | Solução |
|---|---|
| "Python não foi encontrado" ao gerar | Instale em python.org marcando **"Add python.exe to PATH"** e reabra o terminal |
| "Servidor não encontrado" no programa | Rode `docker compose up` e aguarde o `http://localhost:8000/health` responder |
| "Chave inválida" | Cole a chave do Gemini na aba 1 e clique em **Testar conexão** |
| O `.exe` não abre | Verifique se o antivírus não bloqueou; baixe de novo e rode `build-windows.bat` |
| Quero distribuir para outras pessoas | Basta enviar o arquivo `OpenShortsPT.exe` — cada pessoa precisa só do Docker + chave do Gemini |
