# OpenShorts em Português — Guia passo a passo

Esta pasta (`interface-pt/`) contém uma interface **100% em português** para o
OpenShorts: ela transforma vídeos longos (YouTube ou arquivos) em Shorts,
TikToks e Reels verticais 9:16, com legendas automáticas e texto de gancho.

Ela não substitui o painel original (`dashboard/`): é uma camada simples e
direta por cima da **mesma API** (`app.py`), ideal para quem quer usar sem
aprender a interface em inglês.

---

## O que você precisa

| Item | Para quê | Onde conseguir |
|---|---|---|
| Docker + Docker Compose | Rodar o servidor OpenShorts | [docker.com](https://www.docker.com) |
| Chave do Google Gemini (grátis) | A IA que encontra os melhores trechos | [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey) |
| Chave do Upload-Post (opcional, grátis) | Publicar direto nas redes sociais | [upload-post.com](https://upload-post.com) |
| Python 3 | Rodar esta interface | [python.org](https://www.python.org) |

> 💡 **Sem paciência para instalar?** Ative o **modo demonstração** (passo 1 da
> interface) para conhecer todas as telas sem servidor nenhum. E a versão na
> nuvem em [openshorts.app](https://www.openshorts.app) é o mesmo programa
> rodando nos servidores deles (plano grátis com marca d'água).

---

## Parte A — Preparar o servidor (uma única vez)

### 1. Baixe o OpenShorts e suba com Docker

Abra o terminal na pasta onde você quer o projeto:

```bash
git clone https://github.com/mutonby/openshorts.git
cd openshorts
docker compose up --build
```

- Na primeira vez, o download pode levar alguns minutos.
- Quando terminar, o servidor responde em **http://localhost:8000**
  (teste abrindo http://localhost:8000/health — deve mostrar `{"status": "ok"}`).
- Deixe esse terminal aberto. Para parar depois: `Ctrl+C` e `docker compose down`.

### 2. Pegue sua chave gratuita do Gemini

1. Acesse [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)
2. Clique em **Create API key** e copie a chave.
3. Guarde bem: você vai colá-la no passo 1 da interface.

### 3. Suba a interface em português

Em **outro terminal** (na mesma pasta do repositório):

```bash
python3 interface-pt/server.py
```

Abra **http://localhost:8080** no navegador. Pronto — a interface já conversa
com o servidor da porta 8000 sozinha.

---

## Parte B — Gerar seus primeiros Shorts (5 minutos)

### Passo 1 — Configuração

1. Cole sua **chave do Gemini** no campo indicado.
2. Clique em **Testar conexão** → você deve ver *"Servidor conectado!"*.
3. (Opcional) Cole também a chave do **Upload-Post** se quiser publicar
   automaticamente no passo 6.

> A chave fica salva apenas no seu navegador (`localStorage`) e é enviada
> somente ao seu servidor. Se o servidor já tiver `GEMINI_API_KEY` configurada,
> deixe o campo vazio.

### Passo 2 — Escolha o vídeo

- **Link do YouTube:** cole o link de um único vídeo (ex.: podcast, aula,
  entrevista de 10 a 60 minutos).
- **Enviar arquivo:** arraste um MP4/MOV/MKV do seu computador (até 2 GB).
- Marque a caixinha: *"Confirmo que tenho os direitos…"* (obrigatório).

⚠️ O vídeo precisa ter **pelo menos 45 segundos** — Shorts já prontos não
podem ser recortados.

### Passo 3 — Opções dos Shorts

Deixe o padrão e não tem erro:

- **Formato:** Vertical 9:16 (Shorts/TikTok/Reels)
- **Quantos clipes:** 5 (de 1 a 15)
- **Duração:** entre 15 e 60 segundos cada
- **Legendas automáticas:** ligadas
- **Texto de gancho:** ligado (frase de impacto no começo)

Layouts especiais (duas pessoas empilhadas, tela compartilhada etc.) só são
necessários para vídeos com essas características.

### Passo 4 — Gerar

Clique em **✂️ Gerar Shorts agora** e acompanhe a barra de progresso e o
registro. Não feche a página.

- Sem placa de vídeo: 5 a 8 minutos para um vídeo de 8 minutos.
- Com GPU NVIDIA: cerca de 1 minuto.

### Passo 5 — Resultados

- Assista aos clipes no player vertical.
- **Baixar** cada um ou **Baixar todos (ZIP)**.
- **Copiar título/descrição** com um clique para colar na rede social.

### Passo 6 — Publicar (opcional)

Com a chave do Upload-Post: escolha o clipe, marque TikTok/Instagram/YouTube
etc. e clique em **Publicar agora**. Sem a chave, baixe o vídeo e publique
manualmente no aplicativo da rede.

---

## Problemas comuns

| Sintoma | Causa provável | Solução |
|---|---|---|
| "Servidor não encontrado" | Docker parado | Rode `docker compose up` e aguarde o `/health` responder |
| "Missing X-Gemini-Key" | Chave não informada | Cole a chave do Gemini no passo 1 e teste de novo |
| "Vídeo muito curto" | Menos de 45 s | Use um vídeo mais longo |
| "Baixa resolução" | Vídeo abaixo de 720p | Use o arquivo original em vez do link |
| Demora muito | CPU comum | É normal (5–8 min). GPU NVIDIA acelera para ~1 min |
| Quero só testar a tela | — | Ative o **modo demonstração** no passo 1 |

---

## Arquivos desta interface

| Arquivo | O que é |
|---|---|
| `index.html` | A página (toda em português) |
| `style.css` | Visual (escuro, responsivo, sem dependências) |
| `app.js` | Lógica: fala com a API real (`/api/process`, `/api/status`, `/api/social/post`…) |
| `server.py` | Servidor simples (só biblioteca padrão do Python) que serve a página e repassa as chamadas ao backend na porta 8000 |
| `GUIA.md` | Este guia |

Para rodar em outra porta ou com backend em outro endereço:

```bash
PORT=9000 BACKEND_URL=http://localhost:8000 python3 interface-pt/server.py
```

---

## Prefere um programa (sem navegador)?

Existe também a versão **aplicativo de desktop** na pasta `../desktop/`:
janela própria no Windows/Mac/Linux, gerada com um duplo clique em
`desktop/build-windows.bat` (gera `dist\OpenShortsPT.exe`). Veja o
`desktop/README.md` para o passo a passo.
