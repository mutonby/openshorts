/* OpenShorts em Português — lógica da interface (vanilla JS, sem dependências)
 *
 * Fala com a API real do OpenShorts (app.py):
 *   GET  /health                         -> {status}
 *   GET  /api/config                     -> {youtubeUrlEnabled, billingEnabled, localLlm}
 *   POST /api/process                    -> {job_id, status}   (JSON p/ URL, FormData p/ arquivo)
 *   GET  /api/status/{job_id}            -> {status, logs, result:{clips:[...]}, queue}
 *   GET  /api/jobs/{job_id}/download-all -> ZIP com todos os clipes
 *   POST /api/social/post                -> publica em redes sociais (Upload-Post)
 *
 * A chave do Gemini é enviada no cabeçalho X-Gemini-Key (mesmo contrato do
 * dashboard oficial em dashboard/src/App.jsx) e fica só no localStorage.
 */
(function () {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const els = {
    apiBase: $('api-base'), chaveGemini: $('chave-gemini'), chaveUploadPost: $('chave-uploadpost'),
    statusBackend: $('status-backend'), resultadoTeste: $('resultado-teste'),
    modoDemo: $('modo-demo'), abaUrl: $('aba-url'), abaArquivo: $('aba-arquivo'),
    painelUrl: $('painel-url'), painelArquivo: $('painel-arquivo'),
    urlVideo: $('url-video'), arquivoVideo: $('arquivo-video'), areaArrastar: $('area-arrastar'),
    arquivoInfo: $('arquivo-info'), confirmar: $('confirmar-direitos'),
    formato: $('formato'), numClipes: $('num-clipes'), durMin: $('dur-min'), durMax: $('dur-max'),
    legendas: $('legendas'), hookAuto: $('hook-auto'), estiloHook: $('estilo-hook'),
    campoEstiloHook: $('campo-estilo-hook'),
    btnGerar: $('btn-gerar'), feedbackGerar: $('feedback-gerar'),
    progresso: $('progresso'), barra: $('barra-interna'), textoProgresso: $('texto-progresso'),
    infoJob: $('info-job'), logs: $('logs'),
    semResultados: $('sem-resultados'), resultados: $('resultados'), gradeClipes: $('grade-clipes'),
    btnBaixarTudo: $('btn-baixar-tudo'), btnNovo: $('btn-novo'),
    clipePublicar: $('clipe-publicar'), tituloPublicar: $('titulo-publicar'),
    descricaoPublicar: $('descricao-publicar'), btnPublicar: $('btn-publicar'),
    feedbackPublicar: $('feedback-publicar'),
    modalAjuda: $('modal-ajuda'),
  };

  const estado = {
    fonte: 'url',            // 'url' | 'arquivo'
    arquivo: null,
    jobId: null,
    clipes: [],              // clipes do último job concluído
    timerPoll: null,
    demo: false,
  };

  /* ---------- persistência local ---------- */
  const salvar = () => {
    try {
      localStorage.setItem('openshorts_pt', JSON.stringify({
        apiBase: els.apiBase.value.trim(),
        chaveGemini: els.chaveGemini.value.trim(),
        chaveUploadPost: els.chaveUploadPost.value.trim(),
        demo: els.modoDemo.checked,
      }));
    } catch (_) { /* navegador sem localStorage: segue sem salvar */ }
  };
  const carregar = () => {
    try {
      const d = JSON.parse(localStorage.getItem('openshorts_pt') || '{}');
      if (d.apiBase) els.apiBase.value = d.apiBase;
      if (d.chaveGemini) els.chaveGemini.value = d.chaveGemini;
      if (d.chaveUploadPost) els.chaveUploadPost.value = d.chaveUploadPost;
      els.modoDemo.checked = !!d.demo;
    } catch (_) { /* ignora */ }
  };

  const apiBase = () => els.apiBase.value.trim().replace(/\/+$/, '');
  const urlApi = (caminho) => apiBase() + caminho;
  const cabecalhos = (extra) => {
    const h = Object.assign({}, extra || {});
    const chave = els.chaveGemini.value.trim();
    if (chave) h['X-Gemini-Key'] = chave;
    return h;
  };
  const demoAtivo = () => els.modoDemo.checked;

  function feedback(el, msg, tipo) {
    el.textContent = msg || '';
    el.className = 'feedback' + (tipo ? ' feedback--' + tipo : '');
  }

  function definirStatus(texto, classe) {
    els.statusBackend.textContent = '● ' + texto;
    els.statusBackend.className = 'status status--' + classe;
  }

  /* ---------- conexão ---------- */
  async function testarConexao() {
    if (demoAtivo()) {
      definirStatus('modo demonstração', 'demo');
      feedback(els.resultadoTeste, 'Modo demonstração ativo — nenhum servidor é necessário.', 'ok');
      return true;
    }
    feedback(els.resultadoTeste, 'Testando…');
    try {
      const r = await fetch(urlApi('/health'), { headers: cabecalhos() });
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const cfg = await (await fetch(urlApi('/api/config'), { headers: cabecalhos() })).json().catch(() => ({}));
      definirStatus('servidor conectado', 'ok');
      const llm = cfg.localLlm ? ' (LLM local detectado — chave do Gemini opcional)' : '';
      feedback(els.resultadoTeste, 'Servidor conectado!' + llm, 'ok');
      return true;
    } catch (e) {
      definirStatus('servidor não encontrado', 'erro');
      feedback(els.resultadoTeste,
        'Não consegui falar com o servidor. Suba o backend com "docker compose up" ou ative o modo demonstração no passo 1.', 'erro');
      return false;
    }
  }

  /* ---------- abas URL / arquivo ---------- */
  function alternarFonte(fonte) {
    estado.fonte = fonte;
    const ehUrl = fonte === 'url';
    els.abaUrl.classList.toggle('aba--ativa', ehUrl);
    els.abaArquivo.classList.toggle('aba--ativa', !ehUrl);
    els.abaUrl.setAttribute('aria-selected', String(ehUrl));
    els.abaArquivo.setAttribute('aria-selected', String(!ehUrl));
    els.painelUrl.hidden = !ehUrl;
    els.painelArquivo.hidden = ehUrl;
  }
  els.abaUrl.addEventListener('click', () => alternarFonte('url'));
  els.abaArquivo.addEventListener('click', () => alternarFonte('arquivo'));

  function definirArquivo(file) {
    estado.arquivo = file || null;
    if (!file) { els.arquivoInfo.textContent = ''; return; }
    const mb = (file.size / 1024 / 1024).toFixed(1);
    feedback(els.arquivoInfo, 'Arquivo selecionado: ' + file.name + ' (' + mb + ' MB)', 'ok');
  }
  els.areaArrastar.addEventListener('click', () => els.arquivoVideo.click());
  els.areaArrastar.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); els.arquivoVideo.click(); } });
  els.arquivoVideo.addEventListener('change', () => definirArquivo(els.arquivoVideo.files[0]));
  ['dragover', 'dragenter'].forEach((ev) => els.areaArrastar.addEventListener(ev, (e) => { e.preventDefault(); els.areaArrastar.classList.add('arrastar--solto'); }));
  ['dragleave', 'drop'].forEach((ev) => els.areaArrastar.addEventListener(ev, (e) => { e.preventDefault(); els.areaArrastar.classList.remove('arrastar--solto'); }));
  els.areaArrastar.addEventListener('drop', (e) => definirArquivo(e.dataTransfer.files[0]));

  /* ---------- validação ---------- */
  function validar() {
    if (!els.confirmar.checked) return 'Marque a caixinha confirmando que você tem direitos sobre o conteúdo (passo 2).';
    if (estado.fonte === 'url') {
      const u = els.urlVideo.value.trim();
      if (!u) return 'Cole o link do vídeo do YouTube no passo 2.';
      if (!/^https?:\/\//i.test(u)) return 'O link precisa começar com http:// ou https://';
    } else if (!estado.arquivo) {
      return 'Escolha um arquivo de vídeo no passo 2.';
    }
    const min = Number(els.durMin.value), max = Number(els.durMax.value);
    if (!(min >= 5 && min <= 175)) return 'Duração mínima: informe entre 5 e 175 segundos.';
    if (!(max >= 10 && max <= 180)) return 'Duração máxima: informe entre 10 e 180 segundos.';
    if (max < min + 5) return 'A duração máxima precisa ser pelo menos 5 segundos maior que a mínima.';
    const n = Number(els.numClipes.value);
    if (!(n >= 1 && n <= 15)) return 'Número de clipes: informe entre 1 e 15.';
    return null;
  }

  function opcoesComuns() {
    const layouts = Array.from(document.querySelectorAll('.layout:checked')).map((c) => c.value);
    return {
      acknowledged: true,
      output_format: els.formato.value,
      target_clips: Number(els.numClipes.value),
      clip_min_seconds: Number(els.durMin.value),
      clip_max_seconds: Number(els.durMax.value),
      captions: els.legendas.checked ? 'true' : 'false',
      auto_hook: els.hookAuto.checked ? 'true' : 'false',
      auto_hook_style: els.hookAuto.checked ? els.estiloHook.value : '',
      layouts: layouts,
    };
  }

  /* ---------- envio ---------- */
  async function enviarJob() {
    const erro = validar();
    if (erro) { feedback(els.feedbackGerar, erro, 'erro'); return; }
    feedback(els.feedbackGerar, '');
    els.btnGerar.disabled = true;
    els.btnGerar.textContent = 'Enviando…';

    if (demoAtivo()) { iniciarDemo(); els.btnGerar.disabled = false; els.btnGerar.textContent = '✂️ Gerar Shorts agora'; return; }

    const op = opcoesComuns();
    try {
      let resposta;
      if (estado.fonte === 'url') {
        resposta = await fetch(urlApi('/api/process'), {
          method: 'POST',
          headers: cabecalhos({ 'Content-Type': 'application/json' }),
          body: JSON.stringify(Object.assign({ url: els.urlVideo.value.trim() }, op)),
        });
      } else {
        const form = new FormData();
        form.append('file', estado.arquivo);
        Object.keys(op).forEach((k) => {
          const v = op[k];
          form.append(k, Array.isArray(v) ? v.join(',') : String(v));
        });
        resposta = await fetch(urlApi('/api/process'), { method: 'POST', headers: cabecalhos(), body: form });
      }
      const dados = await resposta.json().catch(() => ({}));
      if (!resposta.ok) {
        const detalhe = typeof dados.detail === 'string' ? dados.detail : JSON.stringify(dados.detail || dados);
        throw new Error(detalhe || ('Erro HTTP ' + resposta.status));
      }
      if (dados.needs_confirmation) {
        throw new Error('O vídeo está em baixa resolução (' + (dados.quality_check || {}).max_height + 'p). ' +
          'Use um vídeo de pelo menos 720p ou envie o arquivo original.');
      }
      estado.jobId = dados.job_id || dados.jobId;
      if (!estado.jobId) throw new Error('O servidor não devolveu o ID do trabalho. Resposta: ' + JSON.stringify(dados));
      mostrarProgresso('Trabalho criado! Aguardando na fila…');
      els.infoJob.textContent = 'ID do trabalho: ' + estado.jobId;
      iniciarPoll();
    } catch (e) {
      feedback(els.feedbackGerar, 'Erro ao enviar: ' + e.message, 'erro');
    } finally {
      els.btnGerar.disabled = false;
      els.btnGerar.textContent = '✂️ Gerar Shorts agora';
    }
  }

  /* ---------- progresso / polling ---------- */
  function mostrarProgresso(texto) {
    els.progresso.hidden = false;
    els.textoProgresso.textContent = texto;
    els.progresso.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }
  function definirBarra(pct, texto) {
    els.barra.style.width = Math.max(0, Math.min(100, pct)) + '%';
    if (texto) els.textoProgresso.textContent = texto;
  }
  function pararPoll() { if (estado.timerPoll) { clearInterval(estado.timerPoll); estado.timerPoll = null; } }

  function iniciarPoll() {
    pararPoll();
    const consultar = async () => {
      try {
        const r = await fetch(urlApi('/api/status/' + encodeURIComponent(estado.jobId)), { headers: cabecalhos() });
        if (!r.ok) throw new Error('HTTP ' + r.status);
        const d = await r.json();
        els.logs.textContent = (d.logs || []).join('\n');
        els.logs.scrollTop = els.logs.scrollHeight;
        const st = d.status;
        if (st === 'queued') {
          const pos = d.queue && d.queue.position ? ' Posição na fila: ' + d.queue.position + '.' : '';
          definirBarra(5, 'Na fila…' + pos);
        } else if (st === 'processing') {
          definirBarra(50, 'Processando… transcrevendo, escolhendo os melhores trechos e renderizando.');
        } else if (st === 'complete' || st === 'completed' || st === 'done') {
          pararPoll();
          const clipes = ((d.result || {}).clips) || [];
          definirBarra(100, 'Concluído! ' + clipes.length + ' clipe(s) gerado(s).');
          mostrarClipes(clipes);
          feedback(els.feedbackGerar, 'Pronto! Veja seus Shorts no passo 5.', 'ok');
        } else if (st === 'failed' || st === 'error') {
          pararPoll();
          definirBarra(100, 'O processamento falhou. Veja o registro acima para saber o motivo.');
          feedback(els.feedbackGerar, 'Falhou — confira os logs no passo 4.', 'erro');
        }
      } catch (e) {
        definirBarra(50, 'Aguardando o servidor responder… (' + e.message + ')');
      }
    };
    consultar();
    estado.timerPoll = setInterval(consultar, 2000);
  }

  /* ---------- resultados ---------- */
  function fmtSegundos(s) {
    const n = Number(s);
    if (!isFinite(n)) return '';
    const m = Math.floor(n / 60), resto = Math.round(n % 60);
    return m > 0 ? m + 'min ' + String(resto).padStart(2, '0') + 's' : resto + 's';
  }
  function mostrarClipes(clipes) {
    estado.clipes = clipes;
    els.semResultados.hidden = true;
    els.resultados.hidden = false;
    els.gradeClipes.innerHTML = '';
    els.clipePublicar.innerHTML = '<option value="">— escolha um clipe —</option>';

    clipes.forEach((c, i) => {
      const titulo = c.video_title_for_youtube_short || c.title || ('Clipe ' + (i + 1));
      const gancho = c.viral_hook_text || c.hook_text || '';
      const videoUrl = c.download_url || c.video_url || '';
      const urlCompleta = videoUrl && videoUrl.startsWith('http') ? videoUrl : urlApi(videoUrl || '');
      const dur = (c.start != null && c.end != null) ? (fmtSegundos(c.start) + ' → ' + fmtSegundos(c.end)) : '';

      const card = document.createElement('article');
      card.className = 'clipe';
      card.innerHTML =
        '<video controls preload="metadata" playsinline src="' + urlCompleta + '"></video>' +
        '<div class="clipe-corpo">' +
          '<h3>' + escapar(titulo) + '</h3>' +
          (gancho ? '<div class="gancho">🎯 ' + escapar(gancho) + '</div>' : '') +
          (dur ? '<div class="meta">⏱ ' + dur + ' do vídeo original</div>' : '') +
          '<div class="clipe-acoes">' +
            '<a class="btn" href="' + urlCompleta + '" download>⬇️ Baixar</a>' +
            '<button type="button" class="btn" data-copiar="titulo">📋 Título</button>' +
            '<button type="button" class="btn" data-copiar="descricao">📋 Descrição</button>' +
          '</div>' +
        '</div>';
      card.querySelectorAll('[data-copiar]').forEach((btn) => {
        btn.addEventListener('click', async () => {
          const texto = btn.dataset.copiar === 'titulo'
            ? titulo
            : (c.video_description_for_tiktok || c.video_description_for_instagram || c.description || titulo);
          try { await navigator.clipboard.writeText(texto); btn.textContent = '✅ Copiado!'; }
          catch (_) { btn.textContent = 'Copie manualmente'; }
          setTimeout(() => { btn.textContent = btn.dataset.copiar === 'titulo' ? '📋 Título' : '📋 Descrição'; }, 1800);
        });
      });
      els.gradeClipes.appendChild(card);

      const opt = document.createElement('option');
      opt.value = String(i);
      opt.textContent = 'Clipe ' + (i + 1) + ' — ' + titulo.slice(0, 60);
      els.clipePublicar.appendChild(opt);
    });

    if (clipes.length && !els.tituloPublicar.value) {
      const primeiro = clipes[0];
      els.tituloPublicar.value = primeiro.video_title_for_youtube_short || '';
      els.descricaoPublicar.value = primeiro.video_description_for_tiktok || primeiro.video_description_for_instagram || '';
    }
    els.resultados.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
  function escapar(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
  }

  els.btnBaixarTudo.addEventListener('click', () => {
    if (demoAtivo()) { feedback(els.feedbackGerar, 'No modo demonstração não há arquivos para baixar em ZIP.', 'erro'); return; }
    if (!estado.jobId) return;
    window.location.href = urlApi('/api/jobs/' + encodeURIComponent(estado.jobId) + '/download-all');
  });
  els.btnNovo.addEventListener('click', () => {
    pararPoll();
    estado.jobId = null; estado.clipes = [];
    els.resultados.hidden = true; els.semResultados.hidden = false;
    els.progresso.hidden = true; els.logs.textContent = '';
    definirBarra(0, '');
    document.getElementById('passo-2').scrollIntoView({ behavior: 'smooth' });
  });

  /* ---------- publicar ---------- */
  els.btnPublicar.addEventListener('click', async () => {
    feedback(els.feedbackPublicar, '');
    if (demoAtivo()) { feedback(els.feedbackPublicar, 'Modo demonstração: a publicação é simulada e nada é enviado.', 'ok'); return; }
    if (!estado.jobId || !estado.clipes.length) { feedback(els.feedbackPublicar, 'Gere um clipe primeiro (passos 2 a 4).', 'erro'); return; }
    const idx = Number(els.clipePublicar.value);
    if (!isFinite(idx) || idx < 0 || idx >= estado.clipes.length) { feedback(els.feedbackPublicar, 'Escolha qual clipe publicar.', 'erro'); return; }
    const redes = Array.from(document.querySelectorAll('.rede:checked')).map((c) => c.value);
    if (!redes.length) { feedback(els.feedbackPublicar, 'Marque pelo menos uma rede social.', 'erro'); return; }
    const chave = els.chaveUploadPost.value.trim();
    if (!chave) { feedback(els.feedbackPublicar, 'Informe sua chave do Upload-Post no passo 1 para publicar.', 'erro'); return; }

    els.btnPublicar.disabled = true;
    feedback(els.feedbackPublicar, 'Publicando…');
    try {
      const r = await fetch(urlApi('/api/social/post'), {
        method: 'POST',
        headers: cabecalhos({ 'Content-Type': 'application/json', 'X-Upload-Post-Key': chave }),
        body: JSON.stringify({
          job_id: estado.jobId, clip_index: idx, platforms: redes,
          title: els.tituloPublicar.value.trim(), description: els.descricaoPublicar.value.trim(),
        }),
      });
      const d = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(typeof d.detail === 'string' ? d.detail : 'Erro HTTP ' + r.status);
      feedback(els.feedbackPublicar, 'Publicação enviada para: ' + redes.join(', ') + '! 🎉', 'ok');
    } catch (e) {
      feedback(els.feedbackPublicar, 'Erro ao publicar: ' + e.message, 'erro');
    } finally { els.btnPublicar.disabled = false; }
  });

  /* ---------- modo demonstração ---------- */
  const PASSOS_DEMO = [
    '📥 Baixando o vídeo de demonstração…',
    '🎧 Transcrevendo o áudio com Whisper…',
    '🧠 A IA (Gemini) está analisando os melhores momentos…',
    '✂️ Cortando os trechos virais…',
    '🎨 Reenquadrando para vertical 9:16 e detectando rostos…',
    '💬 Gerando legendas automáticas…',
    '🎯 Adicionando o texto de gancho…',
    '✅ Pronto!',
  ];
  function iniciarDemo() {
    pararPoll();
    els.logs.textContent = '';
    els.infoJob.textContent = 'Modo demonstração — nenhum dado é enviado a servidor algum.';
    mostrarProgresso(PASSOS_DEMO[0]);
    let i = 0;
    const avancar = () => {
      if (i < PASSOS_DEMO.length) {
        els.logs.textContent += PASSOS_DEMO[i] + '\n';
        els.logs.scrollTop = els.logs.scrollHeight;
        definirBarra(Math.round(((i + 1) / PASSOS_DEMO.length) * 100), PASSOS_DEMO[i]);
        i += 1;
        estado.timerPoll = setTimeout(avancar, 900);
      } else {
        estado.timerPoll = null;
        const base = urlApi('/demo.mp4');
        mostrarClipes([
          { video_title_for_youtube_short: 'O momento mais engraçado do vídeo 😂', viral_hook_text: 'Você não vai acreditar nisso! 😳', video_description_for_tiktok: 'Assista até o fim! #shorts #viral', start: 0, end: 15, video_url: base + '#t=0' },
          { video_title_for_youtube_short: 'A parte que todo mundo comenta 🤯', viral_hook_text: 'Pare de fazer isso! 🚫', video_description_for_tiktok: 'Comente o que achou! #shorts', start: 15, end: 30, video_url: base + '#t=15' },
          { video_title_for_youtube_short: 'O final surpreendente 🔥', viral_hook_text: 'Isso muda tudo! 👀', video_description_for_tiktok: 'Siga para mais! #shorts', start: 30, end: 45, video_url: base + '#t=30' },
        ]);
        feedback(els.feedbackGerar, 'Demonstração concluída! Para gerar Shorts de verdade, suba o servidor (guia no botão “Como usar”).', 'ok');
      }
    };
    avancar();
  }

  /* ---------- ajuda / misc ---------- */
  const abrirAjuda = () => { els.modalAjuda.hidden = false; document.body.style.overflow = 'hidden'; };
  const fecharAjuda = () => { els.modalAjuda.hidden = true; document.body.style.overflow = ''; };
  $('btn-ajuda').addEventListener('click', abrirAjuda);
  $('link-ajuda-rodape').addEventListener('click', (e) => { e.preventDefault(); abrirAjuda(); });
  $('btn-fechar-ajuda').addEventListener('click', fecharAjuda);
  els.modalAjuda.addEventListener('click', (e) => { if (e.target === els.modalAjuda) fecharAjuda(); });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') fecharAjuda(); });

  $('btn-testar').addEventListener('click', testarConexao);
  $('btn-mostrar-chave').addEventListener('click', () => {
    els.chaveGemini.type = els.chaveGemini.type === 'password' ? 'text' : 'password';
  });
  els.btnGerar.addEventListener('click', enviarJob);
  els.hookAuto.addEventListener('change', () => { els.campoEstiloHook.style.display = els.hookAuto.checked ? '' : 'none'; });
  [els.apiBase, els.chaveGemini, els.chaveUploadPost, els.modoDemo].forEach((el) => {
    el.addEventListener('change', salvar);
    el.addEventListener('input', salvar);
  });
  els.modoDemo.addEventListener('change', () => {
    if (demoAtivo()) { definirStatus('modo demonstração', 'demo'); feedback(els.resultadoTeste, 'Modo demonstração ativo.', 'ok'); }
    else testarConexao();
  });

  /* ---------- início ---------- */
  carregar();
  alternarFonte('url');
  els.campoEstiloHook.style.display = els.hookAuto.checked ? '' : 'none';
  testarConexao();
})();
