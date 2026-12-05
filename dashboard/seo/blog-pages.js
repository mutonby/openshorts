/* Blog: dated write-ups of experiments and measurements, under /blog.
 *
 * A post is a normal page object with a `blog` field ({ name, blurb }) that the
 * index at /blog lists, newest first. Same rules as the rest of the SEO
 * surface: nothing invented, every number comes from a run we kept the logs
 * of, the self-hosted edition is never called free without the Cloud price
 * next to it, no em dashes.
 */

import { SITE, EDITIONS } from './data.js'
import { esc } from './render.js'

const CLOUD = EDITIONS.cloud
const EDITIONS_LINE =
  `OpenShorts is open source under MIT and free to self-host. The hosted edition, OpenShorts Cloud, ` +
  `has a free plan with a watermark and paid plans from $${CLOUD.lowPrice}/month (<a href="/pricing">all plans</a>).`

const faqBlock = (faq) =>
  `<h2>Common questions</h2><dl class="faq">${faq
    .map((f) => `<dt>${esc(f.q)}</dt><dd>${esc(f.a)}</dd>`)
    .join('')}</dl>`

const sources = (items) =>
  `<h2>Sources</h2><ul class="sources">${items.map((s) => `<li>${s}</li>`).join('')}</ul>`

const code = (text, style = '') => `<pre style="overflow-x:auto;${style}"><code>${esc(text)}</code></pre>`

/* A position in the video as m:ss. */
const clock = (t) => {
  const s = Math.round(t)
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
}

const mmss = (s) => {
  const m = Math.floor(s / 60)
  const r = Math.round(s - m * 60)
  return m ? `${m} min ${r} s` : `${r} s`
}

/* ------------------------------------------- /blog/qwen4-vs-gemini-clip-picker
 *
 * Every figure below is transcribed from the logs of the runs of 5 December
 * 2026 (OpenShorts' own job log and llama-server's timing lines) and from the
 * metadata.json each run wrote. If the test is repeated, replace the whole
 * object: the table, the chart and the prose all read from it. The images
 * (public/screens/qwen4-gemini-*) are frames and renders of those same runs,
 * with their figures baked in, so they have to be redone with it. */

const Q4 = {
  date: '2026-12-05',
  videoSeconds: 551.38,
  windows: 9,
  shortlisted: 8,
  asked: [6, 12], // clips the picker prompt asks for on a video this long
  context: 32768,
  wiredBefore: 4.6, // GB of wired memory on the Mac before loading the model
  wiredAfter: 25.4, // with the model loaded and a job running
  ggufGb: 20.5,
  runs: {
    gemini: {
      label: 'Gemini 3.1 Flash-Lite (cloud)',
      short: 'Gemini',
      pickerSeconds: 7.1,
      cost: '$0.005',
      detailOut: null,
      tps: null,
      offTitle: 2,
      score: 4.3,
      good: 1,
      clips: [[0.1, 26.5], [130.8, 158.5], [252.7, 283.1], [328.0, 354.9], [377.0, 405.1], [446.7, 482.1]],
    },
    qwen: {
      label: 'Qwen4, reasoning on (local)',
      short: 'Qwen4, reasoning on',
      pickerSeconds: 391.4,
      cost: '$0',
      detailIn: 4681,
      detailOut: 23945,
      tps: 65.9,
      offTitle: 0,
      score: 6.0,
      good: 3,
      clips: [[1.9, 19.4], [19.4, 48.6], [48.6, 75.9], [82.5, 103.5], [103.5, 150.5], [158.8, 177.4],
        [203.8, 226.0], [282.1, 303.9], [357.8, 376.9], [377.0, 407.6], [446.7, 476.0]],
    },
    qwenOff: {
      label: 'Qwen4, reasoning off (local)',
      short: 'Qwen4, reasoning off',
      pickerSeconds: 45.0,
      cost: '$0',
      detailOut: 2329,
      tps: 77.8,
      offTitle: 3,
      score: 4.9,
      good: 0,
      clips: [[0.1, 31.9], [31.9, 64.0], [64.5, 100.1], [100.1, 130.8], [192.3, 221.4], [252.7, 282.1],
        [282.1, 314.4], [377.0, 410.0], [410.0, 446.7], [490.0, 537.6]],
    },
  },
  lowEffortOut: 22846, // output tokens of the same call with --reasoning-effort low
  noKey: { clips: 10, pickerSeconds: 369.3, totalSeconds: 754.14, transcribeSeconds: 30 },
}

const covered = (run) => run.clips.reduce((a, [s, e]) => a + (e - s), 0)
const meanLen = (run) => covered(run) / run.clips.length

/* The stretches each run picked, drawn over the length of the video. */
const pickChart = () => {
  const W = 720
  const left = 150
  const right = 16
  const span = W - left - right
  const x = (t) => left + (t / Q4.videoSeconds) * span
  const rows = [
    ['gemini', 'var(--muted)'],
    ['qwen', 'var(--brass)'],
    ['qwenOff', 'var(--ok)'],
  ]
  const rowH = 46
  const top = 14
  const H = top + rows.length * rowH + 26
  const ticks = [0, 120, 240, 360, 480, Q4.videoSeconds]
  const tick = (t) => `${Math.floor(t / 60)}:${String(Math.round(t % 60)).padStart(2, '0')}`
  return `<figure class="diagram">
<svg viewBox="0 0 ${W} ${H}" role="img" aria-labelledby="q4c-t q4c-d" style="font-family:var(--body);max-width:100%">
<title id="q4c-t">The stretches of the video each model turned into clips</title>
<desc id="q4c-d">Three rows over a ${tick(Q4.videoSeconds)} video. ${rows
    .map(([k]) => `${Q4.runs[k].short}: ${Q4.runs[k].clips.length} clips covering ${Math.round(covered(Q4.runs[k]))} seconds.`)
    .join(' ')}</desc>
${rows
    .map(([k, colour], i) => {
      const y = top + i * rowH
      const run = Q4.runs[k]
      return `<text x="0" y="${y + 17}" fill="var(--ink2)" font-size="13">${esc(run.short)}</text>
<text x="0" y="${y + 33}" fill="var(--muted)" font-size="11">${run.clips.length} clips</text>
<rect x="${left}" y="${y + 4}" width="${span}" height="26" rx="4" fill="var(--paper2)" stroke="var(--rule2)"/>
${run.clips
        .map(([s, e]) => `<rect x="${x(s).toFixed(1)}" y="${y + 4}" width="${Math.max(2, x(e) - x(s) - 1).toFixed(1)}" height="26" rx="3" fill="${colour}"/>`)
        .join('')}`
    })
    .join('\n')}
${ticks
    .map((t) => `<text x="${x(t).toFixed(1)}" y="${H - 6}" fill="var(--muted)" font-size="11" text-anchor="${t === 0 ? 'start' : t === Q4.videoSeconds ? 'end' : 'middle'}">${tick(t)}</text>`)
    .join('')}
</svg>
<figcaption>Each block is one clip, placed where it sits in the ${tick(Q4.videoSeconds)} video. Same transcript, same prompt, same pipeline; only the model that picks the moments changes.</figcaption>
</figure>`
}

const QWEN_FAQ = [
  {
    q: 'Can OpenShorts run without a Google Gemini key?',
    a: `Yes. Set LLM_BASE_URL and LLM_MODEL in .env to any OpenAI-compatible server and the moment picker runs on your own model. In this test a full job with no Google key transcribed, picked and rendered ${Q4.noKey.clips} clips on a Mac for $0 in API calls. Without a Gemini key the automatic layout picker falls back to the plain face-tracking crop, titles and hooks are not rewritten from the frames, and a video with no speech cannot be clipped.`,
  },
  {
    q: 'Is Qwen4 better than Gemini at picking clips?',
    a: `On the one video we tested, Qwen4-35B-A3B with reasoning on returned more usable clips than Gemini 3.1 Flash-Lite (${Q4.runs.qwen.good} scored 7 or more out of 10, against ${Q4.runs.gemini.good}) and none of its titles described something outside the clip. It took ${mmss(Q4.runs.qwen.pickerSeconds)} against ${mmss(Q4.runs.gemini.pickerSeconds)}, and its cut points were worse. One video is a first impression, not a benchmark.`,
  },
  {
    q: 'How much memory does Qwen4-35B-A3B need?',
    a: `About 20 GB at the IQ4_XS quantisation. The GGUF files are ${Q4.ggufGb} GB, and wired memory on the Mac went from ${Q4.wiredBefore} GB to ${Q4.wiredAfter} GB with the model loaded and a job running. It fits on a 36 GB Apple Silicon machine, but not next to a game or a browser full of tabs.`,
  },
  {
    q: 'Should I turn reasoning off for a local clip picker?',
    a: `It depends on what you are short of. With reasoning off the picker took ${mmss(Q4.runs.qwenOff.pickerSeconds)} in place of ${mmss(Q4.runs.qwen.pickerSeconds)}, because one call wrote ${Q4.runs.qwenOff.detailOut.toLocaleString('en-US')} tokens in place of ${Q4.runs.qwen.detailOut.toLocaleString('en-US')}. It also picked worse: ${Q4.runs.qwenOff.offTitle} of ${Q4.runs.qwenOff.clips.length} titles described something outside the clip and one clip was the video's sign-off. If the job runs overnight, leave reasoning on.`,
  },
  {
    q: 'How fast is Qwen4-35B-A3B on Apple Silicon?',
    a: `On a MacBook Pro with an M5 Max and 36 GB, llama.cpp generated ${Q4.runs.qwen.tps} tokens per second on the long reasoning call and about 78 on the short ones, with the IQ4_XS GGUF fully on the GPU. Prompt processing ran at over 1,000 tokens per second.`,
  },
  {
    q: 'Does the video leave my machine with a local model?',
    a: 'No. Downloading, transcription, scene detection, face tracking, reframing and encoding run locally either way. With a Gemini key, the moment picker sends the transcript, the automatic layout picker sends a few still frames, and a video with no speech is sent whole. With LLM_BASE_URL pointing at a server on your own machine and no Gemini key, nothing leaves it.',
  },
]

const qwenVsGemini = () => {
  const path = '/blog/qwen4-vs-gemini-clip-picker'
  const { gemini, qwen, qwenOff } = Q4.runs
  const slower = Math.round(qwen.pickerSeconds / gemini.pickerSeconds)
  const row = (name, f) => `<tr><td class="os">${name}</td>${[gemini, qwen, qwenOff].map((r) => `<td>${f(r)}</td>`).join('')}</tr>`
  const n = (v) => v.toLocaleString('en-US')
  return {
    path,
    blog: {
      name: 'Qwen4 on a Mac vs Gemini as the clip picker',
      blurb: `A local open model against the cloud default on the same video: ${qwen.clips.length} clips against ${gemini.clips.length}, ${mmss(qwen.pickerSeconds)} against ${mmss(gemini.pickerSeconds)}.`,
    },
    title: 'Qwen4 vs Gemini as a Clip Picker: Local LLM Test | OpenShorts',
    description: `We ran Qwen4-35B-A3B on a Mac as the OpenShorts clip picker against Gemini 3.1 Flash-Lite: ${qwen.clips.length} clips vs ${gemini.clips.length}, ${mmss(qwen.pickerSeconds)} vs ${mmss(gemini.pickerSeconds)}. Setup and limits.`,
    h1: 'Qwen4 on a Mac against Gemini in the cloud: which one picks better clips?',
    breadcrumb: [{ name: 'Blog', path: '/blog' }, { name: 'Qwen4 vs Gemini as the clip picker' }],
    published: Q4.date,
    updated: Q4.date,
    image: '/screens/qwen4-gemini-summary.png',
    lede: `Qwen4-35B-A3B came out on 4 December 2026 under Apache 2.0. The next day we put it in the step where OpenShorts sends your transcript to a cloud model, the one that picks the moments, and ran it on a laptop against the default, Gemini 3.1 Flash-Lite, on the same ${Math.round(Q4.videoSeconds / 60)}-minute video.`,
    cta: {
      label: 'Run it yourself',
      title: 'The clip picker takes any OpenAI-compatible server',
      body: `Two lines in .env point OpenShorts at your own model. The repo is MIT and free to run; the hosted edition has a free plan with a watermark and paid plans from $${CLOUD.lowPrice}/month.`,
      button: 'Source on GitHub',
      href: SITE.repo,
    },
    tldr: [
      `With reasoning on, Qwen4 returned ${qwen.clips.length} clips and Gemini ${gemini.clips.length}. ${qwen.good} of Qwen4's scored 7 or more out of 10 against ${gemini.good} of Gemini's, and none of its titles described something that is not in the clip (Gemini: ${gemini.offTitle} of ${gemini.clips.length}).`,
      `It took ${mmss(qwen.pickerSeconds)} to pick them, against ${mmss(gemini.pickerSeconds)}: ${slower} times slower. Turning reasoning off brings it down to ${mmss(qwenOff.pickerSeconds)} and the picks get worse. Its cut points are worse than Gemini's either way.`,
      `A full job with no Google key at all transcribed, picked and rendered ${Q4.noKey.clips} clips on the Mac for $0 in API calls. This is one video scored by a language model, not blind: a first impression, with the limits listed at the end.`,
    ],
    facts: [
      { k: 'Clips returned', v: `${qwen.clips.length} vs ${gemini.clips.length}`, s: 'Qwen4 with reasoning vs Gemini' },
      { k: 'Time to pick', v: `${mmss(qwen.pickerSeconds)} vs ${mmss(gemini.pickerSeconds)}`, s: `${mmss(qwenOff.pickerSeconds)} with reasoning off` },
      { k: 'Generation speed', v: `${qwen.tps}-78 tok/s`, s: 'M5 Max, 36 GB, IQ4_XS' },
      { k: 'Picker cost', v: `${qwen.cost} vs ${gemini.cost}`, s: 'Per video, API calls only' },
    ],
    body: `
<figure class="shot">
<img src="/screens/qwen4-gemini-summary.webp" width="1800" height="945" loading="eager"
     alt="Summary of the test. ${[gemini, qwen, qwenOff].map((r) => `${r.short}: ${r.clips.length} clips in ${mmss(r.pickerSeconds)}, ${r.offTitle} of ${r.clips.length} titles about something that is not in the clip.`).join(' ')} Below, the stretches of the ${clock(Q4.videoSeconds)} video each one cut.">
<figcaption>The whole test in one image. The full table and what is behind each number come below.</figcaption>
</figure>

<h2>Why test this at all?</h2>
<p>OpenShorts turns a long video into vertical clips. When you self-host it,
almost all of that runs on your own machine: the download, the transcription
with faster-whisper, scene detection, face tracking, the 9:16 reframe and the
encode. The step that decides what gets cut is the moment picker, a text call
that reads the timestamped transcript and returns the stretches worth cutting,
with a title and a hook for each. By default that call goes to Google Gemini 3.1
Flash-Lite.</p>
<p>It does not have to. The picker accepts any OpenAI-compatible server through
<code>LLM_BASE_URL</code>. The open question was quality: a local model keeps
the transcript at home, but does it pick clips you would post? A new 35B open
model that fits on a laptop was a good excuse to measure it.</p>

<h2>The setup</h2>
<ul>
<li><strong>Machine.</strong> MacBook Pro, M5 Max, 36 GB of memory.</li>
<li><strong>Model.</strong> <a href="https://huggingface.co/Qwen/Qwen4-35B-A3B" rel="noopener">Qwen4-35B-A3B</a> (Apache 2.0), the IQ4_XS GGUF from <a href="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF" rel="noopener">unsloth</a>, ${Q4.ggufGb} GB on disk, all layers on the GPU.</li>
<li><strong>Server.</strong> llama.cpp's <code>llama-server</code>, release build b13002. The Homebrew build available that day did not recognise the model's tokenizer.</li>
<li><strong>Baseline.</strong> Gemini 3.1 Flash-Lite, the model OpenShorts uses by default.</li>
<li><strong>Video.</strong> A ${Math.floor(Q4.videoSeconds / 60)} minute ${Math.round(Q4.videoSeconds % 60)} second product walkthrough in Spanish: one person to camera, with screen shares.</li>
<li><strong>Same everything else.</strong> One transcript, reused in the three runs, the same prompt and the same two-pass pipeline: the transcript is split into ${Q4.windows} windows, each is scored, and the ${Q4.shortlisted} best are sent in one call that returns the clips. Layout choice and rendering used the same code and settings.</li>
</ul>
<p>The server was started like this, and OpenShorts needed two lines:</p>
${code(`llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \\
  --host 127.0.0.1 --port 8081 -c ${Q4.context} -np 1 -ngl 99 --jinja \\
  --alias qwen4-35b-a3b
# add "--reasoning off" for the fast run

# .env of OpenShorts
LLM_BASE_URL=http://host.docker.internal:8081/v1
LLM_MODEL=qwen4-35b-a3b`)}
<p>Wired memory on the Mac went from ${Q4.wiredBefore} GB to ${Q4.wiredAfter} GB with the
model loaded and a job running: about 20 GB. On a 36 GB machine that fits, but
not next to a game and a browser full of tabs.</p>

<h2>The numbers</h2>
<table>
<thead><tr><th></th><th>${esc(gemini.label)}</th><th>${esc(qwen.label)}</th><th>${esc(qwenOff.label)}</th></tr></thead>
<tbody>
${row('Clips returned', (r) => r.clips.length)}
${row('Time to pick the moments', (r) => mmss(r.pickerSeconds))}
${row('Cost of the picker', (r) => r.cost)}
${row('Output tokens in the final call', (r) => (r.detailOut ? n(r.detailOut) : 'not logged'))}
${row('Generation speed in that call', (r) => (r.tps ? `${r.tps} tok/s` : 'n/a'))}
${row('Average clip length', (r) => `${meanLen(r).toFixed(1)} s`)}
${row('Video covered by the clips', (r) => `${Math.round(covered(r))} s of ${Math.round(Q4.videoSeconds)}`)}
${row('Titles describing something outside the clip', (r) => `${r.offTitle} of ${r.clips.length}`)}
${row('Clips scoring 7 or more out of 10', (r) => `${r.good} of ${r.clips.length}`)}
${row('Average score out of 10', (r) => r.score.toFixed(1))}
</tbody>
</table>
${pickChart()}
<p>The prompt asks for ${Q4.asked[0]} to ${Q4.asked[1]} clips on a video this long.
Gemini returned the minimum: one clip from each of six windows, skipping two.
Qwen4 used all ${Q4.shortlisted} shortlisted windows and took up to three clips
from one of them. That is where ${qwen.clips.length} against ${gemini.clips.length} comes from.</p>

<h2>Where Qwen4 was better</h2>
<ul>
<li><strong>It found moments Gemini skipped.</strong> Why the authors ruled out Twilio, a 22-second tutorial (app, QR code, connect), the "production is down and your agent calls you" use case, and a three-way call. The last one is telling: Gemini wrote a title about that group call and then cut the clip eight seconds before it happens.</li>
<li><strong>Its titles match its clips.</strong> None of the ${qwen.clips.length} titles describes something that is not said inside the clip. Gemini did that in ${gemini.offTitle} of ${gemini.clips.length}, and in 3 of 6 when we ran its picker a second time.</li>
<li><strong>Its best clips are tighter.</strong> Its opening clip skips the greeting and goes straight to the promise in 18 seconds. Gemini's version of the same moment spends two seconds on "hello" and runs eight seconds into the next story.</li>
</ul>
<figure class="shot" style="max-width:34rem">
<div style="display:grid;grid-template-columns:1fr 1fr;gap:.75rem">
<img src="/screens/qwen4-gemini-clip-gemini.webp" width="540" height="960" loading="lazy"
     alt="A frame of Gemini's clip: the presenter talking to camera under a human in the loop caption. No group call on screen.">
<img src="/screens/qwen4-gemini-clip-qwen4.webp" width="540" height="960" loading="lazy"
     alt="A frame of Qwen4's clip: a diagram of an agent calling two people at once, with the presenter below.">
</div>
<figcaption>The group call, as each model cut it. Left, Gemini's clip (${clock(gemini.clips[3][0])} to ${clock(gemini.clips[3][1])}), titled <span lang="es">"Llamada grupal con una IA"</span> (group call with an AI): it ends eight seconds before the group call comes up. Right, Qwen4's clip (${clock(qwen.clips[8][0])} to ${clock(qwen.clips[8][1])}), titled <span lang="es">"Cómo hacer llamadas grupales simultáneas usando Tu Agente"</span> (how to make simultaneous group calls with your agent): the stretch where it is explained, with the diagram on screen.</figcaption>
</figure>

<h2>Where it was worse</h2>
<ul>
<li><strong>Cut points.</strong> Qwen4 chains clips back to back, so one clip ends on the exact frame where the next one starts. Only 4 of its ${qwen.clips.length} clips start within 0.4 seconds of a sentence boundary in the transcript, and none ends on one. Gemini starts cleaner.</li>
<li><strong>One bad pick.</strong> It kept a stretch saying the iPhone app was not out yet, which was already out of date, with a price misquoted in the video itself.</li>
<li><strong>Time.</strong> ${mmss(qwen.pickerSeconds)} against ${mmss(gemini.pickerSeconds)}. On a batch of videos that is the difference between a coffee and an overnight job.</li>
</ul>
<p>The endings are bad in all three runs: almost every clip stops mid-sentence.
That is not a model problem. It is ours to fix in the pipeline, by snapping the
cut to the end of the sentence, and it would help whichever model picks.</p>

<h2>Reasoning on or off?</h2>
<p>Almost the whole gap in time is one call. The three scoring calls take under
10 seconds each with reasoning on and under 5 with it off. The final call, the
one that writes the clips, produced ${n(qwen.detailOut)} tokens with reasoning on
and ${n(qwenOff.detailOut)} with it off: ${mmss(363.4)} against 30 seconds.
<code>--reasoning-effort low</code> did not help; the same call still wrote
${n(Q4.lowEffortOut)} tokens.</p>
<p>These are llama-server's own timing lines for that call in the two runs, with
the log prefix trimmed:</p>
${code(`# reasoning on
prompt eval time =    3027.83 ms /  4681 tokens (    0.65 ms per token,  1545.99 tokens per second)
       eval time =  363351.76 ms / 23945 tokens (   15.18 ms per token,    65.90 tokens per second)
      total time =  366379.59 ms / 28626 tokens

# --reasoning off
prompt eval time =    3065.76 ms /  4682 tokens (    0.65 ms per token,  1527.19 tokens per second)
       eval time =   29915.52 ms /  2329 tokens (   12.85 ms per token,    77.82 tokens per second)
      total time =   32981.28 ms /  7011 tokens`, 'font-size:.78rem')}
<p>What the thinking buys is the match between title and cut. With reasoning off
Qwen4 behaves like Gemini: ${qwenOff.offTitle} of its ${qwenOff.clips.length} titles
describe something outside the clip, and it also returned the video's sign-off
("leave a like") as a clip, which the prompt asks it to avoid.</p>
<p>One practical note: with reasoning on, that call used ${n(qwen.detailIn + qwen.detailOut)}
of the ${n(Q4.context)} tokens of context we gave the server. The 16k that is
enough for a non-reasoning model is not enough here.</p>

<h2>The run with no Google key at all</h2>
<p>In the three runs above only the picker changed; the layout choice and the
step that rewrites a title from what is on screen still used Gemini. So we ran a
fourth job with no Google key in the environment. It transcribed the video in
about ${Q4.noKey.transcribeSeconds} seconds, picked for ${mmss(Q4.noKey.pickerSeconds)}, rendered
${Q4.noKey.clips} clips and finished in ${mmss(Q4.noKey.totalSeconds)} on the CPU image, with a
picker cost of $0.000000 in the log. Nothing left the machine.</p>
<p>What you give up without a Gemini key: the automatic layout picker falls back
to the plain face-tracking crop, titles and hooks are not rewritten from the
frames, and a video with no speech cannot be clipped. The
<a href="/self-hosted-ai-clip-maker">self-hosting guide</a> covers the rest of the
setup.</p>

<h2>How the clips were scored</h2>
<p>Each clip got up to 10 points: the hook in the first three seconds (3), whether
it makes sense without the rest of the video (3), clean start and end cuts (2),
and whether the title matches what is said inside (2). The scores were given by
Claude, a language model, reading the transcript of each clip and knowing which
model had produced it. "Title outside the clip" and the sentence-boundary counts
are checks against the transcript, not opinions.</p>
<figure class="shot">
<a href="/screens/qwen4-gemini-review-row.webp"><img src="/screens/qwen4-gemini-review-row.webp" width="1700" height="1771" loading="lazy"
     alt="Three clip cards side by side for the opening of the video, one per run, each with a frame of the clip, a score out of 10 with a note, the hook, the title, the model's reason and whether the cut starts and ends at a sentence boundary. Scores: Gemini 7, Qwen4 with reasoning 8, Qwen4 without reasoning 6.5."></a>
<figcaption>One row of the page the clips were reviewed on: the opening of the video as each run cut it. Labels and notes are translated; the hooks, titles and quotes are the models' own output, in Spanish like the video. Click it to open it full size.</figcaption>
</figure>

<h2>Limits of this test</h2>
<ul>
<li>One video, ${Math.round(Q4.videoSeconds / 60)} minutes, in Spanish, with a noisy transcript. It is a first impression, not a benchmark.</li>
<li>The scoring was not blind and there is no audience data behind it. Nobody posted these clips to see which ones people watch.</li>
<li>Gemini 3.1 Flash-Lite is the cheap tier. A larger Gemini would probably do better than it did here.</li>
<li>Qwen4 ran quantised to IQ4_XS. The full-precision model may behave differently.</li>
<li>Total job time is not compared between runs, because each rendered a different number of clips.</li>
</ul>

<h2>What we are doing with it</h2>
<p>The default stays. When someone is waiting for their clips, ${mmss(gemini.pickerSeconds)}
and half a cent against ${mmss(qwen.pickerSeconds)} is not a close call.</p>
<p>For anyone self-hosting who wants nothing to leave the machine, the answer
changed this week: a model you can run on a laptop now picks clips at least as
well as the cloud default on this video, if you can wait. ${EDITIONS_LINE}</p>

${faqBlock(QWEN_FAQ)}

${sources([
      '<a href="https://huggingface.co/Qwen/Qwen4-35B-A3B" rel="noopener">Qwen/Qwen4-35B-A3B on Hugging Face</a> (model card, Apache 2.0 licence).',
      '<a href="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF" rel="noopener">unsloth/Qwen4-35B-A3B-GGUF</a>, the quantised files used here.',
      `The local-model option is section 6 of the README, "Run without a Google key", at <a href="${SITE.repo}" rel="noopener">github.com/mutonby/openshorts</a>; the code is <code>llm_backend.py</code>.`,
      `Timings are from the OpenShorts job logs and llama-server's own timing lines for the runs of ${Q4.date}.`,
    ])}
`,
    faq: QWEN_FAQ,
    related: ['/self-hosted-ai-clip-maker', '/how-openshorts-works', '/how-to'],
  }
}

/* ----------------------------------------------------------------------- /blog */

const blogIndex = (posts) => {
  const newest = posts.reduce((a, p) => (p.updated > a ? p.updated : a), posts[0].published)
  return {
    path: '/blog',
    title: 'OpenShorts Blog: Experiments, Benchmarks and Build Notes',
    description:
      'Write-ups from building OpenShorts, the open source AI clip maker: model tests, measurements and what changed because of them, with the numbers and the limits.',
    h1: 'OpenShorts blog: experiments, benchmarks and build notes',
    lede: 'What we test while building OpenShorts, written up with the numbers, the setup and what the test cannot tell you.',
    breadcrumb: [{ name: 'Blog' }],
    published: posts[posts.length - 1].published,
    updated: newest,
    ogType: 'website',
    relatedTitle: 'More on this site',
    related: ['/how-to', '/self-hosted-ai-clip-maker', '/how-openshorts-works'],
    faq: [],
    extraNodes: [
      {
        '@type': 'ItemList',
        '@id': `${SITE.url}/blog#list`,
        name: 'OpenShorts blog posts',
        itemListElement: posts.map((p, i) => ({
          '@type': 'ListItem',
          position: i + 1,
          name: p.blog.name,
          url: `${SITE.url}${p.path}`,
        })),
      },
    ],
    body: `
<h2>Posts</h2>
<div class="tools-grid">
${posts.map((p) => `<a href="${p.path}"><strong>${esc(p.blog.name)}</strong><span>${esc(p.published)} · ${esc(p.blog.blurb)}</span></a>`).join('\n')}
</div>

<h2>What this blog is</h2>
<p>OpenShorts is built in the open: the code is on
<a href="${SITE.repo}" rel="noopener">GitHub</a> under MIT. These posts are the
measurements behind the decisions, published with the setup so they can be
repeated. ${EDITIONS_LINE}</p>
`,
  }
}

export function blogPages() {
  // Newest first; the index lists them in this order.
  const posts = [qwenVsGemini()]
  return [...posts, blogIndex(posts)]
}
