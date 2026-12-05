/* /youtube-automation: running a channel's clipping without opening the app.
 * (/auto-clip was folded into the Autopilot section of /platforms/youtube in
 * Dec 2026 and 301s there; its rules are restated in seo/clip-tools.js.)
 *
 * Every rule stated here is a constant in cloud/autopilot.py (checked
 * 23-sep-2026); if one changes there, change it here. Screenshots are the real
 * Autopilot tab in production with the connected channel's name, handle,
 * thumbnails and video titles blurred: that channel belongs to someone who did
 * not agree to be on a marketing page.
 */

import { SITE } from './data.js'
import { esc } from './render.js'

const PUBLISHED = '2026-09-23'

const faqBlock = (faq) =>
  `<h2>Common questions</h2><dl class="faq">${faq
    .map((f) => `<dt>${esc(f.q)}</dt><dd>${esc(f.a)}</dd>`)
    .join('')}</dl>`

const sources = (items) =>
  `<h2>Sources</h2><ul class="sources">${items.map((s) => `<li>${s}</li>`).join('')}</ul>`

const youtubeAutomation = () => ({
  path: '/youtube-automation',
  title: 'YouTube Automation for Shorts, Step by Step | OpenShorts',
  description:
    'Automate the repetitive part of a real YouTube channel: clip every upload into Shorts, schedule them, or wire it to n8n, the API or Claude over MCP.',
  h1: 'YouTube automation: hand the repetitive work to software, keep the channel yours',
  breadcrumb: [{ name: 'Use cases', path: '/use-cases' }, { name: 'YouTube automation' }],
  published: PUBLISHED,
  updated: PUBLISHED,
  relatedTitle: 'Related',
  related: ['/platforms/youtube', '/n8n-youtube-shorts-automation', '/mcp'],
  cta: {
    label: 'Start with no code',
    title: 'Turn on Autopilot for your channel',
    body: 'Every new upload clipped on its own, the best clips scheduled one a day if you want. In every paid plan from $12/month.',
    button: 'Open Autopilot',
    href: `${SITE.url}/#app?tab=autopilot`,
  },
  tldr: [
    '"YouTube automation" means two different things. One is faceless channels that mass-produce videos from templates; YouTube demonetises that as inauthentic content. The other is taking the repetitive work off a real channel: cutting every long video into Shorts, writing the metadata, scheduling the posts. This page is about the second.',
    'With OpenShorts there are three ways to automate it: Autopilot in the app (no code), the n8n template (you approve each clip from Telegram), or the REST API and MCP server for your own scripts and for agents like Claude and ChatGPT.',
  ],
  body: `
<h2>What is worth automating on a YouTube channel</h2>
<p>The work that does not need your judgement, every single week:</p>
<ul>
<li><strong>Cutting Shorts from each long video.</strong> Finding the moments, reframing to 9:16, adding subtitles. This is the slowest part to do by hand and the easiest to automate well.</li>
<li><strong>Posting them on a schedule</strong> to YouTube Shorts, TikTok and Instagram, one a day instead of all at once.</li>
<li><strong>The first draft of titles, descriptions and tags.</strong> You still edit them; the free <a href="/youtube-tag-generator">tag, title and description generator</a> writes the draft.</li>
<li><strong>Transcripts</strong> for show notes and blog posts, from the <a href="/youtube-transcript-generator">transcript generator</a>.</li>
</ul>
<p>What should stay yours: the long video itself, and the decision to publish.
YouTube's monetisation policy was changed on 15 July 2025 to name "inauthentic
content", which includes "AI-generated content made with generic or unoriginal
templates giving the impression of mass production". Automating the chores of a
channel you actually make is not that. Generating the channel is.</p>

<h2>Three ways to automate it, from no code to full control</h2>
<table>
<thead><tr><th>Route</th><th>Who it is for</th><th>You approve each post?</th><th>What you need</th></tr></thead>
<tbody>
<tr><td class="os">Autopilot</td><td>Creators who want it done, no setup</td><td>Your choice: autopublish on or off</td><td>A paid plan, your YouTube channel connected</td></tr>
<tr><td class="os">n8n template</td><td>People who already run n8n</td><td>Yes, from Telegram</td><td>n8n, an OpenShorts API key, a Telegram bot</td></tr>
<tr><td class="os">API and MCP</td><td>Developers and AI agents</td><td>Whatever your code decides</td><td>An API key, or a claude.ai / ChatGPT connector</td></tr>
</tbody>
</table>

<h2>Route 1: Autopilot, no code</h2>
<ol>
<li>Sign in to OpenShorts and open the <strong>Autopilot</strong> tab.</li>
<li>Connect your YouTube channel.</li>
<li>Switch Autopilot on, confirm you own the content, and choose how many minutes of each video to clip (10 to 90).</li>
<li>Optionally switch on autopublish: pick TikTok, Instagram and/or YouTube Shorts, how many clips per video (1 to 5) and the hour to post.</li>
</ol>
<figure class="shot">
<img src="/screens/autopilot-settings.webp" width="920" height="672" loading="eager"
     alt="The Autopilot settings in OpenShorts: connected channel, Autopilot on with a 10 minute cap, autopublish off.">
<figcaption>Autopilot in production, 23 September 2026. Channel name blurred.</figcaption>
</figure>
<p>From then on Autopilot looks at your channel about once an hour, starts a
job for each new upload it finds and emails you when the clips are ready. The exact rules (one automatic
video a day, only new videos, Shorts skipped) are in the
<a href="/platforms/youtube#autopilot">Autopilot section of the YouTube clipper</a>.</p>

<h2>Route 2: the n8n template, with a human in the loop</h2>
<figure class="shot">
<img src="/n8n-content-machine-workflow.png" width="950" height="750" loading="lazy"
     alt="The OpenShorts content machine workflow open in n8n, from the channel trigger to Telegram approval and weekly analytics.">
<figcaption>The importable n8n workflow: watch the channel, clip, approve from Telegram, drip-publish, report weekly.</figcaption>
</figure>
<p>If you run n8n, the free <a href="/n8n-youtube-shorts-automation">n8n YouTube
Shorts template</a> does the same job with one difference that matters: every
clip reaches your Telegram with Publish and Skip buttons, and nothing goes out
until you tap Publish. It reads your channel's public RSS feed, so it needs no
YouTube API key, and a self-hosted OpenShorts works too: change the base URL in
the workflow.</p>

<h2>Route 3: the API and MCP, for your own code and for agents</h2>
<p>Everything the app does is one HTTP call away. <code>POST /api/process</code>
takes a video URL and a <code>webhook_url</code>, and OpenShorts calls you back
once with the finished clips; the details and a working example are on
<a href="/automate-shorts-api">automate shorts with the API</a>. The same
pipeline is exposed as an MCP server, so Claude, ChatGPT, Cursor or n8n's agent
node can clip and publish when you ask them in plain language.</p>
<figure class="shot">
<img src="/screens/connect-an-agent.webp" width="684" height="366" loading="lazy"
     alt="The connect an agent card in the OpenShorts account page, with setup steps for claude.ai and the MCP server URL https://mcp.openshorts.app/mcp.">
<figcaption>Connecting Claude takes one URL: <code>https://mcp.openshorts.app/mcp</code>. The card also has tabs for ChatGPT, Claude Code, Claude Desktop, Cursor, n8n and curl.</figcaption>
</figure>
<p>More on the tools the server exposes on the <a href="/mcp">MCP server page</a>.</p>

<h2>What it costs</h2>
<p>Autopilot, the API and MCP all use the same minutes as the app: 20 free
minutes a month on the free plan (Autopilot itself needs a paid plan), then
$12/month for 100 minutes, $29 for 300 or $59 for 750, as of 23 September 2026.
Self-hosting the MIT licensed code is free with no minute cap; you pay for your
own hardware and API keys.</p>

${faqBlock([
  {
    q: 'Is YouTube automation allowed?',
    a: 'Automating chores on a channel you create is fine. What YouTube does not monetise is inauthentic content: mass-produced, generic or repetitive videos, including AI-generated content made from generic templates. Clipping your own long videos into Shorts is not that.',
  },
  {
    q: 'Can I automate YouTube Shorts from my long videos?',
    a: 'Yes. OpenShorts Autopilot clips each new upload on your channel into vertical Shorts with subtitles and can schedule the best ones one a day. The n8n template and the API do the same for people who want to build their own flow.',
  },
  {
    q: 'Do I need to code?',
    a: 'No. Autopilot is a switch in the app. The n8n template needs n8n; the API and the MCP server are for developers and AI agents.',
  },
  {
    q: 'Can an AI agent run my channel with OpenShorts?',
    a: 'An agent such as Claude or ChatGPT can call OpenShorts over MCP to clip a video, list the clips and publish them. Whether it publishes without asking you is up to how you set it up; the n8n template keeps a human approval step on purpose.',
  },
])}

${sources([
  '<a href="https://support.google.com/youtube/answer/1311392" rel="noopener">YouTube channel monetization policies</a> (inauthentic content, renamed from repetitious content on 15 July 2025), checked 23 September 2026.',
  `Autopilot rules: <code>cloud/autopilot.py</code> in the <a href="${SITE.repo}" rel="noopener">OpenShorts source</a>; plan prices from the OpenShorts billing API, both checked 23 September 2026.`,
])}
`,
  faq: [
    { q: 'Is YouTube automation allowed?', a: 'Automating chores on a channel you create is fine. YouTube does not monetise inauthentic content: mass-produced, generic or repetitive videos, including AI-generated content from generic templates.' },
    { q: 'Can I automate YouTube Shorts from my long videos?', a: 'Yes. OpenShorts Autopilot clips each new upload into vertical Shorts with subtitles and can schedule the best ones one a day.' },
    { q: 'Do I need to code?', a: 'No. Autopilot is a switch in the app. The n8n template needs n8n; the API and MCP server are for developers and AI agents.' },
  ],
})

export function autopilotPages() {
  return [youtubeAutomation()]
}
