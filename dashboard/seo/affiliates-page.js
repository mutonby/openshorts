/* /affiliates: the affiliate program.
 *
 * The program itself (sign-up, links, commissions, payouts) lives on the
 * portal named in data.js AFFILIATES; this page only explains it. Every price
 * is read from PRICE_MODELS and every program figure from AFFILIATES, so the
 * calculator cannot promise a commission the plans do not give.
 *
 * What pays: subscription invoices, monthly or yearly. Top-ups are one-time
 * Stripe payments with no invoice, so they carry no commission, and the page
 * says so. */

import { EDITIONS, PRICE_MODELS, AFFILIATES } from './data.js'
import { demoBlock } from './components.js'
import { esc } from './render.js'

const PUBLISHED = '2026-12-22'
const PATH = '/affiliates'
const RATE = AFFILIATES.rate
const PCT = `${Math.round(RATE * 100)}%`
const CLOUD = EDITIONS.cloud

const PAID = ['Starter', 'Creator', 'Pro'].map((name) => {
  const p = PRICE_MODELS.openshorts.plans.find((x) => x.name === name)
  if (!p) throw new Error(`[affiliates-page] no OpenShorts plan "${name}" in data.js PRICE_MODELS`)
  return p
})
/* Where each calculator slider starts, and how far it goes. */
const SLIDERS = { Starter: [5, 50], Creator: [3, 50], Pro: [1, 30] }

const money = (n) =>
  `$${n.toLocaleString('en-US', { minimumFractionDigits: n % 1 ? 2 : 0, maximumFractionDigits: 2 })}`
const share = (price) => Math.round(price * RATE * 100) / 100

const EXAMPLE = PAID.reduce((sum, p) => sum + SLIDERS[p.name][0] * share(p.monthly.price), 0)

const joinButton = (label) =>
  `<a class="btn-primary aff-btn" href="${AFFILIATES.portal}" rel="noopener" onclick="window.op&amp;&amp;window.op('track','SeoCtaClick',{page:'${PATH}'})">${esc(label)}</a>`

const STYLE = `<style>
.aff-btn{display:inline-block;text-decoration:none}
.aff-btn:hover{color:oklch(17% 0.03 50);filter:brightness(1.06)}
.earn{display:grid;gap:1.5rem 2rem}
@media(min-width:48rem){.earn{grid-template-columns:1.3fr 1fr}}
.earn label{display:block;margin:0 0 1.2rem;font-size:.92rem;color:var(--ink2)}
.earn label:last-child{margin-bottom:0}
.earn .row{display:flex;justify-content:space-between;gap:1rem}
.earn .row b{color:var(--ink);font-weight:500}
.earn input{margin:.5rem 0 .2rem}
.earn small{color:var(--muted);font-size:.8rem}
.earn-total{background:var(--paper);border:1px solid var(--rule2);border-radius:12px;padding:1.1rem 1.2rem;align-self:start}
.earn-total span{display:block;font-size:.82rem;color:var(--muted)}
.earn-total output{display:block;font-family:var(--display);font-size:2.4rem;line-height:1.1;color:var(--ink);margin-bottom:.9rem}
.earn-total output:last-child{font-size:1.6rem;color:var(--brass);margin-bottom:0}
</style>`

/* Rendered complete at build time; the script only recomputes it. */
const calculator = `
<div class="calc" id="earn">
  <div class="earn">
    <div>${PAID.map((p) => {
      const [value, max] = SLIDERS[p.name]
      const each = share(p.monthly.price)
      return `
      <label><span class="row"><b>${esc(p.name)} (${money(p.monthly.price)}/month)</b><span data-n>${value} customers</span></span>
        <input type="range" min="0" max="${max}" step="1" value="${value}" data-each="${each}">
        <small>${money(each)} a month to you for each one</small></label>`
    }).join('')}
    </div>
    <div class="earn-total" aria-live="polite">
      <span>Your commission a month</span><output data-month>${money(EXAMPLE)}</output>
      <span>Over 12 months</span><output data-year>${money(EXAMPLE * 12)}</output>
    </div>
  </div>
  <p class="calc-note">Arithmetic, not a forecast: monthly prices before tax, assuming every customer stays subscribed for the period.</p>
</div>
<script>
(function(){
  var root=document.getElementById('earn'),inputs=[].slice.call(root.querySelectorAll('input'));
  function money(n){return '$'+n.toLocaleString('en-US',{minimumFractionDigits:n%1?2:0,maximumFractionDigits:2})}
  function draw(){
    var total=0;
    inputs.forEach(function(i){
      total+=i.value*i.dataset.each;
      i.parentNode.querySelector('[data-n]').textContent=i.value+(i.value==='1'?' customer':' customers');
    });
    root.querySelector('[data-month]').textContent=money(total);
    root.querySelector('[data-year]').textContent=money(total*12);
  }
  inputs.forEach(function(i){i.addEventListener('input',draw)});
  draw();
})();
</script>`

const commissionTable = `
<table class="plans">
<thead><tr><th>Plan</th><th>Customer pays monthly</th><th>You earn a month</th><th>Customer pays yearly</th><th>You earn a year</th></tr></thead>
<tbody>${PAID.map((p) => {
  const year = Math.round(p.yearly.price * 12)
  return `
<tr><td class="os"><strong>${esc(p.name)}</strong></td><td>${money(p.monthly.price)}</td><td>${money(share(p.monthly.price))}</td><td>${money(year)}</td><td>${money(share(year))}</td></tr>`
}).join('')}
</tbody>
</table>`

const faq = [
  {
    q: 'How much does it cost to join?',
    a: 'Nothing. You do not need a paid OpenShorts plan to be an affiliate either. Each application is reviewed by a person before the link is active.',
  },
  {
    q: 'How are my referrals tracked?',
    a: `Your link sets a first-party cookie that lasts ${AFFILIATES.cookieDays} days. If the visitor creates an account and subscribes, the sale is yours; if they followed more than one affiliate link, the last one counts. Clicks, customers and commissions show in your affiliate dashboard.`,
  },
  {
    q: 'Which payments earn a commission?',
    a: `Every subscription payment of a customer you brought, monthly or yearly, first one and renewals alike, for as long as they stay subscribed. The commission is ${PCT} of what they actually paid, without tax. One-time minute top-ups, the free plan and self-hosted installs do not earn one.`,
  },
  {
    q: 'What if the person already had an OpenShorts account?',
    a: 'Then it is not a referral. The program pays for new customers: people who create their account after following your link.',
  },
  {
    q: 'When and how am I paid?',
    a: `Between the 1st and the 5th of each month, by PayPal, in US dollars, once you have $${AFFILIATES.minPayout} to collect. A smaller balance is not lost: it is added to the next month's. A commission becomes payable once the customer's payment has cleared and its refund window has passed.`,
  },
  {
    q: 'Is there a limit to what I can earn?',
    a: 'No. There is no cap on customers or on commissions, and no tier to unlock: the rate is the same from the first sale.',
  },
  {
    q: 'OpenShorts is open source. Why would anyone pay?',
    a: `Because self-hosting takes a machine with Docker, your own API keys and some patience. OpenShorts Cloud covers the GPU and the keys from $${CLOUD.lowPrice}/month, and adds Autopilot and ready-made posting to social accounts. Tell your audience about both and let them choose.`,
  },
]

export function affiliatesPage() {
  return {
    path: PATH,
    title: `OpenShorts Affiliate Program: ${PCT} Recurring Commission`,
    description: `Earn ${PCT} of every payment from each customer you bring to OpenShorts, for as long as they stay subscribed. Free to join, paid monthly from $${AFFILIATES.minPayout}.`,
    h1: 'Become an OpenShorts affiliate',
    lede: `Earn <strong>${PCT} recurring commission</strong> on every customer you refer: you are paid month after month, for as long as they stay subscribed.`,
    breadcrumb: [{ name: 'Affiliate program' }],
    published: PUBLISHED,
    updated: PUBLISHED,
    ogType: 'website',
    relatedTitle: 'Pages worth sharing with your audience',
    related: ['/how-openshorts-works', '/alternatives/opus-clip', '/podcast-to-shorts', '/mcp'],
    facts: [
      { k: 'Commission', v: PCT, s: 'of every subscription payment' },
      { k: 'Duration', v: 'Recurring', s: 'while the customer stays subscribed' },
      { k: 'Cookie', v: `${AFFILIATES.cookieDays} days`, s: 'from the click on your link' },
      { k: 'Minimum payout', v: `$${AFFILIATES.minPayout}`, s: 'paid monthly by PayPal' },
    ],
    cta: {
      label: 'Free to join',
      title: 'Get your affiliate link',
      body: 'Apply in a few minutes. Your dashboard shows clicks, customers and commissions.',
      button: 'Become an affiliate',
      href: AFFILIATES.portal,
    },
    body: `${STYLE}
<h2>How it works</h2>
<ol>
<li><strong>Sign up.</strong> Fill in the form on the <a href="${AFFILIATES.portal}" rel="noopener">affiliate portal</a> and say where you will promote OpenShorts.</li>
<li><strong>Share your link.</strong> Put it in a video description, a newsletter, a tutorial, a workflow template or a client proposal.</li>
<li><strong>Earn on every payment.</strong> When someone subscribes through your link you get ${PCT} of that payment and of every renewal after it.</li>
</ol>

<h2>How much can you earn?</h2>
<p>Move the sliders to the number of customers you think you could bring.</p>
${calculator}

<h2>Commission per plan</h2>
${commissionTable}

<h2>What you would be recommending</h2>
<p>OpenShorts turns long videos (podcasts, streams, webinars, interviews) into
vertical clips for TikTok, Instagram Reels and YouTube Shorts: it picks the
moments, reframes them to 9:16, and adds captions and hooks. Your audience can
try it before paying: the first video is free up to 30 minutes and needs no card,
and paid plans start at $${CLOUD.lowPrice}/month. The code is open source, so it can
also be self-hosted for free.</p>
${demoBlock('split')}

<h2>Who it suits</h2>
<ul>
<li><strong>YouTubers and streamers</strong> who already show how they repurpose their long videos.</li>
<li><strong>Automation creators</strong> with n8n, Claude or API tutorials: there is an <a href="/n8n-youtube-shorts-automation">importable n8n workflow</a>, an <a href="/mcp">MCP server</a> and a <a href="/automate-shorts-api">REST API</a> to build a video around.</li>
<li><strong>Bloggers and newsletters</strong> that compare video tools.</li>
<li><strong>Agencies and freelancers</strong> who set up clipping for their clients.</li>
</ul>

<h2>The rules, in short</h2>
<ul>
<li>No ads on the OpenShorts name, its variants or misspellings, and no ads that send people straight to openshorts.app.</li>
<li>No buying through your own link, and one affiliate account per person.</li>
<li>No spam, forced clicks, invented discounts or made-up features.</li>
<li>Tell your audience the link is an affiliate link.</li>
<li>Commissions on refunded or disputed payments are reversed.</li>
</ul>
<p>The <a href="${AFFILIATES.terms}" rel="noopener">program terms</a> have the full text.</p>
<p>${joinButton('Become an affiliate')}</p>

<h2>Common questions</h2><dl class="faq">${faq.map((f) => `<dt>${esc(f.q)}</dt><dd>${esc(f.a)}</dd>`).join('')}</dl>
<p>Anything else? Write to <a href="mailto:info@openshorts.app">info@openshorts.app</a>.</p>
`,
    faq,
  }
}
