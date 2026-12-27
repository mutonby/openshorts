import React, { useState, useEffect } from 'react';
import { Sparkles, Plus, X, Loader2, Check } from 'lucide-react';
import { apiJson } from '../lib/api';
import { useAuth } from '../contexts/AuthContext';

const MAX_VOCAB = 30;

const CAPTION_STYLE_OPTIONS = [
  { id: 'default', label: 'Default' },
  { id: 'hormozi', label: 'Hormozi' },
  { id: 'pill', label: 'Pill' },
  { id: 'oneword', label: 'One word' },
  { id: 'clean', label: 'Clean' },
  { id: 'cine', label: 'Cine' },
  { id: 'lime', label: 'Lime box' },
  { id: 'tiktok', label: 'TikTok' },
  { id: 'reels', label: 'Reels' },
  { id: 'shorts', label: 'Shorts Pop' },
  { id: 'gold', label: 'Gold Glow' },
  { id: 'neon', label: 'Neon' },
  { id: 'cyber', label: 'Cyber' },
  { id: 'karaoke', label: 'Karaoke' },
  { id: 'minimal', label: 'Minimal' },
  { id: 'beast', label: 'Beast' },
  { id: 'boxed', label: 'Boxed' },
  { id: 'classic', label: 'Classic' },
];

function parseItems(raw) {
  return raw
    .split(/[\n,]+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

export default function BrandKitCard() {
  const { user, refreshMe } = useAuth();
  const initial = user?.brand_kit || {};
  const [vocabulary, setVocabulary] = useState(Array.isArray(initial.vocabulary) ? initial.vocabulary : []);
  const [censoredWords, setCensoredWords] = useState(Array.isArray(initial.censored_words) ? initial.censored_words : []);
  const [defaultStyle, setDefaultStyle] = useState(initial.default_caption_style || 'default');
  const [vocabInput, setVocabInput] = useState('');
  const [censorInput, setCensorInput] = useState('');
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [status, setStatus] = useState(null); // { ok: boolean, msg: string }

  useEffect(() => {
    let cancelled = false;
    apiJson('/api/account/brand-kit')
      .then((data) => {
        if (cancelled || !data) return;
        const bk = data.brand_kit || data;
        if (Array.isArray(bk.vocabulary)) setVocabulary(bk.vocabulary);
        if (Array.isArray(bk.censored_words)) setCensoredWords(bk.censored_words);
        if (bk.default_caption_style) setDefaultStyle(bk.default_caption_style);
      })
      .catch(() => { /* keep initial from /api/me */ })
      .finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, []);

  const addVocab = () => {
    const incoming = parseItems(vocabInput);
    if (!incoming.length) return;
    setVocabulary((prev) => {
      const seen = new Set(prev.map((w) => w.toLowerCase()));
      const next = [...prev];
      for (const word of incoming) {
        if (next.length >= MAX_VOCAB) break;
        if (!seen.has(word.toLowerCase())) {
          seen.add(word.toLowerCase());
          next.push(word);
        }
      }
      return next;
    });
    setVocabInput('');
    setStatus(null);
  };

  const addCensor = () => {
    const incoming = parseItems(censorInput);
    if (!incoming.length) return;
    setCensoredWords((prev) => {
      const seen = new Set(prev.map((w) => w.toLowerCase()));
      const next = [...prev];
      for (const word of incoming) {
        if (!seen.has(word.toLowerCase())) {
          seen.add(word.toLowerCase());
          next.push(word);
        }
      }
      return next;
    });
    setCensorInput('');
    setStatus(null);
  };

  const save = async () => {
    // Flush any uncommitted text in inputs before saving.
    const nextVocab = [...vocabulary];
    if (vocabInput.trim()) {
      const seen = new Set(nextVocab.map((w) => w.toLowerCase()));
      for (const word of parseItems(vocabInput)) {
        if (nextVocab.length >= MAX_VOCAB) break;
        if (!seen.has(word.toLowerCase())) {
          seen.add(word.toLowerCase());
          nextVocab.push(word);
        }
      }
      setVocabulary(nextVocab);
      setVocabInput('');
    }
    const nextCensor = [...censoredWords];
    if (censorInput.trim()) {
      const seen = new Set(nextCensor.map((w) => w.toLowerCase()));
      for (const word of parseItems(censorInput)) {
        if (!seen.has(word.toLowerCase())) {
          seen.add(word.toLowerCase());
          nextCensor.push(word);
        }
      }
      setCensoredWords(nextCensor);
      setCensorInput('');
    }

    setSaving(true);
    setStatus(null);
    try {
      await apiJson('/api/account/brand-kit', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          vocabulary: nextVocab,
          censored_words: nextCensor,
          default_caption_style: defaultStyle,
        }),
      });
      setStatus({ ok: true, msg: 'Brand Kit saved' });
      refreshMe?.();
    } catch (e) {
      setStatus({ ok: false, msg: e?.detail || 'Could not save Brand Kit. Please try again.' });
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="card p-6 space-y-5">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h3 className="font-display lowercase text-lg text-ink flex items-center gap-2">
            <Sparkles size={16} className="text-brass" /> Brand Kit
          </h3>
          <p className="text-muted text-sm mt-0.5 lowercase">
            Keep proper nouns spelled right, mask custom words, and set your default caption style.
          </p>
        </div>
        {loading && <Loader2 size={15} className="animate-spin text-muted shrink-0 mt-1" />}
      </div>

      {/* Brand Vocabulary */}
      <div className="space-y-2">
        <div className="flex items-center justify-between gap-2">
          <label className="eyebrow">BRAND VOCABULARY</label>
          <span className="readout">{vocabulary.length}/{MAX_VOCAB}</span>
        </div>
        <p className="text-xs text-muted">
          Add brand names, product terms or guest names so AI captions never misspell them (comma-separated or press Enter).
        </p>
        <div className="flex gap-2">
          <input
            type="text"
            value={vocabInput}
            onChange={(e) => setVocabInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ',') {
                e.preventDefault();
                addVocab();
              }
            }}
            disabled={vocabulary.length >= MAX_VOCAB}
            placeholder="e.g. OpenShorts, Supabase, Hormozi"
            className="input-field py-2 text-sm flex-1"
          />
          <button
            type="button"
            onClick={addVocab}
            disabled={!vocabInput.trim() || vocabulary.length >= MAX_VOCAB}
            className="btn-ghost px-3 py-2 text-xs shrink-0"
          >
            <Plus size={14} /> Add
          </button>
        </div>
        {vocabulary.length > 0 && (
          <div className="flex flex-wrap gap-1.5 pt-1">
            {vocabulary.map((word) => (
              <span
                key={word}
                className="inline-flex items-center gap-1.5 rounded-full border border-brass/40 bg-brass/10 px-2.5 py-1 text-xs text-ink"
              >
                {word}
                <button
                  type="button"
                  onClick={() => { setVocabulary((v) => v.filter((x) => x !== word)); setStatus(null); }}
                  aria-label={`Remove ${word}`}
                  className="text-muted hover:text-ink"
                >
                  <X size={12} />
                </button>
              </span>
            ))}
          </div>
        )}
      </div>

      {/* Censored Words */}
      <div className="space-y-2">
        <label className="eyebrow block">CENSORED WORDS</label>
        <p className="text-xs text-muted">
          Words listed here are automatically masked in generated captions.
        </p>
        <div className="flex gap-2">
          <input
            type="text"
            value={censorInput}
            onChange={(e) => setCensorInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ',') {
                e.preventDefault();
                addCensor();
              }
            }}
            placeholder="e.g. competitor name or profanity"
            className="input-field py-2 text-sm flex-1"
          />
          <button
            type="button"
            onClick={addCensor}
            disabled={!censorInput.trim()}
            className="btn-ghost px-3 py-2 text-xs shrink-0"
          >
            <Plus size={14} /> Add
          </button>
        </div>
        {censoredWords.length > 0 && (
          <div className="flex flex-wrap gap-1.5 pt-1">
            {censoredWords.map((word) => (
              <span
                key={word}
                className="inline-flex items-center gap-1.5 rounded-full border border-rule2 bg-paper px-2.5 py-1 text-xs text-ink2"
              >
                {word}
                <button
                  type="button"
                  onClick={() => { setCensoredWords((v) => v.filter((x) => x !== word)); setStatus(null); }}
                  aria-label={`Remove ${word}`}
                  className="text-muted hover:text-ink"
                >
                  <X size={12} />
                </button>
              </span>
            ))}
          </div>
        )}
      </div>

      {/* Default Caption Style */}
      <div className="space-y-2">
        <label htmlFor="brandkit-caption-style" className="eyebrow block">DEFAULT CAPTION STYLE</label>
        <select
          id="brandkit-caption-style"
          value={defaultStyle}
          onChange={(e) => { setDefaultStyle(e.target.value); setStatus(null); }}
          className="input-field py-2 text-sm"
        >
          {CAPTION_STYLE_OPTIONS.map((opt) => (
            <option key={opt.id} value={opt.id}>{opt.label}</option>
          ))}
        </select>
      </div>

      <div className="flex items-center justify-between gap-3 pt-2 border-t border-rule">
        <div>
          {status && (
            <span className={status.ok ? 'badge-ok' : 'badge-danger'}>
              {status.ok && <Check size={12} />} {status.msg}
            </span>
          )}
        </div>
        <button
          type="button"
          onClick={save}
          disabled={saving}
          className="btn-primary px-4 py-2 text-xs"
        >
          {saving ? <Loader2 size={14} className="animate-spin" /> : 'Save Brand Kit'}
        </button>
      </div>
    </div>
  );
}
