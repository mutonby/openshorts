import React, { useState } from 'react';
import { Mic, Gamepad2, Cpu, TrendingUp, ArrowUp, Sparkles } from 'lucide-react';
import Modal from './ui/Modal';
import { track } from '../lib/analytics';

const DEMO_SAMPLES = [
  {
    id: 'podcast',
    label: 'Podcast',
    icon: Mic,
    score: 98,
    title: 'I knew I was marrying her on our third date',
    why: 'Strong emotional hook in the first 2 seconds with automatic two-speaker split-screen framing and word-level captions.',
    video: '/demo/split-vertical.mp4',
    poster: '/screens/split-vertical.webp',
    duration: '00:34',
    layout: '2-Speaker Split',
  },
  {
    id: 'gaming',
    label: 'Gaming',
    icon: Gamepad2,
    score: 95,
    title: 'High-energy clutch reaction & commentary',
    why: 'Peaks in vocal energy detected automatically, cropped to 9:16 with bold pop captions ready for TikTok and Shorts.',
    video: '/demo/clip-vertical.mp4',
    poster: '/screens/ep-clip-1.webp',
    duration: '00:29',
    layout: 'Face + Action',
  },
  {
    id: 'tech',
    label: 'Tech Talk',
    icon: Cpu,
    score: 92,
    title: 'How to overcome adversity and ship faster',
    why: 'Self-contained insight with clean face tracking and punchy opening title overlay that stops the scroll.',
    video: '/demo/talk-vertical.mp4',
    poster: '/screens/talk-vertical.webp',
    duration: '00:41',
    layout: 'Face Tracking',
  },
];

// Instant zero-credit sample preview for visitors who arrive in the dashboard
// without a link ready to paste.
export default function DemoSamplesShowcase({ onFocusInput }) {
  const [activeId, setActiveId] = useState(null);
  const active = DEMO_SAMPLES.find((s) => s.id === activeId) || null;

  const openSample = (id) => {
    setActiveId(id);
    track('DemoSampleOpened', { props: { sample: id } });
  };

  return (
    <>
      <div className="pt-1 space-y-2">
        <p className="text-xs text-muted flex items-center justify-center gap-1.5">
          <Sparkles size={12} className="text-brass" />
          <span>No link handy? Try an instant sample (0 credits):</span>
        </p>
        <div className="flex flex-wrap items-center justify-center gap-2">
          {DEMO_SAMPLES.map((sample) => {
            const Icon = sample.icon;
            return (
              <button
                key={sample.id}
                type="button"
                onClick={() => openSample(sample.id)}
                className="inline-flex items-center gap-1.5 rounded-full border border-rule2 bg-paper2 hover:border-brass px-3 py-1.5 text-xs text-ink2 hover:text-ink transition-colors"
              >
                <Icon size={13} className="text-brass" />
                <span>{sample.label}</span>
                <span className="readout text-ok">{sample.score}</span>
              </button>
            );
          })}
        </div>
      </div>

      {active && (
        <Modal
          isOpen
          onClose={() => setActiveId(null)}
          eyebrow="INSTANT SAMPLE PREVIEW · 0 CREDITS USED"
          title="See what OpenShorts creates"
          size="lg"
        >
          <div className="flex flex-wrap gap-2 mb-4">
            {DEMO_SAMPLES.map((sample) => {
              const Icon = sample.icon;
              const selected = sample.id === active.id;
              return (
                <button
                  key={sample.id}
                  type="button"
                  onClick={() => openSample(sample.id)}
                  className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs transition-colors ${
                    selected
                      ? 'border-brass bg-brass/10 text-ink font-medium'
                      : 'border-rule text-muted hover:text-ink2 hover:border-rule2'
                  }`}
                >
                  <Icon size={13} className={selected ? 'text-brass' : 'text-muted'} />
                  <span>{sample.label}</span>
                  <span className="readout text-ok">{sample.score}/99</span>
                </button>
              );
            })}
          </div>

          <div className="grid sm:grid-cols-[200px_1fr] gap-4 items-start">
            <div className="relative mx-auto w-[180px] sm:w-[200px] aspect-[9/16] rounded-card overflow-hidden bg-black border border-rule">
              <video
                key={active.video}
                src={active.video}
                poster={active.poster}
                controls
                autoPlay
                muted
                loop
                playsInline
                className="w-full h-full object-cover"
              />
            </div>

            <div className="space-y-3 text-left">
              <div className="flex items-start justify-between gap-2">
                <h4 className="text-base font-medium text-ink leading-snug">{active.title}</h4>
                <span className="badge-ok shrink-0 font-semibold">
                  <TrendingUp size={12} /> Viral {active.score}/99
                </span>
              </div>

              <p className="text-xs text-ink2 leading-relaxed">{active.why}</p>

              <div className="flex flex-wrap gap-1.5">
                <span className="readout bg-paper3 px-2 py-0.5 rounded-full">{active.duration}</span>
                <span className="readout bg-paper3 px-2 py-0.5 rounded-full">9:16 HD</span>
                <span className="readout bg-paper3 px-2 py-0.5 rounded-full text-brass">{active.layout}</span>
                <span className="readout bg-paper3 px-2 py-0.5 rounded-full">Word-level captions</span>
              </div>

              <div className="pt-3 border-t border-rule space-y-2">
                <p className="text-xs text-muted">
                  Ready to generate clips like this from your own video?
                </p>
                <button
                  type="button"
                  onClick={() => {
                    setActiveId(null);
                    onFocusInput?.();
                  }}
                  className="btn-primary text-xs px-4 py-2"
                >
                  <ArrowUp size={14} /> Paste your own YouTube link above →
                </button>
              </div>
            </div>
          </div>
        </Modal>
      )}
    </>
  );
}
