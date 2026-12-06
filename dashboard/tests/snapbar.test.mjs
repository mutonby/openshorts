import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import esbuild from 'esbuild';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');

async function loadModule(relPath) {
    const entry = path.join(rootDir, relPath);
    const out = await esbuild.build({
        entryPoints: [entry],
        bundle: true,
        write: false,
        format: 'esm',
        platform: 'node',
        jsx: 'automatic',
        define: { 'import.meta.env': JSON.stringify({ VITE_API_URL: '' }) },
        external: ['react', 'react-dom', 'lucide-react', 'remotion', '@remotion/*'],
        plugins: [
            {
                name: 'stub-remotion-and-media',
                setup(build) {
                    build.onResolve({ filter: /^remotion$/ }, () => ({
                        path: 'remotion-stub',
                        namespace: 'stub',
                    }));
                    build.onLoad({ filter: /.*/, namespace: 'stub' }, () => ({
                        contents: `
                            import React from 'react';
                            export const AbsoluteFill = ({ children, style }) => React.createElement('div', { style }, children);
                            export const Sequence = ({ children }) => React.createElement('div', null, children);
                            export const useCurrentFrame = () => 30;
                            export const useVideoConfig = () => ({ fps: 30, width: 1080, height: 1920, durationInFrames: 900 });
                            export const spring = () => 1;
                            export const interpolate = (_v, _i, o) => o[o.length - 1];
                            export const staticFile = (p) => '/' + p;
                        `,
                        loader: 'js',
                    }));
                    build.onResolve({ filter: /^@remotion\/media$/ }, () => ({
                        path: 'remotion-media-stub',
                        namespace: 'stub-media',
                    }));
                    build.onLoad({ filter: /.*/, namespace: 'stub-media' }, () => ({
                        contents: `
                            import React from 'react';
                            export const Video = (props) => React.createElement('video', props);
                        `,
                        loader: 'js',
                    }));
                    build.onResolve({ filter: /^@remotion\/player$/ }, () => ({
                        path: 'remotion-player-stub',
                        namespace: 'stub-player',
                    }));
                    build.onLoad({ filter: /.*/, namespace: 'stub-player' }, () => ({
                        contents: `
                            import React from 'react';
                            export const Player = () => React.createElement('div', { 'data-testid': 'remotion-player' });
                        `,
                        loader: 'js',
                    }));
                    build.onResolve({ filter: /^@remotion\/web-renderer$/ }, () => ({
                        path: 'remotion-web-stub',
                        namespace: 'stub-web',
                    }));
                    build.onLoad({ filter: /.*/, namespace: 'stub-web' }, () => ({
                        contents: `export const renderMediaOnWeb = async () => ({ getBlob: async () => new Blob() });`,
                        loader: 'js',
                    }));
                },
            },
        ],
    });
    const code = out.outputFiles[0].text;
    const tmpDir = path.join(rootDir, '.tmp-test');
    fs.mkdirSync(tmpDir, { recursive: true });
    const tmpFile = path.join(tmpDir, `${path.basename(relPath).replace(/[^a-z0-9]/gi, '_')}_${Date.now()}_${Math.random().toString(36).slice(2)}.mjs`);
    fs.writeFileSync(tmpFile, code, 'utf8');
    try {
        return await import(pathToFileURL(tmpFile).href);
    } finally {
        fs.rmSync(tmpFile, { force: true });
    }
}

test('hookConfig exports snapbar style, positions, and normalization helpers', async () => {
    const cfg = await loadModule('src/lib/hookConfig.js');
    assert.ok(cfg.HOOK_STYLES.some((s) => s.value === 'snapbar'));
    assert.deepEqual(
        cfg.SNAPBAR_POSITION_OPTIONS.map((p) => p.value),
        ['top', 'top-middle', 'middle'],
    );
    assert.equal(cfg.styleFont('snapbar'), 'montserrat');
    assert.equal(cfg.normalizePositionForStyle('bottom', 'snapbar'), 'top');
    assert.equal(cfg.normalizePositionForStyle('center', 'snapbar'), 'middle');
    assert.equal(cfg.normalizePositionForStyle('top-middle', 'snapbar'), 'top-middle');
    assert.equal(cfg.normalizePositionForStyle('middle', 'pill'), 'center');
    assert.equal(cfg.normalizePositionForStyle('top-middle', 'pill'), 'top');

    const restored = cfg.resolveInitialHookState({
        initialText: 'AI text',
        initialHook: { text: 'Snap hook', style: 'snapbar', position: 'top-middle', duration_seconds: 7 },
        prefs: { style: 'pill', position: 'top' },
    });
    assert.equal(restored.text, 'Snap hook');
    assert.equal(restored.style, 'snapbar');
    assert.equal(restored.position, 'top-middle');
    assert.equal(restored.displayDuration, 7);
});

test('MediaInput renders snapchat textbar filter checkbox initially and shows top / top-middle / middle when enabled', async () => {
    const storage = new Map([
        ['os_auto_hook', '1'],
        ['os_auto_hook_style_v2', 'snapbar'],
        ['os_auto_hook_position', 'top-middle'],
    ]);
    globalThis.localStorage = {
        getItem: (k) => (storage.has(k) ? storage.get(k) : null),
        setItem: (k, v) => storage.set(k, String(v)),
        removeItem: (k) => storage.delete(k),
    };

    const { default: MediaInput } = await loadModule('src/components/MediaInput.jsx');
    const html = renderToStaticMarkup(React.createElement(MediaInput, { onProcess: () => {}, isProcessing: false }));
    assert.match(html, /snapchat/i);
    assert.match(html, /type="checkbox"/);
    assert.match(html, />top</i);
    assert.match(html, />top-middle</i);
    assert.match(html, />middle</i);

    storage.set('os_auto_hook_style_v2', 'pill');
    const htmlUnchecked = renderToStaticMarkup(React.createElement(MediaInput, { onProcess: () => {}, isProcessing: false }));
    assert.match(htmlUnchecked, /snapchat/i);
    assert.doesNotMatch(htmlUnchecked, />top-middle</i);
});

test('HookModal includes Snap Bar style option and top / top-middle / middle position choices', async () => {
    globalThis.localStorage = {
        getItem: () => null,
        setItem: () => {},
        removeItem: () => {},
    };
    const { default: HookModal } = await loadModule('src/components/HookModal.jsx');
    const html = renderToStaticMarkup(
        React.createElement(HookModal, {
            isOpen: true,
            onClose: () => {},
            onGenerate: () => {},
            isProcessing: false,
            videoUrl: '',
            initialText: 'Hook text',
            initialHook: { text: 'Hook text', style: 'snapbar', position: 'top-middle' },
        }),
    );
    assert.match(html, /Snap Bar/i);
    assert.match(html, />top</i);
    assert.match(html, />top-middle</i);
    assert.match(html, />middle</i);
});

test('HookOverlay renders snapbar as a full-width dark semi-transparent bar at top-middle', async () => {
    const { HookOverlay } = await loadModule('src/remotion/compositions/HookOverlay.tsx');
    const html = renderToStaticMarkup(
        React.createElement(HookOverlay, {
            config: {
                text: 'snap text filter thingy!',
                position: 'top-middle',
                size: 'M',
                style: 'snapbar',
                font: 'montserrat',
                entranceAnimation: 'none',
                displayDurationSec: 5,
            },
        }),
    );
    assert.match(html, /width:100%/);
    assert.match(html, /top:35%/);
    assert.match(html, /border-radius:0/);
    assert.match(html, /rgba\(0,\s*0,\s*0,\s*0\.72\)/);
});
