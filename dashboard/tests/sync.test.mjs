import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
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
                name: 'stub-remotion',
                setup(build) {
                    build.onResolve({ filter: /^remotion$/ }, () => ({ path: 'remotion', namespace: 'stub' }));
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
                    build.onResolve({ filter: /^@remotion\/(media|player|web-renderer)$/ }, (args) => ({
                        path: args.path,
                        namespace: 'stub-remotion-pkg',
                    }));
                    build.onLoad({ filter: /.*/, namespace: 'stub-remotion-pkg' }, () => ({
                        contents: `
                            import React from 'react';
                            export const Video = (p) => React.createElement('video', p);
                            export const Player = () => React.createElement('div');
                            export const renderMediaOnWeb = async () => ({ getBlob: async () => new Blob() });
                        `,
                        loader: 'js',
                    }));
                },
            },
        ],
    });
    const tmpDir = path.join(rootDir, '.tmp-test');
    fs.mkdirSync(tmpDir, { recursive: true });
    const tmpFile = path.join(tmpDir, `${path.basename(relPath).replace(/[^a-z0-9]/gi, '_')}_${Date.now()}_${Math.random().toString(36).slice(2)}.mjs`);
    fs.writeFileSync(tmpFile, out.outputFiles[0].text, 'utf8');
    try {
        return await import(pathToFileURL(tmpFile).href);
    } finally {
        fs.rmSync(tmpFile, { force: true });
    }
}

test('SubtitleModal hydrates controls from initialConfig when opened', async () => {
    const { default: SubtitleModal } = await loadModule('src/components/SubtitleModal.jsx');
    const html = renderToStaticMarkup(
        React.createElement(SubtitleModal, {
            isOpen: true,
            onClose: () => {},
            onGenerate: () => {},
            isProcessing: false,
            videoUrl: '',
            jobId: 'j1',
            clipIndex: 0,
            initialConfig: {
                position: 'top',
                font_size: 56,
                font_name: 'Montserrat ExtraBold',
                font_color: '#00FF88',
                highlight_color: '#FF4444',
                border_color: '#000000',
                border_width: 2,
                bg_color: '#111111',
                bg_opacity: 0.5,
                style: 'karaoke',
                effect: 'highlight',
                base_opacity: 0.7,
                uppercase: false,
                reveal: true,
                shadow: 2,
            },
        }),
    );
    // Position 'top' should be aria-checked="true" (not default 'bottom')
    assert.match(html, /role="radio" aria-checked="true"[^>]*><span class="font-medium">top<\/span>/);
    // Size 'L' (56) should be active
    assert.match(html, /role="radio" aria-checked="true"[^>]*><span class="font-medium">L<\/span>/);
    // Montserrat font option should be selected
    assert.match(html, /<option[^>]*value="Montserrat ExtraBold"[^>]*selected=""/);
});

test('App.jsx keeps ResultCard keyed stably by jobId and index and passes onClipUpdated', () => {
    const appSrc = fs.readFileSync(path.join(rootDir, 'src/App.jsx'), 'utf8');
    assert.doesNotMatch(appSrc, /key=\{`\$\{jobId\}-\$\{i\}-\$\{clip\.video_url/);
    assert.match(appSrc, /onClipUpdated=\{/);
});
