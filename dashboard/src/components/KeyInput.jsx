import React, { useState, useEffect, useId } from 'react';
import { Key, Eye, EyeOff, Check } from 'lucide-react';
import { keyInputAction } from '../lib/keyInput';

export default function KeyInput({ onKeySet, savedKey }) {
    const [key, setKey] = useState(savedKey || '');
    const [isVisible, setIsVisible] = useState(false);
    const [notice, setNotice] = useState('');
    const inputId = useId();
    const hintId = useId();

    // The saved key changed elsewhere (or was removed): show that one.
    useEffect(() => {
        setKey(savedKey || '');
    }, [savedKey]);

    const action = keyInputAction(key, savedKey);

    const handleSave = () => {
        if (action === 'set') {
            onKeySet(key.trim());
            setNotice('');
        } else if (action === 'remove') {
            // An empty field saved means "forget the key": App removes it
            // from this browser's storage, so it is no longer sent.
            onKeySet('');
            setNotice('Key removed from this browser.');
        }
    };

    return (
        <div className="card p-4 sm:p-6 mb-8 animate-fade">
            <div className="flex items-center gap-3 mb-4">
                <div className="p-2 bg-paper3 rounded-input text-brass">
                    <Key size={18} />
                </div>
                <h2 className="font-display lowercase text-lg text-ink">
                    <label htmlFor={inputId}>Gemini API Key</label>
                </h2>
            </div>

            <form className="flex flex-col sm:flex-row gap-3" onSubmit={(e) => { e.preventDefault(); handleSave(); }}>
                <div className="relative sm:flex-1">
                    <input
                        id={inputId}
                        type={isVisible ? "text" : "password"}
                        value={key}
                        onChange={(e) => {
                            setKey(e.target.value);
                            setNotice('');
                        }}
                        placeholder="AIzaSy..."
                        autoComplete="off"
                        aria-describedby={hintId}
                        className="input-field pr-12 font-mono"
                    />
                    <button
                        type="button"
                        onClick={() => setIsVisible(!isVisible)}
                        aria-label={isVisible ? 'Hide the key' : 'Show the key'}
                        aria-pressed={isVisible}
                        className="absolute right-3 top-1/2 -translate-y-1/2 text-muted hover:text-ink transition-colors"
                    >
                        {isVisible ? <EyeOff size={18} aria-hidden="true" /> : <Eye size={18} aria-hidden="true" />}
                    </button>
                </div>
                <button
                    type="submit"
                    disabled={action === 'ready' || action === 'none'}
                    className={action === 'ready' ? 'badge-ok px-4 cursor-default' : action === 'remove' ? 'btn-ghost' : 'btn-primary'}
                >
                    {action === 'ready' ? <><Check size={14} /> Ready</> : action === 'remove' ? 'Remove key' : 'Set Key'}
                </button>
            </form>
            {notice && <p className="mt-2 text-xs text-ok" role="status">{notice}</p>}
            <p id={hintId} className="mt-3 text-xs text-muted">
                Your key is stored locally in your browser for convenience. Empty the field and press Remove key to forget it.
                <br />
                <a
                    href="https://aistudio.google.com/app/apikey"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-brass hover:underline mt-1 inline-block"
                >
                    Get your free Gemini API Key here →
                </a>
            </p>
        </div>
    );
}
