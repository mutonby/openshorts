import { useId, useLayoutEffect, useRef } from 'react';
import { X } from 'lucide-react';

const SIZES = {
  sm: 'max-w-sm',
  md: 'max-w-md',
  lg: 'max-w-2xl',
  xl: 'max-w-5xl',
};

export default function Modal({ isOpen, onClose, title, label, eyebrow, size = 'md', children, footer, hideClose = false, fillHeight = false }) {
  const dialog = useRef(null);
  const titleId = useId();
  useLayoutEffect(() => {
    const element = dialog.current;
    if (!isOpen || !element) return undefined;
    const previous = document.activeElement;
    element.showModal();
    return () => {
      if (element.open) element.close();
      if (previous instanceof HTMLElement && previous.isConnected
          && (!document.querySelector('dialog[open]') || previous.closest('dialog[open]'))) {
        previous.focus({ preventScroll: true });
      }
    };
  }, [isOpen]);

  if (!isOpen) return null;
  return (
    <dialog
      ref={dialog}
      aria-modal="true"
      aria-labelledby={title ? titleId : undefined}
      aria-label={title ? undefined : (label || eyebrow || 'Dialog')}
      onCancel={(event) => { event.preventDefault(); onClose?.(); }}
      className="fixed inset-0 m-0 h-full max-h-none w-full max-w-none overflow-hidden bg-transparent p-0 text-inherit backdrop:bg-black/70"
    >
      <div className="flex h-full items-end justify-center animate-fade sm:items-center sm:p-4"
        onMouseDown={(event) => { if (event.target === event.currentTarget) onClose?.(); }}>
        <div
          className={`card relative w-full ${SIZES[size] || SIZES.md} flex flex-col
            ${fillHeight ? 'h-[92dvh] sm:h-[90dvh]' : 'max-h-[92vh] sm:max-h-[90vh]'}
            rounded-b-none sm:rounded-card animate-sheet-up sm:animate-none`}
        >
          <div className="sm:hidden pt-2.5 pb-1 flex justify-center shrink-0" aria-hidden="true">
            <span className="w-9 h-1 rounded-full bg-[color:var(--color-rule-2)]" />
          </div>
          {!hideClose && onClose && (
            <button type="button" onClick={onClose} aria-label="close"
              className="absolute top-3 right-3 sm:top-4 sm:right-4 z-10 p-2 rounded-full text-muted hover:text-ink hover:bg-paper3 transition-colors">
              <X size={18} />
            </button>
          )}
          {(title || eyebrow) && (
            <div className="px-4 sm:px-6 pt-3 sm:pt-6 pb-4 border-b border-rule shrink-0">
              {eyebrow && <p className="eyebrow mb-1.5">{eyebrow}</p>}
              {title && <h2 id={titleId} className="font-display lowercase text-xl sm:text-2xl text-ink leading-tight break-words pr-10">{title}</h2>}
            </div>
          )}
          <div className={`px-4 sm:px-6 py-5 grow ${fillHeight
            ? 'flex min-h-0 flex-col overflow-hidden'
            : 'overflow-y-auto overscroll-contain custom-scrollbar'}`}>
            {children}
          </div>
          {footer && <div className="px-4 sm:px-6 py-4 border-t border-rule shrink-0 safe-bottom">{footer}</div>}
          {!footer && <div className="sm:hidden safe-bottom" />}
        </div>
      </div>
    </dialog>
  );
}
