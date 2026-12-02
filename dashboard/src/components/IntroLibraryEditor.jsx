import MediaLibraryPicker from './MediaLibraryPicker';

export default function IntroLibraryEditor({ value, onChange, disabled }) {
    return (
        <div className="space-y-2 border-t border-rule pt-3 text-xs">
            <span className="eyebrow block">Opening intro</span>
            {value && <div className="flex items-center justify-between gap-2">
                <span className="capitalize text-ink2">{value.replaceAll('-', ' ')}</span>
                <button type="button" className="btn-ghost py-1 text-xs" disabled={disabled} onClick={() => onChange(null)}>Remove intro</button>
            </div>}
            <MediaLibraryPicker kind="intro" label="Browse original intros" action="Use this intro"
                onSelect={(item) => onChange(item.id)} disabled={disabled} />
        </div>
    );
}
