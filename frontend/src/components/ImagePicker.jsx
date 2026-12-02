import { useEffect, useState } from 'react';
import { Database, ImageIcon, RefreshCw, Sparkles, Upload } from 'lucide-react';
import { getDatasetSamples, listGenerated, errorMessage } from '../services/api';
import { useAppState } from '../context/AppState';
import { Callout, ClassChip, FileDrop, Segmented } from './ui';

const ABLATION_OPTIONS = [
  { value: 'C', label: 'C · Quantum' },
  { value: 'B', label: 'B · Classical' },
  { value: 'A', label: 'A · GAN only' },
  { value: 'diffusion_quantum', label: 'Q-diffusion only' },
];

/**
 * Pick an image from an upload, the saved synthetic gallery, or real BreakHis
 * patients. Calls onChange({ kind, file?, path?, preview, label? }).
 */
export default function ImagePicker({ value, onChange, initialSource = 'upload' }) {
  const [source, setSource] = useState(value?.kind === 'path' && value?.synthetic ? 'synthetic' : value?.kind === 'path' ? 'dataset' : initialSource);
  return (
    <div>
      <Segmented
        value={source}
        onChange={setSource}
        options={[
          { value: 'upload', label: <span className="inline-flex items-center gap-1.5"><Upload size={13} />Upload</span> },
          { value: 'synthetic', label: <span className="inline-flex items-center gap-1.5"><Sparkles size={13} />Synthetic</span> },
          { value: 'dataset', label: <span className="inline-flex items-center gap-1.5"><Database size={13} />Real BreakHis</span> },
        ]}
      />
      <div className="mt-4">
        {source === 'upload' && (
          <FileDrop onFile={(file) => onChange({ kind: 'file', file, preview: URL.createObjectURL(file), name: file.name })} />
        )}
        {source === 'synthetic' && <SyntheticGrid selected={value?.path} onPick={onChange} />}
        {source === 'dataset' && <DatasetGrid selected={value?.path} onPick={onChange} />}
      </div>
    </div>
  );
}

function SyntheticGrid({ selected, onPick }) {
  const [ablation, setAblation] = useState('C');
  const [images, setImages] = useState([]);
  const [error, setError] = useState(null);
  const { version } = useAppState();
  useEffect(() => {
    listGenerated({ ablation, limit: 24 })
      .then(({ data }) => { setImages(data.images); setError(null); })
      .catch((e) => setError(errorMessage(e)));
  }, [ablation, version]);
  return (
    <div>
      <select className="select !w-auto" value={ablation} onChange={(e) => setAblation(e.target.value)}>
        {ABLATION_OPTIONS.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
      </select>
      {error && <Callout tone="error" className="mt-3">{error}</Callout>}
      {!error && images.length === 0 && (
        <p className="mt-4 text-sm text-[var(--color-text-faint)]">No saved synthetic images for this ablation yet — generate some on the Generation page.</p>
      )}
      <div className="mt-3 grid max-h-72 grid-cols-4 gap-2 overflow-y-auto pr-1 sm:grid-cols-6">
        {images.map((img) => (
          <button
            key={img.url}
            type="button"
            onClick={() => onPick({ kind: 'path', path: img.path, preview: img.url, label: img.class, synthetic: true, name: img.name })}
            className={`img-tile aspect-square ${selected === img.path ? 'ring-2 ring-cyan-300' : ''}`}
            title={`${img.class} · ${img.name}`}
          >
            <img src={img.url} alt={`Synthetic ${img.class}`} className="pixelated" />
            <span className={`absolute left-1 top-1 h-2 w-2 rounded-full ${img.class === 'malignant' ? 'bg-rose-400' : 'bg-emerald-400'}`} />
          </button>
        ))}
      </div>
    </div>
  );
}

function DatasetGrid({ selected, onPick }) {
  const [split, setSplit] = useState('test');
  const [label, setLabel] = useState('all');
  const [samples, setSamples] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const load = () => {
    setLoading(true);
    getDatasetSamples({ split, label, count: 12 })
      .then(({ data }) => { setSamples(data.samples); setError(null); })
      .catch((e) => setError(errorMessage(e)))
      .finally(() => setLoading(false));
  };
  useEffect(load, [split, label]); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <div>
      <div className="flex flex-wrap items-center gap-2">
        <select className="select !w-auto" value={split} onChange={(e) => setSplit(e.target.value)}>
          <option value="test">Test patients</option>
          <option value="val">Validation patients</option>
          <option value="train">Train patients</option>
        </select>
        <select className="select !w-auto" value={label} onChange={(e) => setLabel(e.target.value)}>
          <option value="all">Both classes</option>
          <option value="benign">Benign</option>
          <option value="malignant">Malignant</option>
        </select>
        <button type="button" className="btn btn-ghost btn-sm" onClick={load} disabled={loading}>
          <RefreshCw size={13} className={loading ? 'animate-spin' : ''} /> Shuffle
        </button>
      </div>
      {error && <Callout tone="error" className="mt-3">{error}</Callout>}
      <div className="mt-3 grid max-h-72 grid-cols-3 gap-2 overflow-y-auto pr-1 sm:grid-cols-4">
        {samples.map((s) => (
          <button
            key={s.path}
            type="button"
            onClick={() => onPick({ kind: 'path', path: s.path, preview: s.image, label: s.label, synthetic: false, name: s.path.split('/').pop() })}
            className={`img-tile aspect-[3/2] ${selected === s.path ? 'ring-2 ring-cyan-300' : ''}`}
            title={`${s.label} · ${s.subtype} · ${s.magnification} · patient ${s.patient_id}`}
          >
            <img src={s.image} alt={s.label} />
            <span className="absolute left-1 top-1"><ClassChip name={s.label} /></span>
          </button>
        ))}
        {!loading && samples.length === 0 && !error && (
          <p className="col-span-full py-6 text-center text-sm text-[var(--color-text-faint)]"><ImageIcon size={16} className="mx-auto mb-2" />No samples.</p>
        )}
      </div>
    </div>
  );
}
