import { useEffect, useState } from 'react';
import { useTheme } from '../context/Theme';
import { useLocation, useNavigate } from 'react-router-dom';
import { Brain, GitCompare, Loader2, ScanSearch } from 'lucide-react';
import ImagePicker from '../components/ImagePicker';
import ElectricBorder from '../components/reactbits/ElectricBorder/ElectricBorder';
import CountUp from '../components/reactbits/CountUp/CountUp';
import { Callout, ClassChip, EmptyState, Field, PageHeader, Panel, Segmented, pct } from '../components/ui';
import { classifyCompare, classifyFile, classifyPath, errorMessage, getRegimes } from '../services/api';
import { useAppState } from '../context/AppState';

function ProbabilityBars({ probabilities }) {
  return (
    <div className="space-y-3">
      {Object.entries(probabilities).map(([name, p]) => (
        <div key={name}>
          <div className="mb-1 flex justify-between text-xs"><span className="text-[var(--color-text-dim)]">{name}</span><span className="mono text-strong">{pct(p, 2)}</span></div>
          <div className="progress-track !h-2.5">
            <div className="h-full rounded-full transition-all duration-700" style={{ width: `${p * 100}%`, background: name === 'Malignant' ? 'linear-gradient(90deg,#f43f5e,#fb7185)' : 'linear-gradient(90deg,#10b981,#34d399)' }} />
          </div>
        </div>
      ))}
    </div>
  );
}

export function RegimeSelect({ regimes, value, onChange }) {
  return (
    <Segmented
      value={value}
      onChange={onChange}
      options={regimes.map((r) => ({ value: r.id, label: r.id, disabled: !r.trained, title: r.trained ? r.name : `${r.name} — not trained yet` }))}
    />
  );
}

export default function ClassifyPage() {
  const { isDark } = useTheme();
  const location = useLocation();
  const navigate = useNavigate();
  const { version } = useAppState();
  const [regimes, setRegimes] = useState([]);
  const [regime, setRegime] = useState(null);
  const [image, setImage] = useState(() => (location.state?.path ? { kind: 'path', path: location.state.path, preview: location.state.preview, label: location.state.label, synthetic: location.state.path.includes('generated') } : null));
  const [result, setResult] = useState(null);
  const [comparison, setComparison] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    getRegimes().then(({ data }) => {
      setRegimes(data.regimes);
      setRegime((current) => current || data.regimes.find((r) => r.trained && r.active)?.id || data.regimes.find((r) => r.trained)?.id || 'C1');
    }).catch((e) => setError(errorMessage(e)));
  }, [version]);

  const run = async (img = image) => {
    if (!img) return;
    setLoading(true); setError(null); setComparison(null);
    try {
      const { data } = img.kind === 'file' ? await classifyFile(img.file, regime) : await classifyPath(img.path, regime);
      setResult(data);
    } catch (e) { setError(errorMessage(e)); setResult(null); } finally { setLoading(false); }
  };
  const compare = async () => {
    if (!image) return;
    setLoading(true); setError(null);
    try {
      const { data } = await classifyCompare(image.kind === 'file' ? { file: image.file } : { path: image.path });
      setComparison(data);
    } catch (e) { setError(errorMessage(e)); } finally { setLoading(false); }
  };

  // Auto-run when arriving from the generation gallery.
  useEffect(() => {
    if (location.state?.path && regime && !result && !loading) run();
  }, [regime]); // eslint-disable-line react-hooks/exhaustive-deps

  const trainedAny = regimes.some((r) => r.trained);
  const malignant = result?.class_name === 'Malignant';
  const expected = image?.label ? String(image.label).toLowerCase() : null;

  return (
    <div className="fade-in space-y-6">
      <PageHeader
        eyebrow="Diagnosis"
        title="Benign vs malignant classification"
        description="Run a trained EfficientNet-B0 on an uploaded image, a real BreakHis test-patient image, or one of your synthetic images. Compare the real-only baseline (C1) with classifiers trained on real + synthetic data (C3 classical, C4 quantum)."
      />
      {!trainedAny && regimes.length > 0 && (
        <Callout tone="warn" title="No classifier is trained yet">Train regime C1 on the Training page, then come back.</Callout>
      )}
      <div className="grid gap-6 xl:grid-cols-[1.1fr_1fr]">
        <Panel title="Input image" subtitle="Upload, pick a synthetic image, or pick a real patient image" icon={ScanSearch}>
          <ImagePicker value={image} onChange={(img) => { setImage(img); setResult(null); setComparison(null); }} />
          {image && (
            <div className="mt-5 flex items-center gap-4 rounded-2xl border border-[var(--color-line)] bg-inset p-3">
              <img src={image.preview} alt="Selected" className={`h-20 w-20 rounded-xl object-cover ${image.synthetic ? 'pixelated' : ''}`} />
              <div className="min-w-0 flex-1 text-xs">
                <p className="truncate font-semibold text-strong">{image.name || image.path || 'Uploaded image'}</p>
                <p className="mt-1 text-[var(--color-text-dim)]">{image.kind === 'file' ? 'Uploaded file' : image.synthetic ? 'Synthetic image (data/generated)' : 'Real BreakHis image'}</p>
                {image.label && <div className="mt-1.5 flex items-center gap-2"><span className="text-[var(--color-text-faint)]">{image.synthetic ? 'Generated as' : 'Ground truth'}</span><ClassChip name={image.label} /></div>}
              </div>
            </div>
          )}
          <div className="mt-5 grid gap-4 sm:grid-cols-[1fr_auto] sm:items-end">
            <Field label="Classifier regime">
              <RegimeSelect regimes={regimes} value={regime} onChange={setRegime} />
            </Field>
            <div className="flex gap-2">
              <button className="btn btn-primary" onClick={() => run()} disabled={!image || loading || !trainedAny}>
                {loading ? <Loader2 size={15} className="animate-spin" /> : <ScanSearch size={15} />} Classify
              </button>
              <button className="btn btn-ghost" onClick={compare} disabled={!image || loading || !trainedAny} title="Run every trained regime"><GitCompare size={15} /> Compare</button>
            </div>
          </div>
          {regime && <p className="mt-2 text-[11px] text-[var(--color-text-faint)]">{regimes.find((r) => r.id === regime)?.name}</p>}
        </Panel>

        <Panel title="Prediction" subtitle={result ? `${result.regime} · ${result.regime_name}` : 'Model output'}>
          {error && <Callout tone="error">{error}</Callout>}
          {!result && !error && <EmptyState icon={ScanSearch} title="No prediction yet">Choose an image and press Classify.</EmptyState>}
          {result && (
            <div className="fade-in">
              <ElectricBorder theme={isDark ? 'dark' : 'light'} color={malignant ? (isDark ? '#fb7185' : '#e11d48') : (isDark ? '#34d399' : '#059669')} speed={0.8} chaos={0.35} thickness={1.5} borderRadius={20} intro={false}>
                <div className="rounded-[20px] p-6 text-center">
                  <p className="text-xs uppercase tracking-[0.18em] text-[var(--color-text-faint)]">Predicted class</p>
                  <p className={`display mt-2 text-4xl font-semibold ${malignant ? 'text-bad' : 'text-ok'}`}>{result.class_name}</p>
                  <p className="mt-2 text-sm text-[var(--color-text-dim)]">
                    confidence <span className="mono text-strong"><CountUp to={result.confidence * 100} decimals={1} duration={0.9} suffix="%" /></span>
                  </p>
                  {expected && (
                    <p className="mt-3 text-xs">
                      {expected === result.class_name.toLowerCase()
                        ? <span className="chip chip-ok">Matches the {image.synthetic ? 'generated' : 'true'} label</span>
                        : <span className="chip chip-bad">Differs from the {image.synthetic ? 'generated' : 'true'} label ({expected})</span>}
                    </p>
                  )}
                </div>
              </ElectricBorder>
              <div className="mt-6"><ProbabilityBars probabilities={result.probabilities} /></div>
              <div className="mt-6 flex flex-wrap gap-2">
                <button className="btn btn-ghost btn-sm" onClick={() => navigate('/explain', { state: image.kind === 'path' ? { path: image.path, preview: image.preview, label: image.label } : undefined })} disabled={image.kind !== 'path'} title={image.kind !== 'path' ? 'Upload the same file on the Explain page' : 'Open Grad-CAM'}>
                  <Brain size={13} /> Why? Show Grad-CAM
                </button>
              </div>
              <p className="mt-5 text-[11px] leading-relaxed text-[var(--color-text-faint)]">{result.disclaimer}</p>
            </div>
          )}
        </Panel>
      </div>

      {comparison && (
        <Panel title="Regime comparison" subtitle="The same image through every trained classifier" icon={GitCompare}>
          <div className="grid gap-4 md:grid-cols-3">
            {comparison.results.map((r) => (
              <div key={r.regime} className="rounded-2xl border border-[var(--color-line)] bg-inset p-4">
                <div className="flex items-center justify-between"><span className="chip chip-violet">{r.regime}</span><ClassChip name={r.class_name} /></div>
                <p className="mt-2 text-xs text-[var(--color-text-dim)]">{r.regime_name}</p>
                <p className="display mt-3 text-2xl font-semibold text-strong">{pct(r.confidence)}</p>
                <div className="mt-3"><ProbabilityBars probabilities={r.probabilities} /></div>
              </div>
            ))}
          </div>
        </Panel>
      )}
    </div>
  );
}
