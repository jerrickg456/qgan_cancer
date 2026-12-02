import { useEffect, useState } from 'react';
import { useLocation } from 'react-router-dom';
import { Brain, Loader2, Sparkles } from 'lucide-react';
import ImagePicker from '../components/ImagePicker';
import TiltedCard from '../components/reactbits/TiltedCard/TiltedCard';
import MiniMarkdown from '../components/MiniMarkdown';
import { Callout, ClassChip, EmptyState, Field, PageHeader, Panel, pct } from '../components/ui';
import { errorMessage, explainFile, explainPath, getRegimes } from '../services/api';
import { RegimeSelect } from './ClassifyPage';
import { useAppState } from '../context/AppState';

export default function ExplainPage() {
  const location = useLocation();
  const { version } = useAppState();
  const [regimes, setRegimes] = useState([]);
  const [regime, setRegime] = useState(null);
  const [image, setImage] = useState(() => (location.state?.path ? { kind: 'path', path: location.state.path, preview: location.state.preview, label: location.state.label, synthetic: location.state.path.includes('generated') } : null));
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    getRegimes().then(({ data }) => {
      setRegimes(data.regimes);
      setRegime((c) => c || data.regimes.find((r) => r.trained && r.active)?.id || data.regimes.find((r) => r.trained)?.id || 'C1');
    }).catch((e) => setError(errorMessage(e)));
  }, [version]);

  const run = async () => {
    if (!image) return;
    setLoading(true); setError(null);
    try {
      const { data } = image.kind === 'file' ? await explainFile(image.file, regime) : await explainPath(image.path, regime);
      setResult(data);
    } catch (e) { setError(errorMessage(e)); setResult(null); } finally { setLoading(false); }
  };
  useEffect(() => { if (location.state?.path && regime && !result && !loading) run(); }, [regime]); // eslint-disable-line react-hooks/exhaustive-deps

  const s = result?.grad_cam_summary;
  return (
    <div className="fade-in space-y-6">
      <PageHeader
        eyebrow="Explainability"
        title="Grad-CAM attention maps"
        description="Grad-CAM back-propagates the predicted class score to EfficientNet's last convolutional block and shows which regions most influenced the decision. It shows where the model looked — not proof that a region is cancerous."
      />
      <div className="grid gap-6 xl:grid-cols-[420px_1fr]">
        <Panel title="Image" icon={Brain}>
          <ImagePicker value={image} onChange={(img) => { setImage(img); setResult(null); }} />
          {image && (
            <div className="mt-4 flex items-center gap-3 text-xs">
              <img src={image.preview} alt="Selected" className={`h-14 w-14 rounded-lg object-cover ${image.synthetic ? 'pixelated' : ''}`} />
              <div className="min-w-0"><p className="truncate font-semibold text-strong">{image.name || image.path || 'Uploaded image'}</p>{image.label && <ClassChip name={image.label} />}</div>
            </div>
          )}
          <div className="mt-5 space-y-4">
            <Field label="Classifier regime"><RegimeSelect regimes={regimes} value={regime} onChange={setRegime} /></Field>
            <button className="btn btn-primary w-full" onClick={run} disabled={!image || loading}>
              {loading ? <Loader2 size={15} className="animate-spin" /> : <Brain size={15} />} {loading ? 'Computing gradients…' : 'Generate Grad-CAM'}
            </button>
          </div>
        </Panel>

        <Panel title="Explanation" subtitle={result ? `${result.regime} · predicted ${result.prediction.class_name} (${pct(result.prediction.confidence)})` : 'Original · heatmap · overlay'}>
          {error && <Callout tone="error">{error}</Callout>}
          {!result && !error && <EmptyState icon={Brain} title="No explanation yet">Pick an image and generate its Grad-CAM.</EmptyState>}
          {result && (
            <div className="fade-in space-y-6">
              <div className="grid gap-4 sm:grid-cols-3">
                {[['original', 'Input (224 × 224)'], ['heatmap', 'Grad-CAM heatmap'], ['overlay', 'Overlay']].map(([key, caption]) => (
                  <TiltedCard
                    key={key}
                    imageSrc={result[key]}
                    altText={caption}
                    captionText={caption}
                    containerHeight="220px"
                    containerWidth="100%"
                    imageHeight="220px"
                    imageWidth="100%"
                    rotateAmplitude={9}
                    scaleOnHover={1.04}
                    flipOnClick={false}
                    showTooltip
                    displayOverlayContent
                    overlayContent={<span className="m-3 inline-block rounded-lg bg-black/60 px-2 py-1 text-[11px] font-semibold text-white">{caption}</span>}
                  />
                ))}
              </div>
              <div className="grid gap-4 md:grid-cols-4">
                {[
                  ['Prediction', <ClassChip key="c" name={result.prediction.class_name} />],
                  ['High-attention area', `${s.high_attention_area_percent}%`],
                  ['Peak / mean attention', `${s.peak_attention} / ${s.mean_attention}`],
                  ['Focus location', s.high_attention_location],
                ].map(([k, v]) => (
                  <div key={k} className="rounded-2xl border border-[var(--color-line)] bg-inset p-3">
                    <p className="text-[11px] text-[var(--color-text-faint)]">{k}</p>
                    <div className="mt-1 text-sm font-semibold text-strong">{v}</div>
                  </div>
                ))}
              </div>
              <div className="rounded-2xl border border-[var(--color-line)] bg-[rgba(139,92,246,.05)] p-5">
                <p className="flex items-center gap-2 text-sm font-semibold text-strong"><Sparkles size={15} className="text-[var(--color-violet-soft)]" /> Plain-language explanation
                  <span className={`chip ${result.ai_explanation.available ? 'chip-ok' : ''}`}>{result.ai_explanation.available ? `Groq · ${result.ai_explanation.model}` : 'Local fallback'}</span>
                </p>
                {!result.ai_explanation.available && result.ai_explanation.message && <p className="mt-1 text-[11px] text-[var(--color-text-faint)]">{result.ai_explanation.message}</p>}
                <MiniMarkdown text={result.ai_explanation.text} className="mt-3 text-sm leading-relaxed text-[var(--color-text-dim)]" />
              </div>
              <p className="text-[11px] text-[var(--color-text-faint)]">{result.disclaimer}</p>
            </div>
          )}
        </Panel>
      </div>
    </div>
  );
}
