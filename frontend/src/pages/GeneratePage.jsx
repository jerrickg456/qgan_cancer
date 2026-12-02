import { useCallback, useEffect, useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Brain, CheckCircle2, Database, Dices, Layers, Loader2, RefreshCw, ScanSearch, Sparkles, Trash2, Wand2,
} from 'lucide-react';
import LightRays from '../components/reactbits/LightRays/LightRays';
import Magnet from '../components/reactbits/Magnet/Magnet';
import { Callout, ClassChip, EmptyState, Field, JobCard, PageHeader, Panel, Segmented, pct } from '../components/ui';
import {
  classifyGeneratedBatch, clearGenerated, deleteGenerated, errorMessage, generateBatch, generateImages, listGenerated,
} from '../services/api';
import { useAppState } from '../context/AppState';

const ABLATIONS = [
  { id: 'C', label: 'C · Quantum diffusion + GAN', short: 'C', mode: 'quantum', diffusion: true, gan: true },
  { id: 'diffusion_quantum', label: 'Quantum diffusion only', short: 'Q-diff', mode: 'quantum', diffusion: true, gan: false },
  { id: 'B', label: 'B · Classical diffusion + GAN', short: 'B', mode: 'classical', diffusion: true, gan: true },
  { id: 'diffusion_classical', label: 'Classical diffusion only', short: 'C-diff', mode: 'classical', diffusion: true, gan: false },
  { id: 'A', label: 'A · GAN only (noise → GAN)', short: 'A', mode: 'gan_only', diffusion: false, gan: true },
];

function readiness(status, ablation, className) {
  return status?.ablations?.[ablation]?.ready?.[className] ?? false;
}

export default function GeneratePage() {
  const navigate = useNavigate();
  const { status, trackJob, version, refreshStatus } = useAppState();
  const [ablation, setAblation] = useState('C');
  const [classLabel, setClassLabel] = useState(1);
  const [count, setCount] = useState(8);
  const [sampler, setSampler] = useState('ddim');
  const [steps, setSteps] = useState(50);
  const [seed, setSeed] = useState('');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const className = classLabel === 0 ? 'benign' : 'malignant';
  const ready = readiness(status, ablation, className);

  // Default to the first pipeline whose checkpoints are actually trained.
  const [autoPicked, setAutoPicked] = useState(false);
  useEffect(() => {
    if (!status || autoPicked) return;
    setAutoPicked(true);
    if (!readiness(status, ablation, 'benign') && !readiness(status, ablation, 'malignant')) {
      const first = ABLATIONS.find((a) => readiness(status, a.id, 'benign') && readiness(status, a.id, 'malignant'));
      if (first) setAblation(first.id);
    }
  }, [status, autoPicked, ablation]);
  const spec = ABLATIONS.find((a) => a.id === ablation);

  const generate = async () => {
    setLoading(true); setError(null);
    try {
      const { data } = await generateImages({
        ablation, class_label: classLabel, num_images: count, sampling_method: sampler,
        ddim_steps: steps, seed: seed === '' ? null : Number(seed), save: true,
      });
      setResult(data);
      refreshStatus();
    } catch (e) { setError(errorMessage(e)); } finally { setLoading(false); }
  };

  return (
    <div className="fade-in space-y-6">
      <PageHeader
        eyebrow="Synthesis"
        title="Generate synthetic histopathology"
        description="Sample the trained, class-conditioned diffusion model (quantum or classical conditioning), optionally refine with the class-specific GAN, and save every image with a JSON provenance sidecar so it can be used to train the classifier."
      />

      <div className="grid gap-6 xl:grid-cols-[400px_1fr]">
        <Panel title="Sampler" subtitle="One-off generation · saved to the gallery" icon={Wand2}>
          <div className="space-y-4">
            <Field label="Pipeline (ablation)">
              <select className="select" value={ablation} onChange={(e) => setAblation(e.target.value)}>
                {ABLATIONS.map((a) => {
                  const ok = readiness(status, a.id, 'benign') || readiness(status, a.id, 'malignant');
                  return <option key={a.id} value={a.id}>{a.label}{ok ? '' : ' — not trained'}</option>;
                })}
              </select>
            </Field>
            <Field label="Class to synthesise">
              <Segmented value={classLabel} onChange={setClassLabel} options={[{ value: 0, label: 'Benign' }, { value: 1, label: 'Malignant' }]} />
            </Field>
            <Field label={`Images: ${count}`}>
              <input type="range" min={1} max={16} value={count} onChange={(e) => setCount(Number(e.target.value))} />
            </Field>
            {spec?.diffusion && (
              <div className="grid grid-cols-2 gap-3">
                <Field label="Sampler">
                  <select className="select" value={sampler} onChange={(e) => setSampler(e.target.value)}>
                    <option value="ddim">DDIM (fast)</option>
                    <option value="ddpm">DDPM (1000 steps)</option>
                  </select>
                </Field>
                <Field label="DDIM steps">
                  <input className="input mono" type="number" min={5} max={1000} value={steps} disabled={sampler !== 'ddim'} onChange={(e) => setSteps(Number(e.target.value))} />
                </Field>
              </div>
            )}
            <Field label="Seed (optional)" hint="Blank = random. Same seed reproduces the same images.">
              <div className="flex gap-2">
                <input className="input mono" placeholder="random" value={seed} onChange={(e) => setSeed(e.target.value.replace(/[^0-9]/g, ''))} />
                <button className="icon-btn shrink-0" title="Random seed" onClick={() => setSeed(String(Math.floor(Math.random() * 1e6)))}><Dices size={15} /></button>
              </div>
            </Field>
            {!ready && status && (
              <Callout tone="warn">The {className} checkpoints for this pipeline are not trained yet. Train them on the Training page.</Callout>
            )}
            <Magnet padding={40} magnetStrength={6} disabled={loading || !ready}>
              <button className="btn btn-primary w-full" onClick={generate} disabled={loading || (!ready && !!status)}>
                {loading ? <Loader2 size={15} className="animate-spin" /> : <Sparkles size={15} />}
                {loading ? 'Denoising…' : `Generate ${count} ${className} image${count > 1 ? 's' : ''}`}
              </button>
            </Magnet>
          </div>
        </Panel>

        <Panel title="Output" subtitle={result ? `${result.num_generated} × ${result.class} · ${result.config.ablation_name} · ${result.config.sampling_method.toUpperCase()}${result.config.sampling_method === 'ddim' ? ` ${result.config.ddim_steps} steps` : ''}` : 'Generated images appear here'} pad>
          <div className="relative">
            {loading && (
              <div className="pointer-events-none absolute inset-0 z-0 overflow-hidden rounded-2xl opacity-70">
                <LightRays raysOrigin="top-center" raysColor="#a78bfa" raysSpeed={1.4} lightSpread={0.9} rayLength={1.6} />
              </div>
            )}
            {error && <Callout tone="error" className="relative z-10 mb-4">{error}</Callout>}
            {!result && !loading && !error && (
              <EmptyState icon={Sparkles} title="No images yet">Pick a pipeline and class, then press Generate. Images are 64 × 64 like the training data.</EmptyState>
            )}
            {loading && !result && <div className="grid h-64 place-items-center text-sm text-[var(--color-text-dim)]">Running reverse diffusion on the GPU…</div>}
            {result && (
              <div className="relative z-10">
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  {result.images.map((src, i) => {
                    const saved = result.saved?.[i];
                    return (
                      <div key={src.slice(-40) + i} className="img-tile aspect-square">
                        <img src={src} alt={`Synthetic ${result.class} ${i + 1}`} className="pixelated" />
                        {saved && (
                          <div className="tile-actions">
                            <button className="btn btn-ghost btn-sm" title="Classify this image" onClick={() => navigate('/classify', { state: { path: saved.path, preview: saved.url, label: result.class } })}><ScanSearch size={12} /></button>
                            <button className="btn btn-ghost btn-sm" title="Explain with Grad-CAM" onClick={() => navigate('/explain', { state: { path: saved.path, preview: saved.url, label: result.class } })}><Brain size={12} /></button>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
                <p className="mt-3 text-[11px] text-[var(--color-text-faint)]">
                  Saved to <span className="mono">data/generated/{result.ablation}/{result.class}/</span> · diffusion {result.config.diffusion_checkpoint || '—'} · GAN {result.config.gan_checkpoint || '—'}. {result.disclaimer}
                </p>
              </div>
            )}
          </div>
        </Panel>
      </div>

      <BatchBuilder status={status} trackJob={trackJob} />
      <Gallery version={version} onChanged={refreshStatus} />
    </div>
  );
}

function BatchBuilder({ status, trackJob }) {
  const [ablation, setAblation] = useState('C');
  const [autoPicked, setAutoPicked] = useState(false);
  useEffect(() => {
    if (!status || autoPicked) return;
    setAutoPicked(true);
    if (!(readiness(status, 'C', 'benign') && readiness(status, 'C', 'malignant'))) {
      const first = ABLATIONS.find((a) => readiness(status, a.id, 'benign') && readiness(status, a.id, 'malignant'));
      if (first) setAblation(first.id);
    }
  }, [status, autoPicked]);
  const [perClass, setPerClass] = useState(200);
  const [steps, setSteps] = useState(50);
  const [job, setJob] = useState(null);
  const [error, setError] = useState(null);
  const counts = status?.synthetic_counts?.[ablation] || { benign: 0, malignant: 0 };
  const readyBoth = readiness(status, ablation, 'benign') && readiness(status, ablation, 'malignant');
  const start = async () => {
    setError(null);
    try {
      const { data } = await generateBatch({ ablation, per_class: perClass, ddim_steps: steps, seed: Date.now() % 1e6, batch_size: 8 });
      trackJob(data.job); setJob(data.job);
    } catch (e) { setError(errorMessage(e)); }
  };
  return (
    <Panel title="Build a synthetic training set" subtitle="Generate a balanced benign + malignant batch for classifier regimes C3 (classical, B) and C4 (quantum, C)" icon={Database}>
      <div className="grid gap-4 lg:grid-cols-[1fr_1fr_1fr_auto] lg:items-end">
        <Field label="Pipeline">
          <select className="select" value={ablation} onChange={(e) => setAblation(e.target.value)}>
            {ABLATIONS.map((a) => <option key={a.id} value={a.id}>{a.label}</option>)}
          </select>
        </Field>
        <Field label={`Images per class: ${perClass}`}>
          <input type="range" min={10} max={1000} step={10} value={perClass} onChange={(e) => setPerClass(Number(e.target.value))} />
        </Field>
        <Field label="DDIM steps" hint="Fewer steps = faster, slightly lower fidelity">
          <input className="input mono" type="number" min={10} max={250} value={steps} onChange={(e) => setSteps(Number(e.target.value))} />
        </Field>
        <button className="btn btn-primary" onClick={start} disabled={!readyBoth && !!status}><Layers size={15} /> Generate {perClass * 2} images</button>
      </div>
      <div className="mt-4 flex flex-wrap items-center gap-2 text-xs text-[var(--color-text-dim)]">
        Currently saved for {ablation}: <ClassChip name="benign" /> <span className="mono">{counts.benign}</span> <ClassChip name="malignant" /> <span className="mono">{counts.malignant}</span>
        {!readyBoth && status && <span className="chip chip-warn">needs trained benign + malignant checkpoints</span>}
      </div>
      {error && <Callout tone="error" className="mt-4">{error}</Callout>}
      {job && <div className="mt-4"><JobCard job={job} /></div>}
    </Panel>
  );
}

function Gallery({ version, onChanged }) {
  const navigate = useNavigate();
  const [ablation, setAblation] = useState('C');
  const [cls, setCls] = useState('');
  const [data, setData] = useState(null);
  const [limit, setLimit] = useState(48);
  const [error, setError] = useState(null);
  const [check, setCheck] = useState(null);
  const [checking, setChecking] = useState(false);

  const load = useCallback(() => {
    listGenerated({ ablation, class: cls || undefined, limit })
      .then(({ data: d }) => { setData(d); setError(null); })
      .catch((e) => setError(errorMessage(e)));
  }, [ablation, cls, limit]);
  useEffect(load, [load, version]);

  const remove = async (img) => {
    await deleteGenerated(img.ablation, img.class, img.name).catch((e) => setError(errorMessage(e)));
    load(); onChanged();
  };
  const clearAll = async () => {
    if (!window.confirm(`Delete every saved ${cls || 'benign and malignant'} image for ablation ${ablation}? This cannot be undone.`)) return;
    await clearGenerated(ablation, cls || undefined).catch((e) => setError(errorMessage(e)));
    load(); onChanged();
  };
  const runCheck = async () => {
    setChecking(true); setCheck(null);
    try { const { data: d } = await classifyGeneratedBatch({ ablation, limit: 64 }); setCheck(d); }
    catch (e) { setError(errorMessage(e)); } finally { setChecking(false); }
  };
  const predictions = useMemo(() => Object.fromEntries((check?.rows || []).map((r) => [r.url, r])), [check]);
  const counts = data?.counts?.[ablation];

  return (
    <Panel
      title="Synthetic gallery"
      subtitle={counts ? `${counts.benign} benign · ${counts.malignant} malignant saved for ${ablation}` : 'Saved synthetic images'}
      icon={Sparkles}
      actions={<>
        <button className="btn btn-ghost btn-sm" onClick={load}><RefreshCw size={13} /></button>
        <button className="btn btn-ghost btn-sm" onClick={runCheck} disabled={checking || !data?.total}>{checking ? <Loader2 size={13} className="animate-spin" /> : <CheckCircle2 size={13} />} Label check</button>
        <button className="btn btn-danger btn-sm" onClick={clearAll} disabled={!data?.total}><Trash2 size={13} /> Clear</button>
      </>}
    >
      <div className="mb-4 flex flex-wrap gap-3">
        <Segmented value={ablation} onChange={(v) => { setAblation(v); setCheck(null); }} options={ABLATIONS.map((a) => ({ value: a.id, label: a.short }))} />
        <Segmented value={cls} onChange={setCls} options={[{ value: '', label: 'Both' }, { value: 'benign', label: 'Benign' }, { value: 'malignant', label: 'Malignant' }]} />
      </div>
      {error && <Callout tone="error" className="mb-4">{error}</Callout>}
      {check && (
        <Callout tone={check.agreement >= 0.7 ? 'ok' : 'warn'} className="mb-4" title={`Classifier ${check.regime} agrees with the generated label on ${pct(check.agreement)} of ${check.rows.length} images`}>
          Benign {check.per_class.benign.agree}/{check.per_class.benign.total} · malignant {check.per_class.malignant.agree}/{check.per_class.malignant.total}. {check.note}
        </Callout>
      )}
      {data && data.images.length === 0 && <EmptyState icon={Sparkles} title="Nothing saved for this pipeline yet">Use the sampler or the batch builder above.</EmptyState>}
      <div className="grid grid-cols-3 gap-2.5 sm:grid-cols-5 lg:grid-cols-8 2xl:grid-cols-10">
        {data?.images.map((img) => {
          const p = predictions[img.url];
          return (
            <div key={img.url} className="img-tile aspect-square" title={`${img.class} · ${img.name}`}>
              <img src={img.url} alt={`Synthetic ${img.class}`} className="pixelated" loading="lazy" />
              <span className={`absolute left-1.5 top-1.5 h-2 w-2 rounded-full ${img.class === 'malignant' ? 'bg-rose-400' : 'bg-emerald-400'}`} />
              {p && <span className={`absolute right-1 top-1 rounded-md px-1 text-[9px] font-bold ${p.agree ? 'bg-emerald-500/80' : 'bg-rose-500/80'} text-white`}>{p.predicted[0]} {Math.round(p.confidence * 100)}</span>}
              <div className="tile-actions">
                <button className="btn btn-ghost btn-sm !px-1.5" title="Classify" onClick={() => navigate('/classify', { state: { path: img.path, preview: img.url, label: img.class } })}><ScanSearch size={11} /></button>
                <button className="btn btn-ghost btn-sm !px-1.5" title="Grad-CAM" onClick={() => navigate('/explain', { state: { path: img.path, preview: img.url, label: img.class } })}><Brain size={11} /></button>
                <button className="btn btn-danger btn-sm !px-1.5" title="Delete" onClick={() => remove(img)}><Trash2 size={11} /></button>
              </div>
            </div>
          );
        })}
      </div>
      {data && data.total > data.images.length && (
        <div className="mt-4 text-center"><button className="btn btn-ghost btn-sm" onClick={() => setLimit((l) => l + 48)}>Show more ({data.total - data.images.length} remaining)</button></div>
      )}
    </Panel>
  );
}
