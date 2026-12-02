import { useEffect, useState } from 'react';
import { useTheme } from '../context/Theme';
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Atom, Dumbbell, Film, Layers, Play, ScanSearch, Sparkles } from 'lucide-react';
import { Callout, ClassChip, Field, JobCard, PageHeader, Panel, Segmented } from '../components/ui';
import { errorMessage, getTrainingHistory, getTrainingSamples, trainClassifier, trainDiffusion, trainGAN } from '../services/api';
import { useAppState } from '../context/AppState';

const COLORS = ['#a78bfa', '#22d3ee', '#f472b6', '#34d399', '#fbbf24', '#60a5fa', '#fb7185'];

function CheckpointLine({ label, ckpt }) {
  if (!ckpt) return null;
  return (
    <div className="flex items-center justify-between gap-3 py-1.5 text-xs">
      <span className="text-[var(--color-text-dim)]">{label}</span>
      {ckpt.ready
        ? <span className="chip chip-ok">{ckpt.epochs_completed ? `${ckpt.epochs_completed} epochs` : 'ready'}{ckpt.loss !== undefined ? ` · loss ${ckpt.loss.toFixed(4)}` : ''}{ckpt.val_accuracy !== undefined ? ` · val acc ${(ckpt.val_accuracy * 100).toFixed(1)}%` : ''}</span>
        : <span className="chip">not trained</span>}
    </div>
  );
}

function useStarter(trackJob) {
  const [job, setJob] = useState(null);
  const [error, setError] = useState(null);
  const start = async (fn, body) => {
    setError(null);
    try { const { data } = await fn(body); trackJob(data.job); setJob(data.job); } catch (e) { setError(errorMessage(e)); }
  };
  return { job, error, start };
}

export default function TrainingPage() {
  const { c } = useTheme();
  const { status, trackJob, version, jobs } = useAppState();
  const [history, setHistory] = useState([]);
  const [metric, setMetric] = useState('diffusion');

  const diff = useStarter(trackJob);
  const gan = useStarter(trackJob);
  const cls = useStarter(trackJob);
  const [diffMode, setDiffMode] = useState('quantum');
  const [diffEpochs, setDiffEpochs] = useState(5);
  const [ganMode, setGanMode] = useState('quantum');
  const [ganClass, setGanClass] = useState('benign');
  const [ganEpochs, setGanEpochs] = useState(20);
  const [regime, setRegime] = useState('C1');
  const [clsEpochs, setClsEpochs] = useState(5);
  const [maxSynth, setMaxSynth] = useState('');

  useEffect(() => { getTrainingHistory().then(({ data }) => setHistory(data.runs)).catch(() => {}); }, [version]);

  const synth = status?.synthetic_counts || {};
  const regimeSynthetic = { C1: null, C3: 'B', C4: 'C' }[regime];
  const synthCounts = regimeSynthetic ? synth[regimeSynthetic] || { benign: 0, malignant: 0 } : null;

  const metricKey = { diffusion: 'diffusion_loss', gan: 'gan_g_loss', classifier: 'classifier_val_acc' }[metric];
  const runs = history.filter((r) => r.series?.[metricKey]?.length);
  const maxLen = Math.max(0, ...runs.map((r) => Math.max(...r.series[metricKey].map((p) => p.step + 1))));
  const chartData = Array.from({ length: maxLen }, (_, i) => {
    const row = { epoch: i + 1 };
    runs.forEach((r) => { const p = r.series[metricKey].find((x) => x.step === i); if (p) row[r.id] = p.value; });
    return row;
  });
  const lastJobs = jobs.filter((j) => j.kind.startsWith('train')).slice(0, 4);

  return (
    <div className="fade-in space-y-6">
      <PageHeader
        eyebrow="Model training"
        title="Train diffusion, GAN and classifiers"
        description="Every run uses train-split patients only, saves checkpoints under checkpoints/, and runs as a background job you can watch or stop. Jobs share the GPU one at a time; extra jobs queue automatically."
      />
      <Callout tone="info">
        Training resumes from the latest checkpoint where possible. On the 4 GB RTX 3050 one diffusion epoch over the 5,310 cached training images takes about 35 seconds (120 epochs ≈ 70 min); a GAN epoch a few seconds; a classifier epoch roughly 2–4 minutes.
      </Callout>

      <div className="grid gap-6 xl:grid-cols-3">
        <Panel title="Diffusion model" subtitle="Class-conditional DDPM (64 × 64)" icon={Atom}>
          <CheckpointLine label="Quantum conditioning" ckpt={status?.diffusion?.quantum} />
          <CheckpointLine label="Classical conditioning" ckpt={status?.diffusion?.classical} />
          <div className="divider my-4" />
          <div className="space-y-4">
            <Field label="Conditioning"><Segmented value={diffMode} onChange={setDiffMode} options={[{ value: 'quantum', label: 'Quantum PQC' }, { value: 'classical', label: 'Classical MLP' }]} /></Field>
            <Field label="Additional epochs" hint="Continues from latest.pt if it exists"><input className="input mono" type="number" min={1} max={500} value={diffEpochs} onChange={(e) => setDiffEpochs(Number(e.target.value))} /></Field>
            <button className="btn btn-primary w-full" onClick={() => diff.start(trainDiffusion, { conditioning: diffMode, epochs: diffEpochs, resume: true })}><Play size={14} /> Train diffusion</button>
            {diff.error && <Callout tone="error">{diff.error}</Callout>}
            {diff.job && <JobCard job={diff.job} />}
          </div>
        </Panel>

        <Panel title="GAN refiner" subtitle="Class-specific residual PatchGAN" icon={Sparkles}>
          {['quantum', 'classical', 'gan_only'].map((m) => (
            <div key={m} className="flex items-center justify-between py-1 text-xs">
              <span className="text-[var(--color-text-dim)]">{m === 'gan_only' ? 'GAN only (A)' : `${m} (${m === 'quantum' ? 'C' : 'B'})`}</span>
              <span className="flex gap-1">
                {['benign', 'malignant'].map((c) => <span key={c} className={`chip ${status?.gan?.[m]?.[c]?.ready ? 'chip-ok' : ''}`}>{c[0].toUpperCase()}{status?.gan?.[m]?.[c]?.ready ? ' ✓' : ' –'}</span>)}
              </span>
            </div>
          ))}
          <div className="divider my-4" />
          <div className="space-y-4">
            <Field label="Mode"><Segmented value={ganMode} onChange={setGanMode} options={[{ value: 'quantum', label: 'Quantum' }, { value: 'classical', label: 'Classical' }, { value: 'gan_only', label: 'GAN only' }]} /></Field>
            <Field label="Class"><Segmented value={ganClass} onChange={setGanClass} options={[{ value: 'benign', label: 'Benign' }, { value: 'malignant', label: 'Malignant' }]} /></Field>
            <Field label="Epochs" hint="A pool of diffusion samples is drawn once, then each epoch takes seconds"><input className="input mono" type="number" min={1} max={500} value={ganEpochs} onChange={(e) => setGanEpochs(Number(e.target.value))} /></Field>
            <button className="btn btn-primary w-full" onClick={() => gan.start(trainGAN, { mode: ganMode, class_name: ganClass, epochs: ganEpochs })}><Play size={14} /> Train GAN</button>
            {gan.error && <Callout tone="error">{gan.error}</Callout>}
            {gan.job && <JobCard job={gan.job} />}
          </div>
        </Panel>

        <Panel title="Classifier" subtitle="EfficientNet-B0 · 224 × 224" icon={ScanSearch}>
          <CheckpointLine label="C1 · real only" ckpt={status?.classifiers?.C1} />
          <CheckpointLine label="C3 · real + classical synthetic" ckpt={status?.classifiers?.C3} />
          <CheckpointLine label="C4 · real + quantum synthetic" ckpt={status?.classifiers?.C4} />
          <div className="divider my-4" />
          <div className="space-y-4">
            <Field label="Regime"><Segmented value={regime} onChange={setRegime} options={[{ value: 'C1', label: 'C1 real' }, { value: 'C3', label: 'C3 +B' }, { value: 'C4', label: 'C4 +C' }]} /></Field>
            {synthCounts && (
              <div className="flex flex-wrap items-center gap-2 text-xs text-[var(--color-text-dim)]">
                Synthetic {regimeSynthetic}: <ClassChip name="benign" /><span className="mono">{synthCounts.benign}</span><ClassChip name="malignant" /><span className="mono">{synthCounts.malignant}</span>
              </div>
            )}
            {synthCounts && (!synthCounts.benign || !synthCounts.malignant) && (
              <Callout tone="warn">Generate a synthetic set for ablation {regimeSynthetic} first (Generate → Build a synthetic training set).</Callout>
            )}
            <div className="grid grid-cols-2 gap-3">
              <Field label="Epochs"><input className="input mono" type="number" min={1} max={100} value={clsEpochs} onChange={(e) => setClsEpochs(Number(e.target.value))} /></Field>
              <Field label="Max synthetic / class"><input className="input mono" placeholder="all" disabled={!synthCounts} value={maxSynth} onChange={(e) => setMaxSynth(e.target.value.replace(/[^0-9]/g, ''))} /></Field>
            </div>
            <button className="btn btn-primary w-full" onClick={() => cls.start(trainClassifier, { regime, epochs: clsEpochs, max_synthetic_per_class: maxSynth ? Number(maxSynth) : null, evaluate_test: true })}><Play size={14} /> Train {regime}</button>
            <p className="text-[11px] text-[var(--color-text-faint)]">Synthetic images are added to the training split only. Validation and test always use real patients, so C1 vs C4 is a fair comparison.</p>
            {cls.error && <Callout tone="error">{cls.error}</Callout>}
            {cls.job && <JobCard job={cls.job} />}
          </div>
        </Panel>
      </div>

      <Panel
        title="Training curves"
        subtitle="Per-epoch values recorded by the experiment logger (results/logs)"
        icon={Dumbbell}
        actions={<Segmented value={metric} onChange={setMetric} options={[{ value: 'diffusion', label: 'Diffusion loss' }, { value: 'gan', label: 'GAN G-loss' }, { value: 'classifier', label: 'Classifier val acc' }]} />}
      >
        {chartData.length === 0 ? (
          <p className="py-10 text-center text-sm text-[var(--color-text-faint)]">No recorded runs for this metric yet.</p>
        ) : (
          <div className="h-72">
            <ResponsiveContainer>
              <LineChart data={chartData}>
                <CartesianGrid stroke={c.grid} />
                <XAxis dataKey="epoch" stroke={c.axis} fontSize={12} tickLine={false} />
                <YAxis stroke={c.axis} fontSize={12} tickLine={false} domain={['auto', 'auto']} />
                <Tooltip contentStyle={c.tooltip} formatter={(v) => Number(v).toFixed(4)} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                {runs.map((r, i) => <Line key={r.id} type="monotone" dataKey={r.id} stroke={COLORS[i % COLORS.length]} dot={false} strokeWidth={2} connectNulls />)}
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}
      </Panel>

      <SampleTimeline version={version} />

      {lastJobs.length > 0 && (
        <Panel title="Recent training jobs" icon={Layers}>
          <div className="grid gap-3 lg:grid-cols-2">{lastJobs.map((j) => <JobCard key={j.id} job={j} />)}</div>
        </Panel>
      )}
    </div>
  );
}

function SampleTimeline({ version }) {
  const [runs, setRuns] = useState([]);
  const [run, setRun] = useState(null);
  const [index, setIndex] = useState(0);
  useEffect(() => {
    getTrainingSamples().then(({ data }) => {
      setRuns(data.runs);
      setRun((current) => current || data.runs[0]?.id || null);
    }).catch(() => {});
  }, [version]);
  const selected = runs.find((r) => r.id === run);
  const grids = selected?.grids || [];
  useEffect(() => { setIndex(Math.max(0, grids.length - 1)); }, [run, grids.length]);
  if (!runs.length) return null;
  const grid = grids[Math.min(index, grids.length - 1)];
  return (
    <Panel title="Sample timeline" subtitle="Fixed-seed samples saved during training — top row benign, bottom row malignant" icon={Film}
      actions={<select className="select !w-auto" value={run || ''} onChange={(e) => setRun(e.target.value)}>{runs.map((r) => <option key={r.id} value={r.id}>{r.id}</option>)}</select>}>
      {grid && (
        <>
          <div className="img-tile"><img src={`${grid.url}?v=${version}`} alt={grid.name} className="pixelated" /></div>
          {grids.length > 1 && (
            <div className="mt-4 flex items-center gap-4">
              <span className="mono w-24 text-xs text-strong">{grid.name.replace('_', ' ')}</span>
              <input type="range" min={0} max={grids.length - 1} value={index} onChange={(e) => setIndex(Number(e.target.value))} />
            </div>
          )}
        </>
      )}
    </Panel>
  );
}
