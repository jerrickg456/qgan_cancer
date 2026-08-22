import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Activity, ArrowRight, Atom, BarChart3, Brain, Cpu,
  Database, FlaskConical, Gauge, Image, Microscope, Search, ShieldCheck,
  Sparkles, TriangleAlert, Workflow, Zap,
} from 'lucide-react';
import { getHealth, getTrainingStatus } from '../services/api';

const PIPELINE_STEPS = [
  { icon: Database, label: 'BreakHis', detail: 'Patient-level source data', color: '#3457d5' },
  { icon: Image, label: 'Preprocess', detail: 'Resize and augmentation', color: '#087e8b' },
  { icon: Atom, label: 'PQC condition', detail: '4-qubit PennyLane circuit', color: '#635bce' },
  { icon: Zap, label: 'DDPM', detail: 'Quantum-conditioned denoising', color: '#3457d5' },
  { icon: Sparkles, label: 'GAN refine', detail: 'PatchGAN texture refinement', color: '#168565' },
  { icon: Search, label: 'Classify', detail: 'EfficientNet-B0 regimes', color: '#c4455d' },
  { icon: Brain, label: 'Explain', detail: 'Grad-CAM attribution', color: '#635bce' },
  { icon: BarChart3, label: 'Evaluate', detail: 'FID, KID and leakage checks', color: '#b66b09' },
];

const WORKFLOWS = [
  { to: '/dataset', icon: Database, label: 'Inspect dataset', detail: 'Verify class balance and patient-safe splits' },
  { to: '/generate', icon: Sparkles, label: 'Generate samples', detail: 'Run quantum or classical conditioning' },
  { to: '/evaluation', icon: BarChart3, label: 'Review evidence', detail: 'Compare quality, realism and memorization' },
];

function MetricCard({ icon: Icon, label, value, detail, tone = 'blue' }) {
  const tones = {
    blue: { fg: '#2949bd', bg: '#f1f4ff', border: '#dfe5fa' },
    teal: { fg: '#087e8b', bg: '#edf9fa', border: '#d4ebed' },
    violet: { fg: '#574ebc', bg: '#f4f2fc', border: '#e3dff7' },
    green: { fg: '#168565', bg: '#eef8f4', border: '#d5ebe3' },
  };
  const color = tones[tone] || tones.blue;

  return (
    <div className="glass-card p-5 animate-fade-in">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-[11px] font-medium uppercase tracking-[0.08em] text-text-muted">{label}</p>
          <p className="mt-2 text-2xl font-semibold tracking-[-0.035em] text-text-primary">{value}</p>
          <p className="mt-1 text-[11px] text-text-muted">{detail}</p>
        </div>
        <div className="grid h-9 w-9 shrink-0 place-items-center rounded-lg border" style={{ color: color.fg, background: color.bg, borderColor: color.border }}>
          <Icon size={17} strokeWidth={1.8} />
        </div>
      </div>
    </div>
  );
}

function PipelineMap() {
  return (
    <section className="glass-card overflow-hidden">
      <div className="flex flex-col gap-2 border-b border-border px-5 py-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="flex items-center gap-2 text-sm font-semibold text-text-primary"><Workflow size={16} className="text-accent-blue" />Research pipeline</div>
          <p className="mt-1 text-[11px] text-text-muted">Data lineage from source images to quantitative validation</p>
        </div>
        <span className="w-fit rounded-md bg-navy-800 px-2.5 py-1 font-mono text-[9px] uppercase tracking-[0.08em] text-text-secondary">8 controlled stages</span>
      </div>

      <div className="grid grid-cols-1 divide-y divide-border sm:grid-cols-2 sm:divide-x sm:divide-y-0 lg:grid-cols-4">
        {PIPELINE_STEPS.map((step, index) => {
          const Icon = step.icon;
          return (
            <div key={step.label} className={`relative min-h-[126px] p-4 ${(index > 3) ? 'border-t border-border' : ''}`}>
              <div className="mb-5 flex items-center justify-between">
                <span className="font-mono text-[9px] text-text-muted">{String(index + 1).padStart(2, '0')}</span>
                <Icon size={16} strokeWidth={1.8} style={{ color: step.color }} />
              </div>
              <p className="text-[13px] font-semibold text-text-primary">{step.label}</p>
              <p className="mt-1 text-[10px] leading-relaxed text-text-muted">{step.detail}</p>
            </div>
          );
        })}
      </div>
    </section>
  );
}

function TrainingRow({ label, data }) {
  const running = Boolean(data?.running);
  const progress = Math.min(Number(data?.progress || 0), 100);
  return (
    <div className="border-b border-border px-5 py-4 last:border-b-0">
      <div className="flex items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <span className={`h-2 w-2 rounded-full ${running ? 'bg-accent-blue animate-pulse' : 'bg-slate-300'}`} />
          <div>
            <p className="text-[12px] font-semibold capitalize text-text-primary">{label}</p>
            <p className="mt-0.5 text-[10px] text-text-muted">
              {running ? `Epoch ${data.epoch || 0} of ${data.total_epochs || 0}` : data?.error ? 'Action required' : 'Ready when training is started'}
            </p>
          </div>
        </div>
        <span className={`status-badge ${running ? 'status-training' : data?.error ? 'status-offline' : 'status-online'}`}>
          {running ? `${Math.round(progress)}%` : data?.error ? 'Error' : 'Idle'}
        </span>
      </div>
      {running && (
        <div className="mt-3 h-1.5 overflow-hidden rounded-full bg-navy-800">
          <div className="h-full rounded-full bg-accent-blue transition-all duration-500" style={{ width: `${progress}%` }} />
        </div>
      )}
    </div>
  );
}

export default function Dashboard() {
  const [health, setHealth] = useState(null);
  const [training, setTraining] = useState({});
  const [error, setError] = useState(null);

  useEffect(() => {
    let mounted = true;
    const loadHealth = () => getHealth()
      .then((response) => { if (mounted) { setHealth(response.data); setError(null); } })
      .catch(() => { if (mounted) setError('The FastAPI service is not responding on port 8000.'); });
    const loadTraining = () => getTrainingStatus()
      .then((response) => { if (mounted) setTraining(response.data); })
      .catch(() => {});

    loadHealth();
    loadTraining();
    const interval = window.setInterval(loadTraining, 3000);
    return () => { mounted = false; window.clearInterval(interval); };
  }, []);

  const gpu = health?.gpu_info || {};
  const config = health?.config_summary || {};
  const computeName = gpu.cuda_available ? (gpu.gpu_name?.replace('NVIDIA GeForce ', '') || 'CUDA GPU') : 'CPU';
  const trainingEntries = Object.entries(training);

  return (
    <div className="space-y-6">
      <header className="animate-fade-in">
        <div className="mb-3 flex flex-wrap items-center gap-2">
          <span className="rounded-md border border-border bg-white px-2.5 py-1 text-[10px] font-semibold uppercase tracking-[0.1em] text-text-secondary">Research operations</span>
          <span className={`status-badge ${health ? 'status-online' : 'status-offline'}`}>{health ? 'Backend connected' : 'Backend unavailable'}</span>
        </div>
        <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
          <div className="max-w-3xl">
            <h1 className="text-3xl font-semibold tracking-[-0.045em] text-text-primary sm:text-[34px]">QDiff-GAN control center</h1>
            <p className="mt-2 max-w-2xl text-sm leading-6 text-text-secondary">
              Operate the quantum-conditioned diffusion and GAN pipeline for synthetic breast histopathology research, classification, and evidence-based evaluation.
            </p>
          </div>
          <Link to="/dataset" className="btn-primary inline-flex w-fit items-center gap-2">Open dataset workspace <ArrowRight size={15} /></Link>
        </div>
      </header>

      {error && (
        <div className="flex items-center gap-3 rounded-xl border border-[#efd7dc] bg-[#fff7f8] p-4 text-[#a83c50] animate-fade-in">
          <TriangleAlert size={17} /><p className="text-xs font-medium">{error}</p>
        </div>
      )}

      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard icon={Activity} label="API status" value={health ? 'Healthy' : 'Offline'} detail={health?.project || 'QDiff-GAN backend'} tone="green" />
        <MetricCard icon={Cpu} label="Compute" value={computeName} detail={gpu.vram_total_gb ? `${gpu.vram_total_gb} GB total VRAM` : 'Classical execution device'} tone="violet" />
        <MetricCard icon={Atom} label="Quantum layer" value={`${config.num_qubits || 4} qubits`} detail="PennyLane default.qubit" tone="teal" />
        <MetricCard icon={Gauge} label="Diffusion setup" value={`${config.diffusion_timesteps || 1000} steps`} detail={`${config.image_size || 64} × ${config.image_size || 64} training resolution`} tone="blue" />
      </section>

      <PipelineMap />

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-[1.1fr_.9fr]">
        <section className="glass-card overflow-hidden">
          <div className="flex items-center justify-between border-b border-border px-5 py-4">
            <div>
              <h2 className="text-sm font-semibold text-text-primary">Training monitor</h2>
              <p className="mt-1 text-[11px] text-text-muted">Live state reported by the backend every three seconds</p>
            </div>
            <Activity size={17} className="text-text-muted" />
          </div>
          <div>
            {(trainingEntries.length ? trainingEntries : [['diffusion', {}], ['gan', {}], ['classifier', {}]]).map(([name, data]) => (
              <TrainingRow key={name} label={name} data={data} />
            ))}
          </div>
        </section>

        <section className="glass-card overflow-hidden">
          <div className="border-b border-border px-5 py-4">
            <h2 className="text-sm font-semibold text-text-primary">Backend profile</h2>
            <p className="mt-1 text-[11px] text-text-muted">Active configuration exposed by the health endpoint</p>
          </div>
          <dl className="divide-y divide-border px-5">
            {[
              ['Project', health?.project || 'QDiff-GAN'],
              ['Image resolution', `${config.image_size || 64} × ${config.image_size || 64} px`],
              ['Quantum qubits', config.num_qubits || 4],
              ['Diffusion timesteps', config.diffusion_timesteps || 1000],
              ['Mixed precision', config.mixed_precision ? 'Enabled' : 'Disabled'],
              ['Execution device', gpu.cuda_available ? 'CUDA' : 'CPU'],
            ].map(([label, value]) => (
              <div key={label} className="flex items-center justify-between gap-4 py-3 text-[11px]">
                <dt className="text-text-muted">{label}</dt><dd className="font-mono font-medium text-text-primary">{String(value)}</dd>
              </div>
            ))}
          </dl>
        </section>
      </div>

      <section>
        <div className="mb-3 flex items-end justify-between">
          <div><h2 className="text-sm font-semibold text-text-primary">Continue the workflow</h2><p className="mt-1 text-[11px] text-text-muted">Move through the pipeline using backend-backed workspaces</p></div>
        </div>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          {WORKFLOWS.map(({ to, icon: Icon, label, detail }) => (
            <Link key={to} to={to} className="glass-card group flex items-center gap-4 p-4">
              <div className="grid h-10 w-10 shrink-0 place-items-center rounded-lg border border-border bg-navy-900 text-accent-blue"><Icon size={17} /></div>
              <div className="min-w-0"><p className="text-[12px] font-semibold text-text-primary">{label}</p><p className="mt-1 truncate text-[10px] text-text-muted">{detail}</p></div>
              <ArrowRight size={15} className="ml-auto shrink-0 text-text-muted transition-transform group-hover:translate-x-0.5 group-hover:text-accent-blue" />
            </Link>
          ))}
        </div>
      </section>

      <section className="grid grid-cols-1 gap-4 md:grid-cols-3">
        {[
          { icon: ShieldCheck, title: 'Patient-safe splitting', text: 'Train, validation, and test partitions are created by patient ID to reduce leakage.' },
          { icon: FlaskConical, title: 'Controlled ablations', text: 'Quantum, classical, and unconditional modes are evaluated through explicit experiment regimes.' },
          { icon: Microscope, title: 'Research boundaries', text: 'Outputs are synthetic research artifacts and are not intended for clinical diagnosis.' },
        ].map(({ icon: Icon, title, text }) => (
          <div key={title} className="rounded-xl border border-border bg-white/80 p-4">
            <div className="mb-3 flex items-center gap-2"><Icon size={14} className="text-accent-emerald" /><h3 className="text-[11px] font-semibold text-text-primary">{title}</h3></div>
            <p className="text-[10px] leading-5 text-text-muted">{text}</p>
          </div>
        ))}
      </section>
    </div>
  );
}
