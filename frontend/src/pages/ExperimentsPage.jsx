import { useEffect, useState } from 'react';
import { AlertTriangle, CheckCircle2, Clock3, FlaskConical, Loader2, TerminalSquare } from 'lucide-react';
import { getExperiments } from '../services/api';

const DEFAULT_ABLATIONS = {
  A: { name: 'GAN only', quantum: false, diffusion: false, gan: true },
  B: { name: 'Classical diffusion + GAN', quantum: false, diffusion: true, gan: true },
  C: { name: 'Quantum diffusion + GAN', quantum: true, diffusion: true, gan: true },
};

const DEFAULT_CLASSIFIERS = {
  C1: { name: 'Real only', use_synthetic: false },
  C3: { name: 'Real + Classical Synthetic', use_synthetic: true, quantum_synthetic: false },
  C4: { name: 'Real + Quantum Synthetic', use_synthetic: true, quantum_synthetic: true },
};

const COMMANDS = {
  A: 'python scripts/run_experiment.py gan-only --dry-run',
  B: 'python scripts/run_experiment.py classical --dry-run',
  C: 'python scripts/run_experiment.py quantum --dry-run',
};

function Flag({ label, enabled }) {
  return (
    <span className={`rounded-md border px-2 py-1 text-[9px] font-semibold ${enabled ? 'border-[#dce4fa] bg-[#f2f5ff] text-[#2949bd]' : 'border-border bg-navy-900 text-text-muted'}`}>
      {label} · {enabled ? 'on' : 'off'}
    </span>
  );
}

function Value({ value, percent = false, digits = 3 }) {
  if (value == null) return <span className="text-text-muted">—</span>;
  if (typeof value === 'number') return <span>{percent ? `${(value * 100).toFixed(1)}%` : value.toFixed(digits)}</span>;
  return <span>{String(value)}</span>;
}

function ResultStatus({ status }) {
  const completed = String(status).toLowerCase() === 'completed';
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-[9px] font-semibold ${completed ? 'border-[#cfe6dc] bg-[#f1f9f5] text-[#168565]' : 'border-border bg-navy-900 text-text-muted'}`}>
      {completed ? <CheckCircle2 size={11} /> : <Clock3 size={11} />}{status || 'Not yet run'}
    </span>
  );
}

export default function ExperimentsPage() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    getExperiments()
      .then((response) => { setData(response.data); setLoading(false); })
      .catch(() => { setError('Experiment registry could not be loaded from the backend.'); setLoading(false); });
  }, []);

  if (loading) return <div className="flex h-64 items-center justify-center"><Loader2 size={28} className="animate-spin text-accent-blue" /></div>;

  const ablations = data?.ablation_configs || DEFAULT_ABLATIONS;
  const classifiers = data?.classifier_configs || DEFAULT_CLASSIFIERS;
  const ablationRows = data?.ablation_table?.rows || [];
  const classifierRows = data?.classifier_comparison?.rows || [];

  return (
    <div className="space-y-6">
      <header className="animate-fade-in">
        <span className="mb-3 inline-flex rounded-md border border-border bg-white px-2.5 py-1 text-[10px] font-semibold uppercase tracking-[0.1em] text-text-secondary">Reproducible studies</span>
        <h1 className="text-3xl font-semibold tracking-[-0.04em] text-text-primary">Experiment registry</h1>
        <p className="mt-2 max-w-2xl text-sm leading-6 text-text-secondary">Compare controlled generator ablations and classifier regimes recorded by the backend experiment manager.</p>
      </header>

      {error && (
        <div className="flex items-center gap-3 rounded-xl border border-[#efd7dc] bg-[#fff7f8] p-4 text-[#a83c50]"><AlertTriangle size={17} /><p className="text-xs font-medium">{error}</p></div>
      )}

      <div className="flex items-start gap-3 rounded-xl border border-[#dce4f5] bg-[#f5f7fc] p-4">
        <TerminalSquare size={18} className="mt-0.5 shrink-0 text-accent-blue" />
        <div>
          <p className="text-xs font-semibold text-text-primary">Experiments are launched explicitly from the terminal</p>
          <p className="mt-1 text-[11px] leading-5 text-text-muted">The API is read-only for long-running studies. Review each pipeline with <span className="font-mono text-text-secondary">--dry-run</span>, then remove that flag when ready.</p>
        </div>
      </div>

      <section>
        <div className="mb-3"><h2 className="text-sm font-semibold text-text-primary">Generator ablations</h2><p className="mt-1 text-[11px] text-text-muted">Configurations A–C defined by the backend</p></div>
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
          {Object.entries(ablations).map(([id, config], index) => (
            <article key={id} className="glass-card overflow-hidden animate-fade-in" style={{ animationDelay: `${index * 60}ms` }}>
              <div className="border-b border-border p-5">
                <div className="flex items-start justify-between gap-3">
                  <div><p className="font-mono text-[10px] font-medium text-accent-blue">ABLATION {id}</p><h3 className="mt-1.5 text-sm font-semibold text-text-primary">{config.name}</h3></div>
                  <FlaskConical size={17} className="text-text-muted" />
                </div>
                <div className="mt-4 flex flex-wrap gap-2"><Flag label="Quantum" enabled={config.quantum} /><Flag label="Diffusion" enabled={config.diffusion} /><Flag label="GAN" enabled={config.gan} /></div>
              </div>
              <div className="bg-navy-950 p-4"><p className="mb-1.5 text-[9px] font-semibold uppercase tracking-[0.08em] text-text-muted">Preview command</p><code className="block overflow-x-auto whitespace-nowrap font-mono text-[10px] text-text-secondary">{COMMANDS[id] || 'python scripts/run_experiment.py --help'}</code></div>
            </article>
          ))}
        </div>
      </section>

      <section className="glass-card overflow-hidden">
        <div className="border-b border-border px-5 py-4"><h2 className="text-sm font-semibold text-text-primary">Ablation evidence</h2><p className="mt-1 text-[11px] text-text-muted">Lower FID and KID indicate closer generated/real feature distributions</p></div>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[720px] text-left text-[11px]">
            <thead className="bg-navy-950 text-[9px] uppercase tracking-[0.07em] text-text-muted"><tr>{['ID', 'Configuration', 'FID ↓', 'KID ↓', 'F1 ↑', 'AUC ↑', 'Status'].map((head) => <th key={head} className="px-5 py-3 font-semibold">{head}</th>)}</tr></thead>
            <tbody className="divide-y divide-border">
              {(ablationRows.length ? ablationRows : Object.entries(ablations).map(([id, config]) => ({ id, name: config.name, status: 'Not yet run' }))).map((row) => (
                <tr key={row.id} className="transition-colors hover:bg-navy-950"><td className="px-5 py-3 font-mono font-medium text-accent-blue">{row.id}</td><td className="px-5 py-3 font-medium text-text-primary">{row.name}</td><td className="px-5 py-3 font-mono"><Value value={row.fid} digits={2} /></td><td className="px-5 py-3 font-mono"><Value value={row.kid} digits={4} /></td><td className="px-5 py-3 font-mono"><Value value={row.f1} percent /></td><td className="px-5 py-3 font-mono"><Value value={row.auc} percent /></td><td className="px-5 py-3"><ResultStatus status={row.status} /></td></tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="grid grid-cols-1 gap-6 xl:grid-cols-[.8fr_1.2fr]">
        <div className="glass-card p-5">
          <div className="mb-4"><h2 className="text-sm font-semibold text-text-primary">Classifier regimes</h2><p className="mt-1 text-[11px] text-text-muted">Run together with the backend classifier experiment pipeline</p></div>
          <div className="space-y-2">
            {Object.entries(classifiers).map(([id, config]) => (
              <div key={id} className="flex items-center gap-3 rounded-lg border border-border bg-navy-950 p-3"><span className="grid h-8 w-8 shrink-0 place-items-center rounded-md bg-white font-mono text-[10px] font-semibold text-accent-blue">{id}</span><div className="min-w-0"><p className="truncate text-[11px] font-semibold text-text-primary">{config.name}</p><p className="mt-0.5 text-[9px] text-text-muted">{config.use_synthetic ? 'Includes synthetic training data' : 'Real BreakHis images only'}</p></div></div>
            ))}
          </div>
          <code className="mt-4 block rounded-lg border border-border bg-white p-3 font-mono text-[10px] text-text-secondary">python scripts/run_experiment.py classifiers --dry-run</code>
        </div>

        <div className="glass-card overflow-hidden">
          <div className="border-b border-border px-5 py-4"><h2 className="text-sm font-semibold text-text-primary">Classifier comparison</h2><p className="mt-1 text-[11px] text-text-muted">Generalization results by training regime</p></div>
          <div className="overflow-x-auto"><table className="w-full min-w-[640px] text-left text-[10px]"><thead className="bg-navy-950 text-[9px] uppercase tracking-[0.06em] text-text-muted"><tr>{['Regime', 'Accuracy', 'Precision', 'Recall', 'F1', 'AUC', 'Status'].map((head) => <th key={head} className="px-4 py-3 font-semibold">{head}</th>)}</tr></thead><tbody className="divide-y divide-border">{(classifierRows.length ? classifierRows : Object.entries(classifiers).map(([id, config]) => ({ id, name: config.name, status: 'Not yet run' }))).map((row) => <tr key={row.id} className="hover:bg-navy-950"><td className="px-4 py-3"><span className="font-mono font-semibold text-accent-blue">{row.id}</span><span className="ml-2 text-text-primary">{row.name}</span></td><td className="px-4 py-3 font-mono"><Value value={row.accuracy} percent /></td><td className="px-4 py-3 font-mono"><Value value={row.precision} percent /></td><td className="px-4 py-3 font-mono"><Value value={row.recall} percent /></td><td className="px-4 py-3 font-mono"><Value value={row.f1} percent /></td><td className="px-4 py-3 font-mono"><Value value={row.auc} percent /></td><td className="px-4 py-3"><ResultStatus status={row.status} /></td></tr>)}</tbody></table></div>
        </div>
      </section>
    </div>
  );
}
