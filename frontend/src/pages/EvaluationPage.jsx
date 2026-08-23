import { useEffect, useState } from 'react';
import { AlertTriangle, Award, Loader2, ShieldCheck, TrendingUp } from 'lucide-react';
import { getEvaluationMetrics } from '../services/api';

function Metric({ label, value, format = 'number', color = '#2949bd' }) {
  let display = '—';
  if (value !== null && value !== undefined) {
    if (format === 'percent') display = `${(Number(value) * 100).toFixed(1)}%`;
    else if (format === 'integer') display = String(value);
    else display = Number(value).toFixed(4);
  }
  return (
    <div className="rounded-xl border border-border bg-navy-800 p-4">
      <p className="text-[10px] font-semibold uppercase tracking-[0.08em] text-text-muted">{label}</p>
      <p className="mt-1.5 text-xl font-semibold" style={{ color }}>{display}</p>
    </div>
  );
}

function ConfusionMatrix({ matrix }) {
  if (!matrix?.length) return null;
  const maximum = Math.max(1, ...matrix.flat());
  return (
    <div className="grid grid-cols-2 gap-2" aria-label="Confusion matrix">
      {matrix.flatMap((row, rowIndex) => row.map((value, columnIndex) => (
        <div
          key={`${rowIndex}-${columnIndex}`}
          className="grid aspect-square place-items-center rounded-lg border border-border text-sm font-semibold text-text-primary"
          style={{ background: `rgba(${rowIndex === columnIndex ? '31, 143, 108' : '182, 71, 90'}, ${0.06 + (value / maximum) * 0.22})` }}
        >
          {value}
        </div>
      )))}
    </div>
  );
}

export default function EvaluationPage() {
  const [report, setReport] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    getEvaluationMetrics()
      .then(({ data }) => setReport(data))
      .catch((requestError) => setError(
        requestError.response?.data?.detail || 'No measured evaluation report is available yet.'
      ))
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <div className="flex h-64 items-center justify-center"><Loader2 size={28} className="animate-spin text-accent-blue" /></div>;

  const generationRows = Object.entries(report?.generation || {});
  const classifierRows = Object.entries(report?.classifier || {});

  return (
    <div className="space-y-6">
      <header className="animate-fade-in">
        <span className="mb-3 inline-flex rounded-md border border-border bg-white px-2.5 py-1 text-[10px] font-semibold uppercase tracking-[0.1em] text-text-secondary">Measured evidence only</span>
        <h1 className="text-3xl font-semibold tracking-[-0.04em] text-text-primary">Evaluation report</h1>
        <p className="mt-2 max-w-2xl text-sm leading-6 text-text-secondary">Generation quality, memorization diagnostics, and held-out classifier validation from the reproducible backend pipeline.</p>
      </header>

      {error && (
        <div className="glass-card p-8 text-center animate-fade-in">
          <AlertTriangle size={30} className="mx-auto mb-3 text-accent-amber" />
          <p className="text-sm font-medium text-text-primary">Evaluation is not ready</p>
          <p className="mx-auto mt-2 max-w-xl text-xs leading-5 text-text-muted">{error}</p>
          <code className="mt-4 inline-block rounded-lg border border-border bg-navy-950 px-3 py-2 font-mono text-[10px] text-text-secondary">python scripts/evaluate.py --ablations C</code>
        </div>
      )}

      {report && (
        <>
          <div className="flex flex-wrap items-center gap-x-6 gap-y-2 rounded-xl border border-[#dce4f5] bg-[#f5f7fc] px-4 py-3 text-[10px] text-text-muted">
            <span><strong className="text-text-secondary">Dataset:</strong> {report.dataset}</span>
            <span><strong className="text-text-secondary">Created:</strong> {new Date(report.created_at).toLocaleString()}</span>
            <span><strong className="text-text-secondary">Commit:</strong> <span className="font-mono">{report.git_commit?.slice(0, 8)}</span></span>
          </div>

          <section className="space-y-3">
            <div><h2 className="flex items-center gap-2 text-sm font-semibold text-text-primary"><TrendingUp size={17} className="text-accent-blue" /> Generator ablations</h2><p className="mt-1 text-[11px] text-text-muted">FID and KID are comparable only when evaluated with the same preprocessing and sample size.</p></div>
            {generationRows.length ? generationRows.map(([ablation, metrics]) => (
              <article key={ablation} className="glass-card p-5 animate-fade-in">
                <div className="mb-4 flex items-center justify-between"><div><p className="font-mono text-[10px] font-semibold text-accent-blue">ABLATION {ablation}</p><p className="mt-1 text-xs text-text-muted">{metrics.preprocessing}</p></div><Award size={18} className="text-text-muted" /></div>
                <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
                  <Metric label="FID ↓" value={metrics.fid} />
                  <Metric label="KID mean ↓" value={metrics.kid_mean} color="#6d4bc3" />
                  <Metric label="Generated samples" value={metrics.generated_samples} format="integer" color="#168565" />
                  <Metric label="Near duplicates" value={metrics.memorization?.flagged_near_duplicates} format="integer" color="#a95722" />
                </div>
                {metrics.sample_size_caveat && <p className="mt-4 text-[10px] leading-5 text-text-muted">{metrics.sample_size_caveat}</p>}
              </article>
            )) : <p className="text-xs text-text-muted">No generator ablation metrics were recorded.</p>}
          </section>

          <section className="space-y-3">
            <div><h2 className="flex items-center gap-2 text-sm font-semibold text-text-primary"><ShieldCheck size={17} className="text-accent-emerald" /> Classifier regimes</h2><p className="mt-1 text-[11px] text-text-muted">Validation uses patient-disjoint BreakHis data.</p></div>
            {classifierRows.length ? classifierRows.map(([regime, run]) => {
              const metrics = run.validation_metrics || {};
              return (
                <article key={regime} className="glass-card grid gap-5 p-5 lg:grid-cols-[1fr_150px]">
                  <div><p className="font-mono text-[10px] font-semibold text-accent-blue">REGIME {regime}</p><h3 className="mt-1 text-sm font-semibold text-text-primary">{run.name}</h3><div className="mt-4 grid grid-cols-2 gap-3 md:grid-cols-4"><Metric label="Accuracy" value={metrics.accuracy} format="percent" color="#168565" /><Metric label="Precision" value={metrics.precision} format="percent" /><Metric label="Recall" value={metrics.recall} format="percent" color="#6d4bc3" /><Metric label="ROC-AUC" value={metrics.roc_auc} format="percent" color="#a95722" /></div></div>
                  <div><p className="mb-2 text-[10px] font-semibold uppercase tracking-[0.08em] text-text-muted">Confusion matrix</p><ConfusionMatrix matrix={metrics.confusion_matrix} /></div>
                </article>
              );
            }) : <p className="text-xs text-text-muted">No classifier metrics were recorded.</p>}
          </section>
        </>
      )}
    </div>
  );
}
