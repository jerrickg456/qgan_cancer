import { useEffect, useState } from 'react';
import { useTheme } from '../context/Theme';
import {
  Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts';
import { BarChart3, FlaskConical, Gauge, Play, Target } from 'lucide-react';
import { Callout, EmptyState, Field, JobCard, PageHeader, Panel, num, pct } from '../components/ui';
import { errorMessage, getExperiments, listGenerated, runEvaluation } from '../services/api';
import { useAppState } from '../context/AppState';

const REGIME_COLORS = { C1: '#a78bfa', C3: '#22d3ee', C4: '#f472b6', 'C4-filtered': '#f59e0b', 'C4-balanced': '#10b981' };
const colorFor = (id) => REGIME_COLORS[id] || '#64748b';

function ConfusionMatrix({ matrix, title }) {
  if (!matrix) return null;
  const labels = ['Benign', 'Malignant'];
  const max = Math.max(...matrix.flat(), 1);
  return (
    <div>
      <p className="mb-2 text-xs font-semibold text-strong">{title}</p>
      <div className="grid grid-cols-[auto_1fr_1fr] gap-1 text-[11px]">
        <span />
        {labels.map((l) => <span key={l} className="text-center text-[var(--color-text-faint)]">pred {l}</span>)}
        {matrix.map((row, i) => (
          <div key={labels[i]} className="contents">
            <span className="flex items-center pr-2 text-[var(--color-text-faint)]">true {labels[i]}</span>
            {row.map((v, j) => (
              <div key={j} className="mono grid h-12 place-items-center rounded-lg text-sm text-strong"
                style={{ background: i === j ? `rgba(52,211,153,${0.12 + 0.6 * v / max})` : `rgba(251,113,133,${0.08 + 0.6 * v / max})` }}>{v}</div>
            ))}
          </div>
        ))}
      </div>
    </div>
  );
}

export default function ResultsPage() {
  const { c } = useTheme();
  const { version, trackJob, status } = useAppState();
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [ablations, setAblations] = useState(['C']);
  const [maxImages, setMaxImages] = useState(200);
  const [realism, setRealism] = useState(true);
  const [memo, setMemo] = useState(true);
  const [job, setJob] = useState(null);

  useEffect(() => { getExperiments().then(({ data: d }) => { setData(d); setError(null); }).catch((e) => setError(errorMessage(e))); }, [version]);

  const start = async () => {
    setError(null);
    try {
      const { data: d } = await runEvaluation({ ablations, max_images: maxImages, run_realism: realism, run_memorization: memo });
      trackJob(d.job); setJob(d.job);
    } catch (e) { setError(errorMessage(e)); }
  };

  const [counts, setCounts] = useState(null);
  useEffect(() => { listGenerated({ limit: 1 }).then(({ data: d }) => setCounts(d.counts)).catch(() => {}); }, [version]);
  const synth = counts || status?.synthetic_counts || {};
  const available = ['A', 'B', 'C', 'diffusion_quantum', 'diffusion_classical'].filter((a) => (synth[a]?.benign || 0) + (synth[a]?.malignant || 0) >= 2);
  const classifierRows = data?.classifier || [];
  const measured = classifierRows.filter((r) => r.status === 'Measured');
  const metricKeys = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc'];
  const barData = metricKeys.map((m) => {
    const row = { metric: m === 'roc_auc' ? 'ROC-AUC' : m[0].toUpperCase() + m.slice(1) };
    measured.forEach((r) => { const src = r.test || r.validation; row[r.id] = src?.[m] ?? null; });
    return row;
  });
  const rocSeries = measured.filter((r) => r.roc_curve).map((r) => ({ id: r.id, points: r.roc_curve.fpr.map((x, i) => ({ fpr: x, tpr: r.roc_curve.tpr[i] })) }));
  const genRows = data?.generation || [];

  return (
    <div className="fade-in space-y-6">
      <PageHeader
        eyebrow="Evidence"
        title="Evaluation & experiment results"
        description="Measured values only. Generation quality is compared across ablations (A GAN-only, B classical, C quantum); diagnostic value is compared across classifier regimes (C1 real only, C3 + classical synthetic, C4 + quantum synthetic) on held-out real test patients."
      />
      {error && <Callout tone="error">{error}</Callout>}

      <Panel title="Run a generation evaluation" subtitle="FID · KID (Inception features), real-vs-synthetic two-sample test (linear probe, 5-fold CV), nearest-neighbour memorization" icon={Gauge}>
        <div className="grid gap-4 lg:grid-cols-[1.3fr_1fr_auto_auto] lg:items-end">
          <Field label="Synthetic sets">
            <div className="flex flex-wrap gap-2">
              {['A', 'B', 'C', 'diffusion_quantum', 'diffusion_classical'].map((a) => {
                const ok = available.includes(a);
                const on = ablations.includes(a);
                return (
                  <button key={a} type="button" disabled={!ok} onClick={() => setAblations((cur) => (on ? cur.filter((x) => x !== a) : [...cur, a]))}
                    className={`chip ${on && ok ? 'chip-violet' : ''} ${ok ? 'cursor-pointer' : 'opacity-40'}`} title={ok ? '' : 'No synthetic images saved'}>
                    {a} {synth[a] ? `(${(synth[a].benign || 0) + (synth[a].malignant || 0)})` : ''}
                  </button>
                );
              })}
            </div>
          </Field>
          <Field label={`Max images per set: ${maxImages}`} hint="Real reference set is class-matched from train patients">
            <input type="range" min={20} max={1000} step={20} value={maxImages} onChange={(e) => setMaxImages(Number(e.target.value))} />
          </Field>
          <div className="space-y-2 text-xs text-[var(--color-text-dim)]">
            <label className="flex items-center gap-2"><input type="checkbox" checked={realism} onChange={(e) => setRealism(e.target.checked)} /> Two-sample test</label>
            <label className="flex items-center gap-2"><input type="checkbox" checked={memo} onChange={(e) => setMemo(e.target.checked)} /> Memorization</label>
          </div>
          <button className="btn btn-primary" onClick={start} disabled={!ablations.some((a) => available.includes(a))}><Play size={14} /> Evaluate</button>
        </div>
        <p className="mt-3 text-[11px] text-[var(--color-text-faint)]">The first run downloads Inception-v3 weights for FID. With a few hundred images FID/KID are noisy — compare sets with each other, not with published values.</p>
        {job && <div className="mt-4"><JobCard job={job} /></div>}
      </Panel>

      <Panel title="Generation ablations" subtitle={data?.report_created_at ? `Last evaluated ${new Date(data.report_created_at).toLocaleString()}` : 'Not evaluated yet'} icon={FlaskConical}>
        <div className="overflow-x-auto">
          <table className="table">
            <thead><tr><th>Set</th><th>Pipeline</th><th>Images (B / M)</th><th>FID ↓</th><th>KID ↓</th><th title="Accuracy of a linear probe separating real from synthetic; 50% = indistinguishable">Separability → 50%</th><th>Memorization</th><th>Status</th></tr></thead>
            <tbody>
              {genRows.map((r) => (
                <tr key={r.id}>
                  <td className="mono text-strong">{r.id}</td>
                  <td>{r.name}</td>
                  <td className="num">{r.synthetic_counts.benign} / {r.synthetic_counts.malignant}</td>
                  <td className="num">{num(r.fid, 2)}</td>
                  <td className="num">{r.kid !== null && r.kid !== undefined ? `${num(r.kid, 4)} ± ${num(r.kid_std, 4)}` : '—'}</td>
                  <td className="num">{pct(r.realism_accuracy)}{r.realism_std != null ? ` ± ${(r.realism_std * 100).toFixed(1)}` : ''}</td>
                  <td className="text-xs">{r.memorization?.interpretation || r.memorization?.status || (r.memorization ? 'measured' : '—')}</td>
                  <td><span className={`chip ${r.status === 'Measured' ? 'chip-ok' : r.status === 'Images ready' ? 'chip-info' : ''}`}>{r.status}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>

      <Panel title="Classifier regimes" subtitle="Test-patient metrics when available (otherwise validation)" icon={Target}>
        {classifierRows.length === 0 ? <EmptyState icon={BarChart3} title="No classifier results">Train C1 and C4 on the Training page.</EmptyState> : (
          <>
            <div className="overflow-x-auto">
              <table className="table">
                <thead><tr><th>Regime</th><th>Training data</th><th>Real + synthetic</th><th>Split</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th><th>Specificity</th></tr></thead>
                <tbody>
                  {classifierRows.flatMap((r) => {
                    const rows = [];
                    const make = (split, m) => (
                      <tr key={`${r.id}-${split}`}>
                        <td className="mono text-strong">{split === 'test' || !r.test ? r.id : ''}</td>
                        <td>{split === 'test' || !r.test ? r.name : ''}</td>
                        <td className="num">{(split === 'test' || !r.test) && r.real_training_images ? `${r.real_training_images} + ${r.synthetic_training_images || 0}` : ''}</td>
                        <td><span className={`chip ${split === 'test' ? 'chip-violet' : ''}`}>{split}</span></td>
                        {['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'specificity'].map((k) => <td key={k} className="num">{k === 'roc_auc' ? num(m?.[k], 4) : pct(m?.[k])}</td>)}
                      </tr>
                    );
                    if (r.status !== 'Measured') {
                      rows.push(<tr key={r.id}><td className="mono text-strong">{r.id}</td><td>{r.name}</td><td /><td colSpan={7}><span className="chip">{r.status}</span></td></tr>);
                      return rows;
                    }
                    if (r.test) rows.push(make('test', r.test));
                    rows.push(make('validation', r.validation));
                    return rows;
                  })}
                </tbody>
              </table>
            </div>
            {measured.length > 0 && (
              <div className="mt-6 grid gap-6 xl:grid-cols-2">
                <div className="h-72">
                  <ResponsiveContainer>
                    <BarChart data={barData}>
                      <CartesianGrid stroke={c.grid} vertical={false} />
                      <XAxis dataKey="metric" stroke={c.axis} fontSize={12} tickLine={false} axisLine={false} />
                      <YAxis domain={[0, 1]} stroke={c.axis} fontSize={12} tickLine={false} axisLine={false} />
                      <Tooltip contentStyle={c.tooltip} formatter={(v) => (v === null ? '—' : Number(v).toFixed(4))} cursor={{ fill: c.cursor }} />
                      <Legend wrapperStyle={{ fontSize: 12 }} />
                      {measured.map((r) => <Bar key={r.id} dataKey={r.id} fill={colorFor(r.id)} radius={[5, 5, 0, 0]} />)}
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <div className="h-72">
                  <ResponsiveContainer>
                    <LineChart>
                      <CartesianGrid stroke={c.grid} />
                      <XAxis type="number" dataKey="fpr" domain={[0, 1]} stroke={c.axis} fontSize={12} label={{ value: 'False positive rate', position: 'insideBottom', offset: -2, fill: c.axis, fontSize: 11 }} />
                      <YAxis type="number" dataKey="tpr" domain={[0, 1]} stroke={c.axis} fontSize={12} />
                      <Tooltip contentStyle={c.tooltip} formatter={(v) => Number(v).toFixed(3)} />
                      <Legend wrapperStyle={{ fontSize: 12 }} />
                      <Line data={[{ fpr: 0, tpr: 0 }, { fpr: 1, tpr: 1 }]} dataKey="tpr" stroke="#3a4170" strokeDasharray="4 4" dot={false} name="chance" />
                      {rocSeries.map((s) => <Line key={s.id} data={s.points} dataKey="tpr" name={`${s.id} ROC`} stroke={colorFor(s.id)} dot={false} strokeWidth={2} />)}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}
            {measured.length > 0 && (
              <div className="mt-6 grid gap-6 sm:grid-cols-2 xl:grid-cols-3">
                {measured.map((r) => <ConfusionMatrix key={r.id} matrix={r.confusion_matrix} title={`${r.id} · ${r.test ? 'test' : 'validation'} confusion matrix`} />)}
              </div>
            )}
          </>
        )}
      </Panel>
      {data?.notes && (
        <Callout tone="info" title="Reading these numbers">
          <ul className="list-disc space-y-1 pl-4">{data.notes.map((n) => <li key={n}>{n}</li>)}</ul>
        </Callout>
      )}
    </div>
  );
}
