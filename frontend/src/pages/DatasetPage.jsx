import { useEffect, useState } from 'react';
import {
  CheckCircle2, Database, Image as ImageIcon, Layers3, Loader2,
  RefreshCw, ShieldCheck, TriangleAlert, Users,
} from 'lucide-react';
import { getDatasetSummary, scanDataset } from '../services/api';

const SPLIT_META = {
  train: { label: 'Training', color: '#3457d5' },
  val: { label: 'Validation', color: '#087e8b' },
  test: { label: 'Test', color: '#635bce' },
};

function SummaryCard({ icon: Icon, label, value, detail, color = '#3457d5' }) {
  return (
    <div className="glass-card p-5">
      <div className="flex items-start justify-between">
        <div><p className="text-[10px] font-semibold uppercase tracking-[0.08em] text-text-muted">{label}</p><p className="mt-2 text-2xl font-semibold tracking-[-0.035em] text-text-primary">{value}</p><p className="mt-1 text-[10px] text-text-muted">{detail}</p></div>
        <div className="grid h-9 w-9 place-items-center rounded-lg border border-border bg-navy-900" style={{ color }}><Icon size={17} /></div>
      </div>
    </div>
  );
}

function DistributionBar({ label, value, total, color }) {
  const percentage = total ? (value / total) * 100 : 0;
  return (
    <div>
      <div className="mb-1.5 flex items-center justify-between text-[11px]"><span className="font-medium capitalize text-text-secondary">{label}</span><span className="font-mono text-text-primary">{value.toLocaleString()} <span className="text-text-muted">· {percentage.toFixed(1)}%</span></span></div>
      <div className="h-2 overflow-hidden rounded-full bg-navy-800"><div className="h-full rounded-full transition-all duration-700" style={{ width: `${percentage}%`, background: color }} /></div>
    </div>
  );
}

export default function DatasetPage() {
  const [summary, setSummary] = useState(null);
  const [loading, setLoading] = useState(true);
  const [scanning, setScanning] = useState(false);
  const [error, setError] = useState(null);

  const fetchDataset = () => {
    setLoading(true);
    setError(null);
    getDatasetSummary()
      .then((response) => { setSummary(response.data); setLoading(false); })
      .catch(() => { setError('Dataset statistics are not available. Run the preparation script or scan the configured BreakHis directory.'); setLoading(false); });
  };

  useEffect(() => { fetchDataset(); }, []);

  const handleScan = async () => {
    setScanning(true);
    setError(null);
    try {
      const response = await scanDataset();
      setSummary(response.data);
    } catch (requestError) {
      setError(requestError.response?.data?.detail || 'The BreakHis dataset scan failed.');
    } finally {
      setScanning(false);
    }
  };

  const totalImages = summary?.total_images || 0;
  const magnifications = Object.entries(summary?.magnifications || {});
  const classDistribution = Object.entries(summary?.class_distribution || {});
  const splits = Object.entries(summary?.splits || {});

  return (
    <div className="space-y-6">
      <header className="animate-fade-in">
        <div className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
          <div>
            <span className="mb-3 inline-flex rounded-md border border-border bg-white px-2.5 py-1 text-[10px] font-semibold uppercase tracking-[0.1em] text-text-secondary">Source data control</span>
            <h1 className="text-3xl font-semibold tracking-[-0.04em] text-text-primary">BreakHis dataset</h1>
            <p className="mt-2 max-w-2xl text-sm leading-6 text-text-secondary">Measured histopathology inventory, optical magnifications, and leakage-safe patient partitions.</p>
          </div>
          <button onClick={handleScan} disabled={scanning || loading} className="btn-secondary inline-flex w-fit items-center gap-2">
            {scanning ? <Loader2 size={15} className="animate-spin" /> : <RefreshCw size={15} />}{scanning ? 'Scanning dataset…' : 'Rescan configured dataset'}
          </button>
        </div>
      </header>

      {error && <div className="flex items-start gap-3 rounded-xl border border-[#efd7dc] bg-[#fff7f8] p-4 text-[#a83c50]"><TriangleAlert size={17} className="mt-0.5 shrink-0" /><p className="text-xs leading-5">{error}</p></div>}
      {loading && <div className="glass-card flex h-52 items-center justify-center"><Loader2 size={26} className="animate-spin text-accent-blue" /></div>}

      {summary && !loading && (
        <>
          <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <SummaryCard icon={ImageIcon} label="Total images" value={totalImages.toLocaleString()} detail="Measured image files" />
            <SummaryCard icon={Users} label="Patients" value={(summary.num_patients || 0).toLocaleString()} detail="Unique patient identifiers" color="#635bce" />
            <SummaryCard icon={Layers3} label="Magnifications" value={magnifications.length || '—'} detail={summary.magnification === 'all' ? '40X, 100X, 200X, 400X' : `${summary.magnification} filter`} color="#087e8b" />
            <SummaryCard icon={ShieldCheck} label="Patient leakage" value={summary.patient_leakage ? 'Detected' : 'None'} detail="Cross-split patient overlap" color={summary.patient_leakage ? '#c4455d' : '#168565'} />
          </section>

          <section className="grid grid-cols-1 gap-6 xl:grid-cols-[1.2fr_.8fr]">
            <div className="glass-card overflow-hidden">
              <div className="border-b border-border px-5 py-4"><h2 className="text-sm font-semibold text-text-primary">Patient-level partitions</h2><p className="mt-1 text-[11px] text-text-muted">Actual split counts from the prepared manifest</p></div>
              <div className="overflow-x-auto">
                <table className="w-full min-w-[620px] text-left text-[11px]">
                  <thead className="bg-navy-950 text-[9px] uppercase tracking-[0.07em] text-text-muted"><tr>{['Partition', 'Images', 'Share', 'Patients', 'Benign', 'Malignant'].map((head) => <th key={head} className="px-5 py-3 font-semibold">{head}</th>)}</tr></thead>
                  <tbody className="divide-y divide-border">
                    {splits.map(([key, split]) => {
                      const meta = SPLIT_META[key] || { label: key, color: '#3457d5' };
                      const share = totalImages ? ((split.images || 0) / totalImages) * 100 : 0;
                      return (
                        <tr key={key} className="hover:bg-navy-950">
                          <td className="px-5 py-3"><span className="mr-2 inline-block h-2 w-2 rounded-full" style={{ background: meta.color }} /><span className="font-medium text-text-primary">{meta.label}</span></td>
                          <td className="px-5 py-3 font-mono text-text-primary">{(split.images || 0).toLocaleString()}</td>
                          <td className="px-5 py-3 font-mono text-text-secondary">{share.toFixed(1)}%</td>
                          <td className="px-5 py-3 font-mono text-text-secondary">{split.patients ?? '—'}</td>
                          <td className="px-5 py-3 font-mono text-text-secondary">{split.classes?.benign?.toLocaleString?.() ?? '—'}</td>
                          <td className="px-5 py-3 font-mono text-text-secondary">{split.classes?.malignant?.toLocaleString?.() ?? '—'}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <div className="flex items-start gap-2 border-t border-border bg-[#f6faf8] px-5 py-3 text-[#35725e]"><CheckCircle2 size={14} className="mt-0.5 shrink-0" /><p className="text-[10px] leading-5">Patients are assigned to exactly one partition, preventing image-level leakage between training and evaluation.</p></div>
            </div>

            <div className="glass-card p-5">
              <div className="mb-5"><h2 className="text-sm font-semibold text-text-primary">Binary class distribution</h2><p className="mt-1 text-[11px] text-text-muted">Benign and malignant sample balance</p></div>
              <div className="space-y-5">
                {classDistribution.map(([label, value], index) => <DistributionBar key={label} label={label} value={value} total={totalImages} color={index === 0 ? '#168565' : '#c4455d'} />)}
              </div>
              <div className="mt-6 rounded-lg border border-border bg-navy-950 p-4"><p className="text-[10px] font-semibold text-text-primary">Imbalance is preserved and reported</p><p className="mt-1 text-[10px] leading-5 text-text-muted">Training should use suitable sampling or weighting while evaluation remains representative of the held-out distribution.</p></div>
            </div>
          </section>

          <section className="glass-card overflow-hidden">
            <div className="border-b border-border px-5 py-4"><h2 className="text-sm font-semibold text-text-primary">Optical magnification inventory</h2><p className="mt-1 text-[11px] text-text-muted">Image counts across acquisition scales</p></div>
            <div className="grid grid-cols-1 divide-y divide-border sm:grid-cols-2 sm:divide-x sm:divide-y-0 lg:grid-cols-4">
              {magnifications.map(([label, count]) => {
                const percentage = totalImages ? (count / totalImages) * 100 : 0;
                return <div key={label} className="p-5"><p className="font-mono text-[10px] font-medium text-accent-blue">{label}</p><p className="mt-2 text-xl font-semibold text-text-primary">{count.toLocaleString()}</p><div className="mt-3 h-1.5 overflow-hidden rounded-full bg-navy-800"><div className="h-full rounded-full bg-accent-blue" style={{ width: `${percentage}%` }} /></div><p className="mt-2 text-[9px] text-text-muted">{percentage.toFixed(1)}% of dataset</p></div>;
              })}
            </div>
          </section>

          {summary.sample_images?.length > 0 && (
            <section>
              <div className="mb-3"><h2 className="text-sm font-semibold text-text-primary">Scan samples</h2><p className="mt-1 text-[11px] text-text-muted">Preprocessed examples returned by the latest dataset scan</p></div>
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-8">{summary.sample_images.map((sample, index) => <figure key={index} className="glass-card overflow-hidden"><img src={sample.image} alt={`${sample.label} histopathology sample`} className="aspect-square w-full object-cover" /><figcaption className="border-t border-border px-2 py-2 text-center text-[9px] capitalize text-text-secondary">{sample.label}</figcaption></figure>)}</div>
            </section>
          )}

          <div className="flex items-start gap-3 rounded-xl border border-border bg-white p-4"><Database size={16} className="mt-0.5 shrink-0 text-accent-blue" /><div><p className="text-[11px] font-semibold text-text-primary">Configured source</p><p className="mt-1 text-[10px] leading-5 text-text-muted">BreakHis binary classification hierarchy · all magnifications · deterministic split seed 42 · research use only.</p></div></div>
        </>
      )}
    </div>
  );
}
