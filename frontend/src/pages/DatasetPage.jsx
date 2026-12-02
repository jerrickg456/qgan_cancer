import { useEffect, useState } from 'react';
import { useTheme } from '../context/Theme';
import { Bar, BarChart, CartesianGrid, Cell, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Database, RefreshCw, ShieldCheck, Users } from 'lucide-react';
import { Callout, ClassChip, JobCard, PageHeader, Panel, Segmented, Stat } from '../components/ui';
import { errorMessage, getDatasetSamples, getDatasetSummary, prepareDataset } from '../services/api';
import { useAppState } from '../context/AppState';
import GlareHover from '../components/reactbits/GlareHover/GlareHover';


export default function DatasetPage() {
  const { c } = useTheme();
  const { version, trackJob } = useAppState();
  const [summary, setSummary] = useState(null);
  const [error, setError] = useState(null);
  const [job, setJob] = useState(null);
  const [split, setSplit] = useState('train');
  const [label, setLabel] = useState('all');
  const [samples, setSamples] = useState([]);
  const [loadingSamples, setLoadingSamples] = useState(false);

  useEffect(() => {
    getDatasetSummary().then(({ data }) => { setSummary(data); setError(null); }).catch((e) => setError(errorMessage(e)));
  }, [version]);

  const loadSamples = () => {
    setLoadingSamples(true);
    getDatasetSamples({ split, label, count: 16 })
      .then(({ data }) => setSamples(data.samples))
      .catch((e) => setError(errorMessage(e)))
      .finally(() => setLoadingSamples(false));
  };
  useEffect(loadSamples, [split, label, version]); // eslint-disable-line react-hooks/exhaustive-deps

  const prepare = async () => {
    try {
      const { data } = await prepareDataset({ magnification: 'all' });
      trackJob(data.job);
      setJob(data.job);
    } catch (e) { setError(errorMessage(e)); }
  };

  const splitRows = summary ? ['train', 'val', 'test'].map((name) => ({
    name: name === 'val' ? 'Validation' : name[0].toUpperCase() + name.slice(1),
    benign: summary.splits[name].classes.benign || 0,
    malignant: summary.splits[name].classes.malignant || 0,
    patients: summary.splits[name].patients,
    images: summary.splits[name].images,
  })) : [];
  const magRows = summary ? Object.entries(summary.magnifications).map(([k, v]) => ({ name: k, images: v })) : [];
  const subtypeRows = summary ? Object.entries(summary.subtypes || {}).map(([k, v]) => ({ name: k.replace('_', ' '), images: v, malignant: k.includes('carcinoma') })) : [];

  return (
    <div className="fade-in space-y-6">
      <PageHeader
        eyebrow="Data foundation"
        title="BreakHis dataset"
        description="Images are split by patient — every patient belongs to exactly one of train, validation or test — so neither the generators nor the classifier ever see a test patient during training."
        actions={<button className="btn btn-ghost" onClick={prepare}><RefreshCw size={15} /> Rebuild manifest</button>}
      />
      {job && <JobCard job={job} />}
      {error && <Callout tone="error">{error}</Callout>}

      {summary && (
        <>
          <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
            <Stat label="Images" value={summary.total_images} icon={Database} hint={`${summary.magnification} magnifications`} />
            <Stat label="Patients" value={summary.num_patients} icon={Users} tone="cyan" hint="Grouped, never split" />
            <Stat label="Benign / malignant" value={`${summary.class_distribution.benign} / ${summary.class_distribution.malignant}`} tone="pink" hint={`${((summary.class_distribution.malignant / summary.total_images) * 100).toFixed(1)}% malignant`} />
            <Stat label="Patient leakage" value={summary.patient_leakage ? 'Detected' : 'None'} icon={ShieldCheck} tone="green" hint={`Split seed ${summary.split_seed}`} />
          </div>

          <div className="grid gap-6 xl:grid-cols-2">
            <Panel title="Patient-level splits" subtitle="Images per class in each split">
              <div className="h-64">
                <ResponsiveContainer>
                  <BarChart data={splitRows} barGap={4}>
                    <CartesianGrid stroke={c.grid} vertical={false} />
                    <XAxis dataKey="name" stroke={c.axis} fontSize={12} tickLine={false} axisLine={false} />
                    <YAxis stroke={c.axis} fontSize={12} tickLine={false} axisLine={false} />
                    <Tooltip contentStyle={c.tooltip} cursor={{ fill: c.cursor }} />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Bar dataKey="benign" name="Benign" fill="#34d399" radius={[6, 6, 0, 0]} />
                    <Bar dataKey="malignant" name="Malignant" fill="#fb7185" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <table className="table mt-3">
                <thead><tr><th>Split</th><th>Patients</th><th>Images</th><th>Benign</th><th>Malignant</th></tr></thead>
                <tbody>
                  {splitRows.map((r) => (
                    <tr key={r.name}><td className="text-strong">{r.name}</td><td className="num">{r.patients}</td><td className="num">{r.images}</td><td className="num">{r.benign}</td><td className="num">{r.malignant}</td></tr>
                  ))}
                </tbody>
              </table>
            </Panel>
            <Panel title="Composition" subtitle="Magnification and histological subtype">
              <div className="grid gap-4 sm:grid-cols-2">
                <div className="h-64">
                  <ResponsiveContainer>
                    <BarChart data={magRows}>
                      <CartesianGrid stroke={c.grid} vertical={false} />
                      <XAxis dataKey="name" stroke={c.axis} fontSize={12} tickLine={false} axisLine={false} />
                      <YAxis stroke={c.axis} fontSize={12} tickLine={false} axisLine={false} />
                      <Tooltip contentStyle={c.tooltip} cursor={{ fill: c.cursor }} />
                      <Bar dataKey="images" name="Images" fill="#8b5cf6" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <div className="h-64">
                  <ResponsiveContainer>
                    <BarChart data={subtypeRows} layout="vertical" margin={{ left: 30 }}>
                      <XAxis type="number" stroke={c.axis} fontSize={11} tickLine={false} axisLine={false} />
                      <YAxis type="category" dataKey="name" stroke={c.axis} fontSize={10} tickLine={false} axisLine={false} width={90} />
                      <Tooltip contentStyle={c.tooltip} cursor={{ fill: c.cursor }} />
                      <Bar dataKey="images" radius={[0, 6, 6, 0]}>
                        {subtypeRows.map((r) => <Cell key={r.name} fill={r.malignant ? '#fb7185' : '#34d399'} />)}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </Panel>
          </div>
        </>
      )}

      <Panel
        title="Sample browser"
        subtitle="Random real tissue from the selected split"
        actions={<button className="btn btn-ghost btn-sm" onClick={loadSamples} disabled={loadingSamples}><RefreshCw size={13} className={loadingSamples ? 'animate-spin' : ''} /> Shuffle</button>}
      >
        <div className="mb-4 flex flex-wrap gap-3">
          <Segmented value={split} onChange={setSplit} options={[{ value: 'train', label: 'Train' }, { value: 'val', label: 'Validation' }, { value: 'test', label: 'Test' }]} />
          <Segmented value={label} onChange={setLabel} options={[{ value: 'all', label: 'All' }, { value: 'benign', label: 'Benign' }, { value: 'malignant', label: 'Malignant' }]} />
        </div>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-6">
          {samples.map((s) => (
            <GlareHover key={s.path} width="100%" height="auto" background="var(--t-panel-a)" borderRadius="14px" borderColor="var(--t-line)" glareColor="#c4b5fd" glareOpacity={0.35}>
              <div className="w-full">
                <img src={s.image} alt={`${s.label} tissue`} className="aspect-[3/2] w-full object-cover" />
                <div className="flex items-center justify-between gap-2 px-2.5 py-2">
                  <ClassChip name={s.label} />
                  <span className="mono truncate text-[10px] text-[var(--color-text-faint)]">{s.magnification} · {s.subtype?.replace('_', ' ')}</span>
                </div>
              </div>
            </GlareHover>
          ))}
        </div>
      </Panel>
    </div>
  );
}
