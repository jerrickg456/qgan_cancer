import { useEffect, useState } from 'react';
import { useTheme } from '../context/Theme';
import { Bar, BarChart, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Atom, Dices, Play } from 'lucide-react';
import Orb from '../components/reactbits/Orb/Orb';
import DecryptedText from '../components/reactbits/DecryptedText/DecryptedText';
import { Callout, Field, PageHeader, Panel, Segmented } from '../components/ui';
import { errorMessage, getQuantumCircuit, runQuantumCircuit } from '../services/api';


function CircuitDiagram({ qubits, layers }) {
  const { c: pal } = useTheme();
  const colW = 54;
  const encodeX = 70;
  const startX = encodeX + 60;
  const layerW = colW * 2 + 40;
  const width = startX + layers * layerW + 70;
  const rowH = 46;
  const height = qubits * rowH + 30;
  const y = (q) => 26 + q * rowH;
  const gate = (x, q, label, color) => (
    <g key={`${x}-${q}-${label}`}>
      <rect x={x - 19} y={y(q) - 14} width={38} height={28} rx={7} fill={pal.svgBg} stroke={color} strokeWidth={1.4} />
      <text x={x} y={y(q) + 4} textAnchor="middle" fontSize={11} fill={pal.svgText} fontFamily="JetBrains Mono">{label}</text>
    </g>
  );
  return (
    <div className="overflow-x-auto">
      <svg viewBox={`0 0 ${width} ${height}`} className="min-w-[640px]" role="img" aria-label="Parameterized quantum circuit diagram">
        {Array.from({ length: qubits }, (_, q) => (
          <g key={q}>
            <text x={10} y={y(q) + 4} fontSize={12} fill={pal.svgDim} fontFamily="JetBrains Mono">q{q}</text>
            <line x1={34} x2={width - 50} y1={y(q)} y2={y(q)} stroke={pal.gridStrong} />
            {gate(encodeX, q, 'Ry', '#06b6d4')}
            <g>
              <rect x={width - 48} y={y(q) - 13} width={34} height={26} rx={6} fill={pal.svgBg} stroke="#f472b6" />
              <text x={width - 31} y={y(q) + 4} textAnchor="middle" fontSize={11} fill="#ec4899" fontFamily="JetBrains Mono">⟨Z⟩</text>
            </g>
          </g>
        ))}
        {Array.from({ length: layers }, (_, l) => {
          const x0 = startX + l * layerW;
          // Matches backend/models/quantum_layer.py: Rz → CNOT(0,1),(2,3) → [layer>0] CNOT(1,2) → Ry
          const evenPairs = [];
          for (let i = 0; i < qubits - 1; i += 2) evenPairs.push([i, i + 1]);
          const oddPairs = [];
          if (qubits > 2 && l > 0) for (let i = 1; i < qubits - 1; i += 2) oddPairs.push([i, i + 1]);
          const cnot = (x, [c, t]) => (
            <g key={`c${x}-${c}`}>
              <line x1={x} x2={x} y1={y(c)} y2={y(t)} stroke="#06b6d4" strokeWidth={1.3} />
              <circle cx={x} cy={y(c)} r={3.8} fill="#06b6d4" />
              <circle cx={x} cy={y(t)} r={7.5} fill={pal.svgBg} stroke="#06b6d4" strokeWidth={1.3} />
              <line x1={x - 7.5} x2={x + 7.5} y1={y(t)} y2={y(t)} stroke="#06b6d4" strokeWidth={1.3} />
              <line x1={x} x2={x} y1={y(t) - 7.5} y2={y(t) + 7.5} stroke="#06b6d4" strokeWidth={1.3} />
            </g>
          );
          return (
            <g key={l}>
              <rect x={x0 - 30} y={4} width={layerW - 10} height={height - 8} rx={12} fill="rgba(139,92,246,.05)" stroke="rgba(139,92,246,.25)" strokeDasharray="4 4" />
              <text x={x0 - 22} y={height - 8} fontSize={10} fill="#a78bfa" fontFamily="JetBrains Mono">layer {l + 1}</text>
              {Array.from({ length: qubits }, (_, q) => gate(x0, q, 'Rz', '#a78bfa'))}
              {evenPairs.map((pair) => cnot(x0 + 44, pair))}
              {oddPairs.map((pair) => cnot(x0 + 72, pair))}
              {Array.from({ length: qubits }, (_, q) => gate(x0 + colW * 2, q, 'Ry', '#a78bfa'))}
            </g>
          );
        })}
      </svg>
    </div>
  );
}

function BlochSphere({ qubit }) {
  const { c: pal } = useTheme();
  const r = 46;
  const cx = 60;
  const cy = 60;
  // Simple oblique projection of the Bloch vector.
  const px = cx + r * (qubit.x * 0.95 - qubit.y * 0.35);
  const py = cy - r * (qubit.z * 0.95 - qubit.y * 0.2);
  return (
    <div className="rounded-2xl border border-[var(--color-line)] bg-inset p-3 text-center">
      <svg viewBox="0 0 120 120" className="mx-auto h-28 w-28">
        <circle cx={cx} cy={cy} r={r} fill="rgba(139,92,246,.06)" stroke={pal.gridStrong} />
        <ellipse cx={cx} cy={cy} rx={r} ry={r * 0.32} fill="none" stroke={pal.gridStrong} strokeDasharray="3 3" />
        <line x1={cx} y1={cy - r} x2={cx} y2={cy + r} stroke={pal.grid} />
        <text x={cx} y={cy - r - 3} textAnchor="middle" fontSize={8} fill={pal.axis}>|0⟩</text>
        <text x={cx} y={cy + r + 9} textAnchor="middle" fontSize={8} fill={pal.axis}>|1⟩</text>
        <line x1={cx} y1={cy} x2={px} y2={py} stroke="url(#bv)" strokeWidth={2.4} strokeLinecap="round" />
        <circle cx={px} cy={py} r={4} fill="#06b6d4" />
        <defs><linearGradient id="bv" x1="0" x2="1"><stop offset="0" stopColor="#a78bfa" /><stop offset="1" stopColor="#06b6d4" /></linearGradient></defs>
      </svg>
      <p className="mono text-xs text-strong">q{qubit.qubit}</p>
      <p className="mono text-[11px] text-[var(--color-text-dim)]">⟨Z⟩ = {qubit.z_expectation.toFixed(4)}</p>
    </div>
  );
}

export default function QuantumPage() {
  const { c } = useTheme();
  const [circuit, setCircuit] = useState(null);
  const [classLabel, setClassLabel] = useState(0);
  const [seed, setSeed] = useState(42);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => { getQuantumCircuit().then(({ data }) => setCircuit(data)).catch((e) => setError(errorMessage(e))); }, []);

  const run = async (nextSeed = seed) => {
    setLoading(true); setError(null);
    try {
      const { data } = await runQuantumCircuit({ class_label: classLabel, seed: Number(nextSeed), use_trained: true });
      setResult(data);
    } catch (e) { setError(errorMessage(e)); } finally { setLoading(false); }
  };

  const qubits = circuit?.config?.num_qubits || 4;
  const layers = circuit?.config?.num_layers || 2;
  const measurementRows = result?.quantum_measurements.map((v, i) => ({ name: `q${i}`, value: v, angle: result.input_angles[i] })) || [];

  return (
    <div className="fade-in space-y-6">
      <PageHeader
        eyebrow="Quantum conditioning"
        title="Parameterized quantum circuit"
        description="The latent vector and class embedding are projected to 4 rotation angles, processed by a trainable 4-qubit circuit, and the Pauli-Z expectations are projected to the 128-d vector that conditions every UNet block through FiLM."
      />
      {error && <Callout tone="error">{error}</Callout>}

      <div className="grid gap-6 xl:grid-cols-[1fr_360px]">
        <Panel title="Circuit" subtitle={`${qubits} qubits · ${layers} variational layers · ${circuit?.config?.backend || 'default.qubit'} · ${circuit?.config?.diff_method || 'backprop'}`} icon={Atom}>
          <CircuitDiagram qubits={qubits} layers={layers} />
          <div className="mt-4 grid gap-3 text-xs text-[var(--color-text-dim)] sm:grid-cols-3">
            <p><span className="font-semibold text-info">Ry(θ)</span> angle encoding of the projected latent + class embedding (θ ∈ [0, π]).</p>
            <p><span className="font-semibold text-vio">Rz · Ry</span> trainable rotations learned jointly with the diffusion model.</p>
            <p><span className="font-semibold text-bad">CNOT + ⟨Z⟩</span> entangles neighbouring qubits (pairs, then the middle pair from layer 2); expectations feed a learned 4 → 128 projection.</p>
          </div>
        </Panel>
        <Panel title="Run the circuit" subtitle={circuit?.trained_checkpoint ? 'Using weights from the trained quantum diffusion checkpoint' : 'No trained checkpoint yet — random initial weights'}>
          <div className="relative mx-auto -mt-2 h-44 w-44">
            <Orb hue={classLabel ? 300 : 0} hoverIntensity={0.5} rotateOnHover forceHoverState={loading} backgroundColor={c.orbBg} />
          </div>
          <div className="mt-2 space-y-4">
            <Field label="Class embedding">
              <Segmented value={classLabel} onChange={setClassLabel} options={[{ value: 0, label: 'Benign' }, { value: 1, label: 'Malignant' }]} />
            </Field>
            <Field label="Latent seed" hint="Same seed + class → identical measurements">
              <div className="flex gap-2">
                <input className="input mono" type="number" value={seed} onChange={(e) => setSeed(e.target.value)} />
                <button className="icon-btn shrink-0" title="Random seed" onClick={() => { const s = Math.floor(Math.random() * 100000); setSeed(s); run(s); }}><Dices size={15} /></button>
              </div>
            </Field>
            <button className="btn btn-primary w-full" onClick={() => run()} disabled={loading}>
              <Play size={15} /> {loading ? 'Simulating…' : 'Execute on simulator'}
            </button>
          </div>
        </Panel>
      </div>

      {result && (
        <div className="grid gap-6 xl:grid-cols-2">
          <Panel title="Measurements" subtitle={`${result.class_name} · seed ${seed} · ${result.trained ? 'trained weights' : 'untrained weights'}`}>
            <div className="h-56">
              <ResponsiveContainer>
                <BarChart data={measurementRows}>
                  <XAxis dataKey="name" stroke={c.axis} fontSize={12} tickLine={false} axisLine={false} />
                  <YAxis domain={[-1, 1]} stroke={c.axis} fontSize={12} tickLine={false} axisLine={false} />
                  <ReferenceLine y={0} stroke={c.gridStrong} />
                  <Tooltip contentStyle={c.tooltip} cursor={{ fill: c.cursor }} formatter={(v) => Number(v).toFixed(5)} />
                  <Bar dataKey="value" name="⟨Z⟩" radius={[6, 6, 6, 6]}>
                    {measurementRows.map((r) => <Cell key={r.name} fill={r.value >= 0 ? '#a78bfa' : '#06b6d4'} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
            <table className="table mt-2">
              <thead><tr><th>Qubit</th><th>Input angle θ</th><th>⟨Z⟩</th></tr></thead>
              <tbody>
                {measurementRows.map((r) => (
                  <tr key={r.name}>
                    <td className="text-strong">{r.name}</td>
                    <td className="num"><DecryptedText key={`${r.angle}`} text={r.angle.toFixed(5)} animateOn="view" speed={30} maxIterations={10} characters="0123456789." /></td>
                    <td className="num"><DecryptedText key={`${r.value}`} text={r.value.toFixed(5)} animateOn="view" speed={30} maxIterations={12} characters="0123456789.-" /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Panel>
          <div className="space-y-6">
            <Panel title="Bloch vectors" subtitle="Polar angle from ⟨Z⟩; azimuth uses the encoding angle as a visual proxy">
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                {result.bloch_spheres.map((q) => <BlochSphere key={q.qubit} qubit={q} />)}
              </div>
            </Panel>
            <Panel title="Conditioning vector" subtitle={`${result.conditioning_dim}-d output · ‖c‖ = ${result.conditioning_vector_norm.toFixed(3)}`}>
              <div className="grid gap-[3px]" style={{ gridTemplateColumns: 'repeat(32, minmax(0, 1fr))' }}>
                {(() => {
                  const vec = result.conditioning_vector || [];
                  const max = Math.max(...vec.map((v) => Math.abs(v)), 1e-6);
                  return vec.map((v, i) => (
                    <div key={i} title={`c[${i}] = ${v}`} className="aspect-square rounded-[3px]"
                      style={{ background: v >= 0 ? `rgba(167,139,250,${0.15 + 0.85 * Math.abs(v) / max})` : `rgba(34,211,238,${0.15 + 0.85 * Math.abs(v) / max})` }} />
                  ));
                })()}
              </div>
              <p className="mt-3 text-[11px] text-[var(--color-text-faint)]">{result.disclaimer}</p>
            </Panel>
          </div>
        </div>
      )}
    </div>
  );
}
