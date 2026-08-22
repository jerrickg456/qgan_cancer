import { useState, useEffect } from 'react';
import { Atom, Loader2, Zap, Play, RefreshCw } from 'lucide-react';
import { getQuantumCircuit, runQuantumCircuit } from '../services/api';

function QuantumCircuitSVG({ numQubits, numLayers, measurements }) {
  const wireSpacing = 50;
  const gateWidth = 36;
  const startX = 60;
  const h = numQubits * wireSpacing + 40;
  const layerWidth = gateWidth * 3 + 30;
  const totalW = startX + 80 + numLayers * layerWidth + 120;

  const gateColor = (type) => {
    switch (type) {
      case 'ry-enc': return '#06b6d4';
      case 'rz': return '#8b5cf6';
      case 'ry': return '#3b82f6';
      case 'cnot-ctrl': return '#f59e0b';
      case 'cnot-tgt': return '#f59e0b';
      case 'measure': return '#10b981';
      default: return '#64748b';
    }
  };

  const gates = [];
  let gateId = 0;

  // Encoding gates
  for (let q = 0; q < numQubits; q++) {
    gates.push({ id: gateId++, type: 'ry-enc', label: `Ry(x${q})`, qubit: q, x: startX + 40 });
  }

  // Variational layers
  for (let l = 0; l < numLayers; l++) {
    const lx = startX + 100 + l * layerWidth;

    // Rz gates
    for (let q = 0; q < numQubits; q++) {
      gates.push({ id: gateId++, type: 'rz', label: `Rz`, qubit: q, x: lx });
    }

    // CNOT gates
    for (let q = 0; q < numQubits - 1; q += 2) {
      gates.push({ id: gateId++, type: 'cnot-ctrl', label: '●', qubit: q, x: lx + gateWidth + 5, targetQubit: q + 1 });
      gates.push({ id: gateId++, type: 'cnot-tgt', label: '⊕', qubit: q + 1, x: lx + gateWidth + 5 });
    }

    // Ry gates
    for (let q = 0; q < numQubits; q++) {
      gates.push({ id: gateId++, type: 'ry', label: `Ry`, qubit: q, x: lx + (gateWidth + 5) * 2 });
    }
  }

  // Measurements
  const mx = startX + 100 + numLayers * layerWidth + 20;
  for (let q = 0; q < numQubits; q++) {
    gates.push({ id: gateId++, type: 'measure', label: '⟨Z⟩', qubit: q, x: mx });
  }

  return (
    <div className="overflow-x-auto">
      <svg viewBox={`0 0 ${totalW} ${h}`} className="w-full min-w-[600px]" style={{ maxHeight: '300px' }}>
        <defs>
          <filter id="glow">
            <feGaussianBlur stdDeviation="2" result="blur" />
            <feComposite in="SourceGraphic" in2="blur" operator="over" />
          </filter>
        </defs>

        {/* Wires */}
        {Array.from({ length: numQubits }).map((_, q) => (
          <g key={`wire-${q}`}>
            <line x1={10} y1={30 + q * wireSpacing} x2={totalW - 10} y2={30 + q * wireSpacing}
              stroke="#252b5e" strokeWidth={1.5} />
            <text x={5} y={34 + q * wireSpacing} fill="#64748b" fontSize={11} fontFamily="JetBrains Mono">
              q{q}
            </text>
          </g>
        ))}

        {/* CNOT vertical connections */}
        {gates.filter(g => g.type === 'cnot-ctrl').map(g => (
          <line key={`cnot-line-${g.id}`}
            x1={g.x + gateWidth / 2} y1={30 + g.qubit * wireSpacing}
            x2={g.x + gateWidth / 2} y2={30 + g.targetQubit * wireSpacing}
            stroke="#f59e0b" strokeWidth={2} opacity={0.6}
          />
        ))}

        {/* Gates */}
        {gates.map((g, i) => {
          const y = 30 + g.qubit * wireSpacing;
          const color = gateColor(g.type);
          const w = g.type.includes('cnot') ? 28 : gateWidth;
          const delay = i * 30;

          if (g.type === 'cnot-ctrl') {
            return (
              <g key={g.id}>
                <circle cx={g.x + w / 2} cy={y} r={6} fill={color}
                  style={{ animation: `fadeIn 0.3s ease-out ${delay}ms both` }} />
              </g>
            );
          }
          if (g.type === 'cnot-tgt') {
            return (
              <g key={g.id}>
                <circle cx={g.x + w / 2} cy={y} r={10} fill="none" stroke={color} strokeWidth={2}
                  style={{ animation: `fadeIn 0.3s ease-out ${delay}ms both` }} />
                <line x1={g.x + w / 2 - 7} y1={y} x2={g.x + w / 2 + 7} y2={y} stroke={color} strokeWidth={2} />
                <line x1={g.x + w / 2} y1={y - 7} x2={g.x + w / 2} y2={y + 7} stroke={color} strokeWidth={2} />
              </g>
            );
          }
          if (g.type === 'measure') {
            return (
              <g key={g.id} style={{ animation: `fadeIn 0.3s ease-out ${delay}ms both` }}>
                <rect x={g.x} y={y - 14} width={w} height={28} rx={6}
                  fill={`${color}20`} stroke={color} strokeWidth={1.5} />
                <text x={g.x + w / 2} y={y + 4} textAnchor="middle" fill={color}
                  fontSize={10} fontWeight={600} fontFamily="JetBrains Mono">
                  {measurements?.[g.qubit] != null ? measurements[g.qubit].toFixed(2) : g.label}
                </text>
              </g>
            );
          }

          return (
            <g key={g.id} style={{ animation: `fadeIn 0.3s ease-out ${delay}ms both` }}>
              <rect x={g.x} y={y - 14} width={w} height={28} rx={6}
                fill={`${color}20`} stroke={color} strokeWidth={1.5} />
              <text x={g.x + w / 2} y={y + 4} textAnchor="middle" fill={color}
                fontSize={10} fontWeight={600} fontFamily="JetBrains Mono">{g.label}</text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

function BlochSphere({ data, size = 100 }) {
  if (!data) return null;
  const cx = size / 2, cy = size / 2, r = size / 2 - 8;
  const px = cx + data.x * r * 0.7;
  const py = cy - data.z * r * 0.7;

  return (
    <div className="flex flex-col items-center gap-1">
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`}>
        {/* Sphere outline */}
        <circle cx={cx} cy={cy} r={r} fill="none" stroke="#252b5e" strokeWidth={1} />
        <ellipse cx={cx} cy={cy} rx={r} ry={r * 0.3} fill="none" stroke="#252b5e" strokeWidth={0.5} strokeDasharray="3,3" />
        {/* Axes */}
        <line x1={cx} y1={cy - r} x2={cx} y2={cy + r} stroke="#1a1f4a" strokeWidth={0.5} />
        <line x1={cx - r} y1={cy} x2={cx + r} y2={cy} stroke="#1a1f4a" strokeWidth={0.5} />
        {/* State labels */}
        <text x={cx} y={8} textAnchor="middle" fill="#60a5fa" fontSize={8}>|0⟩</text>
        <text x={cx} y={size - 2} textAnchor="middle" fill="#f43f5e" fontSize={8}>|1⟩</text>
        {/* State point */}
        <circle cx={px} cy={py} r={4} fill="#8b5cf6" filter="url(#glow)">
          <animate attributeName="r" values="4;6;4" dur="2s" repeatCount="indefinite" />
        </circle>
        <line x1={cx} y1={cy} x2={px} y2={py} stroke="#8b5cf6" strokeWidth={1.5} opacity={0.6} />
        <defs>
          <filter id="glow">
            <feGaussianBlur stdDeviation="2" result="blur" />
            <feComposite in="SourceGraphic" in2="blur" operator="over" />
          </filter>
        </defs>
      </svg>
      <span className="text-[10px] text-text-muted">q{data.qubit}: ⟨Z⟩={data.z_expectation.toFixed(3)}</span>
    </div>
  );
}

function MeasurementBars({ measurements }) {
  if (!measurements?.length) return null;
  return (
    <div className="space-y-2">
      {measurements.map((val, i) => {
        const normalized = (val + 1) / 2; // [-1,1] → [0,1]
        const color = val > 0 ? '#3b82f6' : '#f43f5e';
        return (
          <div key={i} className="flex items-center gap-3">
            <span className="text-xs text-text-muted w-8 font-mono">q{i}</span>
            <div className="flex-1 h-5 bg-navy-800 rounded-full overflow-hidden relative">
              <div className="absolute inset-y-0 left-1/2 w-px bg-border z-10" />
              <div className="h-full rounded-full transition-all duration-1000"
                style={{
                  width: `${normalized * 100}%`,
                  background: `linear-gradient(90deg, #f43f5e, #64748b 50%, #3b82f6)`,
                  animationDelay: `${i * 100}ms`,
                }} />
            </div>
            <span className="text-xs font-mono w-16 text-right"
              style={{ color }}>{val.toFixed(4)}</span>
          </div>
        );
      })}
    </div>
  );
}

export default function QuantumCircuitPage() {
  const [circuit, setCircuit] = useState(null);
  const [runResult, setRunResult] = useState(null);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [classLabel, setClassLabel] = useState(0);
  const [error, setError] = useState(null);

  useEffect(() => {
    getQuantumCircuit()
      .then(r => { setCircuit(r.data); setLoading(false); })
      .catch(e => { setError('Failed to load quantum circuit info. Ensure backend is running.'); setLoading(false); });
  }, []);

  const handleRun = async () => {
    setRunning(true); setError(null);
    try {
      const resp = await runQuantumCircuit({ class_label: classLabel, seed: Math.floor(Math.random() * 10000) });
      setRunResult(resp.data);
    } catch (e) {
      setError(e.response?.data?.detail || 'Quantum circuit execution failed.');
    }
    setRunning(false);
  };

  if (loading) return (
    <div className="flex items-center justify-center h-64">
      <Loader2 size={32} className="animate-spin text-accent-purple" />
    </div>
  );

  return (
    <div className="space-y-6">
      <div className="animate-fade-in">
        <h1 className="text-3xl font-bold gradient-text">Quantum Circuit</h1>
        <p className="text-text-secondary mt-1">Live parameterized quantum circuit — PennyLane simulation</p>
      </div>

      {error && (
        <div className="glass-card p-4 border-accent-rose/30 animate-fade-in">
          <p className="text-sm text-accent-rose">{error}</p>
        </div>
      )}

      {circuit && (
        <>
          {/* Circuit Config */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4 stagger-children">
            {[
              { icon: Atom, label: 'Qubits', value: circuit.num_qubits, color: '#8b5cf6' },
              { label: 'Variational Layers', value: circuit.num_layers, color: '#3b82f6' },
              { label: 'Total Gates', value: circuit.total_gates, color: '#06b6d4' },
              { label: 'Trainable Parameters', value: circuit.total_trainable_params, color: '#10b981' },
            ].map((item, i) => (
              <div key={i} className="glass-card p-4 text-center animate-fade-in" style={{ animationDelay: `${i * 80}ms` }}>
                {item.icon && <item.icon size={24} style={{ color: item.color }} className="mx-auto mb-2" />}
                <p className="text-xs text-text-muted">{item.label}</p>
                <p className="text-2xl font-bold" style={{ color: item.color }}>{item.value}</p>
              </div>
            ))}
          </div>

          {/* Interactive SVG Circuit Diagram */}
          <div className="glass-card p-6 animate-fade-in" style={{ animationDelay: '100ms' }}>
            <div className="flex items-center justify-between mb-4">
              <h2 className="text-lg font-semibold text-text-primary flex items-center gap-2">
                <Atom size={18} className="text-accent-purple" /> Circuit Diagram
              </h2>
              <div className="flex items-center gap-3">
                <select value={classLabel} onChange={e => setClassLabel(parseInt(e.target.value))}
                  className="bg-navy-800 border border-border rounded-lg px-3 py-1.5 text-xs text-text-primary focus:border-accent-purple focus:outline-none">
                  <option value={0}>Benign (0)</option>
                  <option value={1}>Malignant (1)</option>
                </select>
                <button onClick={handleRun} disabled={running}
                  className="flex items-center gap-2 px-4 py-1.5 rounded-lg text-xs font-medium transition-all animate-quantum-glow"
                  style={{
                    background: 'linear-gradient(135deg, #8b5cf620, #3b82f620)',
                    border: '1px solid #8b5cf640',
                    color: '#a78bfa',
                  }}>
                  {running ? <><Loader2 size={14} className="animate-spin" /> Executing...</>
                    : <><Play size={14} /> Run Circuit</>}
                </button>
              </div>
            </div>
            <p className="text-xs text-text-muted mb-4">
              Live quantum circuit — each run executes a real PennyLane simulation with random inputs
            </p>
            <div className="bg-navy-950 rounded-xl p-4 border border-border">
              <QuantumCircuitSVG
                numQubits={circuit.num_qubits}
                numLayers={circuit.num_layers}
                measurements={runResult?.quantum_measurements}
              />
            </div>
          </div>

          {/* Run Results */}
          {runResult && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6 animate-fade-in">
              {/* Measurements */}
              <div className="glass-card p-6">
                <h3 className="text-sm font-semibold text-text-primary mb-4 flex items-center gap-2">
                  <Zap size={16} className="text-accent-blue" /> Pauli-Z Measurements
                </h3>
                <MeasurementBars measurements={runResult.quantum_measurements} />
                <div className="mt-4 p-3 rounded-lg bg-navy-800 space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="text-text-muted">Class</span>
                    <span className={runResult.class_label === 0 ? 'text-accent-emerald' : 'text-accent-rose'}>{runResult.class_name}</span>
                  </div>
                  <div className="flex justify-between text-xs">
                    <span className="text-text-muted">Conditioning Norm</span>
                    <span className="text-text-primary">{runResult.conditioning_vector_norm.toFixed(4)}</span>
                  </div>
                  <div className="flex justify-between text-xs">
                    <span className="text-text-muted">Backend</span>
                    <span className="text-accent-purple-light">{runResult.backend}</span>
                  </div>
                </div>
              </div>

              {/* Bloch Spheres */}
              <div className="glass-card p-6">
                <h3 className="text-sm font-semibold text-text-primary mb-4">Qubit States (Bloch Sphere)</h3>
                <div className="grid grid-cols-2 gap-4">
                  {runResult.bloch_spheres?.map((bs, i) => (
                    <BlochSphere key={i} data={bs} size={110} />
                  ))}
                </div>
              </div>
            </div>
          )}

          {/* Input Angles */}
          {runResult && (
            <div className="glass-card p-6 animate-fade-in">
              <h3 className="text-sm font-semibold text-text-primary mb-4">Input Angles (after projection + sigmoid → [0, π])</h3>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                {runResult.input_angles?.map((angle, i) => (
                  <div key={i} className="p-3 rounded-xl bg-navy-800 border border-border text-center">
                    <p className="text-xs text-text-muted mb-1">q{i} angle</p>
                    <p className="text-lg font-bold text-accent-cyan font-mono">{angle.toFixed(4)}</p>
                    <p className="text-[10px] text-text-muted">{(angle * 180 / Math.PI).toFixed(1)}°</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Trainable Weights */}
          {runResult?.quantum_weights && (
            <div className="glass-card p-6 animate-fade-in">
              <h3 className="text-sm font-semibold text-text-primary mb-4">Trainable Quantum Weights</h3>
              <div className="space-y-3">
                {runResult.quantum_weights.map((layer, i) => (
                  <div key={i} className="p-3 rounded-xl bg-navy-800 border border-border">
                    <p className="text-xs text-accent-purple-light font-medium mb-2">Layer {i}</p>
                    <div className="grid grid-cols-2 gap-3">
                      <div>
                        <p className="text-[10px] text-text-muted mb-1">Rz parameters</p>
                        <div className="flex gap-2 flex-wrap">
                          {layer.rz_params.map((v, j) => (
                            <span key={j} className="text-xs font-mono text-accent-purple-light bg-accent-purple/10 px-2 py-0.5 rounded">
                              {v.toFixed(4)}
                            </span>
                          ))}
                        </div>
                      </div>
                      <div>
                        <p className="text-[10px] text-text-muted mb-1">Ry parameters</p>
                        <div className="flex gap-2 flex-wrap">
                          {layer.ry_params.map((v, j) => (
                            <span key={j} className="text-xs font-mono text-accent-blue-light bg-accent-blue/10 px-2 py-0.5 rounded">
                              {v.toFixed(4)}
                            </span>
                          ))}
                        </div>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Gate Breakdown */}
          <div className="glass-card p-6 animate-fade-in">
            <h2 className="text-lg font-semibold text-text-primary mb-4">Gate Breakdown</h2>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
              {Object.entries(circuit.gate_counts || {}).map(([gate, count]) => (
                <div key={gate} className="p-4 rounded-xl bg-navy-800 border border-border">
                  <p className="text-xs text-text-muted mb-1">{gate}</p>
                  <p className="text-xl font-bold text-text-primary">{count}</p>
                  <div className="h-1 rounded mt-2 bg-gradient-to-r from-accent-blue to-accent-purple"
                    style={{ width: `${Math.min((count / (circuit.total_gates || 1)) * 100 * 2, 100)}%` }} />
                </div>
              ))}
            </div>
          </div>

          {/* Circuit Details */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6 animate-fade-in">
            <div className="glass-card p-6">
              <h2 className="text-lg font-semibold text-text-primary mb-3">Measurements</h2>
              <div className="flex items-center gap-4">
                <span className="text-sm text-text-secondary">{circuit.measurements}</span>
                <span className="text-xs text-text-muted">|</span>
                <span className="text-sm text-text-secondary">Circuit Depth: ~{circuit.circuit_depth}</span>
                <span className="text-xs text-text-muted">|</span>
                <span className="text-sm text-text-secondary">Backend: {circuit.config?.backend || 'default.qubit'}</span>
              </div>
            </div>

            {circuit.description && (
              <div className="glass-card p-6">
                <h2 className="text-lg font-semibold text-text-primary mb-3">Description</h2>
                <p className="text-sm text-text-secondary leading-relaxed">{circuit.description}</p>
              </div>
            )}
          </div>

          {/* Disclaimer */}
          <div className="glass-card p-4 border-accent-purple/20 animate-fade-in">
            <p className="text-[10px] text-text-muted leading-relaxed">{circuit.disclaimer}</p>
          </div>
        </>
      )}
    </div>
  );
}
