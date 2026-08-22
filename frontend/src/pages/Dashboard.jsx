import { useState, useEffect } from 'react';
import { Activity, Cpu, Image, BarChart3, Atom, AlertTriangle, Zap, Database, Sparkles, Search, Brain, ArrowRight } from 'lucide-react';
import { getHealth, getTrainingStatus } from '../services/api';

const PIPELINE_STEPS = [
  { icon: Database, label: 'BreakHis\nDataset', color: '#3b82f6', desc: '2013 histopathology images' },
  { icon: Image, label: 'Preprocess', color: '#06b6d4', desc: 'Resize, augment, normalize' },
  { icon: Atom, label: 'Quantum\nPQC', color: '#8b5cf6', desc: 'PennyLane parameterized circuit' },
  { icon: Zap, label: 'DDPM\nDiffusion', color: '#60a5fa', desc: 'Denoising diffusion model' },
  { icon: Sparkles, label: 'GAN\nRefiner', color: '#10b981', desc: 'Texture & detail refinement' },
  { icon: Image, label: 'Synthetic\nImages', color: '#f59e0b', desc: 'Generated histopathology' },
  { icon: Search, label: 'EfficientNet\nB0', color: '#f43f5e', desc: 'Classification backbone' },
  { icon: Brain, label: 'Grad-CAM', color: '#a78bfa', desc: 'Visual explanations' },
];

function PipelineVisualization() {
  const [activeStep, setActiveStep] = useState(0);

  useEffect(() => {
    const timer = setInterval(() => setActiveStep(s => (s + 1) % PIPELINE_STEPS.length), 2000);
    return () => clearInterval(timer);
  }, []);

  return (
    <div className="glass-card p-6 overflow-hidden">
      <h2 className="text-lg font-semibold text-text-primary mb-6 flex items-center gap-2">
        <Zap size={18} className="text-accent-purple" />
        Pipeline Architecture
      </h2>
      <div className="flex items-center justify-between gap-1 overflow-x-auto pb-2">
        {PIPELINE_STEPS.map((step, i) => {
          const Icon = step.icon;
          const isActive = i === activeStep;
          const isPast = i < activeStep;
          return (
            <div key={i} className="flex items-center flex-shrink-0">
              <div
                className={`relative flex flex-col items-center gap-2 p-3 rounded-xl transition-all duration-500 cursor-default min-w-[80px]
                  ${isActive ? 'scale-110 z-10' : 'scale-100'}
                `}
                style={{
                  background: isActive ? `${step.color}15` : 'transparent',
                  borderColor: isActive ? step.color : 'transparent',
                  border: isActive ? `1px solid ${step.color}40` : '1px solid transparent',
                  boxShadow: isActive ? `0 0 20px ${step.color}20` : 'none',
                }}
              >
                <div
                  className="p-2 rounded-lg transition-all duration-300"
                  style={{
                    background: `${step.color}${isActive ? '30' : '15'}`,
                  }}
                >
                  <Icon size={18} style={{ color: step.color }} />
                </div>
                <span className="text-[10px] text-center leading-tight whitespace-pre-line"
                  style={{ color: isActive || isPast ? step.color : '#94a3b8' }}>
                  {step.label}
                </span>
                {isActive && (
                  <span className="text-[9px] text-text-muted text-center absolute -bottom-4 left-0 right-0 whitespace-nowrap">
                    {step.desc}
                  </span>
                )}
              </div>
              {i < PIPELINE_STEPS.length - 1 && (
                <ArrowRight size={14} className="flex-shrink-0 mx-0.5"
                  style={{
                    color: i < activeStep ? PIPELINE_STEPS[i + 1].color : '#252b5e',
                    transition: 'color 0.5s',
                  }}
                />
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

function MetricCard({ icon: Icon, label, value, subtitle, color = 'blue', delay = 0 }) {
  const colorMap = {
    blue: { bg: 'from-accent-blue/20 to-accent-blue/5', border: 'border-accent-blue/20', icon: '#3b82f6' },
    purple: { bg: 'from-accent-purple/20 to-accent-purple/5', border: 'border-accent-purple/20', icon: '#8b5cf6' },
    cyan: { bg: 'from-accent-cyan/20 to-accent-cyan/5', border: 'border-accent-cyan/20', icon: '#06b6d4' },
    emerald: { bg: 'from-accent-emerald/20 to-accent-emerald/5', border: 'border-accent-emerald/20', icon: '#10b981' },
    rose: { bg: 'from-accent-rose/20 to-accent-rose/5', border: 'border-accent-rose/20', icon: '#f43f5e' },
    amber: { bg: 'from-accent-amber/20 to-accent-amber/5', border: 'border-accent-amber/20', icon: '#f59e0b' },
  };
  const c = colorMap[color] || colorMap.blue;
  return (
    <div
      className={`rounded-2xl p-5 bg-gradient-to-br ${c.bg} ${c.border} border transition-all hover:scale-[1.02] animate-fade-in`}
      style={{ animationDelay: `${delay}ms` }}
    >
      <div className="flex items-center gap-3 mb-3">
        <div className="p-2 rounded-lg" style={{ background: `${c.icon}15` }}>
          <Icon size={18} style={{ color: c.icon }} />
        </div>
        <span className="text-sm text-text-secondary">{label}</span>
      </div>
      <p className="text-2xl font-bold text-text-primary">{value ?? '—'}</p>
      {subtitle && <p className="text-xs text-text-muted mt-1">{subtitle}</p>}
    </div>
  );
}

function TrainingStatusBar({ name, status }) {
  if (!status?.running && !status?.progress) return null;
  return (
    <div className="glass-card p-4 animate-fade-in">
      <div className="flex items-center justify-between mb-2">
        <span className="text-sm font-medium text-text-primary capitalize">{name} Training</span>
        <span className="status-badge status-training">
          {status.running ? `Epoch ${status.epoch}/${status.total_epochs}` : 'Completed'}
        </span>
      </div>
      <div className="w-full h-2 bg-navy-800 rounded-full overflow-hidden">
        <div className="h-full rounded-full transition-all duration-500 bg-gradient-to-r from-accent-blue to-accent-purple"
          style={{ width: `${Math.min(status.progress || 0, 100)}%` }} />
      </div>
      {status.loss != null && <p className="text-xs text-text-muted mt-1">Loss: {status.loss.toFixed(4)}</p>}
    </div>
  );
}

export default function Dashboard() {
  const [health, setHealth] = useState(null);
  const [training, setTraining] = useState({});
  const [error, setError] = useState(null);

  useEffect(() => {
    getHealth().then(r => setHealth(r.data)).catch(e => setError('Backend not running. Start with: uvicorn backend.main:app --reload'));
    const interval = setInterval(() => {
      getTrainingStatus().then(r => setTraining(r.data)).catch(() => {});
    }, 3000);
    return () => clearInterval(interval);
  }, []);

  const gpu = health?.gpu_info || {};

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="animate-fade-in">
        <h1 className="text-3xl font-bold gradient-text">Dashboard</h1>
        <p className="text-text-secondary mt-1">
          Quantum Diffusion-Enhanced GAN — Synthetic Breast Histopathology Research
        </p>
      </div>

      {error && (
        <div className="glass-card p-4 border-accent-amber/30 flex items-center gap-3 animate-fade-in">
          <AlertTriangle size={18} className="text-accent-amber" />
          <p className="text-sm text-accent-amber">{error}</p>
        </div>
      )}

      {/* Metrics Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard icon={Activity} label="Status" value={health ? 'Online' : 'Offline'}
          subtitle={health ? 'Backend running' : 'Start backend'} color={health ? 'emerald' : 'rose'} delay={0} />
        <MetricCard icon={Cpu} label="GPU" value={gpu.gpu_name?.replace('NVIDIA GeForce ', '') || 'N/A'}
          subtitle={gpu.vram_total_gb ? `${gpu.vram_total_gb} GB VRAM` : undefined} color="purple" delay={100} />
        <MetricCard icon={Atom} label="Quantum Qubits" value={health?.config_summary?.num_qubits || 4}
          subtitle="Simulated PQC via PennyLane" color="cyan" delay={200} />
        <MetricCard icon={Image} label="Image Size" value={`${health?.config_summary?.image_size || 128}×${health?.config_summary?.image_size || 128}`}
          subtitle="Training resolution" color="blue" delay={300} />
      </div>

      {/* Pipeline Architecture */}
      <PipelineVisualization />

      {/* Training Status */}
      <div className="space-y-3 animate-fade-in" style={{ animationDelay: '200ms' }}>
        <h2 className="text-lg font-semibold text-text-primary">Training Status</h2>
        {Object.entries(training).map(([name, status]) => (
          <TrainingStatusBar key={name} name={name} status={status} />
        ))}
        {Object.values(training).every(s => !s.running && !s.progress) && (
          <div className="glass-card p-6 text-center">
            <p className="text-text-muted">No training in progress</p>
            <p className="text-xs text-text-muted mt-1">Navigate to Generate or Classification to start training</p>
          </div>
        )}
      </div>

      {/* Research Methodology */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4 animate-fade-in" style={{ animationDelay: '300ms' }}>
        <div className="glass-card p-5">
          <div className="flex items-center gap-2 mb-3">
            <div className="p-2 rounded-lg bg-accent-purple/15"><Atom size={16} className="text-accent-purple" /></div>
            <h3 className="text-sm font-semibold text-text-primary">Quantum Conditioning</h3>
          </div>
          <p className="text-xs text-text-muted leading-relaxed">
            Parameterized quantum circuit with {health?.config_summary?.num_qubits || 4} qubits processes latent vectors
            through Ry encoding, Rz/Ry variational layers, and CNOT entanglement gates. Pauli-Z
            expectations produce conditioning vectors for diffusion.
          </p>
        </div>
        <div className="glass-card p-5">
          <div className="flex items-center gap-2 mb-3">
            <div className="p-2 rounded-lg bg-accent-blue/15"><Zap size={16} className="text-accent-blue" /></div>
            <h3 className="text-sm font-semibold text-text-primary">Diffusion + GAN</h3>
          </div>
          <p className="text-xs text-text-muted leading-relaxed">
            DDPM with lightweight UNet (~2M params) generates images from quantum-conditioned noise.
            ResNet-based GAN refiner with PatchGAN discriminator and perceptual loss
            improves texture and detail quality.
          </p>
        </div>
        <div className="glass-card p-5">
          <div className="flex items-center gap-2 mb-3">
            <div className="p-2 rounded-lg bg-accent-emerald/15"><Brain size={16} className="text-accent-emerald" /></div>
            <h3 className="text-sm font-semibold text-text-primary">Explainable Classification</h3>
          </div>
          <p className="text-xs text-text-muted leading-relaxed">
            EfficientNet-B0 classifier with Grad-CAM visualization highlights regions
            influencing predictions. Trained on both real and synthetic data to evaluate
            augmentation benefits.
          </p>
        </div>
      </div>

      {/* Disclaimer */}
      <div className="glass-card p-4 border-accent-purple/20 animate-fade-in" style={{ animationDelay: '400ms' }}>
        <p className="text-xs text-text-muted leading-relaxed">
          <strong className="text-accent-purple-light">Research Disclaimer:</strong> This system generates synthetic histopathology images
          for research purposes. All quantum circuits are simulated on classical hardware via PennyLane. No quantum speedup, quantum advantage,
          or clinical diagnostic capability is claimed. Generated images are labeled as synthetic research data.
        </p>
      </div>
    </div>
  );
}
