import { useState, useEffect } from 'react';
import { FlaskConical, Loader2, CheckCircle, Clock, Play, AlertTriangle } from 'lucide-react';
import { getExperiments, runExperiment } from '../services/api';

const STATUS_STYLES = {
  completed: { color: '#10b981', icon: CheckCircle, text: 'Completed' },
  pending: { color: '#f59e0b', icon: Clock, text: 'Pending' },
  running: { color: '#3b82f6', icon: Loader2, text: 'Running' },
  failed: { color: '#f43f5e', icon: AlertTriangle, text: 'Failed' },
};

const EXPERIMENT_CONFIGS = [
  { name: 'Quantum + Diffusion + GAN', key: 'quantum_diffusion_gan', quantum: true, diffusion: true, gan: true },
  { name: 'Classical + Diffusion + GAN', key: 'classical_diffusion_gan', quantum: false, diffusion: true, gan: true },
  { name: 'Quantum + Diffusion Only', key: 'quantum_diffusion', quantum: true, diffusion: true, gan: false },
  { name: 'Classical + Diffusion Only', key: 'classical_diffusion', quantum: false, diffusion: true, gan: false },
];

export default function ExperimentsPage() {
  const [experiments, setExperiments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [runningExp, setRunningExp] = useState(null);
  const [error, setError] = useState(null);

  const fetchExperiments = () => {
    getExperiments()
      .then(r => { setExperiments(r.data?.experiments || []); setLoading(false); })
      .catch(() => { setLoading(false); });
  };

  useEffect(() => { fetchExperiments(); }, []);

  const handleRun = async (config) => {
    setRunningExp(config.key); setError(null);
    try {
      await runExperiment(config);
      fetchExperiments();
    } catch (e) {
      setError(e.response?.data?.detail || 'Experiment failed');
    }
    setRunningExp(null);
  };

  if (loading) return (
    <div className="flex items-center justify-center h-64">
      <Loader2 size={32} className="animate-spin text-accent-blue" />
    </div>
  );

  return (
    <div className="space-y-6">
      <div className="animate-fade-in">
        <h1 className="text-3xl font-bold gradient-text">Experiments</h1>
        <p className="text-text-secondary mt-1">Ablation studies comparing quantum vs classical conditioning</p>
      </div>

      {error && (
        <div className="glass-card p-4 border-accent-rose/30 animate-fade-in">
          <p className="text-sm text-accent-rose">{error}</p>
        </div>
      )}

      {/* Experiment Configs */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {EXPERIMENT_CONFIGS.map((config, i) => (
          <div key={config.key} className="glass-card p-5 animate-fade-in" style={{ animationDelay: `${i * 80}ms` }}>
            <div className="flex items-start justify-between">
              <div>
                <h3 className="text-sm font-semibold text-text-primary">{config.name}</h3>
                <div className="flex gap-2 mt-2">
                  {[
                    { label: 'Quantum', enabled: config.quantum, color: '#8b5cf6' },
                    { label: 'Diffusion', enabled: config.diffusion, color: '#3b82f6' },
                    { label: 'GAN', enabled: config.gan, color: '#10b981' },
                  ].map(badge => (
                    <span key={badge.label} className="text-[10px] px-2 py-0.5 rounded-full font-medium"
                      style={{
                        color: badge.enabled ? badge.color : '#64748b',
                        background: badge.enabled ? `${badge.color}15` : '#1a1f4a',
                        border: `1px solid ${badge.enabled ? badge.color + '30' : '#252b5e'}`,
                      }}>
                      {badge.label} {badge.enabled ? '✓' : '✗'}
                    </span>
                  ))}
                </div>
              </div>
              <button
                onClick={() => handleRun(config)}
                disabled={runningExp === config.key}
                className="p-2 rounded-lg hover:bg-white/5 transition-colors text-text-muted hover:text-accent-blue"
              >
                {runningExp === config.key ? <Loader2 size={16} className="animate-spin" /> : <Play size={16} />}
              </button>
            </div>
          </div>
        ))}
      </div>

      {/* Results Table */}
      <div className="glass-card p-6 animate-fade-in" style={{ animationDelay: '200ms' }}>
        <h2 className="text-lg font-semibold text-text-primary mb-4 flex items-center gap-2">
          <FlaskConical size={18} className="text-accent-cyan" /> Experiment Results
        </h2>
        {experiments.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-border">
                  {['Experiment', 'Status', 'FID ↓', 'KID ↓', 'IS ↑', 'Classifier Acc'].map(h => (
                    <th key={h} className="text-left py-3 px-4 text-xs text-text-muted font-medium">{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {experiments.map((exp, i) => {
                  const st = STATUS_STYLES[exp.status] || STATUS_STYLES.pending;
                  const StIcon = st.icon;
                  return (
                    <tr key={i} className="border-b border-border/50 hover:bg-white/5 transition-colors">
                      <td className="py-3 px-4 text-text-primary">{exp.name}</td>
                      <td className="py-3 px-4">
                        <span className="status-badge" style={{ background: `${st.color}15`, color: st.color }}>
                          <StIcon size={12} className={exp.status === 'running' ? 'animate-spin' : ''} />
                          {st.text}
                        </span>
                      </td>
                      <td className="py-3 px-4 font-mono text-text-secondary">{exp.fid?.toFixed(2) ?? '—'}</td>
                      <td className="py-3 px-4 font-mono text-text-secondary">{exp.kid?.toFixed(4) ?? '—'}</td>
                      <td className="py-3 px-4 font-mono text-text-secondary">{exp.inception_score?.toFixed(2) ?? '—'}</td>
                      <td className="py-3 px-4 font-mono text-text-secondary">
                        {exp.classifier_accuracy ? `${(exp.classifier_accuracy * 100).toFixed(1)}%` : '—'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="text-center py-12">
            <FlaskConical size={48} className="text-text-muted mx-auto mb-4" />
            <p className="text-text-muted">No experiments run yet</p>
            <p className="text-xs text-text-muted mt-2">Click a play button above to start an ablation study</p>
          </div>
        )}
      </div>
    </div>
  );
}
