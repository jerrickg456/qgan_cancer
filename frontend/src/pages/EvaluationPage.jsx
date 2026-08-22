import { useState, useEffect } from 'react';
import { BarChart3, Loader2, Award, Target, AlertTriangle, TrendingUp } from 'lucide-react';
import { getEvaluationMetrics } from '../services/api';

function ConfusionMatrixSVG({ matrix, labels = ['Benign', 'Malignant'] }) {
  if (!matrix || !matrix.length) return null;
  const size = 200;
  const cellSize = size / labels.length;
  const maxVal = Math.max(...matrix.flat());

  return (
    <svg viewBox={`0 0 ${size + 80} ${size + 60}`} className="w-full max-w-[300px]">
      {/* Labels */}
      {labels.map((label, i) => (
        <g key={label}>
          <text x={40 + i * cellSize + cellSize / 2} y={20} textAnchor="middle" fill="#94a3b8" fontSize={10}>{label}</text>
          <text x={35} y={45 + i * cellSize + cellSize / 2} textAnchor="end" fill="#94a3b8" fontSize={10}>{label}</text>
        </g>
      ))}
      <text x={40 + size / 2} y={size + 55} textAnchor="middle" fill="#64748b" fontSize={9}>Predicted</text>
      <text x={-40 - size / 2} y={12} textAnchor="middle" fill="#64748b" fontSize={9} transform="rotate(-90)">Actual</text>
      
      {/* Cells */}
      {matrix.map((row, i) => 
        row.map((val, j) => {
          const intensity = maxVal > 0 ? val / maxVal : 0;
          const isCorrect = i === j;
          const color = isCorrect ? `rgba(16,185,129,${0.2 + intensity * 0.6})` : `rgba(244,63,94,${0.1 + intensity * 0.5})`;
          return (
            <g key={`${i}-${j}`}>
              <rect x={40 + j * cellSize} y={30 + i * cellSize} width={cellSize - 2} height={cellSize - 2}
                fill={color} rx={6} style={{ animation: `fadeIn 0.5s ease-out ${(i * 2 + j) * 100}ms both` }} />
              <text x={40 + j * cellSize + cellSize / 2} y={30 + i * cellSize + cellSize / 2 + 4}
                textAnchor="middle" fill="#f1f5f9" fontSize={14} fontWeight={600}>{val}</text>
            </g>
          );
        })
      )}
    </svg>
  );
}

function MetricBadge({ label, value, color = '#3b82f6', unit = '%' }) {
  const display = unit === '%' ? `${(value * 100).toFixed(1)}%` : value?.toFixed?.(4) ?? value;
  return (
    <div className="p-4 rounded-xl bg-navy-800 border border-border text-center animate-fade-in">
      <p className="text-xs text-text-muted mb-1">{label}</p>
      <p className="text-xl font-bold" style={{ color }}>{display}</p>
    </div>
  );
}

export default function EvaluationPage() {
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    getEvaluationMetrics()
      .then(r => { setMetrics(r.data); setLoading(false); })
      .catch(e => { setError('No evaluation results yet. Train models and run evaluation first.'); setLoading(false); });
  }, []);

  if (loading) return (
    <div className="flex items-center justify-center h-64">
      <Loader2 size={32} className="animate-spin text-accent-blue" />
    </div>
  );

  return (
    <div className="space-y-6">
      <div className="animate-fade-in">
        <h1 className="text-3xl font-bold gradient-text">Evaluation</h1>
        <p className="text-text-secondary mt-1">Model performance metrics and quality evaluation</p>
      </div>

      {error && (
        <div className="glass-card p-6 text-center animate-fade-in">
          <AlertTriangle size={32} className="text-accent-amber mx-auto mb-3" />
          <p className="text-text-secondary">{error}</p>
          <p className="text-xs text-text-muted mt-2">
            Generation quality metrics (FID, KID) require generating images first.
            Classification metrics require training the classifier.
          </p>
        </div>
      )}

      {metrics && (
        <>
          {/* Generation Quality */}
          {metrics.generation && (
            <div className="glass-card p-6 space-y-4 animate-fade-in">
              <h2 className="text-lg font-semibold flex items-center gap-2">
                <TrendingUp size={18} className="text-accent-blue" /> Generation Quality
              </h2>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                <MetricBadge label="FID ↓" value={metrics.generation.fid} color="#3b82f6" unit="" />
                <MetricBadge label="KID ↓" value={metrics.generation.kid} color="#8b5cf6" unit="" />
                <MetricBadge label="IS ↑" value={metrics.generation.inception_score} color="#06b6d4" unit="" />
                <MetricBadge label="SSIM ↑" value={metrics.generation.ssim} color="#10b981" unit="" />
              </div>
            </div>
          )}

          {/* Classification Metrics */}
          {metrics.classification && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6 animate-fade-in" style={{ animationDelay: '100ms' }}>
              <div className="glass-card p-6 space-y-4">
                <h2 className="text-lg font-semibold flex items-center gap-2">
                  <Target size={18} className="text-accent-emerald" /> Classification Metrics
                </h2>
                <div className="grid grid-cols-2 gap-3">
                  <MetricBadge label="Accuracy" value={metrics.classification.accuracy} color="#10b981" />
                  <MetricBadge label="Precision" value={metrics.classification.precision} color="#3b82f6" />
                  <MetricBadge label="Recall" value={metrics.classification.recall} color="#8b5cf6" />
                  <MetricBadge label="F1 Score" value={metrics.classification.f1} color="#06b6d4" />
                  {metrics.classification.auc_roc && (
                    <MetricBadge label="AUC-ROC" value={metrics.classification.auc_roc} color="#f59e0b" />
                  )}
                </div>
              </div>

              {/* Confusion Matrix */}
              <div className="glass-card p-6 space-y-4">
                <h2 className="text-lg font-semibold flex items-center gap-2">
                  <Award size={18} className="text-accent-purple" /> Confusion Matrix
                </h2>
                <div className="flex justify-center">
                  <ConfusionMatrixSVG matrix={metrics.classification.confusion_matrix} />
                </div>
              </div>
            </div>
          )}

          {/* Memorization Check */}
          {metrics.memorization && (
            <div className="glass-card p-6 animate-fade-in" style={{ animationDelay: '200ms' }}>
              <h2 className="text-lg font-semibold text-text-primary mb-4">Memorization Check</h2>
              <div className="grid grid-cols-3 gap-4">
                <MetricBadge label="Avg SSIM" value={metrics.memorization.avg_ssim} color="#f59e0b" unit="" />
                <MetricBadge label="Max SSIM" value={metrics.memorization.max_ssim} color="#f43f5e" unit="" />
                <MetricBadge label="Status" value={metrics.memorization.passed ? 'Passed ✓' : 'Warning ⚠'} 
                  color={metrics.memorization.passed ? '#10b981' : '#f43f5e'} unit="" />
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
