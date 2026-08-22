import { useState } from 'react';
import { Search, Upload, Loader2, AlertTriangle, Shield, Target } from 'lucide-react';
import { classifyImage, trainClassifier } from '../services/api';

function ConfidenceGauge({ value, className }) {
  const radius = 45;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference - (value * circumference);
  const color = value > 0.8 ? '#10b981' : value > 0.5 ? '#f59e0b' : '#f43f5e';
  
  return (
    <div className={`relative inline-flex items-center justify-center ${className}`}>
      <svg width={120} height={120} viewBox="0 0 120 120">
        <circle cx={60} cy={60} r={radius} fill="none" stroke="#1a1f4a" strokeWidth={8} />
        <circle cx={60} cy={60} r={radius} fill="none" stroke={color} strokeWidth={8}
          strokeLinecap="round" strokeDasharray={circumference} strokeDashoffset={offset}
          transform="rotate(-90 60 60)" style={{ transition: 'stroke-dashoffset 1s ease-out' }} />
      </svg>
      <div className="absolute text-center">
        <p className="text-2xl font-bold" style={{ color }}>{(value * 100).toFixed(1)}%</p>
        <p className="text-[9px] text-text-muted">confidence</p>
      </div>
    </div>
  );
}

export default function ClassificationPage() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [trainingMode, setTrainingMode] = useState('real_only');
  const [trainEpochs, setTrainEpochs] = useState(30);
  const [isTraining, setIsTraining] = useState(false);

  const handleFile = (e) => {
    const f = e.target.files[0];
    if (f) {
      setFile(f);
      setPreview(URL.createObjectURL(f));
      setResult(null);
    }
  };

  const handleClassify = async () => {
    if (!file) return;
    setLoading(true); setError(null);
    try {
      const resp = await classifyImage(file);
      setResult(resp.data);
    } catch (e) {
      setError(e.response?.data?.detail || 'Classification failed');
    }
    setLoading(false);
  };

  const handleTrain = async () => {
    setIsTraining(true); setError(null);
    try {
      await trainClassifier({ epochs: trainEpochs, training_mode: trainingMode });
    } catch (e) {
      setError(e.response?.data?.detail || 'Training failed');
    }
    setIsTraining(false);
  };

  return (
    <div className="space-y-6">
      <div className="animate-fade-in">
        <h1 className="text-3xl font-bold gradient-text">Classification</h1>
        <p className="text-text-secondary mt-1">Upload and classify breast histopathology images</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Upload & Predict */}
        <div className="space-y-4">
          <div className="glass-card p-6 space-y-4 animate-fade-in">
            <h2 className="text-sm font-semibold flex items-center gap-2"><Search size={16} /> Classify Image</h2>
            
            <label className="block border-2 border-dashed border-border rounded-xl p-8 text-center cursor-pointer hover:border-accent-blue/40 transition-colors">
              <input type="file" accept="image/*" onChange={handleFile} className="hidden" />
              <Upload size={32} className="mx-auto mb-3 text-text-muted" />
              <p className="text-sm text-text-secondary">{file ? file.name : 'Click to upload histopathology image'}</p>
              <p className="text-xs text-text-muted mt-1">PNG, JPG, TIFF supported</p>
            </label>

            {preview && (
              <div className="rounded-xl overflow-hidden border border-border">
                <img src={preview} alt="Upload" className="w-full max-h-64 object-contain bg-navy-800" />
              </div>
            )}

            <button onClick={handleClassify} disabled={!file || loading} className="btn-primary w-full flex items-center justify-center gap-2">
              {loading ? <><Loader2 size={16} className="animate-spin" /> Classifying...</> : <><Target size={16} /> Predict</>}
            </button>
          </div>

          {/* Training */}
          <div className="glass-card p-6 space-y-4 animate-fade-in" style={{ animationDelay: '100ms' }}>
            <h2 className="text-sm font-semibold flex items-center gap-2"><Shield size={16} className="text-accent-blue" /> Train Classifier</h2>
            <div>
              <label className="text-xs text-text-secondary mb-1 block">Training Mode</label>
              <select value={trainingMode} onChange={e => setTrainingMode(e.target.value)}
                className="w-full bg-navy-800 border border-border rounded-lg px-3 py-2 text-sm text-text-primary focus:border-accent-blue focus:outline-none">
                <option value="real_only">Mode A — Real Data Only</option>
                <option value="real_synthetic">Mode B — Real + Synthetic Data</option>
              </select>
            </div>
            <div>
              <label className="text-xs text-text-secondary mb-1 block">Epochs</label>
              <input type="number" min={1} max={100} value={trainEpochs} onChange={e => setTrainEpochs(parseInt(e.target.value))}
                className="w-full bg-navy-800 border border-border rounded-lg px-3 py-2 text-sm text-text-primary focus:border-accent-blue focus:outline-none" />
            </div>
            <button onClick={handleTrain} disabled={isTraining} className="btn-secondary w-full flex items-center justify-center gap-2">
              {isTraining ? <><Loader2 size={16} className="animate-spin" /> Starting...</> : 'Train EfficientNet-B0'}
            </button>
          </div>
        </div>

        {/* Results */}
        <div>
          {error && (
            <div className="glass-card p-4 border-accent-rose/30 mb-4 animate-fade-in">
              <p className="text-sm text-accent-rose">{error}</p>
            </div>
          )}

          {result && (
            <div className="glass-card p-6 space-y-4 animate-fade-in">
              <h2 className="text-sm font-semibold text-text-primary">Prediction Result</h2>

              {result.warning && (
                <div className="p-3 rounded-lg bg-accent-amber/10 border border-accent-amber/20 flex items-start gap-2">
                  <AlertTriangle size={16} className="text-accent-amber mt-0.5" />
                  <p className="text-xs text-accent-amber">{result.warning}</p>
                </div>
              )}

              {/* Prediction with gauge */}
              <div className="flex items-center justify-center gap-8 py-4">
                <ConfidenceGauge value={result.confidence} />
                <div className="text-center">
                  <p className={`text-3xl font-bold ${result.class === 0 ? 'text-accent-emerald' : 'text-accent-rose'}`}>
                    {result.class_name}
                  </p>
                  <p className="text-sm text-text-muted mt-1">Prediction</p>
                </div>
              </div>

              {/* Probability Bars */}
              <div className="space-y-3">
                {Object.entries(result.probabilities || {}).map(([cls, prob]) => (
                  <div key={cls}>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="text-text-secondary">{cls}</span>
                      <span className="text-text-primary font-medium">{(prob * 100).toFixed(1)}%</span>
                    </div>
                    <div className="h-3 bg-navy-800 rounded-full overflow-hidden">
                      <div className="h-full rounded-full bg-gradient-to-r from-accent-blue to-accent-purple transition-all duration-1000"
                        style={{ width: `${prob * 100}%` }} />
                    </div>
                  </div>
                ))}
              </div>

              {/* Disclaimer */}
              <p className="text-[10px] text-text-muted leading-relaxed border-t border-border pt-3 mt-3">{result.disclaimer}</p>
            </div>
          )}

          {!result && !error && (
            <div className="glass-card p-16 text-center animate-fade-in">
              <Search size={48} className="text-text-muted mx-auto mb-4" />
              <p className="text-text-muted">Upload an image and click "Predict"</p>
              <p className="text-xs text-text-muted mt-2">EfficientNet-B0 classifier with pretrained ImageNet weights</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
