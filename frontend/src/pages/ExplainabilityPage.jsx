import { useState } from 'react';
import { Brain, Upload, Loader2, AlertTriangle, Eye, Layers } from 'lucide-react';
import { explainImage } from '../services/api';

export default function ExplainabilityPage() {
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [activeTab, setActiveTab] = useState('overlay');

  const handleFile = (e) => {
    const f = e.target.files[0];
    if (f) { setFile(f); setResult(null); }
  };

  const handleExplain = async () => {
    if (!file) return;
    setLoading(true); setError(null);
    try {
      const resp = await explainImage(file);
      setResult(resp.data);
    } catch (e) {
      setError(e.response?.data?.detail || 'Explanation failed. Ensure classifier is trained.');
    }
    setLoading(false);
  };

  const tabs = [
    { id: 'original', label: 'Original', icon: Eye },
    { id: 'heatmap', label: 'Grad-CAM', icon: Layers },
    { id: 'overlay', label: 'Overlay', icon: Brain },
  ];

  return (
    <div className="space-y-6">
      <div className="animate-fade-in">
        <h1 className="text-3xl font-bold gradient-text">Explainability</h1>
        <p className="text-text-secondary mt-1">Grad-CAM visual explanation of classification predictions</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Upload */}
        <div className="glass-card p-6 space-y-4 animate-fade-in">
          <h2 className="text-sm font-semibold flex items-center gap-2"><Brain size={16} /> Upload Image</h2>
          <label className="block border-2 border-dashed border-border rounded-xl p-8 text-center cursor-pointer hover:border-accent-blue/40 transition-colors">
            <input type="file" accept="image/*" onChange={handleFile} className="hidden" />
            <Upload size={32} className="mx-auto mb-3 text-text-muted" />
            <p className="text-sm text-text-secondary">{file ? file.name : 'Upload histopathology image'}</p>
          </label>

          {/* Color Legend */}
          <div className="p-3 rounded-xl bg-navy-800 border border-border">
            <p className="text-xs text-text-muted mb-2 font-medium">Grad-CAM Heatmap Legend</p>
            <div className="h-3 rounded-full overflow-hidden"
              style={{ background: 'linear-gradient(90deg, #0000ff, #00ffff, #00ff00, #ffff00, #ff0000)' }} />
            <div className="flex justify-between text-[9px] text-text-muted mt-1">
              <span>Low attention</span>
              <span>High attention</span>
            </div>
          </div>

          <button onClick={handleExplain} disabled={!file || loading} className="btn-primary w-full flex items-center justify-center gap-2">
            {loading ? <><Loader2 size={16} className="animate-spin" /> Analyzing...</> : <><Brain size={16} /> Generate Explanation</>}
          </button>
        </div>

        {/* Result */}
        <div className="lg:col-span-2">
          {error && (
            <div className="glass-card p-4 border-accent-rose/30 mb-4 animate-fade-in">
              <p className="text-sm text-accent-rose">{error}</p>
            </div>
          )}

          {result && (
            <div className="space-y-4 animate-fade-in">
              {result.warning && (
                <div className="glass-card p-3 border-accent-amber/20 flex items-start gap-2">
                  <AlertTriangle size={14} className="text-accent-amber mt-0.5" />
                  <p className="text-xs text-accent-amber">{result.warning}</p>
                </div>
              )}

              {/* Prediction Summary */}
              <div className="glass-card p-4 flex items-center justify-between">
                <div>
                  <p className="text-xs text-text-muted">Prediction</p>
                  <p className={`text-2xl font-bold ${result.prediction.class === 0 ? 'text-accent-emerald' : 'text-accent-rose'}`}>
                    {result.prediction.class_name}
                  </p>
                </div>
                <div className="text-right">
                  <p className="text-xs text-text-muted">Confidence</p>
                  <p className="text-2xl font-bold text-text-primary">{(result.prediction.confidence * 100).toFixed(1)}%</p>
                </div>
              </div>

              {/* Image Tabs */}
              <div className="glass-card p-6">
                <div className="flex gap-2 mb-4">
                  {tabs.map(tab => {
                    const TabIcon = tab.icon;
                    return (
                      <button key={tab.id} onClick={() => setActiveTab(tab.id)}
                        className={`px-4 py-2 rounded-lg text-sm transition-all flex items-center gap-2 ${activeTab === tab.id
                          ? 'bg-accent-blue/20 text-accent-blue-light font-medium' : 'text-text-secondary hover:bg-navy-900'}`}>
                        <TabIcon size={14} /> {tab.label}
                      </button>
                    );
                  })}
                </div>
                <div className="rounded-xl overflow-hidden border border-border bg-navy-800">
                  <img src={result[activeTab]} alt={activeTab} className="w-full max-h-[500px] object-contain" />
                </div>
              </div>

              {/* Side-by-side comparison */}
              <div className="glass-card p-6">
                <h3 className="text-sm font-semibold text-text-primary mb-4">Comparison View</h3>
                <div className="grid grid-cols-3 gap-3">
                  {tabs.map(tab => (
                    <div key={tab.id} className="space-y-2 cursor-pointer" onClick={() => setActiveTab(tab.id)}>
                      <p className="text-xs text-text-muted text-center">{tab.label}</p>
                      <div className={`rounded-xl overflow-hidden border transition-all ${activeTab === tab.id ? 'border-accent-blue ring-2 ring-accent-blue/20' : 'border-border'}`}>
                        <img src={result[tab.id]} alt={tab.label} className="w-full aspect-square object-cover" />
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Disclaimer */}
              <div className="glass-card p-4 border-accent-purple/20">
                <p className="text-[10px] text-text-muted">{result.disclaimer}</p>
              </div>
            </div>
          )}

          {!result && !error && (
            <div className="glass-card p-16 text-center animate-fade-in">
              <Brain size={48} className="text-text-muted mx-auto mb-4" />
              <p className="text-text-muted">Upload an image and click "Generate Explanation"</p>
              <p className="text-xs text-text-muted mt-2">Grad-CAM highlights regions that influenced the model's prediction</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
