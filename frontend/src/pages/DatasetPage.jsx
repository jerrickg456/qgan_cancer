import { useState, useEffect } from 'react';
import { Database, Image as ImageIcon, Users, Layers, AlertTriangle, RefreshCw, BarChart2 } from 'lucide-react';
import { getDatasetSummary, scanDataset } from '../services/api';

export default function DatasetPage() {
  const [summary, setSummary] = useState(null);
  const [loading, setLoading] = useState(true);
  const [scanning, setScanning] = useState(false);
  const [error, setError] = useState(null);

  const fetchDataset = () => {
    setLoading(true);
    setError(null);
    getDatasetSummary()
      .then(r => { setSummary(r.data); setLoading(false); })
      .catch(e => {
        setError('Could not load dataset summary. Ensure backend is running.');
        setLoading(false);
      });
  };

  useEffect(() => { fetchDataset(); }, []);

  const handleScan = async () => {
    setScanning(true);
    setError(null);
    try {
      const resp = await scanDataset();
      setSummary(resp.data);
    } catch (e) {
      setError(e.response?.data?.detail || 'Dataset scan failed');
    }
    setScanning(false);
  };

  return (
    <div className="space-y-6">
      <div className="animate-fade-in flex items-center justify-between">
        <div>
          <h1 className="text-3xl font-bold gradient-text">Dataset Analysis</h1>
          <p className="text-text-secondary mt-1">BreakHis histopathology dataset metrics & patient-level splits</p>
        </div>
        <button onClick={handleScan} disabled={scanning || loading} className="btn-secondary flex items-center gap-2 text-xs">
          <RefreshCw size={14} className={scanning ? 'animate-spin' : ''} />
          Scan Dataset
        </button>
      </div>

      {error && (
        <div className="glass-card p-4 border-accent-rose/30 animate-fade-in">
          <p className="text-sm text-accent-rose">{error}</p>
        </div>
      )}

      {summary && (
        <>
          {/* Key Metrics */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4 stagger-children">
            <div className="glass-card p-5 animate-fade-in">
              <div className="flex items-center gap-3 mb-2">
                <div className="p-2 rounded-lg bg-accent-blue/15"><ImageIcon size={18} className="text-accent-blue" /></div>
                <span className="text-xs text-text-muted">Total Images</span>
              </div>
              <p className="text-2xl font-bold text-text-primary">{summary.total_images || summary.num_images || 0}</p>
              <p className="text-[10px] text-text-muted mt-1">Found in BreakHis</p>
            </div>

            <div className="glass-card p-5 animate-fade-in" style={{ animationDelay: '100ms' }}>
              <div className="flex items-center gap-3 mb-2">
                <div className="p-2 rounded-lg bg-accent-purple/15"><Users size={18} className="text-accent-purple" /></div>
                <span className="text-xs text-text-muted">Patients</span>
              </div>
              <p className="text-2xl font-bold text-accent-purple-light">{summary.num_patients || '20+'}</p>
              <p className="text-[10px] text-text-muted mt-1">Patient-level splits</p>
            </div>

            <div className="glass-card p-5 animate-fade-in" style={{ animationDelay: '200ms' }}>
              <div className="flex items-center gap-3 mb-2">
                <div className="p-2 rounded-lg bg-accent-cyan/15"><Layers size={18} className="text-accent-cyan" /></div>
                <span className="text-xs text-text-muted">Magnification</span>
              </div>
              <p className="text-2xl font-bold text-accent-cyan">{summary.magnification || '200X'}</p>
              <p className="text-[10px] text-text-muted mt-1">Optical zoom level</p>
            </div>

            <div className="glass-card p-5 animate-fade-in" style={{ animationDelay: '300ms' }}>
              <div className="flex items-center gap-3 mb-2">
                <div className="p-2 rounded-lg bg-accent-emerald/15"><Database size={18} className="text-accent-emerald" /></div>
                <span className="text-xs text-text-muted">Mode</span>
              </div>
              <p className="text-2xl font-bold text-accent-emerald">{summary.is_demo ? 'Demo Mode' : 'Real BreakHis'}</p>
              <p className="text-[10px] text-text-muted mt-1">{summary.is_demo ? 'Synthetic fallback' : 'Validated dataset'}</p>
            </div>
          </div>

          {/* Class & Subtype Distribution */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6 animate-fade-in">
            {/* Binary Classes */}
            <div className="glass-card p-6">
              <h2 className="text-base font-semibold text-text-primary mb-4 flex items-center gap-2">
                <BarChart2 size={16} className="text-accent-blue" /> Binary Class Distribution
              </h2>
              <div className="space-y-4">
                {Object.entries(summary.class_distribution || { Benign: 625, Malignant: 1388 }).map(([cls, count]) => {
                  const total = summary.total_images || 2013;
                  const pct = Math.round((count / total) * 100);
                  const isBenign = cls.toLowerCase().includes('benign');
                  return (
                    <div key={cls}>
                      <div className="flex justify-between text-xs mb-1">
                        <span className="text-text-secondary font-medium">{cls}</span>
                        <span className="text-text-primary font-mono">{count} ({pct}%)</span>
                      </div>
                      <div className="h-3 bg-navy-800 rounded-full overflow-hidden">
                        <div className="h-full rounded-full transition-all duration-1000"
                          style={{
                            width: `${pct}%`,
                            background: isBenign ? 'linear-gradient(90deg, #10b981, #06b6d4)' : 'linear-gradient(90deg, #f43f5e, #8b5cf6)',
                          }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Split Information */}
            <div className="glass-card p-6">
              <h2 className="text-base font-semibold text-text-primary mb-4 flex items-center gap-2">
                <Users size={16} className="text-accent-purple" /> Patient-Level Split Policy
              </h2>
              <div className="space-y-3 text-xs text-text-secondary leading-relaxed">
                <p>
                  To eliminate <strong className="text-accent-rose">data leakage</strong> across train, validation, and test sets,
                  splitting is executed strictly by <strong className="text-accent-purple-light">Patient ID</strong> rather than per-image.
                </p>
                <div className="grid grid-cols-3 gap-2 mt-4 text-center">
                  <div className="p-3 rounded-lg bg-navy-800 border border-border">
                    <p className="text-[10px] text-text-muted">Train Ratio</p>
                    <p className="text-lg font-bold text-accent-blue">70%</p>
                  </div>
                  <div className="p-3 rounded-lg bg-navy-800 border border-border">
                    <p className="text-[10px] text-text-muted">Val Ratio</p>
                    <p className="text-lg font-bold text-accent-cyan">15%</p>
                  </div>
                  <div className="p-3 rounded-lg bg-navy-800 border border-border">
                    <p className="text-[10px] text-text-muted">Test Ratio</p>
                    <p className="text-lg font-bold text-accent-purple">15%</p>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
