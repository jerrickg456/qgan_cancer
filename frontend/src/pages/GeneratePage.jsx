import { useEffect, useState } from 'react';
import { Sparkles, Download, Loader2, AlertTriangle, Zap, ArrowRight, CheckCircle2 } from 'lucide-react';
import { generateImages, getModelStatus, trainDiffusion } from '../services/api';

function DiffusionProcessDiagram({ modelStatus }) {
  const quantumDiffusionReady = modelStatus?.diffusion?.quantum?.ready;
  const benignGanReady = modelStatus?.gan?.quantum?.benign?.ready;
  const malignantGanReady = modelStatus?.gan?.quantum?.malignant?.ready;
  const pipelineReady = quantumDiffusionReady && benignGanReady && malignantGanReady;

  return (
    <div className="glass-card p-6 text-center space-y-6">
      <div className="flex items-center justify-center gap-2 mb-2">
        <Zap size={20} className="text-accent-purple" />
        <h3 className="text-sm font-semibold text-text-primary">Generation Pipeline</h3>
      </div>
      <div className="flex items-center justify-center gap-3 flex-wrap">
        {[
          { label: 'Random Noise z', color: '#94a3b8', sub: 'z ~ N(0,1)' },
          { label: 'Quantum PQC', color: '#8b5cf6', sub: 'PennyLane circuit' },
          { label: 'DDPM Denoise', color: '#3b82f6', sub: 'T timesteps' },
          { label: 'GAN Refine', color: '#10b981', sub: 'ResNet refiner' },
          { label: 'Synthetic Image', color: '#b66b09', sub: '64 × 64 output' },
        ].map((step, i) => (
          <div key={i} className="flex items-center gap-3">
            <div className="flex flex-col items-center gap-1 animate-fade-in" style={{ animationDelay: `${i * 150}ms` }}>
              <div className="px-3 py-2 rounded-lg border text-xs font-medium"
                style={{ borderColor: `${step.color}40`, color: step.color, background: `${step.color}10` }}>
                {step.label}
              </div>
              <span className="text-[9px] text-text-muted">{step.sub}</span>
            </div>
            {i < 4 && <ArrowRight size={12} className="text-text-muted flex-shrink-0" />}
          </div>
        ))}
      </div>
      <div className={`p-4 rounded-xl border ${pipelineReady ? 'bg-accent-emerald/5 border-accent-emerald/20' : 'bg-accent-amber/5 border-accent-amber/20'}`}>
        <div className="flex items-start gap-2">
          {pipelineReady
            ? <CheckCircle2 size={16} className="text-accent-emerald mt-0.5 flex-shrink-0" />
            : <AlertTriangle size={16} className="text-accent-amber mt-0.5 flex-shrink-0" />}
          <div className="text-left">
            <p className={`text-sm font-medium ${pipelineReady ? 'text-accent-emerald' : 'text-accent-amber'}`}>
              {pipelineReady ? 'Quantum pipeline ready' : 'Training checkpoints are incomplete'}
            </p>
            <p className="text-xs text-text-muted mt-1">
              {pipelineReady
                ? 'The trained diffusion model and both class-specific GAN refiners are available on this system.'
                : 'Generation is enabled only for combinations with validated local checkpoints.'}
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}

export default function GeneratePage() {
  const [classLabel, setClassLabel] = useState(0);
  const [numImages, setNumImages] = useState(4);
  const [useQuantum, setUseQuantum] = useState(true);
  const [useDiffusion, setUseDiffusion] = useState(true);
  const [useGan, setUseGan] = useState(true);
  const [samplingMethod, setSamplingMethod] = useState('ddim');
  const [seed, setSeed] = useState('');
  const [images, setImages] = useState([]);
  const [generating, setGenerating] = useState(false);
  const [training, setTraining] = useState(false);
  const [trainEpochs, setTrainEpochs] = useState(20);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  const [modelsUntrained, setModelsUntrained] = useState(null);
  const [modelStatus, setModelStatus] = useState(null);

  const refreshModelStatus = async () => {
    try {
      const response = await getModelStatus();
      setModelStatus(response.data);
    } catch {
      setModelStatus(null);
    }
  };

  useEffect(() => {
    refreshModelStatus();
  }, []);

  const className = classLabel === 0 ? 'benign' : 'malignant';
  const conditioningMode = useQuantum ? 'quantum' : 'classical';
  const ganMode = useDiffusion ? conditioningMode : 'gan_only';
  const diffusionReady = !useDiffusion || modelStatus?.diffusion?.[conditioningMode]?.ready;
  const ganReady = !useGan || modelStatus?.gan?.[ganMode]?.[className]?.ready;
  const configurationReady = Boolean(
    modelStatus && (useDiffusion || useGan) && diffusionReady && ganReady
  );

  const handleGenerate = async () => {
    setGenerating(true); setError(null);
    try {
      const resp = await generateImages({
        class_label: classLabel, num_images: numImages,
        use_quantum: useQuantum, use_diffusion: useDiffusion,
        use_gan: useGan, sampling_method: samplingMethod,
        seed: seed ? parseInt(seed) : null,
      });
      setImages(resp.data.images);
      setResult(resp.data);
      // Check if models were trained
      setModelsUntrained(resp.data.models_untrained);
      refreshModelStatus();
    } catch (e) {
      setError(e.response?.data?.detail || 'Generation failed. Ensure backend is running and models are trained.');
    }
    setGenerating(false);
  };

  const handleTrainDiffusion = async () => {
    setTraining(true); setError(null);
    try {
      await trainDiffusion({ epochs: trainEpochs, use_quantum: useQuantum });
      setError(null);
    } catch (e) {
      setError(e.response?.data?.detail || 'Training failed');
    }
    setTraining(false);
  };

  const handleDownload = (imgSrc, idx) => {
    const a = document.createElement('a');
    a.href = imgSrc;
    a.download = `synthetic_${result?.class || 'image'}_${idx}.png`;
    a.click();
  };

  return (
    <div className="space-y-6">
      <div className="animate-fade-in">
        <h1 className="text-3xl font-bold gradient-text">Generate</h1>
        <p className="text-text-secondary mt-1">Generate synthetic breast histopathology images</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Controls */}
        <div className="space-y-4">
          {/* Generation Controls */}
          <div className="glass-card p-6 space-y-4 animate-fade-in">
            <h2 className="text-sm font-semibold text-text-primary flex items-center gap-2"><Sparkles size={16} /> Generation Controls</h2>

            <div>
              <label className="text-xs text-text-secondary mb-1 block">Class</label>
              <select value={classLabel} onChange={e => setClassLabel(parseInt(e.target.value))}
                className="w-full bg-navy-800 border border-border rounded-lg px-3 py-2 text-sm text-text-primary focus:border-accent-blue focus:outline-none">
                <option value={0}>Benign</option>
                <option value={1}>Malignant</option>
              </select>
            </div>

            <div>
              <label className="text-xs text-text-secondary mb-1 block">Number of Images</label>
              <input type="number" min={1} max={16} value={numImages} onChange={e => setNumImages(parseInt(e.target.value))}
                className="w-full bg-navy-800 border border-border rounded-lg px-3 py-2 text-sm text-text-primary focus:border-accent-blue focus:outline-none" />
            </div>

            <div>
              <label className="text-xs text-text-secondary mb-1 block">Sampling Method</label>
              <select value={samplingMethod} onChange={e => setSamplingMethod(e.target.value)}
                className="w-full bg-navy-800 border border-border rounded-lg px-3 py-2 text-sm text-text-primary focus:border-accent-blue focus:outline-none">
                <option value="ddim">DDIM (Faster)</option>
                <option value="ddpm">DDPM (1,000 steps)</option>
              </select>
            </div>

            <div>
              <label className="text-xs text-text-secondary mb-1 block">Seed (optional)</label>
              <input type="text" value={seed} onChange={e => setSeed(e.target.value)} placeholder="Random"
                className="w-full bg-navy-800 border border-border rounded-lg px-3 py-2 text-sm text-text-primary placeholder-text-muted focus:border-accent-blue focus:outline-none" />
            </div>

            {/* Toggles */}
            <div className="space-y-2">
              {[
                { label: 'Quantum Conditioning', state: useQuantum, setter: setUseQuantum, color: '#8b5cf6' },
                { label: 'Diffusion (DDPM)', state: useDiffusion, setter: setUseDiffusion, color: '#3b82f6' },
                { label: 'GAN Refinement', state: useGan, setter: setUseGan, color: '#06b6d4' },
              ].map(({ label, state, setter, color }) => (
                <label key={label} className="flex items-center justify-between cursor-pointer p-2 rounded-lg hover:bg-navy-900">
                  <span className="text-sm text-text-secondary">{label}</span>
                  <div className="w-10 h-5 rounded-full transition-all relative cursor-pointer"
                    style={{ background: state ? `${color}40` : '#d7dde5' }}
                    onClick={() => setter(!state)}>
                    <div className="w-4 h-4 rounded-full absolute top-0.5 transition-all"
                      style={{
                        background: state ? color : '#64748b',
                        left: state ? '20px' : '2px',
                      }} />
                  </div>
                </label>
              ))}
            </div>

            {!configurationReady && (
              <p className="text-xs text-accent-amber leading-relaxed">
                {!modelStatus
                  ? 'Checking local model checkpoints…'
                  : 'This model combination has not been trained. Select Quantum + Diffusion, with optional GAN refinement.'}
              </p>
            )}

            <button onClick={handleGenerate} disabled={generating || !configurationReady} className="btn-primary w-full flex items-center justify-center gap-2">
              {generating ? <><Loader2 size={16} className="animate-spin" /> Generating...</> : <><Sparkles size={16} /> Generate Images</>}
            </button>
          </div>

          {/* Training */}
          <div className="glass-card p-6 space-y-4 animate-fade-in" style={{ animationDelay: '100ms' }}>
            <h2 className="text-sm font-semibold text-text-primary flex items-center gap-2">
              <Zap size={16} className="text-accent-blue" /> Train Diffusion Model
            </h2>
            <p className="text-xs text-text-muted">Train on BreakHis dataset with quantum conditioning</p>
            <div>
              <label className="text-xs text-text-secondary mb-1 block">Epochs</label>
              <input type="number" min={1} max={100} value={trainEpochs} onChange={e => setTrainEpochs(parseInt(e.target.value))}
                className="w-full bg-navy-800 border border-border rounded-lg px-3 py-2 text-sm text-text-primary focus:border-accent-blue focus:outline-none" />
            </div>
            <button onClick={handleTrainDiffusion} disabled={training} className="btn-secondary w-full flex items-center justify-center gap-2">
              {training ? <><Loader2 size={16} className="animate-spin" /> Starting...</> : 'Start Training'}
            </button>
          </div>
        </div>

        {/* Gallery */}
        <div className="lg:col-span-2">
          {error && (
            <div className="glass-card p-4 border-accent-rose/30 mb-4 animate-fade-in">
              <p className="text-sm text-accent-rose">{error}</p>
            </div>
          )}

          {result && (
            <div className="glass-card p-4 mb-4 border-accent-emerald/20 animate-fade-in">
              <div className="flex items-center gap-4 text-xs text-text-muted">
                <span>Class: <strong className={result.class === 'benign' ? 'text-accent-emerald' : 'text-accent-rose'}>{result.class}</strong></span>
                <span>Quantum: {result.config?.quantum ? '✓' : '✗'}</span>
                <span>Diffusion: {result.config?.diffusion ? '✓' : '✗'}</span>
                <span>GAN: {result.config?.gan ? '✓' : '✗'}</span>
              </div>
              <p className="text-[10px] text-accent-amber mt-2">{result.disclaimer}</p>
            </div>
          )}

          {modelsUntrained && (
            <div className="mb-4">
              <div className="glass-card p-4 border-accent-amber/30 animate-fade-in">
                <div className="flex items-start gap-2">
                  <AlertTriangle size={16} className="text-accent-amber mt-0.5 flex-shrink-0" />
                  <div>
                    <p className="text-sm font-medium text-accent-amber">Untrained Model Output</p>
                    <p className="text-xs text-text-muted mt-1">
                      The images below are from an untrained model and appear as noise. This is expected behavior —
                      the model needs to be trained on the BreakHis dataset first. The quantum circuit IS executing
                      and producing conditioning vectors, but the diffusion UNet hasn't learned to denoise yet.
                    </p>
                  </div>
                </div>
              </div>
            </div>
          )}

          <div className="glass-card p-6 animate-fade-in" style={{ animationDelay: '100ms' }}>
            <h2 className="text-sm font-semibold text-text-primary mb-4">Generated Gallery</h2>
            {images.length > 0 ? (
              <div className="grid grid-cols-2 md:grid-cols-4 gap-4 stagger-children">
                {images.map((img, i) => (
                  <div key={i} className="rounded-xl overflow-hidden border border-border group relative animate-scale-in"
                    style={{ animationDelay: `${i * 100}ms` }}>
                    <img src={img} alt={`Synthetic ${i}`} className="w-full aspect-square object-cover" />
                    <div className="absolute inset-0 bg-gradient-to-t from-navy-950/80 to-transparent opacity-0 group-hover:opacity-100 transition-opacity flex items-end justify-center pb-2 gap-2">
                      <span className="text-[10px] px-2 py-0.5 rounded bg-accent-amber/20 text-accent-amber font-medium">SYNTHETIC</span>
                      <button onClick={() => handleDownload(img, i)}
                        className="p-1 rounded bg-white/10 hover:bg-white/20 transition-colors">
                        <Download size={12} className="text-white" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <DiffusionProcessDiagram modelStatus={modelStatus} />
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
