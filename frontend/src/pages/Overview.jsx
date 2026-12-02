import { useEffect, useState } from 'react';
import { useTheme } from '../context/Theme';
import { Link } from 'react-router-dom';
import {
  ArrowRight, Atom, BarChart3, Brain, CheckCircle2, Circle, Cpu, Database, Dumbbell,
  ImageIcon, Layers, ScanSearch, Sparkles,
} from 'lucide-react';
import Aurora from '../components/reactbits/Aurora/Aurora';
import SplitText from '../components/reactbits/SplitText/SplitText';
import DecryptedText from '../components/reactbits/DecryptedText/DecryptedText';
import StarBorder from '../components/reactbits/StarBorder/StarBorder';
import { JobCard, Panel, Stat } from '../components/ui';
import { useAppState } from '../context/AppState';
import { getDatasetSummary, getExperiments } from '../services/api';

function Step({ done, partial, index, title, detail, to, cta }) {
  return (
    <div className="flex items-start gap-4 rounded-2xl border border-[var(--color-line)] bg-inset p-4 transition-colors hover:border-[var(--color-line-strong)]">
      <div className="mt-0.5 shrink-0">
        {done ? <CheckCircle2 size={20} className="text-ok" /> : partial ? <Circle size={20} className="text-warn" /> : <Circle size={20} className="text-[var(--color-text-faint)]" />}
      </div>
      <div className="min-w-0 flex-1">
        <p className="text-sm font-semibold text-strong"><span className="mono mr-2 text-[var(--color-text-faint)]">{String(index).padStart(2, '0')}</span>{title}</p>
        <p className="mt-1 text-xs leading-relaxed text-[var(--color-text-dim)]">{detail}</p>
      </div>
      <Link to={to} className="btn btn-ghost btn-sm shrink-0">{cta}<ArrowRight size={13} /></Link>
    </div>
  );
}

export default function Overview() {
  const { isDark } = useTheme();
  const { status, health, activeJobs, jobs, version } = useAppState();
  const [dataset, setDataset] = useState(null);
  const [experiments, setExperiments] = useState(null);

  useEffect(() => {
    getDatasetSummary().then(({ data }) => setDataset(data)).catch(() => setDataset(null));
    getExperiments().then(({ data }) => setExperiments(data)).catch(() => {});
  }, [version]);

  const synth = status?.synthetic_counts || {};
  const totalSynthetic = Object.values(synth).reduce((acc, c) => acc + (c.benign || 0) + (c.malignant || 0), 0);
  const classifiers = status?.classifiers || {};
  const trainedRegimes = Object.entries(classifiers).filter(([, c]) => c.ready).map(([k]) => k);
  const qDiff = status?.diffusion?.quantum;
  const qGan = status?.gan?.quantum;
  const ganReady = qGan && qGan.benign.ready && qGan.malignant.ready;
  const cSynth = synth.C || {};
  const measuredGen = experiments?.generation?.some((g) => g.fid !== null && g.fid !== undefined);
  const c4 = experiments?.classifier?.find((c) => c.id === 'C4');

  const steps = [
    { title: 'Prepare BreakHis with patient-level splits', detail: dataset ? `${dataset.total_images.toLocaleString()} images · ${dataset.num_patients} patients · zero cross-split leakage.` : 'Build the manifest so no patient appears in more than one split.', done: !!dataset, to: '/dataset', cta: 'Dataset' },
    { title: 'Train the quantum-conditioned diffusion model', detail: qDiff?.ready ? `Checkpoint ready · ${qDiff.epochs_completed ?? '?'} of ${qDiff.required_epochs} planned epochs completed.` : 'DDPM UNet conditioned by the 4-qubit PQC, trained on train patients only.', done: qDiff?.training_complete, partial: qDiff?.ready && !qDiff?.training_complete, to: '/training', cta: 'Train' },
    { title: 'Train class-specific GAN refiners', detail: ganReady ? 'Benign and malignant refiners are ready.' : 'Residual PatchGAN refiners sharpen diffusion samples per class.', done: ganReady, partial: qGan && (qGan.benign.ready || qGan.malignant.ready), to: '/training', cta: 'Train' },
    { title: 'Generate a labelled synthetic dataset', detail: (cSynth.benign || 0) + (cSynth.malignant || 0) > 0 ? `${cSynth.benign || 0} benign + ${cSynth.malignant || 0} malignant quantum synthetic images saved with provenance.` : 'Batch-generate benign and malignant images into data/generated/C.', done: cSynth.benign > 0 && cSynth.malignant > 0, partial: cSynth.benign > 0 || cSynth.malignant > 0, to: '/generate', cta: 'Generate' },
    { title: 'Train the classifier on real data (C1)', detail: classifiers.C1?.ready ? 'Real-only EfficientNet-B0 baseline is trained.' : 'Baseline EfficientNet-B0 on real train patients.', done: classifiers.C1?.ready, to: '/training', cta: 'Train' },
    { title: 'Train real + synthetic classifier (C4)', detail: classifiers.C4?.ready ? `Trained with ${c4?.synthetic_training_images ?? 'synthetic'} quantum synthetic images added to training.` : 'Adds quantum synthetic images to classifier training data only.', done: classifiers.C4?.ready, to: '/training', cta: 'Train' },
    { title: 'Evaluate and compare', detail: measuredGen ? 'FID / KID / realism measured — compare C1 vs C4 on held-out test patients.' : 'Measure FID, KID, realism and memorization; compare classifier regimes.', done: measuredGen, to: '/results', cta: 'Results' },
  ];
  const completed = steps.filter((s) => s.done).length;

  return (
    <div className="fade-in space-y-6">
      <section className="panel relative overflow-hidden">
        <div className="absolute inset-0 opacity-80">
          <Aurora colorStops={['#7c3aed', '#22d3ee', '#db2777']} amplitude={1.1} blend={0.55} speed={0.6} mouseInteraction={false} />
        </div>
        <div className="hero-fade absolute inset-0" />
        <div className="relative px-6 pb-8 pt-16 sm:px-10 sm:pt-24">
          <p className="eyebrow">Final-year research project · BreakHis</p>
          <SplitText
            tag="h1"
            text="Quantum-conditioned diffusion for breast histopathology"
            className="display mt-3 max-w-4xl text-4xl font-semibold leading-[1.05] text-strong sm:text-5xl"
            textAlign="left"
            delay={22}
            duration={0.9}
            splitType="words"
            trigger="load"
          />
          <p className="mt-5 max-w-2xl text-sm leading-relaxed text-[var(--color-text-dim)] sm:text-base">
            A 4-qubit parameterized quantum circuit conditions a DDPM, a residual GAN refines its samples, and an
            EfficientNet-B0 measures whether the synthetic images help benign-vs-malignant diagnosis.
          </p>
          <div className="mt-7 flex flex-wrap items-center gap-3">
            <Link to="/generate">
              <StarBorder as="span" color="#a78bfa" trailColor="#22d3ee" duration={5} thickness={1.5} radius={14} backgroundColor={isDark ? 'rgba(10,10,25,.8)' : 'rgba(255,255,255,.9)'} textColor={isDark ? '#fff' : '#151935'} theme={isDark ? 'dark' : 'light'} className="inline-flex">
                <span className="inline-flex items-center gap-2 px-1 text-sm font-semibold"><Sparkles size={15} /> Generate synthetic tissue</span>
              </StarBorder>
            </Link>
            <Link to="/classify" className="btn btn-ghost"><ScanSearch size={15} /> Classify an image</Link>
            <span className="chip chip-violet mono">
              <DecryptedText text={`|ψ⟩ 4 qubits · ${completed}/${steps.length} pipeline steps`} animateOn="view" speed={40} maxIterations={14} sequential />
            </span>
          </div>
        </div>
      </section>

      <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
        <Stat label="Real images" value={dataset?.total_images} icon={Database} tone="violet" hint={dataset ? `${dataset.num_patients} patients · ${Object.keys(dataset.magnifications).length} magnifications` : 'Prepare dataset'} />
        <Stat label="Synthetic images" value={status ? totalSynthetic : undefined} icon={ImageIcon} tone="cyan" hint="Saved with JSON provenance" />
        <Stat label="Trained classifiers" value={status ? trainedRegimes.length : undefined} suffix=" / 3" icon={Layers} tone="green" hint={trainedRegimes.length ? trainedRegimes.join(' · ') : 'C1 · C3 · C4'} />
        <Stat label="Compute" value={health?.gpu_info?.cuda_available ? 'CUDA' : 'CPU'} icon={Cpu} tone="pink" hint={health?.gpu_info?.gpu_name || health?.torch} />
      </div>

      <div className="grid gap-6 xl:grid-cols-[1.4fr_1fr]">
        <Panel title="End-to-end workflow" subtitle="Follow these steps to go from real tissue to a classifier trained with synthetic data" icon={Dumbbell}>
          <div className="space-y-2.5">
            {steps.map((s, i) => <Step key={s.title} index={i + 1} {...s} />)}
          </div>
        </Panel>
        <div className="space-y-6">
          <Panel title="Background jobs" subtitle="Training, generation and evaluation progress" icon={BarChart3}>
            {jobs.length === 0 ? (
              <p className="text-sm text-[var(--color-text-faint)]">Nothing running. Jobs started on other pages appear here.</p>
            ) : (
              <div className="space-y-2">
                {(activeJobs.length ? activeJobs : jobs.slice(0, 3)).map((job) => <JobCard key={job.id} job={job} compact />)}
              </div>
            )}
          </Panel>
          <Panel title="Architecture" subtitle="What each stage contributes" icon={Atom}>
            <ul className="space-y-3 text-sm">
              {[
                [Database, 'Patient-safe data', 'Train patients only ever reach the generators.'],
                [Atom, 'PQC conditioning', 'Ry encoding → Rz · CNOT · Ry layers → ⟨Z⟩ → 128-d.'],
                [Sparkles, 'DDPM + GAN refiner', '1,000-step DDPM, DDIM sampling, PatchGAN refinement.'],
                [ScanSearch, 'EfficientNet-B0', 'C1 real only vs C3/C4 real + synthetic.'],
                [Brain, 'Grad-CAM', 'Shows where the classifier looked, not proof of disease.'],
              ].map(([Icon, t, d]) => (
                <li key={t} className="flex gap-3">
                  <Icon size={16} className="mt-0.5 shrink-0 text-[var(--color-violet-soft)]" />
                  <span><span className="font-semibold text-strong">{t}</span><span className="block text-xs text-[var(--color-text-dim)]">{d}</span></span>
                </li>
              ))}
            </ul>
          </Panel>
        </div>
      </div>
    </div>
  );
}
