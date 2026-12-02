import { useState } from 'react';
import { BrowserRouter, Navigate, NavLink, Route, Routes, useLocation } from 'react-router-dom';
import {
  Activity, Atom, BarChart3, Brain, Cpu, Database, Dumbbell, LayoutDashboard, Menu,
  Microscope, Moon, ScanSearch, Sparkles, Sun, X,
} from 'lucide-react';
import ClickSpark from './components/reactbits/ClickSpark/ClickSpark';
import GradientText from './components/reactbits/GradientText/GradientText';
import { AppStateProvider, useAppState } from './context/AppState';
import { ThemeProvider, useTheme } from './context/Theme';
import { Callout, JobCard } from './components/ui';
import Overview from './pages/Overview';
import DatasetPage from './pages/DatasetPage';
import QuantumPage from './pages/QuantumPage';
import GeneratePage from './pages/GeneratePage';
import TrainingPage from './pages/TrainingPage';
import ClassifyPage from './pages/ClassifyPage';
import ExplainPage from './pages/ExplainPage';
import ResultsPage from './pages/ResultsPage';

const NAV = [
  { group: 'Workspace', items: [
    { to: '/', icon: LayoutDashboard, label: 'Overview', hint: 'Pipeline status' },
    { to: '/dataset', icon: Database, label: 'Dataset', hint: 'BreakHis · patient splits' },
  ] },
  { group: 'Synthesis', items: [
    { to: '/quantum', icon: Atom, label: 'Quantum circuit', hint: '4-qubit PQC conditioner' },
    { to: '/generate', icon: Sparkles, label: 'Generate', hint: 'Diffusion + GAN images' },
    { to: '/training', icon: Dumbbell, label: 'Training', hint: 'Diffusion · GAN · classifier' },
  ] },
  { group: 'Diagnosis', items: [
    { to: '/classify', icon: ScanSearch, label: 'Classify', hint: 'EfficientNet C1 / C3 / C4' },
    { to: '/explain', icon: Brain, label: 'Explain', hint: 'Grad-CAM attention' },
    { to: '/results', icon: BarChart3, label: 'Results', hint: 'FID · KID · F1 · AUC' },
  ] },
];

function Sidebar({ open, onClose }) {
  const { isDark } = useTheme();
  return (
    <>
      {open && <button aria-label="Close navigation" className="fixed inset-0 z-40 bg-black/50 lg:hidden" onClick={onClose} />}
      <aside className={`sidebar fixed inset-y-0 left-0 z-50 flex w-72 flex-col transition-transform duration-200 lg:translate-x-0 ${open ? 'translate-x-0' : '-translate-x-full'}`}>
        <div className="flex h-[72px] items-center gap-3 px-5">
          <div className="grid h-10 w-10 place-items-center rounded-xl bg-gradient-to-br from-violet-500 via-indigo-500 to-cyan-400 shadow-[0_0_30px_-6px_rgba(139,92,246,.9)]">
            <Microscope size={19} className="text-white" />
          </div>
          <div className="min-w-0">
            <GradientText colors={isDark ? ['#c4b5fd', '#67e8f9', '#f9a8d4', '#c4b5fd'] : ['#6d28d9', '#0891b2', '#db2777', '#6d28d9']} animationSpeed={6} className="display text-lg font-bold">QDiff-GAN</GradientText>
            <p className="truncate text-[11px] text-[var(--color-text-faint)]">Quantum histopathology lab</p>
          </div>
          <button className="icon-btn ml-auto lg:hidden" onClick={onClose} aria-label="Close menu"><X size={16} /></button>
        </div>
        <nav className="flex-1 overflow-y-auto px-3 pb-4 pt-2">
          {NAV.map((section) => (
            <div key={section.group} className="mb-5">
              <p className="mb-2 px-3 text-[10px] font-semibold uppercase tracking-[0.18em] text-[var(--color-text-faint)]">{section.group}</p>
              <div className="space-y-1">
                {section.items.map(({ to, icon: Icon, label, hint }) => (
                  <NavLink key={to} to={to} end={to === '/'} onClick={onClose} className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}>
                    <Icon size={17} className="shrink-0" />
                    <span className="min-w-0">
                      <span className="block truncate text-[13px] font-medium">{label}</span>
                      <span className="block truncate text-[10.5px] text-[var(--color-text-faint)]">{hint}</span>
                    </span>
                  </NavLink>
                ))}
              </div>
            </div>
          ))}
        </nav>
        <div className="m-3 rounded-2xl border border-[var(--color-line)] bg-[rgba(139,92,246,.06)] p-3 text-[11px] leading-relaxed text-[var(--color-text-dim)]">
          <p className="flex items-center gap-1.5 font-semibold text-[var(--color-violet-soft)]"><Activity size={12} /> Research use only</p>
          Simulated quantum circuits · synthetic images are not patient data · not a medical device.
        </div>
      </aside>
    </>
  );
}

function ThemeToggle() {
  const { isDark, toggle } = useTheme();
  const label = isDark ? 'Switch to light theme' : 'Switch to dark theme';
  return (
    <button type="button" className="theme-toggle" onClick={toggle} aria-label={label} title={label} aria-pressed={isDark}>
      <span className="knob">{isDark ? <Moon size={13} /> : <Sun size={13} />}</span>
    </button>
  );
}

function JobsIndicator() {
  const { activeJobs, jobs } = useAppState();
  const [open, setOpen] = useState(false);
  const recent = jobs.slice(0, 6);
  return (
    <div className="relative">
      <button className="btn btn-ghost btn-sm" onClick={() => setOpen((v) => !v)} aria-expanded={open}>
        {activeJobs.length > 0 ? <span className="pulse-dot !bg-cyan-300" /> : <span className="h-2 w-2 rounded-full bg-[var(--color-text-faint)]" />}
        {activeJobs.length > 0 ? `${activeJobs.length} job${activeJobs.length > 1 ? 's' : ''} running` : 'Jobs'}
      </button>
      {open && (
        <>
          <button className="fixed inset-0 z-40 cursor-default" aria-label="Close jobs" onClick={() => setOpen(false)} />
          <div className="panel absolute right-0 z-50 mt-2 w-[min(92vw,420px)] space-y-2 p-3 shadow-2xl">
            <p className="px-1 text-xs font-semibold text-[var(--color-text-dim)]">Background jobs</p>
            {recent.length === 0 && <p className="px-1 py-4 text-sm text-[var(--color-text-faint)]">No jobs yet. Training, batch generation and evaluation run here.</p>}
            {recent.map((job) => <JobCard key={job.id} job={job} compact />)}
          </div>
        </>
      )}
    </div>
  );
}

function Shell() {
  const [open, setOpen] = useState(false);
  const { health, backendDown } = useAppState();
  const location = useLocation();
  const current = NAV.flatMap((s) => s.items).find((i) => i.to === location.pathname);
  const gpu = health?.gpu_info;
  return (
    <div className="relative min-h-screen">
      <div className="app-backdrop" />
      <Sidebar open={open} onClose={() => setOpen(false)} />
      <div className="relative z-10 lg:ml-72">
        <header className="topbar sticky top-0 z-30 flex h-[72px] items-center gap-3 px-4 sm:px-6 lg:px-8">
          <button className="icon-btn lg:hidden" onClick={() => setOpen(true)} aria-label="Open menu"><Menu size={17} /></button>
          <div className="min-w-0">
            <p className="truncate text-sm font-semibold text-strong">{current?.label || 'QDiff-GAN'}</p>
            <p className="hidden truncate text-[11px] text-[var(--color-text-faint)] sm:block">{current?.hint}</p>
          </div>
          <div className="ml-auto flex items-center gap-2">
            {health && (
              <span className="chip hidden md:inline-flex" title={health.platform}>
                <Cpu size={12} /> {gpu?.cuda_available ? `${gpu.gpu_name} · ${gpu.vram_total_gb} GB` : 'CPU only'}
              </span>
            )}
            <span className={`chip ${backendDown ? 'chip-bad' : 'chip-ok'}`}>
              {backendDown ? 'Backend offline' : <><span className="pulse-dot" /> API online</>}
            </span>
            <JobsIndicator />
            <ThemeToggle />
          </div>
        </header>
        <ClickSpark sparkColor="#a78bfa" sparkSize={9} sparkRadius={18} sparkCount={7} duration={420}>
          <main className="mx-auto max-w-[1440px] p-4 sm:p-6 lg:p-8">
            {backendDown && (
              <Callout tone="error" title="The FastAPI backend is not reachable" className="mb-6">
                Start it from the project root with <code className="mono">.venv\Scripts\python -m uvicorn backend.main:app --port 8000</code>. This page reconnects automatically.
              </Callout>
            )}
            <Routes>
              <Route path="/" element={<Overview />} />
              <Route path="/dataset" element={<DatasetPage />} />
              <Route path="/quantum" element={<QuantumPage />} />
              <Route path="/generate" element={<GeneratePage />} />
              <Route path="/training" element={<TrainingPage />} />
              <Route path="/classify" element={<ClassifyPage />} />
              <Route path="/explain" element={<ExplainPage />} />
              <Route path="/results" element={<ResultsPage />} />
              <Route path="/evaluation" element={<Navigate to="/results" replace />} />
              <Route path="/experiments" element={<Navigate to="/results" replace />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </main>
        </ClickSpark>
      </div>
    </div>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <ThemeProvider>
        <AppStateProvider>
          <Shell />
        </AppStateProvider>
      </ThemeProvider>
    </BrowserRouter>
  );
}
