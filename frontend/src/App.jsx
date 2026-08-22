import { BrowserRouter, NavLink, Route, Routes, useLocation } from 'react-router-dom';
import { useState } from 'react';
import {
  Activity, Atom, BarChart3, Brain, ChevronLeft, ChevronRight, Database,
  FlaskConical, LayoutDashboard, Menu, Microscope, Search, Sparkles, X,
} from 'lucide-react';
import Dashboard from './pages/Dashboard';
import DatasetPage from './pages/DatasetPage';
import GeneratePage from './pages/GeneratePage';
import ClassificationPage from './pages/ClassificationPage';
import ExplainabilityPage from './pages/ExplainabilityPage';
import EvaluationPage from './pages/EvaluationPage';
import ExperimentsPage from './pages/ExperimentsPage';
import QuantumCircuitPage from './pages/QuantumCircuitPage';

const NAV_GROUPS = [
  {
    label: 'Workspace',
    items: [
      { path: '/', icon: LayoutDashboard, label: 'Overview', description: 'System and pipeline' },
      { path: '/dataset', icon: Database, label: 'Dataset', description: 'BreakHis analysis' },
    ],
  },
  {
    label: 'Model workflow',
    items: [
      { path: '/quantum', icon: Atom, label: 'Quantum circuit', description: 'PQC conditioning' },
      { path: '/generate', icon: Sparkles, label: 'Generation', description: 'Diffusion + GAN' },
      { path: '/classify', icon: Search, label: 'Classification', description: 'EfficientNet-B0' },
      { path: '/explain', icon: Brain, label: 'Explainability', description: 'Grad-CAM review' },
    ],
  },
  {
    label: 'Validation',
    items: [
      { path: '/evaluation', icon: BarChart3, label: 'Evaluation', description: 'Quality metrics' },
      { path: '/experiments', icon: FlaskConical, label: 'Experiments', description: 'Ablation studies' },
    ],
  },
];

const ALL_NAV_ITEMS = NAV_GROUPS.flatMap((group) => group.items);

function BrandMark() {
  return (
    <div className="brand-mark" aria-hidden="true">
      <Microscope size={18} strokeWidth={1.8} />
    </div>
  );
}

function Sidebar({ collapsed, mobileOpen, onCollapse, onMobileClose }) {
  return (
    <>
      {mobileOpen && (
        <button aria-label="Close navigation" className="fixed inset-0 z-40 bg-slate-950/20 backdrop-blur-[1px] lg:hidden" onClick={onMobileClose} />
      )}

      <aside className={`app-sidebar fixed inset-y-0 left-0 z-50 flex flex-col transition-all duration-200
        ${collapsed ? 'lg:w-20' : 'lg:w-72'}
        ${mobileOpen ? 'translate-x-0' : '-translate-x-full lg:translate-x-0'}`}>
        <div className={`flex h-[76px] items-center border-b border-border ${collapsed ? 'lg:justify-center lg:px-3' : 'px-5'}`}>
          <BrandMark />
          <div className={`ml-3 min-w-0 ${collapsed ? 'lg:hidden' : ''}`}>
            <p className="truncate text-[15px] font-semibold tracking-[-0.02em] text-text-primary">QDiff-GAN</p>
            <p className="truncate text-[11px] text-text-muted">Histopathology research suite</p>
          </div>
          <button className="icon-button ml-auto lg:hidden" onClick={onMobileClose} aria-label="Close menu"><X size={18} /></button>
        </div>

        <nav className="flex-1 overflow-y-auto px-3 py-5">
          {NAV_GROUPS.map((group) => (
            <div key={group.label} className="mb-6 last:mb-0">
              <p className={`mb-2 px-3 text-[10px] font-semibold uppercase tracking-[0.13em] text-text-muted ${collapsed ? 'lg:hidden' : ''}`}>{group.label}</p>
              <div className="space-y-1">
                {group.items.map(({ path, icon: Icon, label, description }) => (
                  <NavLink
                    key={path}
                    to={path}
                    end={path === '/'}
                    onClick={onMobileClose}
                    title={collapsed ? label : undefined}
                    className={({ isActive }) => `sidebar-link ${isActive ? 'sidebar-link-active' : ''} ${collapsed ? 'lg:justify-center lg:px-2' : ''}`}
                  >
                    <Icon size={17} strokeWidth={1.8} className="shrink-0" />
                    <span className={`min-w-0 ${collapsed ? 'lg:hidden' : ''}`}>
                      <span className="block truncate text-[13px] font-medium">{label}</span>
                      <span className="mt-0.5 block truncate text-[10px] text-text-muted">{description}</span>
                    </span>
                  </NavLink>
                ))}
              </div>
            </div>
          ))}
        </nav>

        <div className="border-t border-border p-3">
          <div className={`research-note ${collapsed ? 'lg:hidden' : ''}`}>
            <div className="flex items-center gap-2"><Activity size={13} /><span>Research use only</span></div>
            <p>Simulated quantum circuits · No clinical claims</p>
          </div>
          <button onClick={onCollapse} className="mt-2 hidden w-full items-center justify-center gap-2 rounded-lg px-3 py-2 text-xs text-text-muted transition-colors hover:bg-navy-800 hover:text-text-primary lg:flex">
            {collapsed ? <ChevronRight size={16} /> : <><ChevronLeft size={16} /><span>Collapse navigation</span></>}
          </button>
        </div>
      </aside>
    </>
  );
}

function AppShell() {
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const location = useLocation();
  const current = ALL_NAV_ITEMS.find((item) => item.path === location.pathname) || ALL_NAV_ITEMS[0];

  return (
    <div className="min-h-screen">
      <Sidebar collapsed={collapsed} mobileOpen={mobileOpen} onCollapse={() => setCollapsed((value) => !value)} onMobileClose={() => setMobileOpen(false)} />

      <div className={`min-h-screen transition-[margin] duration-200 ${collapsed ? 'lg:ml-20' : 'lg:ml-72'}`}>
        <header className="app-topbar sticky top-0 z-30 flex h-[76px] items-center px-4 sm:px-6 lg:px-8">
          <button className="icon-button mr-3 lg:hidden" onClick={() => setMobileOpen(true)} aria-label="Open menu"><Menu size={19} /></button>
          <div className="min-w-0">
            <p className="truncate text-sm font-semibold text-text-primary">{current.label}</p>
            <p className="hidden truncate text-[11px] text-text-muted sm:block">{current.description}</p>
          </div>
          <div className="ml-auto flex items-center gap-2 sm:gap-3">
            <span className="hidden rounded-md border border-border bg-white px-2.5 py-1 text-[10px] font-medium text-text-secondary md:inline-flex">BreakHis · 64 × 64</span>
            <span className="system-pill"><span className="system-dot" />Local research environment</span>
          </div>
        </header>

        <main className="workspace-bg min-h-[calc(100vh-76px)]">
          <div className="mx-auto max-w-[1460px] p-4 sm:p-6 lg:p-8">
            <Routes>
              <Route path="/" element={<Dashboard />} />
              <Route path="/dataset" element={<DatasetPage />} />
              <Route path="/generate" element={<GeneratePage />} />
              <Route path="/classify" element={<ClassificationPage />} />
              <Route path="/explain" element={<ExplainabilityPage />} />
              <Route path="/evaluation" element={<EvaluationPage />} />
              <Route path="/experiments" element={<ExperimentsPage />} />
              <Route path="/quantum" element={<QuantumCircuitPage />} />
            </Routes>
          </div>
        </main>
      </div>
    </div>
  );
}

export default function App() {
  return <BrowserRouter><AppShell /></BrowserRouter>;
}
