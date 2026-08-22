import { BrowserRouter as Router, Routes, Route, NavLink } from 'react-router-dom';
import { useState } from 'react';
import {
  LayoutDashboard, Database, Sparkles, Search, Brain,
  BarChart3, FlaskConical, Atom, Menu, X, Activity
} from 'lucide-react';
import Dashboard from './pages/Dashboard';
import DatasetPage from './pages/DatasetPage';
import GeneratePage from './pages/GeneratePage';
import ClassificationPage from './pages/ClassificationPage';
import ExplainabilityPage from './pages/ExplainabilityPage';
import EvaluationPage from './pages/EvaluationPage';
import ExperimentsPage from './pages/ExperimentsPage';
import QuantumCircuitPage from './pages/QuantumCircuitPage';

const NAV_ITEMS = [
  { path: '/', icon: LayoutDashboard, label: 'Dashboard' },
  { path: '/dataset', icon: Database, label: 'Dataset' },
  { path: '/generate', icon: Sparkles, label: 'Generate' },
  { path: '/classify', icon: Search, label: 'Classification' },
  { path: '/explain', icon: Brain, label: 'Explainability' },
  { path: '/evaluation', icon: BarChart3, label: 'Evaluation' },
  { path: '/experiments', icon: FlaskConical, label: 'Experiments' },
  { path: '/quantum', icon: Atom, label: 'Quantum Circuit' },
];

function Sidebar({ collapsed, setCollapsed }) {
  return (
    <aside className={`fixed left-0 top-0 h-full z-40 transition-all duration-300 ${collapsed ? 'w-[68px]' : 'w-60'}`}
      style={{ background: 'linear-gradient(180deg, #0a0e27 0%, #111638 100%)', borderRight: '1px solid rgba(59,130,246,0.1)' }}>
      
      {/* Header */}
      <div className="flex items-center h-16 px-4 gap-3">
        <div className="w-8 h-8 rounded-lg flex items-center justify-center flex-shrink-0"
          style={{ background: 'linear-gradient(135deg, #3b82f6, #8b5cf6)' }}>
          <Atom size={18} className="text-white" />
        </div>
        {!collapsed && (
          <div className="overflow-hidden">
            <h1 className="text-sm font-bold text-white truncate leading-tight">Quantum DGAN</h1>
            <p className="text-[10px] text-slate-400 truncate">Histopathology Research</p>
          </div>
        )}
        <button onClick={() => setCollapsed(!collapsed)} className="ml-auto text-slate-400 hover:text-white p-1">
          {collapsed ? <Menu size={16} /> : <X size={16} />}
        </button>
      </div>

      {/* Navigation */}
      <nav className="mt-4 px-2 space-y-1">
        {NAV_ITEMS.map(({ path, icon: Icon, label }) => (
          <NavLink key={path} to={path} end={path === '/'}
            className={({ isActive }) =>
              `flex items-center gap-3 px-3 py-2.5 rounded-xl text-sm transition-all duration-200 group
              ${isActive
                ? 'bg-accent-blue/10 text-accent-blue-light font-medium'
                : 'text-text-secondary hover:text-white hover:bg-white/5'}`
            }>
            <Icon size={18} className="flex-shrink-0" />
            {!collapsed && <span className="truncate">{label}</span>}
          </NavLink>
        ))}
      </nav>

      {/* Footer */}
      {!collapsed && (
        <div className="absolute bottom-4 left-4 right-4">
          <div className="glass-card p-3 text-center">
            <p className="text-[10px] text-text-muted">Simulated Quantum Circuits</p>
            <p className="text-[10px] text-accent-purple-light">No quantum advantage claimed</p>
          </div>
        </div>
      )}
    </aside>
  );
}

export default function App() {
  const [collapsed, setCollapsed] = useState(false);

  return (
    <Router>
      <div className="flex min-h-screen">
        <Sidebar collapsed={collapsed} setCollapsed={setCollapsed} />
        <main className={`flex-1 transition-all duration-300 ${collapsed ? 'ml-[68px]' : 'ml-60'}`}>
          <div className="p-6 max-w-[1400px] mx-auto">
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
    </Router>
  );
}
