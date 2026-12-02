import { useEffect, useRef, useState } from 'react';
import { useTheme } from '../context/Theme';
import { AlertTriangle, CheckCircle2, Info, Loader2, Square, Upload, XCircle } from 'lucide-react';
import SpotlightCard from './reactbits/SpotlightCard/SpotlightCard';
import BlurText from './reactbits/BlurText/BlurText';
import ShinyText from './reactbits/ShinyText/ShinyText';
import CountUp from './reactbits/CountUp/CountUp';
import { cancelJob, getJob } from '../services/api';
import { useAppState, useJob } from '../context/AppState';

export function PageHeader({ eyebrow, title, description, actions }) {
  const { isDark } = useTheme();
  return (
    <div className="mb-7 flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
      <div className="min-w-0">
        {eyebrow && <ShinyText text={eyebrow} className="eyebrow" color={isDark ? '#a78bfa' : '#6d28d9'} shineColor={isDark ? '#e9d5ff' : '#22d3ee'} speed={3} />}
        <BlurText
          key={title}
          text={title}
          animateBy="words"
          delay={60}
          className="display mt-2 text-3xl font-semibold text-strong sm:text-4xl"
        />
        {description && <p className="mt-3 max-w-3xl text-sm leading-relaxed text-[var(--color-text-dim)]">{description}</p>}
      </div>
      {actions && <div className="flex shrink-0 flex-wrap gap-2">{actions}</div>}
    </div>
  );
}

/** Glass panel with a React Bits spotlight that follows the cursor. */
export function Panel({ title, subtitle, icon: Icon, actions, children, className = '', spotlight = true, pad = true }) {
  const { isDark } = useTheme();
  const header = (title || actions) && (
    <div className="mb-4 flex items-start justify-between gap-3">
      <div className="flex min-w-0 items-start gap-3">
        {Icon && (
          <div className="grid h-9 w-9 shrink-0 place-items-center rounded-xl border border-[var(--color-line-strong)] bg-[rgba(139,92,246,.1)] text-[var(--color-violet-soft)]">
            <Icon size={17} />
          </div>
        )}
        <div className="min-w-0">
          {title && <h3 className="panel-title">{title}</h3>}
          {subtitle && <p className="panel-sub">{subtitle}</p>}
        </div>
      </div>
      {actions && <div className="flex shrink-0 items-center gap-2">{actions}</div>}
    </div>
  );
  const body = <div className={pad ? 'panel-pad' : ''}>{header}{children}</div>;
  if (!spotlight) return <section className={`panel ${className}`}>{body}</section>;
  return (
    <SpotlightCard
      className={`panel !rounded-[1.25rem] ${className}`}
      spotlightColor={isDark ? 'rgba(139, 92, 246, 0.18)' : 'rgba(139, 92, 246, 0.10)'}
      intensity={0.9}
      spotlightSize={420}
      borderGlow={0.5}
      theme={isDark ? 'dark' : 'light'}
      style={{ padding: 0, '--spotlight-card-border': 'transparent', '--spotlight-card-shadow': 'var(--t-panel-shadow)' }}
    >
      {body}
    </SpotlightCard>
  );
}

export function Stat({ label, value, decimals = 0, suffix = '', hint, tone = 'violet', icon: Icon }) {
  const tones = {
    violet: 'from-violet-500/20 text-vio',
    cyan: 'from-cyan-400/20 text-info',
    green: 'from-emerald-400/20 text-ok',
    pink: 'from-pink-400/20 text-bad',
    amber: 'from-amber-400/20 text-warn',
  };
  const numeric = typeof value === 'number' && Number.isFinite(value);
  return (
    <Panel className="h-full">
      <div className="flex items-start justify-between gap-3">
        <p className="text-xs font-medium text-[var(--color-text-faint)]">{label}</p>
        {Icon && <div className={`grid h-8 w-8 place-items-center rounded-lg bg-gradient-to-br to-transparent ${tones[tone]}`}><Icon size={15} /></div>}
      </div>
      <p className="display mt-3 text-3xl font-semibold text-strong">
        {numeric ? <CountUp to={value} decimals={decimals} duration={1.2} separator="," suffix={suffix} /> : (value ?? '—')}
      </p>
      {hint && <p className="mt-1.5 text-xs text-[var(--color-text-faint)]">{hint}</p>}
    </Panel>
  );
}

export function Callout({ tone = 'info', title, children, className = '' }) {
  const icons = { info: Info, warn: AlertTriangle, error: XCircle, ok: CheckCircle2 };
  const Icon = icons[tone] || Info;
  return (
    <div className={`callout callout-${tone} ${className}`}>
      <Icon size={17} className="mt-0.5 shrink-0" />
      <div className="min-w-0">
        {title && <p className="font-semibold">{title}</p>}
        <div className={title ? 'mt-0.5 opacity-90' : ''}>{children}</div>
      </div>
    </div>
  );
}

export function Segmented({ options, value, onChange, disabled }) {
  return (
    <div className="segmented" role="radiogroup">
      {options.map((opt) => {
        const o = typeof opt === 'object' ? opt : { value: opt, label: opt };
        return (
          <button
            type="button"
            key={String(o.value)}
            role="radio"
            aria-checked={value === o.value}
            data-active={value === o.value}
            disabled={disabled || o.disabled}
            title={o.title}
            onClick={() => onChange(o.value)}
          >
            {o.label}
          </button>
        );
      })}
    </div>
  );
}

export function Field({ label, hint, children }) {
  return (
    <label className="block">
      <span className="field-label">{label}</span>
      {children}
      {hint && <span className="mt-1 block text-[11px] text-[var(--color-text-faint)]">{hint}</span>}
    </label>
  );
}

export function ProgressBar({ value, indeterminate }) {
  return (
    <div className="progress-track">
      <div className={`progress-fill ${indeterminate ? 'indeterminate' : ''}`} style={{ width: `${Math.max(2, Math.min(100, value || 0))}%` }} />
    </div>
  );
}

const STATUS_CHIP = {
  queued: 'chip-warn', running: 'chip-info', completed: 'chip-ok', failed: 'chip-bad', cancelled: 'chip',
};

/** Live view of one background job with progress, logs and cancel. */
export function JobCard({ jobId, job: jobProp, compact = false, onDone }) {
  const live = useJob(jobId || jobProp?.id);
  const job = live || jobProp;
  const [showLogs, setShowLogs] = useState(false);
  const [detail, setDetail] = useState(null);
  const notified = useRef(false);
  const { refreshJobs } = useAppState();

  useEffect(() => {
    if (job && ['completed', 'failed', 'cancelled'].includes(job.status) && !notified.current) {
      notified.current = true;
      onDone?.(job);
    }
  }, [job, onDone]);

  useEffect(() => {
    if (!showLogs || !job) return undefined;
    let stop = false;
    const load = () => getJob(job.id).then(({ data }) => { if (!stop) setDetail(data); }).catch(() => {});
    load();
    const id = setInterval(load, 2000);
    return () => { stop = true; clearInterval(id); };
  }, [showLogs, job?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!job) return null;
  const active = ['queued', 'running'].includes(job.status);
  return (
    <div className={`rounded-2xl border border-[var(--color-line)] bg-inset ${compact ? 'p-3' : 'p-4'}`}>
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            {active && <Loader2 size={14} className="shrink-0 animate-spin text-info" />}
            <p className="truncate text-sm font-semibold text-strong">{job.title}</p>
          </div>
          <p className="mt-1 truncate text-xs text-[var(--color-text-dim)]" title={job.message}>{job.message}</p>
        </div>
        <div className="flex shrink-0 items-center gap-2">
          <span className={`chip ${STATUS_CHIP[job.status] || ''}`}>{job.status}</span>
          {active && (
            <button className="btn btn-danger btn-sm" onClick={() => cancelJob(job.id).then(refreshJobs)} title="Cancel job">
              <Square size={11} /> Stop
            </button>
          )}
        </div>
      </div>
      {(active || job.status === 'completed') && (
        <div className="mt-3 flex items-center gap-3">
          <div className="flex-1"><ProgressBar value={job.progress} indeterminate={job.status === 'queued'} /></div>
          <span className="mono w-12 text-right text-xs text-[var(--color-text-dim)]">{Math.round(job.progress)}%</span>
        </div>
      )}
      {job.error && <p className="mt-2 text-xs text-bad">{job.error}</p>}
      {!compact && (
        <button className="mt-2 text-[11px] font-medium text-[var(--color-violet-soft)] hover:text-strong" onClick={() => setShowLogs((v) => !v)}>
          {showLogs ? 'Hide log' : 'Show log'}
        </button>
      )}
      {showLogs && <div className="log-box mt-2">{(detail?.logs || []).join('\n') || 'No log lines yet.'}</div>}
    </div>
  );
}

export function EmptyState({ icon: Icon = Info, title, children, action }) {
  return (
    <div className="grid place-items-center rounded-2xl border border-dashed border-[var(--color-line-strong)] px-6 py-12 text-center">
      <div className="grid h-12 w-12 place-items-center rounded-2xl bg-[rgba(139,92,246,.12)] text-[var(--color-violet-soft)]"><Icon size={22} /></div>
      <p className="mt-4 font-semibold text-strong">{title}</p>
      {children && <div className="mt-1 max-w-md text-sm text-[var(--color-text-dim)]">{children}</div>}
      {action && <div className="mt-5">{action}</div>}
    </div>
  );
}

export function FileDrop({ onFile, accept = 'image/*', label = 'Drop a histopathology image or click to browse' }) {
  const [drag, setDrag] = useState(false);
  const input = useRef(null);
  return (
    <div
      className="dropzone flex cursor-pointer flex-col items-center justify-center px-4 py-10 text-center"
      data-drag={drag}
      onClick={() => input.current?.click()}
      onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
      onDragLeave={() => setDrag(false)}
      onDrop={(e) => { e.preventDefault(); setDrag(false); const f = e.dataTransfer.files?.[0]; if (f) onFile(f); }}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') input.current?.click(); }}
    >
      <Upload size={22} className="text-[var(--color-violet-soft)]" />
      <p className="mt-3 text-sm font-medium text-strong">{label}</p>
      <p className="mt-1 text-xs text-[var(--color-text-faint)]">PNG, JPG or TIFF</p>
      <input ref={input} type="file" accept={accept} className="hidden" onChange={(e) => { const f = e.target.files?.[0]; if (f) onFile(f); e.target.value = ''; }} />
    </div>
  );
}

export function ClassChip({ name }) {
  if (!name) return null;
  const malignant = String(name).toLowerCase() === 'malignant';
  return <span className={`chip ${malignant ? 'chip-bad' : 'chip-ok'}`}>{String(name).charAt(0).toUpperCase() + String(name).slice(1)}</span>;
}

export const pct = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v) ? '—' : `${(v * 100).toFixed(d)}%`);
export const num = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v) ? '—' : Number(v).toFixed(d));
