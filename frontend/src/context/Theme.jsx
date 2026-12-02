import { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';

const ThemeContext = createContext(null);
const STORAGE_KEY = 'qdiff-theme';

function initialTheme() {
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved === 'light' || saved === 'dark') return saved;
  } catch { /* storage unavailable */ }
  return 'light';
}

/** Colours for things CSS variables can't reach (SVG chart attributes, WebGL effects). */
const PALETTES = {
  light: {
    axis: '#7a809e',
    grid: 'rgba(40,48,110,.09)',
    gridStrong: 'rgba(40,48,110,.28)',
    cursor: 'rgba(109,40,217,.06)',
    tooltip: { background: '#ffffff', border: '1px solid rgba(40,48,110,.18)', borderRadius: 12, color: '#151935', fontSize: 12, boxShadow: '0 10px 30px -12px rgba(20,25,60,.25)' },
    svgBg: '#ffffff',
    svgText: '#151935',
    svgDim: '#4a5070',
    orbBg: '#ffffff',
    neutralLine: '#c5c9dc',
    effectTheme: 'light',
  },
  dark: {
    axis: '#6b7199',
    grid: 'rgba(148,163,255,.08)',
    gridStrong: 'rgba(148,163,255,.35)',
    cursor: 'rgba(139,92,246,.08)',
    tooltip: { background: '#0d1020', border: '1px solid rgba(148,163,255,.25)', borderRadius: 12, color: '#e8eaff', fontSize: 12 },
    svgBg: 'rgba(13,16,32,.95)',
    svgText: '#e8eaff',
    svgDim: '#a3a8cc',
    orbBg: '#0b0d1b',
    neutralLine: '#3a4170',
    effectTheme: 'dark',
  },
};

export function ThemeProvider({ children }) {
  const [theme, setTheme] = useState(initialTheme);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.querySelector('meta[name="theme-color"]')?.setAttribute('content', theme === 'dark' ? '#05060d' : '#f5f6fb');
    try { localStorage.setItem(STORAGE_KEY, theme); } catch { /* ignore */ }
  }, [theme]);

  const toggle = useCallback(() => setTheme((t) => (t === 'dark' ? 'light' : 'dark')), []);
  const value = useMemo(() => ({ theme, setTheme, toggle, isDark: theme === 'dark', c: PALETTES[theme] }), [theme, toggle]);
  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>;
}

export function useTheme() {
  const value = useContext(ThemeContext);
  if (!value) throw new Error('useTheme must be used inside ThemeProvider');
  return value;
}
