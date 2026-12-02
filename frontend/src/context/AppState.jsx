import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import { getHealth, getJobs, getModelStatus } from '../services/api';

const AppStateContext = createContext(null);

/**
 * Polls background jobs and checkpoint status. Jobs are polled quickly while
 * any job is active; model status refreshes whenever a job finishes so every
 * page sees newly trained checkpoints and freshly generated images.
 */
export function AppStateProvider({ children }) {
  const [jobs, setJobs] = useState([]);
  const [status, setStatus] = useState(null);
  const [health, setHealth] = useState(null);
  const [backendDown, setBackendDown] = useState(false);
  const [version, setVersion] = useState(0); // bumps when a job finishes
  const activeIds = useRef(new Set());

  const refreshStatus = useCallback(async () => {
    try {
      const { data } = await getModelStatus();
      setStatus(data);
      setBackendDown(false);
    } catch (error) {
      if (error?.code === 'ERR_NETWORK' || error?.response?.status >= 500) setBackendDown(true);
    }
  }, []);

  const refreshJobs = useCallback(async () => {
    try {
      const { data } = await getJobs();
      setJobs(data.jobs);
      setBackendDown(false);
      const nowActive = new Set(data.jobs.filter((j) => ['queued', 'running'].includes(j.status)).map((j) => j.id));
      const finished = [...activeIds.current].some((id) => !nowActive.has(id));
      activeIds.current = nowActive;
      if (finished) {
        setVersion((v) => v + 1);
        refreshStatus();
      }
      return data.jobs;
    } catch (error) {
      if (error?.code === 'ERR_NETWORK') setBackendDown(true);
      return [];
    }
  }, [refreshStatus]);

  useEffect(() => {
    getHealth().then(({ data }) => setHealth(data)).catch(() => setBackendDown(true));
    refreshStatus();
    refreshJobs();
  }, [refreshJobs, refreshStatus]);

  const hasActive = jobs.some((j) => ['queued', 'running'].includes(j.status));
  useEffect(() => {
    const id = setInterval(refreshJobs, hasActive ? 1500 : 8000);
    return () => clearInterval(id);
  }, [hasActive, refreshJobs]);

  useEffect(() => {
    const id = setInterval(refreshStatus, 30000);
    return () => clearInterval(id);
  }, [refreshStatus]);

  useEffect(() => {
    if (!backendDown) return undefined;
    const id = setInterval(() => {
      getHealth().then(({ data }) => { setHealth(data); setBackendDown(false); refreshStatus(); refreshJobs(); }).catch(() => {});
    }, 4000);
    return () => clearInterval(id);
  }, [backendDown, refreshJobs, refreshStatus]);

  const trackJob = useCallback((job) => {
    if (!job) return;
    setJobs((prev) => [job, ...prev.filter((j) => j.id !== job.id)]);
    activeIds.current.add(job.id);
  }, []);

  const value = useMemo(() => ({
    jobs, status, health, backendDown, version,
    refreshJobs, refreshStatus, trackJob,
    activeJobs: jobs.filter((j) => ['queued', 'running'].includes(j.status)),
  }), [jobs, status, health, backendDown, version, refreshJobs, refreshStatus, trackJob]);

  return <AppStateContext.Provider value={value}>{children}</AppStateContext.Provider>;
}

export function useAppState() {
  const value = useContext(AppStateContext);
  if (!value) throw new Error('useAppState must be used inside AppStateProvider');
  return value;
}

/** Latest state of one job (from the shared poller). */
export function useJob(jobId) {
  const { jobs } = useAppState();
  return jobs.find((j) => j.id === jobId) || null;
}
