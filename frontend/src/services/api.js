import axios from 'axios';

const api = axios.create({ baseURL: '/api', timeout: 600000 });

/** Turn any axios error into a readable sentence for the UI. */
export function errorMessage(error) {
  const detail = error?.response?.data?.detail;
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) return detail.map((d) => d.msg || JSON.stringify(d)).join('; ');
  if (error?.code === 'ERR_NETWORK') return 'Cannot reach the backend on http://127.0.0.1:8000 — is it running?';
  return error?.message || 'Unexpected error';
}

const form = (fields) => {
  const data = new FormData();
  Object.entries(fields).forEach(([key, value]) => {
    if (value !== undefined && value !== null && value !== '') data.append(key, value);
  });
  return data;
};

// System
export const getHealth = () => api.get('/health');
export const getModelStatus = () => api.get('/models/status');
export const getTrainingHistory = () => api.get('/training/history');
export const getTrainingSamples = () => api.get('/training/samples');

// Jobs
export const getJobs = () => api.get('/jobs');
export const getJob = (id) => api.get(`/jobs/${id}`);
export const cancelJob = (id) => api.post(`/jobs/${id}/cancel`);

// Dataset
export const getDatasetSummary = () => api.get('/dataset/summary');
export const getDatasetSamples = (body) => api.post('/dataset/samples', body);
export const prepareDataset = (body = {}) => api.post('/dataset/prepare', body);

// Quantum
export const getQuantumCircuit = () => api.get('/quantum/circuit');
export const runQuantumCircuit = (body) => api.post('/quantum/run', body);

// Generation
export const generateImages = (body) => api.post('/generate', body);
export const generateBatch = (body) => api.post('/generate/batch', body);
export const listGenerated = (params) => api.get('/generated', { params });
export const deleteGenerated = (ablation, cls, name) => api.delete(`/generated/${ablation}/${cls}/${name}`);
export const clearGenerated = (ablation, cls) => api.delete(`/generated/${ablation}`, { params: cls ? { class: cls } : {} });

// Training
export const trainDiffusion = (body) => api.post('/train/diffusion', body);
export const trainGAN = (body) => api.post('/train/gan', body);
export const trainClassifier = (body) => api.post('/train/classifier', body);

// Classification / explainability
export const getRegimes = () => api.get('/classifier/regimes');
export const classifyFile = (file, regime) => api.post('/classify', form({ file, regime }));
export const classifyPath = (path, regime) => api.post('/classify/path', { path, regime });
export const classifyCompare = ({ file, path }) => api.post('/classify/compare', form({ file, path }));
export const classifyGeneratedBatch = (body) => api.post('/classify/generated-batch', body);
export const explainFile = (file, regime) => api.post('/explain', form({ file, regime }));
export const explainPath = (path, regime) => api.post('/explain/path', { path, regime });

// Evaluation / experiments
export const getEvaluation = () => api.get('/evaluation');
export const runEvaluation = (body) => api.post('/evaluation/run', body);
export const getExperiments = () => api.get('/experiments');

export default api;
