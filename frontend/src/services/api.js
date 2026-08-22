import axios from 'axios';

const API_BASE = '/api';

const api = axios.create({
  baseURL: API_BASE,
  timeout: 300000, // 5 minutes for long training ops
});

// System
export const getHealth = () => api.get('/health');
export const getTrainingStatus = () => api.get('/training/status');
export const getAllResults = () => api.get('/results');

// Dataset
export const getDatasets = () => api.get('/datasets');
export const analyzeDataset = (data) => api.post('/dataset/analyze', data);
export const getDatasetSummary = () => api.get('/dataset/summary');
export const scanDataset = () => api.post('/dataset/analyze', {
  dataset_name: 'breakhis',
  magnification: 'all',
}).then(response => ({
  ...response,
  data: {
    ...response.data.total_statistics,
    splits: {
      train: response.data.train,
      val: response.data.val,
      test: response.data.test,
    },
    is_demo: false,
    magnification: 'all',
  },
}));

// Generation
export const generateImages = (data) => api.post('/generate', data);
export const trainDiffusion = (data) => api.post('/train/diffusion', data);
export const trainGAN = (data) => api.post('/train/gan', data);

// Classification
export const classifyImage = (file) => {
  const form = new FormData();
  form.append('file', file);
  return api.post('/classify', form, { headers: { 'Content-Type': 'multipart/form-data' } });
};
export const trainClassifier = (data) => api.post('/train/classifier', data);

// Explainability
export const explainImage = (file) => {
  const form = new FormData();
  form.append('file', file);
  return api.post('/explain', form, { headers: { 'Content-Type': 'multipart/form-data' } });
};

// Experiments
export const getExperiments = () => api.get('/experiments');
export const runExperiment = (data) => api.post('/experiments/run', data);
export const getEvaluationMetrics = () => api.get('/evaluation');

// Quantum
export const getQuantumCircuit = () => api.get('/quantum/circuit');
export const runQuantumCircuit = (data) => api.post('/quantum/run', data);

export default api;
