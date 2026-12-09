export interface ApiError {
  detail?: string;
}

const TOKEN_KEY = "neuroeeg_token";
export const API_BASE = (import.meta as any).env?.VITE_API_BASE_URL || "";

export function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

export function getStoredToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}

export function setStoredToken(token: string | null): void {
  if (token) localStorage.setItem(TOKEN_KEY, token);
  else localStorage.removeItem(TOKEN_KEY);
}

async function request<T>(url: string, options: RequestInit = {}): Promise<T> {
  const token = getStoredToken();
  const headers: Record<string, string> = {
    ...(options.headers as Record<string, string> | undefined),
  };
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }
  const resp = await fetch(apiUrl(url), { ...options, headers });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error((data as ApiError).detail || `HTTP ${resp.status}`);
  }
  return data as T;
}

export const api = {
  health: () => request<any>("/api/health"),
  login: (username: string, password: string) =>
    request<any>("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password }),
    }),
  me: () => request<any>("/api/auth/me"),
  dashboardStats: () => request<any>("/api/dashboard/stats"),
  listSamples: () => request<any>("/api/samples"),
  uploadFile: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<any>("/api/upload", { method: "POST", body: form });
  },
  preprocess: (payload: Record<string, unknown>) =>
    request<any>("/api/eeg/preprocess", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  extractFeatures: (payload: Record<string, unknown>) =>
    request<any>("/api/eeg/features", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  trainModels: (payload: { include_deep_learning: boolean; epochs: number; n_splits: number; seed: number }) =>
    request<any>("/api/model/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  predict: (payload: { recording_id?: string; sample_id?: string; model_name?: string }) =>
    request<any>("/api/model/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  evaluation: () => request<any>("/api/model/evaluation"),
  experiments: () => request<any>("/api/experiments"),
  datasets: () => request<any>("/api/datasets"),
  getSettings: () => request<any>("/api/settings"),
  updateSettings: (payload: Record<string, unknown>) =>
    request<any>("/api/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
};
