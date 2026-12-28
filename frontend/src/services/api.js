import axios from "axios";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "/api";

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 180000,
});

export function getStoredTokens() {
  return {
    accessToken: localStorage.getItem("access_token"),
    refreshToken: localStorage.getItem("refresh_token"),
  };
}

export function setStoredTokens(accessToken, refreshToken) {
  if (accessToken) localStorage.setItem("access_token", accessToken);
  if (refreshToken) localStorage.setItem("refresh_token", refreshToken);
}

export function clearStoredTokens() {
  localStorage.removeItem("access_token");
  localStorage.removeItem("refresh_token");
  localStorage.removeItem("user");
}

api.interceptors.request.use((config) => {
  const { accessToken } = getStoredTokens();
  if (accessToken) {
    config.headers.Authorization = `Bearer ${accessToken}`;
  }
  return config;
});

let refreshingPromise = null;

api.interceptors.response.use(
  (response) => response,
  async (error) => {
    const original = error.config;
    const status = error.response?.status;
    if (
      status === 401 &&
      original &&
      !original._retry &&
      !original.url?.includes("/auth/login") &&
      !original.url?.includes("/auth/register") &&
      !original.url?.includes("/auth/refresh")
    ) {
      original._retry = true;
      const { refreshToken } = getStoredTokens();
      if (refreshToken) {
        try {
          if (!refreshingPromise) {
            refreshingPromise = axios
              .post(`${API_BASE_URL}/auth/refresh`, { refresh_token: refreshToken })
              .finally(() => {
                refreshingPromise = null;
              });
          }
          const resp = await refreshingPromise;
          setStoredTokens(resp.data.access_token, resp.data.refresh_token);
          localStorage.setItem("user", JSON.stringify(resp.data.user));
          original.headers.Authorization = `Bearer ${resp.data.access_token}`;
          return api(original);
        } catch {
          clearStoredTokens();
          window.location.href = "/login";
        }
      }
    }
    return Promise.reject(error);
  }
);

export function extractErrorMessage(err, fallback = "An unexpected error occurred.") {
  return err?.response?.data?.detail || err?.response?.data?.error || err?.message || fallback;
}

export default api;
