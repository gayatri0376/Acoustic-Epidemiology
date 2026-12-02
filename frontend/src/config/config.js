// ONE place for all environment-driven settings.
const env = import.meta.env;

export const API_BASE_URL = (env.VITE_API_BASE_URL || 'http://localhost:8000').replace(/\/$/, '');
export const DEMO_MODE = env.VITE_DEMO_MODE === 'true';

// Endpoint paths with safe production/development fallbacks
export const ENDPOINTS = {
  health: '/api/v1/health/',
  login: env.VITE_AUTH_LOGIN_PATH || '/api/v1/auth/login/',
  register: env.VITE_AUTH_REGISTER_PATH || '/api/v1/auth/register/',
  logout: env.VITE_AUTH_LOGOUT_PATH || '/api/v1/auth/logout/',
  me: env.VITE_AUTH_ME_PATH || '/api/v1/auth/me/',
};

export const AUTH_CONFIG = {
  mode: env.VITE_AUTH_MODE || 'token',
  identifierField: env.VITE_AUTH_IDENTIFIER_FIELD || 'email',
  tokenKey: env.VITE_AUTH_TOKEN_KEY || 'token',
  tokenScheme: env.VITE_AUTH_TOKEN_SCHEME || 'Token',
};

export const ROLES = ['patient', 'doctor', 'admin'];
export const ROLE_HOME = {
  patient: '/patient/dashboard',
  doctor: '/doctor/dashboard',
  admin: '/admin/dashboard',
};
