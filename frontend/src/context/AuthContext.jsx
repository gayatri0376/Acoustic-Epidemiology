import { createContext, useContext, useEffect, useState, useCallback } from 'react';
import * as authService from '../services/authService';
import { setUnauthorizedHandler } from '../services/api';

export const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(true); // true while restoring the session

  useEffect(() => {
    let cancelled = false;
    authService.restoreSession().then((u) => {
      if (!cancelled) { setUser(u); setLoading(false); }
    });
    // If the server says "401" later, drop the session so the user is sent to /login.
    setUnauthorizedHandler(() => setUser(null));
    return () => { cancelled = true; };
  }, []);

  // Backend verifies credentials and returns the user's true role automatically.
  const login = useCallback(async (identifier, password) => {
    const verified = await authService.login(identifier, password);
    setUser(verified);
    return verified;
  }, []);

  const register = useCallback(async (registrationDetails) => {
    const createdUser = await authService.register(registrationDetails);
    setUser(createdUser);
    return createdUser;
  }, []);

  const logout = useCallback(async () => {
    await authService.logout();
    setUser(null);
  }, []);

  return (
    <AuthContext.Provider value={{ user, loading, login, register, logout }}>
      {children}
    </AuthContext.Provider>
  );
}

export const useAuth = () => useContext(AuthContext);
