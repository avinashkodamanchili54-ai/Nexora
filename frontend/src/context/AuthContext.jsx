import { createContext, useContext, useState, useEffect } from "react";
import { API_BASE } from "../constants";

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [token, setToken] = useState(() => localStorage.getItem("nexora_token") || null);
  const [loading, setLoading] = useState(true);

  // On mount, verify the stored token
  useEffect(() => {
    if (!token) { setLoading(false); return; }
    let retry, active = true;
    const check = () => fetch(`${API_BASE}/api/auth/me`, { headers: { Authorization: `Bearer ${token}` } })
      .then(async (r) => {
        if (!active) return;
        if (r.ok) setUser(await r.json());
        else if (r.status < 500) { localStorage.removeItem("nexora_token"); setToken(null); }
        else throw new Error("server not ready");
        setLoading(false);
      })
      .catch(() => { if (active) retry = setTimeout(check, 3000); });   // the server is down, which is no reason to sign out
    check();
    // A page that was refused asks again who is signed in. An ended login then leads to the login page, not to errors.
    window.addEventListener("nexora:check-login", check);
    return () => { active = false; clearTimeout(retry); window.removeEventListener("nexora:check-login", check); };
  }, [token]);

  const login = (tok, userData) => {
    localStorage.setItem("nexora_token", tok);
    if (userData.preferred_language) {
      localStorage.setItem("nexora_lang", userData.preferred_language);
    }
    setToken(tok);
    setUser(userData);
  };

  const logout = () => {
    localStorage.removeItem("nexora_token");
    setToken(null);
    setUser(null);
    window.location.hash = "#/login";
  };

  const updateProfile = (updatedUser) => setUser(updatedUser);

  return (
    <AuthContext.Provider value={{ user, token, loading, login, logout, updateProfile }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}

