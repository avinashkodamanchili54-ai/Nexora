import { createContext, useContext, useState, useEffect, useCallback, useRef } from "react";
import { API_BASE } from "../constants";
import { useTranslation } from "react-i18next";
import { fetchFarmAlerts, saveAlertsRead } from "../api";
import { useAuth } from "./AuthContext";

const AlertsContext = createContext(null);

const READ_KEY = "nexora_read_alerts";

function readIds() {
  try { return JSON.parse(localStorage.getItem(READ_KEY) || "[]"); } catch { return []; }
}

/** A farmer with no saved farm still gets weather alerts for the place in their profile. */
async function profileAlerts(user, found) {
  const farm = user.farm_profile || {};
  if (!farm.center_lat && !farm.location) return { alerts: found, status: "noFarm" };
  const params = new URLSearchParams({
    crop: user.crop_type || "Paddy (Rice)",
    ...(farm.center_lat ? { lat: farm.center_lat, lon: farm.center_lon } : {}),
    ...(farm.location ? { location: farm.location } : {}),
  });
  const res = await fetch(`${API_BASE}/api/alerts?${params}`);
  if (!res.ok) throw new Error("alerts");
  const data = await res.json();
  return { alerts: [...found, ...data.alerts], status: "noFarm" };
}

export function AlertsProvider({ children }) {
  const { user } = useAuth();
  const { i18n } = useTranslation();
  const lang = (i18n.resolvedLanguage || i18n.language || "en").split("-")[0];
  const [alerts, setAlerts] = useState([]);
  const [unchecked, setUnchecked] = useState([]);
  const [old, setOld] = useState([]); // weather saved earlier, because the service did not answer
  const [status, setStatus] = useState("loading"); // loading | ready | noFarm | failed
  const now = useRef(""); // a slow answer for another login or language must not replace this one's
  const unreadCount = alerts.filter((a) => !a.read).length;

  const fetchAlerts = useCallback(async () => {
    const mine = `${user?.user_id || ""}|${lang}`;
    now.current = mine;
    if (!user) return;
    try {
      const farms = await fetchFarmAlerts(lang);
      const result = farms.farms ? { ...farms, status: "ready" } : await profileAlerts(user, farms.alerts);
      if (mine !== now.current) return;
      const seen = readIds();
      setAlerts(result.alerts.map((a) => ({ ...a, read: a.read || seen.includes(a.id) })));
      setUnchecked(result.unchecked || []);
      setOld(result.old || []);
      setStatus(result.status);
    } catch {
      if (mine === now.current) setStatus("failed"); // alerts already on screen stay
    }
  }, [user, lang]);

  const userId = user?.user_id;
  useEffect(() => { setAlerts([]); setUnchecked([]); setOld([]); setStatus("loading"); }, [userId]);

  useEffect(() => {
    fetchAlerts();
    const interval = setInterval(fetchAlerts, 5 * 60 * 1000); // poll every 5 min
    const onShow = () => document.visibilityState === "visible" && fetchAlerts(); // a phone stops timers in the background
    window.addEventListener("nexora:farm-saved", fetchAlerts);
    window.addEventListener("nexora:scan-done", fetchAlerts);
    document.addEventListener("visibilitychange", onShow);
    return () => {
      clearInterval(interval);
      window.removeEventListener("nexora:farm-saved", fetchAlerts);
      window.removeEventListener("nexora:scan-done", fetchAlerts);
      document.removeEventListener("visibilitychange", onShow);
    };
  }, [fetchAlerts]);

  const markRead = (done) => {
    if (!done.length) return;
    localStorage.setItem(READ_KEY, JSON.stringify([...new Set([...readIds(), ...done])].slice(-200)));
    saveAlertsRead(done).catch(() => {}); // this phone still remembers it
    setAlerts((prev) => prev.map((a) => (done.includes(a.id) ? { ...a, read: true } : a)));
  };
  const markAllRead = () => markRead(alerts.filter((a) => !a.read).map((a) => a.id));

  return (
    <AlertsContext.Provider value={{ alerts, unreadCount, unchecked, old, status, markRead, markAllRead, refetch: fetchAlerts }}>
      {children}
    </AlertsContext.Provider>
  );
}

export function useAlerts() {
  const ctx = useContext(AlertsContext);
  if (!ctx) throw new Error("useAlerts must be inside AlertsProvider");
  return ctx;
}

