import { useState } from "react";
import { useTranslation } from "react-i18next";
import { useAlerts } from "../context/AlertsContext";

const SHOWN_KEY = "nexora_shown_alerts";

function shownIds() {
  try { return JSON.parse(localStorage.getItem(SHOWN_KEY) || "[]"); } catch { return []; }
}

/** Shows a new alert by itself, once. It sits above the page, so it never covers a button. */
export default function NewAlertBanner({ onOpen }) {
  const { t } = useTranslation();
  const { alerts } = useAlerts();
  const [shown, setShown] = useState(shownIds);
  const fresh = alerts.filter((a) => !a.read && a.severity !== "info" && !shown.includes(a.id));
  if (!fresh.length) return null;

  const done = () => {
    const ids = [...new Set([...shownIds(), ...fresh.map((a) => a.id)])].slice(-200);
    localStorage.setItem(SHOWN_KEY, JSON.stringify(ids));
    setShown(ids);
  };
  const first = fresh[0]; // the server sends the most serious first
  const title = first.code ? t(`alerts.${first.code}.title`, { ...first.values, defaultValue: first.title }) : first.title;

  return (
    <div className={`new-alert new-alert-${first.severity}`} role="alert">
      <button type="button" className="new-alert-open" onClick={() => { done(); onOpen(); }}>
        <span aria-hidden="true">{first.icon}</span>
        <span><strong>{title}</strong>{first.farm && <small>📍 {first.farm}</small>}</span>
        {fresh.length > 1 && <span className="new-alert-more">+{fresh.length - 1}</span>}
      </button>
      <button type="button" className="new-alert-close" onClick={done} aria-label={t("alerts.close")}>✕</button>
    </div>
  );
}
