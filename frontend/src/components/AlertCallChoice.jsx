import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { fetchAlertCalls, saveAlertCalls } from "../api";

/** The farmer decides whether Krishi Sakhi may ring their phone about new alerts. */
export default function AlertCallChoice() {
  const { t } = useTranslation();
  const [choice, setChoice] = useState(null);
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let active = true;
    fetchAlertCalls().then((c) => active && setChoice(c)).catch(() => {});
    return () => { active = false; };
  }, []);

  if (!choice) return null;
  const change = async (event) => {
    const on = event.target.checked;
    setBusy(true);
    setFailed(false);
    try { setChoice(await saveAlertCalls(on)); } catch { setFailed(true); } finally { setBusy(false); }
  };

  return (
    <div className="alert-calls">
      <label className="daily-check">
        <input type="checkbox" checked={choice.on} disabled={busy} onChange={change} />
        <span><strong>{t("alerts.callMe")}</strong><br /><small>{t("alerts.callMeHelp")}</small></span>
      </label>
      {choice.on && !choice.ready && <p className="alerts-note" role="status">{t("alerts.callsNotReady")}</p>}
      {failed && <p className="alerts-note" role="alert">{t("alerts.callsFailed")}</p>}
    </div>
  );
}
