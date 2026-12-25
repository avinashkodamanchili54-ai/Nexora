import { useTranslation } from "react-i18next";
import { useAlerts } from "../context/AlertsContext";
import AlertCallChoice from "./AlertCallChoice";

const SEVERITY_STYLES = {
  critical: { border: "#dc2626", bg: "#fef2f2", badge: "alert-critical" },
  high:     { border: "#ea580c", bg: "#fff7ed", badge: "alert-high" },
  moderate: { border: "#d97706", bg: "#fffbeb", badge: "alert-moderate" },
  info:     { border: "#0284c7", bg: "#f0f9ff", badge: "alert-info" },
};

export default function AlertsPanel({ onClose, onNavigate }) {
  const { t } = useTranslation();
  const { alerts, unreadCount, unchecked, old, status, markRead, markAllRead } = useAlerts();
  const say = (alert, part) => (alert.code ? t(`alerts.${alert.code}.${part}`, { ...alert.values, defaultValue: alert[part] }) : alert[part]);
  const nothing = { loading: "alerts.loading", failed: "alerts.failed", noFarm: "alerts.noFarm" }[status]
    || (unchecked.length ? "" : "alerts.noAlerts");

  const unread = alerts.filter((a) => !a.read);
  const read = alerts.filter((a) => a.read);

  const item = (alert) => {
    const style = SEVERITY_STYLES[alert.severity] || SEVERITY_STYLES.info;
    return (
      <li
        key={alert.id}
        className={`alert-item ${alert.read ? "alert-read" : "alert-unread"}`}
        style={{ borderLeftColor: style.border, background: style.bg }}
      >
        <div className="alert-top">
          <span className="alert-icon">{alert.icon || "⚠️"}</span>
          <span className="alert-title">{say(alert, "title")}</span>
          <span className={`alert-badge ${style.badge}`}>{t(`alerts.severity.${alert.severity}`, { defaultValue: alert.severity })}</span>
        </div>
        {alert.farm && <span className="alert-farm">📍 {alert.farm}</span>}
        <p className="alert-body">{say(alert, "body")}</p>
        {alert.advice && <p className="alert-advice"><strong>{t("alerts.whatToDo")}</strong>{alert.advice}</p>}
        <div className="alert-buttons">
          {alert.action && alert.action_tab && (
            <button type="button" className="alert-action-btn" onClick={() => { onNavigate(alert.action_tab); onClose(); }}>
              {t(`tabs.${alert.action_tab}`)} →
            </button>
          )}
          {!alert.read && (
            <button type="button" className="alert-action-btn" onClick={() => markRead([alert.id])}>✓ {t("alerts.readThis")}</button>
          )}
        </div>
        <span className="alert-time">
          {alert.timestamp ? new Date(alert.timestamp).toLocaleString("en-IN", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }) : ""}
        </span>
      </li>
    );
  };

  return (
    <div className="alerts-panel" role="dialog" aria-modal="true" aria-label={t("alerts.title")}>
      <div className="alerts-header">
        <h3>{t("alerts.title")}</h3>
        <div className="alerts-header-actions">
          {unreadCount > 0 && (
            <button type="button" className="link-btn" onClick={markAllRead}>
              {t("alerts.markRead")}
            </button>
          )}
          <button type="button" className="icon-btn" onClick={onClose} aria-label={t("alerts.close")}>
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
              <path d="M18 6 6 18M6 6l12 12" />
            </svg>
          </button>
        </div>
      </div>

      <AlertCallChoice />
      {unchecked.length > 0 && (
        <p className="alerts-note" role="status">{t("alerts.unchecked", { farms: [...new Set(unchecked)].filter(Boolean).join(", ") })}</p>
      )}
      {old.length > 0 && (
        <p className="alerts-note" role="status">{t("alerts.oldWeather", {
          farms: [...new Set(old.map((o) => o.farm))].filter(Boolean).join(", "),
          time: new Date(old[0].at).toLocaleString("en-IN", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }),
        })}</p>
      )}
      {alerts.length > 0 && status === "failed" && <p className="alerts-note" role="status">{t("alerts.failed")}</p>}

      {unread.length === 0 ? (
        <div className="alerts-empty">
          <span>🌿</span>
          {nothing && <p>{t(read.length && status !== "failed" ? "alerts.allRead" : nothing)}</p>}
        </div>
      ) : (
        <ul className="alerts-list" role="list">
          {unread.map(item)}
        </ul>
      )}
      {read.length > 0 && (
        <details className="alerts-old">
          <summary>{t("alerts.readOnes", { count: read.length })}</summary>
          <ul className="alerts-list" role="list">{read.map(item)}</ul>
        </details>
      )}
    </div>
  );
}

