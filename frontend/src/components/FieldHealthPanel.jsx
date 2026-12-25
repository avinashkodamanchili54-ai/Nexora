import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { fetchFieldHealth } from "../api";
import { useAuth } from "../context/AuthContext";

const TRENDS = ["rising", "steady", "falling", "unknown"];

function GreennessChart({ readings, showDate, t }) {
  const times = readings.map((r) => new Date(r.date).getTime());
  const span = Math.max(1, times[times.length - 1] - times[0]);
  const x = (i) => (readings.length === 1 ? 330 : 40 + ((times[i] - times[0]) / span) * 580);
  const y = (v) => 150 - Math.min(1, Math.max(0, v)) * 130;
  return (
    <svg viewBox="0 0 660 185" className="field-chart" role="img"
      aria-label={t("field.chartLabel", { from: showDate(readings[0].date), to: showDate(readings[readings.length - 1].date) })}>
      {[0, 0.5, 1].map((v) => (
        <g key={v}>
          <line x1="40" x2="620" y1={y(v)} y2={y(v)} stroke="#d5ddd5" />
          <text x="32" y={y(v) + 4} textAnchor="end" fontSize="12" fill="#4b5b4b">{v}</text>
        </g>
      ))}
      <polyline fill="none" stroke="#2f6b34" strokeWidth="2.5" points={readings.map((r, i) => `${x(i)},${y(r.ndvi)}`).join(" ")} />
      {readings.map((r, i) => (
        <circle key={r.date} cx={x(i)} cy={y(r.ndvi)} r="4" fill="#2f6b34">
          <title>{`${showDate(r.date)}: ${r.ndvi.toFixed(2)}`}</title>
        </circle>
      ))}
      <text x="40" y="176" fontSize="12" fill="#4b5b4b">{showDate(readings[0].date)}</text>
      {readings.length > 1 ? (
        <text x="620" y="176" textAnchor="end" fontSize="12" fill="#4b5b4b">{showDate(readings[readings.length - 1].date)}</text>
      ) : null}
    </svg>
  );
}

export default function FieldHealthPanel({ center, boundary, location, hasPlace }) {
  const { token } = useAuth();
  const { t, i18n } = useTranslation();
  const showDate = (iso) =>
    new Date(`${iso}T00:00:00`).toLocaleDateString(`${i18n.language}-IN`, { day: "numeric", month: "short", year: "numeric" });
  const [result, setResult] = useState(null);
  const [error, setError] = useState(false);
  const [loading, setLoading] = useState(false);
  const hasOutline = boundary.length >= 3;
  const target = JSON.stringify(hasOutline ? boundary : center);
  const latestTarget = useRef(target);
  latestTarget.current = target;

  // A result belongs to one place only, so clear it when the place changes.
  useEffect(() => {
    setResult(null);
    setError(false);
    setLoading(false);
  }, [target]);

  const check = async () => {
    setLoading(true);
    setResult(null);
    setError(false);
    try {
      const data = await fetchFieldHealth(hasOutline ? { boundary } : { lat: center.lat, lon: center.lon }, token);
      if (latestTarget.current === target) setResult(data);
    } catch {
      if (latestTarget.current === target) setError(true);
    } finally {
      if (latestTarget.current === target) setLoading(false);
    }
  };

  const trend = result?.available ? TRENDS.find((k) => k === result.trend) || "unknown" : null;
  return (
    <section className="panel-card field-check">
      <h3>{t("field.title")}</h3>
      <p className="muted">
        {t(hasOutline ? "field.outlineHelp" : "field.areaHelp")}
      </p>
      <button type="button" className="primary-btn" onClick={check} disabled={loading || !(hasOutline || hasPlace)}>
        {t(loading ? "field.reading" : hasOutline ? "field.checkField" : "field.checkArea")}
      </button>
      {!hasOutline && !hasPlace ? <p className="muted">{t("field.needPlace")}</p> : null}
      {loading ? <p className="muted" role="status">{t("field.slow")}</p> : null}
      {error ? <p className="error-text" role="alert">{t("field.failed")}</p> : null}
      {result && !result.available ? (
        <div className="reminder-box" role="status"><strong>{t(`field.reasons.${result.reason}`, result.message)}</strong></div>
      ) : null}

      {trend ? (
        <div role="status">
          <div className="reminder-box">
            <strong>{t(`field.${trend}Title`)}</strong>
            <p>{t(`field.${trend}Text`)}</p>
          </div>
          {!result.recent ? (
            <p className="error-text">{t("field.stale", { days: result.latest.days_old })}</p>
          ) : null}
          <div className="weather-metrics-grid">
            <div className="metric-tile"><span>{t("field.lastImage")}</span><strong>{showDate(result.latest.date)}</strong></div>
            <div className="metric-tile"><span>{t("field.greenness")}</span><strong>{result.latest.ndvi.toFixed(2)}</strong></div>
            <div className="metric-tile"><span>{t("field.moisture")}</span><strong>{result.latest.ndmi.toFixed(2)}</strong></div>
            <div className="metric-tile"><span>{t("field.clearOfCloud")}</span><strong>{result.latest.clear_percent}%</strong></div>
          </div>
          <GreennessChart readings={result.readings} showDate={showDate} t={t} />
          <p className="muted">
            {result.view === "field"
              ? t("field.fieldSummary", { acres: result.acres })
              : t("field.areaSummary", { place: location })}
            {" · "}
            {t("field.details", {
              pixels: result.latest.pixels,
              views: result.readings.length,
              days: result.images_checked,
              source: result.source,
            })}
          </p>
          <p className="muted">
            {t("field.note")}
          </p>
        </div>
      ) : null}
    </section>
  );
}
