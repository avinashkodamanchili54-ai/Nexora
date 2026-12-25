import { useTranslation } from "react-i18next";

export default function WeatherAlertBanner({ alert }) {
  const { t } = useTranslation();
  if (!alert) return null;

  return (
    <section
      className={`weather-card ${alert.risk_level === "High" ? "risk-high" : "risk-mod"}`}
      aria-label={t("weather.label", "Weather Disease Advisory")}
    >
      <div className="weather-top">
        <strong>
          {t("weather.advisory", "Weather Advisory")} — {alert.location} ({t("weather.risk", "Risk")}: {alert.risk_level})
        </strong>
        <span className="weather-metrics">
          {t("weather.humidity", "Humidity")}: {alert.humidity_percent}% | {t("weather.temp", "Temp")}: {alert.temperature_c}°C
        </span>
      </div>
      <p>{alert.advisory} {alert.recommended_action}</p>
    </section>
  );
}
