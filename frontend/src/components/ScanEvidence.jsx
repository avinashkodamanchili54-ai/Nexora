import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { fetchScanEvidence } from "../api";

// Loaded by itself after every scan. It sits beside the result and never changes it.
export default function ScanEvidence({ scanResult, fieldId = "", doubted = false }) {
  const { t, i18n } = useTranslation();
  const lang = (i18n.resolvedLanguage || i18n.language || "en").split("-")[0];
  const [data, setData] = useState(null);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const { scan_id: scanId, disease_id: diseaseId } = scanResult;
  const unsure = scanResult.low_confidence || doubted;
  const healthy = diseaseId === "normal" || diseaseId.includes("healthy");

  useEffect(() => {
    let active = true;
    setData(null);
    setFailed(false);
    fetchScanEvidence(diseaseId, !unsure, lang, scanResult.guidance?.crop, fieldId)
      .then((found) => { if (active) setData(found); })
      .catch(() => { if (active) setFailed(true); });
    return () => { active = false; };
  }, [scanId, diseaseId, unsure, attempt, lang, fieldId]);

  const sky = data?.weather;
  const rows = [["temp", "temp_c", "°C"], ["humidity", "humidity_percent", "%"], ["rain", "rain_mm", " mm"]];
  const cell = (from, key, unit) => (from?.[key] === undefined || from?.[key] === null ? "–" : `${from[key]}${unit}`);
  const texts = (list) => list.map((item) => (
    <li key={item.source + item.text}>{item.text} <span className="muted">({item.source})</span></li>
  ));

  return (
    <section className="panel-card scan-evidence" aria-busy={!data && !failed}>
      <h3>{t("evidence.title")}</h3>
      <p className="muted">{t("evidence.note")}</p>
      {!data && !failed ? <p role="status">{t("evidence.loading")}</p> : null}
      {failed ? (
        <p role="status">
          {t("evidence.failed")}{" "}
          <button type="button" className="secondary-btn" onClick={() => setAttempt((n) => n + 1)}>{t("evidence.retry")}</button>
        </p>
      ) : null}
      {data ? (
        <>
          <h4>{t("evidence.weather")}</h4>
          {!sky.available ? (
            <p>{t(sky.reason === "location_unknown" ? "evidence.noPlace" : "evidence.noWeather")}</p>
          ) : (
            <>
              <div className="evidence-scroll">
                <table>
                  <thead>
                    <tr>
                      <td />
                      <th scope="col">{t("evidence.now")}</th>
                      {sky.climate ? <th scope="col">{t("evidence.last", { days: sky.climate.days })}</th> : null}
                      {sky.climate ? <th scope="col">{t("evidence.usual", { years: sky.climate.years })}</th> : null}
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map(([label, key, unit]) => (
                      <tr key={key}>
                        <th scope="row">{t(`evidence.${label}`)}</th>
                        <td>{cell(sky.now, key, unit)}</td>
                        {sky.climate ? <td>{cell(sky.climate.recent, key, unit)}</td> : null}
                        {sky.climate ? <td>{cell(sky.climate.usual, key, unit)}</td> : null}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {sky.climate ? null : <p className="muted">{t("evidence.noClimate")}</p>}
              {sky.next_3_days_rain_mm === null ? null : <p>{t("evidence.next", { mm: sky.next_3_days_rain_mm })}</p>}
              <p className="muted">{t("evidence.weatherSource", { source: sky.source, place: sky.place })}</p>
            </>
          )}
          {healthy ? null : (
            <>
              <h4>{t("evidence.guides")}</h4>
              {data.passages.length ? <ul lang="en">{texts(data.passages)}</ul> : <p>{t("evidence.noGuides")}</p>}
              {unsure ? <p>{t("evidence.unsure")}</p> : null}
              {data.products.length ? (
                <>
                  <h4>{t("evidence.products")}</h4>
                  <ul lang="en">{texts(data.products)}</ul>
                  <p className="muted">{t("evidence.productsNote")}</p>
                </>
              ) : null}
              {data.passages.length || data.products.length ? <p className="muted">{t("evidence.english")}</p> : null}
            </>
          )}
        </>
      ) : null}
    </section>
  );
}
