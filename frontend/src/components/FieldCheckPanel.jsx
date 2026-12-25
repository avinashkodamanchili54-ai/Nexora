import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { runOneCheck, speakInBrowser, stopRegionalSpeech } from "../api";

/**
 * One answer for one photo and one farm. The farmer picks the farm if they have several, and may answer a few
 * questions about what they see. When that does not fit the photo, the medicine is taken away and an expert is offered.
 */
export default function FieldCheckPanel({ scanResult, language = "en", onChecked, onAskExpert }) {
  const { t } = useTranslation();
  const [data, setData] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const latest = useRef(0);
  const { scan_id: scanId, low_confidence: unclear } = scanResult;

  const load = async (change = {}) => {
    const mine = ++latest.current;
    setBusy(true);
    setError("");
    try {
      const found = await runOneCheck({ scan_id: scanId, language, ...change });
      if (mine !== latest.current) return;
      setData(found);
      onChecked(found);
    } catch {
      if (mine !== latest.current) return;
      setError(t("fieldCheck.failed"));
      onChecked(null);
    } finally {
      if (mine === latest.current) setBusy(false);
    }
  };

  useEffect(() => { setData(null); load(); return () => { latest.current += 1; }; /* eslint-disable-next-line react-hooks/exhaustive-deps */ }, [scanId, language]);

  const status = data && unclear && ["agrees", "likely"].includes(data.status) ? "unsure" : data?.status;
  const tone = { doubt: "warn", unsure: "warn", agrees: "good", healthy: "good" }[status] || "";
  const day = data && new Date(`${data.look_again_on}T00:00:00`).toLocaleDateString(`${language}-IN`, { day: "numeric", month: "long" });

  return (
    <section className="panel-card one-check" aria-busy={busy}>
      <h3>{t("check.title")}</h3>
      {!data && busy ? <p role="status">{t("chat.checking")}</p> : null}
      {error ? (
        <p role="alert">{error}{" "}
          <button type="button" className="secondary-btn" onClick={() => load()}>{t("evidence.retry")}</button>
        </p>
      ) : null}
      {data ? (
        <>
          {data.farms.length > 1 ? (
            <label className="one-check-farm">{t("check.whichFarm")}
              <select value={data.farm?.id || ""} disabled={busy} onChange={(e) => load({ field_id: e.target.value })}>
                {data.farm ? null : <option value="" disabled>{t("check.choose")}</option>}
                {data.farms.map((f) => (
                  <option key={f.id} value={f.id}>{f.name}{f.acres ? ` · ${f.acres} ${t("savedFarms.acres")}` : ""}</option>
                ))}
              </select>
            </label>
          ) : null}

          <p className={`one-check-result ${tone}`} role="status">
            <strong>{t(`check.${status}`, { disease: data.disease_name })}</strong>
            {data.points_to ? <> {t("check.pointsTo", { disease: data.points_to })}</> : null}
          </p>

          {data.questions.length ? <h4>{t("simple.checks")}</h4> : null}
          {data.questions.map((q) => (
            <div key={q.key} className="one-check-question">
              <p id={`q-${q.key}`} lang={q.translated ? language : "en"}>{q.question}</p>
              <div className="btn-group" role="group" aria-labelledby={`q-${q.key}`}>
                {["yes", "no", "not_sure"].map((option) => (
                  <button key={option} type="button" disabled={busy} aria-pressed={data.answers[q.key] === option}
                    className={`secondary-btn ${data.answers[q.key] === option ? "btn-selected" : ""}`}
                    onClick={() => load({ answers: { [q.key]: option } })}>
                    {t(`fieldCheck.${option}`)}
                  </button>
                ))}
                <button type="button" className="secondary-btn" onClick={() => { stopRegionalSpeech(); speakInBrowser(q.question, q.translated ? language : "en"); }}>
                  🔊 {t("fieldCheck.listen")}
                </button>
              </div>
            </div>
          ))}

          {data.medicine && status !== "unsure" ? <><h4>{t("evidence.forLand")}</h4><p className="land-advice">{data.medicine}</p></> : null}
          {data.satellite ? <p>🛰️ {t(`check.green_${data.satellite.trend}`, { date: data.satellite.date })}</p> : null}
          {status === "doubt" || status === "unsure" ? (
            <>
              <button type="button" className="primary-btn" onClick={onAskExpert}>{t("cases.newTitle")}</button>
              {data.kvk?.centres?.slice(0, 1).map((c) => (
                <p key={c.address}><strong>{t("fieldCheck.kvkName")}, {c.district}</strong><br />{c.address}</p>
              ))}
              {data.kvk?.call_centre ? (
                <p><a href={`tel:${data.kvk.call_centre.number.replace(/-/g, "")}`}>📞 {data.kvk.call_centre.name}: {data.kvk.call_centre.number}</a></p>
              ) : null}
            </>
          ) : null}
          <p className="muted">📅 {t("check.lookAgain", { date: day })}</p>
        </>
      ) : null}
    </section>
  );
}
