import { useTranslation } from "react-i18next";
import { useState } from "react";
import FieldCheckPanel from "./FieldCheckPanel";
import ScanEvidence from "./ScanEvidence";
import { playRegionalSpeech, stopRegionalSpeech } from "../api";

export default function RootCausePanel({
  scanResult,
  scanPreviewUrl,
  regionalResource,
  selectedLanguage,
  onAskAssistant,
  onAskExpert,
}) {
  const { t } = useTranslation();
  const [check, setCheck] = useState(undefined);   // undefined while it loads, null when it failed
  const [speaking, setSpeaking] = useState(false);

  if (!scanResult) {
    return (
      <section className="panel-card empty-state-card">
        <h2>{t("tabs.rootcause")}</h2>
        <p className="muted">
          {t("simple.noPhoto")}
        </p>
      </section>
    );
  }

  const inv = scanResult.investigation;
  const g = scanResult.guidance;

  const toggleSpeech = () => {
    if (speaking) {
      stopRegionalSpeech();
      setSpeaking(false);
      return;
    }
    setSpeaking(true);
    playRegionalSpeech(
      inv.llm_explanation || scanResult.speech_summary,
      selectedLanguage || scanResult.language,
      () => setSpeaking(false)
    );
  };

  const doubted = check?.status === "doubt";

  return (
    <div className="stack-layout">
      <section className="panel-card diagnosis-hero">
        <div className="result-top">
          <div>
            <span className={`sev-badge ${scanResult.low_confidence ? "sev-mod" : "sev-none"}`}>{t(scanResult.low_confidence ? "chat.notSure" : "chat.looksLike")}</span>
            <h2>{scanResult.disease_name}</h2>
            <p className="crop-sub">
              {inv.next_inspection}
            </p>
          </div>

          <div className="btn-group">
            <button type="button" className="voice-btn" onClick={toggleSpeech}>
              {speaking ? t("simple.stop") : t("simple.listen")}
            </button>
            <button
              type="button"
              className="secondary-btn"
              onClick={() => onAskAssistant(scanResult.disease_name)}
            >
              {t("tabs.assistant")}
            </button>
            <button type="button" className="secondary-btn" onClick={onAskExpert}>{t("cases.newTitle")}</button>
          </div>
        </div>

        {inv.needs_expert_verification ? (
          <div className="warn-banner" role="status">
            {t("simple.verify")}
          </div>
        ) : null}

        <div className="speech-summary-card">
          {inv.llm_explanation || scanResult.speech_summary}
        </div>

        {scanPreviewUrl ? <img className="result-photo" src={scanPreviewUrl} alt={t("chat.yourPhoto")} /> : null}
      </section>

      <FieldCheckPanel scanResult={scanResult} language={selectedLanguage || scanResult.language}
        onChecked={setCheck} onAskExpert={onAskExpert} />

      {check === undefined ? null : <ScanEvidence scanResult={scanResult} fieldId={check?.farm?.id} doubted={doubted} />}

      <section className="panel-card">
        <h3>{t("simple.what")}</h3>
        <div className="guidance-grid">
          <div className="guidance-box safe-box">
            <h4>{t("simple.first")}</h4>
            <ul>
              {(g.organic_controls?.length ? g.organic_controls : ["Follow clean field sanitation and proper drainage."]).map((o, i) => (
                <li key={i}>{o}</li>
              ))}
            </ul>
          </div>

          {doubted ? null : <div className="guidance-box">
            <h4>{t("simple.treat")}</h4>
            <ul>
              {inv.action_plan.map((a, i) => (
                <li key={i}>{a}</li>
              ))}
            </ul>
          </div>}

          <div className="guidance-box danger-box">
            <h4>{t("library.avoid")}</h4>
            <ul>
              {(g.do_not_do?.length ? g.do_not_do : ["Do not mix unverified chemicals on shopkeeper advice."]).map((d, i) => (
                <li key={i}>{d}</li>
              ))}
            </ul>
          </div>

          <div className="guidance-box">
            <h4>{t("result.preventions")}</h4>
            <ul>
              {g.preventions.map((p, i) => (
                <li key={i}>{p}</li>
              ))}
            </ul>
          </div>
        </div>

        {regionalResource ? (
          <div className="regional-banner">
            <strong>{t("simple.help")}:</strong>{" "}
            {regionalResource.helpline_name} — <strong>{regionalResource.helpline_number}</strong> ·{" "}
            {regionalResource.local_center} ({regionalResource.safety_note})
          </div>
        ) : null}
      </section>

      <details className="panel-card">
        <summary>{t("simple.possible")}</summary>
        {inv.hypotheses.map((h) => (
          <div key={h.cause_id}><h4>{h.title}</h4><p className="muted">{h.explanation}</p></div>
        ))}
      </details>
    </div>
  );
}
