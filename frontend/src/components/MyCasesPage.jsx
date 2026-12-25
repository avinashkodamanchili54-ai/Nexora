import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { fetchMyCase, fetchMyCases, sendMyCase, updateMyCase } from "../api";

const FROM_EXPERT = ["reply", "question", "visit", "undecided"];
const CASE_LANGUAGES = { te: "తెలుగు", hi: "हिन्दी", en: "English" };
const when = (iso) => new Date(iso).toLocaleString("en-IN", { dateStyle: "medium", timeStyle: "short" });

function Status({ item }) {
  const { t } = useTranslation();
  return <span className={`sev-badge ${item.status === "answered" || item.status === "needs_info" ? "sev-mod" : "sev-none"}`}>{t(`cases.status.${item.status}`)}</span>;
}

function NewCase({ farmProfile, land, suggestion, language, onSent, onCancel }) {
  const { t } = useTranslation();
  const days = farmProfile.days_after_sowing;
  const [form, setForm] = useState({
    language: CASE_LANGUAGES[language] ? language : "en",
    crop: farmProfile.crop,
    crop_age: days > 0 ? t("cases.days", { count: days }) : "",
    symptoms: suggestion || "",
    place: [land.village, land.mandal, land.district].filter(Boolean).join(", ").slice(0, 100),
    urgent: false,
    agreed: false,
  });
  const [error, setError] = useState("");
  const [sending, setSending] = useState(false);
  const set = (name) => (e) => setForm((f) => ({ ...f, [name]: e.target.type === "checkbox" ? e.target.checked : e.target.value }));

  const send = async (event) => {
    event.preventDefault();
    setSending(true);
    setError("");
    try {
      onSent((await sendMyCase(form)).number);
    } catch (e) {
      setError(e.message);
      setSending(false);
    }
  };

  return (
    <section className="panel-card">
      <h2>{t("cases.newTitle")}</h2>
      <form onSubmit={send} className="case-form">
        <div className="form-row">
          <div className="form-group">
            <label htmlFor="c-crop">{t("cases.crop")}</label>
            <input id="c-crop" required minLength={2} maxLength={60} value={form.crop} onChange={set("crop")} />
          </div>
          <div className="form-group">
            <label htmlFor="c-age">{t("cases.age")}</label>
            <input id="c-age" required maxLength={60} value={form.crop_age} onChange={set("crop_age")} />
          </div>
        </div>
        <div className="form-group">
          <label htmlFor="c-symptoms">{t("cases.symptoms")}</label>
          <textarea id="c-symptoms" className="case-text" rows={5} required minLength={10} maxLength={500} value={form.symptoms} onChange={set("symptoms")} />
        </div>
        <div className="form-row">
          <div className="form-group">
            <label htmlFor="c-place">{t("cases.place")}</label>
            <input id="c-place" maxLength={100} value={form.place} onChange={set("place")} />
          </div>
          <div className="form-group">
            <label htmlFor="c-language">{t("cases.language")}</label>
            <select id="c-language" value={form.language} onChange={set("language")}>
              {Object.entries(CASE_LANGUAGES).map(([code, label]) => <option key={code} value={code}>{label}</option>)}
            </select>
          </div>
        </div>
        <label className="case-check"><input type="checkbox" checked={form.urgent} onChange={set("urgent")} /> {t("cases.urgent")}</label>
        <label className="case-check"><input type="checkbox" required checked={form.agreed} onChange={set("agreed")} /> {t("cases.agree")}</label>
        {error && <p className="error-banner" role="alert">{error}</p>}
        <div className="case-buttons">
          <button type="submit" className="primary-btn" disabled={sending || !form.agreed}>{sending ? t("cases.sending") : t("cases.send")}</button>
          <button type="button" className="secondary-btn" onClick={onCancel}>{t("cases.back")}</button>
        </div>
      </form>
    </section>
  );
}

function CaseView({ number, onBack }) {
  const { t } = useTranslation();
  const [item, setItem] = useState(null);
  const [text, setText] = useState("");
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    fetchMyCase(number).then(setItem).catch((e) => setError(e.message));
  }, [number]);

  const update = async (kind) => {
    setSaving(true);
    setError("");
    try {
      setItem(await updateMyCase(number, { kind, text }));
      setText("");
    } catch (e) {
      setError(e.message);
    } finally {
      setSaving(false);
    }
  };

  return (
    <section className="panel-card">
      <button type="button" className="secondary-btn" onClick={onBack}>{t("cases.back")}</button>
      {!item && !error && <p className="muted" role="status">{t("cases.loading")}</p>}
      {item && (
        <>
          <div className="section-head case-head">
            <h2>{item.crop}, {item.crop_age}</h2>
            <Status item={item} />
          </div>
          <p>{item.symptoms}</p>
          <p className="muted">{t("cases.number", { number: item.number })}</p>
          {item.status === "open" && <p role="status">{t("cases.waiting")}</p>}
          <ol className="case-history">
            {item.events.filter((e) => e.kind !== "consent" && e.kind !== "heard").map((e, i) => (
              <li key={i} className={FROM_EXPERT.includes(e.kind) ? "from-expert" : undefined}>
                <strong>{t(`cases.event.${e.kind}`)}</strong> <span className="muted">{when(e.created_at)}</span>
                {e.text && <p>{e.text}</p>}
              </li>
            ))}
          </ol>
          {item.status === "needs_info" && (
            <form onSubmit={(e) => { e.preventDefault(); update("farmer_answer"); }}>
              <label htmlFor="c-answer"><strong>{t("cases.yourAnswer")}</strong></label>
              <textarea id="c-answer" className="case-text" rows={3} required minLength={2} maxLength={500} value={text} onChange={(e) => setText(e.target.value)} />
              <button type="submit" className="primary-btn" disabled={saving || text.trim().length < 2}>{t("cases.send")}</button>
            </form>
          )}
          {item.status === "answered" && (
            <div>
              <h3>{t("cases.howNow")}</h3>
              <div className="case-buttons">
                {["better", "same", "worse"].map((kind) => (
                  <button key={kind} type="button" className="secondary-btn" disabled={saving} onClick={() => update(kind)}>{t(`cases.outcome.${kind}`)}</button>
                ))}
              </div>
            </div>
          )}
        </>
      )}
      {error && <p className="error-banner" role="alert">{error}</p>}
    </section>
  );
}

export default function MyCasesPage({ farmProfile, land, suggestion, language }) {
  const { t } = useTranslation();
  const [cases, setCases] = useState(null);
  const [error, setError] = useState("");
  const [view, setView] = useState(suggestion ? "new" : "list"); // "list", "new" or a case number

  useEffect(() => {
    if (view !== "list") return;
    setError("");
    fetchMyCases().then(setCases).catch((e) => setError(e.message));
  }, [view]);

  if (view === "new") {
    return <NewCase farmProfile={farmProfile} land={land} suggestion={suggestion} language={language} onSent={setView} onCancel={() => setView("list")} />;
  }
  if (view !== "list") return <CaseView number={view} onBack={() => setView("list")} />;
  return (
    <section className="panel-card">
      <div className="section-head">
        <div>
          <h2>{t("cases.title")}</h2>
          <p className="muted">{t("cases.intro")}</p>
        </div>
        <button type="button" className="primary-btn" onClick={() => setView("new")}>{t("cases.newTitle")}</button>
      </div>
      {error && <p className="error-banner" role="alert">{error}</p>}
      {!cases && !error && <p className="muted" role="status">{t("cases.loading")}</p>}
      {cases?.length === 0 && <p>{t("cases.none")}</p>}
      {cases?.length > 0 && (
        <ul className="case-list">
          {cases.map((c) => (
            <li key={c.number}>
              <button type="button" onClick={() => setView(c.number)}>
                <span><strong>{c.crop}, {c.crop_age}</strong><span className="muted"> · {when(c.created_at)}</span></span>
                <span>{c.symptoms}</span>
                <span><Status item={c} /></span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
