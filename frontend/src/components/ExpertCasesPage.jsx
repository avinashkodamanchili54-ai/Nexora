import { useEffect, useState } from "react";
import { answerCase, fetchCase, fetchCases } from "../api";

const STATUS = { open: "Waiting for you", needs_info: "Waiting for the farmer", answered: "Answered", closed: "Closed" };
const LANGUAGE = { te: "Telugu", hi: "Hindi", en: "English" };
const ACTIONS = {
  reply: { label: "Reply", hint: "Tell the farmer what to do." },
  question: { label: "Ask for more information", hint: "Write one question. The farmer's answer will appear here." },
  visit: { label: "Needs a field visit", hint: "Tell the farmer whom to meet, and what to do until then." },
  undecided: { label: "Cannot decide", hint: "Tell the farmer you are not sure, and where to get help." },
};
const EVENT = {
  consent: "Farmer agreed to share", words: "What the farmer said", reply: "Expert replied", question: "Expert asked",
  visit: "Field visit needed", undecided: "Expert could not decide", farmer_answer: "Farmer answered", heard: "Farmer heard the reply",
  better: "Farmer says: better", same: "Farmer says: same", worse: "Farmer says: worse",
};
const when = (iso) => new Date(iso).toLocaleString("en-IN", { dateStyle: "medium", timeStyle: "short" });

function Badges({ item }) {
  return (
    <span className="badge-row">
      {item.urgent && <span className="sev-badge sev-high">Urgent</span>}
      <span className={`sev-badge ${item.status === "open" ? "sev-mod" : "sev-none"}`}>{STATUS[item.status]}</span>
    </span>
  );
}

function CaseView({ number, onBack }) {
  const [item, setItem] = useState(null);
  const [kind, setKind] = useState("reply");
  const [text, setText] = useState("");
  const [error, setError] = useState("");
  const [sending, setSending] = useState(false);

  useEffect(() => {
    fetchCase(number).then(setItem).catch((e) => setError(e.message));
  }, [number]);

  const send = async (event) => {
    event.preventDefault();
    setSending(true);
    setError("");
    try {
      setItem(await answerCase(number, { kind, text }));
      setText("");
    } catch (e) {
      setError(e.message);
    } finally {
      setSending(false);
    }
  };

  return (
    <section className="panel-card">
      <button type="button" className="secondary-btn" onClick={onBack}>Back to all cases</button>
      {!item && !error && <p className="muted" role="status">Loading case…</p>}
      {item && (
        <>
          <div className="section-head case-head">
            <h2>Case {item.number}: {item.crop}, {item.crop_age}</h2>
            <Badges item={item} />
          </div>
          <dl className="case-facts">
            <dt>Symptoms</dt><dd>{item.symptoms}</dd>
            <dt>Place</dt><dd>{item.place || "Not given"}</dd>
            <dt>Phone</dt><dd>{item.from_app ? "Sent from the app, which will show your answer" : item.caller || "Not sent by the phone company"}</dd>
            {item.weather && <><dt>Weather</dt><dd>{item.weather.advisory}</dd></>}
          </dl>
          {item.possible_causes.length > 0 && (
            <details className="case-causes">
              <summary>Computer's guesses from the symptoms (not a diagnosis)</summary>
              <ul>{item.possible_causes.map((c) => <li key={c.name}><strong>{c.name}</strong>: {[].concat(c.symptoms).join("; ")}</li>)}</ul>
            </details>
          )}
          <h3>History</h3>
          <ol className="case-history">
            {item.events.map((e, i) => (
              <li key={i}>
                <strong>{EVENT[e.kind] || e.kind}</strong> <span className="muted">{when(e.created_at)}</span>
                {e.kind !== "consent" && e.text && <p>{e.text}</p>}
              </li>
            ))}
          </ol>
          {item.status === "closed" ? <p className="muted">This case is closed.</p> : (
            <form onSubmit={send}>
              <fieldset className="case-actions">
                <legend>Your answer</legend>
                {Object.entries(ACTIONS).map(([id, a]) => (
                  <label key={id}><input type="radio" name="kind" checked={kind === id} onChange={() => setKind(id)} /> {a.label}</label>
                ))}
              </fieldset>
              <label htmlFor="case-text">{ACTIONS[kind].hint} Write in {LANGUAGE[item.language]}. It is read out exactly as written, so do not name a pesticide or an amount.</label>
              <textarea id="case-text" className="case-text" rows={4} minLength={5} maxLength={500} required value={text} lang={item.language} onChange={(e) => setText(e.target.value)} />
              <button type="submit" className="primary-btn" disabled={sending || text.trim().length < 5}>{sending ? "Sending…" : "Send to farmer"}</button>
            </form>
          )}
        </>
      )}
      {error && <p className="error-banner" role="alert">{error}</p>}
    </section>
  );
}

export default function ExpertCasesPage() {
  const [cases, setCases] = useState(null);
  const [error, setError] = useState("");
  const [open, setOpen] = useState(null);

  const load = () => {
    setError("");
    fetchCases().then(setCases).catch((e) => setError(e.message));
  };
  useEffect(() => { if (!open) load(); }, [open]);

  if (open) return <CaseView number={open} onBack={() => setOpen(null)} />;
  return (
    <section className="panel-card">
      <div className="section-head">
        <div>
          <h2>Farmer cases</h2>
          <p className="muted">Sent by phone or from the app. Urgent and waiting cases come first.</p>
        </div>
        <button type="button" className="secondary-btn" onClick={load}>Refresh</button>
      </div>
      {error && <p className="error-banner" role="alert">{error}</p>}
      {!cases && !error && <p className="muted" role="status">Loading cases…</p>}
      {cases?.length === 0 && <p>No farmer has opened a case yet.</p>}
      {cases?.length > 0 && (
        <ul className="case-list">
          {cases.map((c) => (
            <li key={c.number}>
              <button type="button" onClick={() => setOpen(c.number)}>
                <span><strong>{c.crop}, {c.crop_age}</strong><span className="muted"> · {c.number} · {when(c.created_at)}</span></span>
                <span>{c.symptoms}</span>
                <Badges item={c} />
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
