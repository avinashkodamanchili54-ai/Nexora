import { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { addSpray, fetchSprays, joinBuyer, removeSpray, stopBuyer } from "../api";
import { shortDate, SprayRisk } from "./SprayRisk";

const today = () => new Date(Date.now() - new Date().getTimezoneOffset() * 60000).toISOString().slice(0, 10);

export default function SprayDiaryPage({ crop, language }) {
  const { t } = useTranslation();
  const [data, setData] = useState(null);
  const [form, setForm] = useState({ product: "", crop, sprayed_on: today(), acres: "" });
  const [code, setCode] = useState("");
  const [agreed, setAgreed] = useState(false);
  const [said, setSaid] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const set = (name) => (e) => setForm((f) => ({ ...f, [name]: e.target.value }));

  const load = useCallback(() => fetchSprays().then(setData).catch((e) => setError(e.message)), []);
  useEffect(() => { load(); }, [load]);

  const act = async (work) => {
    setBusy(true); setError(""); setSaid("");
    try { await work(); await load(); } catch (e) { setError(e.message); } finally { setBusy(false); }
  };
  const save = (event) => {
    event.preventDefault();
    act(async () => {
      setSaid((await addSpray({ ...form, acres: form.acres ? Number(form.acres) : null, language })).say);
      setForm((f) => ({ ...f, product: "" }));
    });
  };
  const join = (event) => {
    event.preventDefault();
    act(async () => { await joinBuyer(code); setCode(""); setAgreed(false); });
  };

  return (
    <>
      <section className="panel-card">
        <h2>{t("sprays.title")}</h2>
        <p className="muted">{t("sprays.intro")}</p>
        <form onSubmit={save} className="case-form">
          <div className="form-row">
            <div className="form-group">
              <label htmlFor="s-product">{t("sprays.product")}</label>
              <input id="s-product" required minLength={2} maxLength={80} value={form.product} onChange={set("product")} />
            </div>
            <div className="form-group">
              <label htmlFor="s-crop">{t("cases.crop")}</label>
              <input id="s-crop" required minLength={2} maxLength={60} value={form.crop} onChange={set("crop")} />
            </div>
          </div>
          <div className="form-row">
            <div className="form-group">
              <label htmlFor="s-day">{t("sprays.day")}</label>
              <input id="s-day" type="date" required max={today()} value={form.sprayed_on} onChange={set("sprayed_on")} />
            </div>
            <div className="form-group">
              <label htmlFor="s-acres">{t("sprays.acres")}</label>
              <input id="s-acres" type="number" min="0.1" max="1000" step="any" value={form.acres} onChange={set("acres")} />
            </div>
          </div>
          <button type="submit" className="primary-btn" disabled={busy}>{t("sprays.save")}</button>
        </form>
        {said && <p role="status"><strong>{said}</strong></p>}
        {error && <p className="error-banner" role="alert">{error}</p>}
      </section>

      <section className="panel-card">
        <h2>{t("sprays.past")}</h2>
        {data && !data.sprays.length && <p className="muted">{t("sprays.none")}</p>}
        <ul className="case-history">
          {(data?.sprays || []).map((s) => (
            <li key={s.spray_id}>
              <div className="section-head"><strong>{s.product}</strong><SprayRisk risk={s.status} /></div>
              <p>{s.crop}, {shortDate(s.sprayed_on)}{s.acres ? `, ${s.acres} ${t("sprays.acreUnit")}` : ""}</p>
              {s.waiting && <p>{t("sprays.harvestFrom", { day: shortDate(s.harvest_from) })}</p>}
              <button type="button" className="secondary-btn" disabled={busy}
                onClick={() => window.confirm(t("sprays.removeAsk")) && act(() => removeSpray(s.spray_id))}>{t("sprays.remove")}</button>
            </li>
          ))}
        </ul>
      </section>

      <section className="panel-card">
        <h2>{t("sprays.buyers")}</h2>
        {(data?.buyers || []).map((b) => (
          <div key={b.buyer_id} className="section-head">
            <strong>{b.name}</strong>
            <button type="button" className="secondary-btn" disabled={busy} onClick={() => act(() => stopBuyer(b.buyer_id))}>{t("sprays.stop")}</button>
          </div>
        ))}
        <form onSubmit={join} className="case-form">
          <div className="form-group">
            <label htmlFor="s-code">{t("sprays.code")}</label>
            <input id="s-code" required inputMode="numeric" pattern="[0-9]{6}" maxLength={6} value={code} onChange={(e) => setCode(e.target.value)} />
          </div>
          <label className="case-check"><input type="checkbox" required checked={agreed} onChange={(e) => setAgreed(e.target.checked)} /> {t("sprays.agree")}</label>
          <button type="submit" className="primary-btn" disabled={busy || !agreed}>{t("sprays.share")}</button>
        </form>
      </section>
    </>
  );
}
