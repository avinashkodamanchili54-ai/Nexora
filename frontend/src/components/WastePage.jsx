import { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { acceptWaste, addWaste, cancelWaste, fetchWaste, wastePaid } from "../api";

export const WASTE_KINDS = ["straw", "stalks", "husk", "cobs", "leaves", "other"];
export const rupees = (n) => `₹${Math.round(n).toLocaleString("en-IN")}`;

export function LotLine({ lot }) {
  const { t } = useTranslation();
  const size = [lot.acres && `${lot.acres} ${t("sprays.acreUnit")}`, lot.tonnes && `${lot.tonnes} ${t("waste.tonnes")}`].filter(Boolean).join(", ");
  return <><strong>{lot.crop}, {t(`waste.kind.${lot.kind}`)}</strong><p>{size}, {lot.place}{lot.ready_on ? `, ${lot.ready_on}` : ""}</p></>;
}

export default function WastePage({ crop, place, language }) {
  const { t } = useTranslation();
  const [lots, setLots] = useState(null);
  const [form, setForm] = useState({ crop, kind: "straw", acres: "", place, ready_on: "" });
  const [error, setError] = useState("");
  const [said, setSaid] = useState("");
  const [busy, setBusy] = useState(false);
  const set = (name) => (e) => setForm((f) => ({ ...f, [name]: e.target.value }));

  const load = useCallback(() => fetchWaste().then(setLots).catch((e) => setError(e.message)), []);
  useEffect(() => { load(); }, [load]);

  const act = async (work) => {
    setBusy(true); setError(""); setSaid("");
    let failed = "";
    try { await work(); } catch (e) { failed = e.message; }
    await load();
    if (failed) setError(failed);
    setBusy(false);
  };
  const add = (event) => {
    event.preventDefault();
    act(async () => {
      setSaid((await addWaste({ ...form, acres: Number(form.acres), ready_on: form.ready_on || null, language })).say);
      setForm((f) => ({ ...f, acres: "" }));
    });
  };
  const accept = (o) => window.confirm(t("waste.acceptAsk", { buyer: o.buyer, price: rupees(o.price) }))
    && act(() => acceptWaste(o.offer_id, o.price));

  return (
    <>
      <section className="panel-card">
        <h2>{t("waste.title")}</h2>
        <p className="muted">{t("waste.intro")}</p>
        <form onSubmit={add} className="case-form">
          <div className="form-row">
            <div className="form-group">
              <label htmlFor="w-crop">{t("cases.crop")}</label>
              <input id="w-crop" required minLength={2} maxLength={60} value={form.crop} onChange={set("crop")} />
            </div>
            <div className="form-group">
              <label htmlFor="w-kind">{t("waste.what")}</label>
              <select id="w-kind" value={form.kind} onChange={set("kind")}>
                {WASTE_KINDS.map((k) => <option key={k} value={k}>{t(`waste.kind.${k}`)}</option>)}
              </select>
            </div>
          </div>
          <div className="form-row">
            <div className="form-group">
              <label htmlFor="w-acres">{t("waste.acres")}</label>
              <input id="w-acres" type="number" required min="0.1" max="1000" step="any" value={form.acres} onChange={set("acres")} />
            </div>
            <div className="form-group">
              <label htmlFor="w-place">{t("cases.place")}</label>
              <input id="w-place" required minLength={2} maxLength={80} value={form.place} onChange={set("place")} />
            </div>
          </div>
          <div className="form-group">
            <label htmlFor="w-ready">{t("waste.ready")}</label>
            <input id="w-ready" type="date" value={form.ready_on} onChange={set("ready_on")} />
          </div>
          <button type="submit" className="primary-btn" disabled={busy}>{t("waste.list")}</button>
        </form>
        {said && <p role="status"><strong>{said}</strong></p>}
        {error && <p className="error-banner" role="alert">{error}</p>}
      </section>

      <section className="panel-card">
        <h2>{t("waste.mine")}</h2>
        {lots && !lots.length && <p className="muted">{t("waste.none")}</p>}
        <ul className="case-history">
          {(lots || []).map((lot) => (
            <li key={lot.lot_id}>
              <LotLine lot={lot} />
              <p className="muted">{t(`waste.status.${lot.status}`)}</p>
              {lot.offers.map((o) => (
                <div key={o.offer_id} className="section-head">
                  <span><strong>{o.buyer}</strong>: {t("waste.perTonne", { price: rupees(o.price) })}
                    {o.weighed_tonnes ? ` · ${o.weighed_tonnes} ${t("waste.tonnes")} = ${rupees(o.amount)}` : ""}</span>
                  {lot.status === "open" && <button type="button" className="primary-btn" disabled={busy} onClick={() => accept(o)}>{t("waste.accept")}</button>}
                </div>
              ))}
              {lot.status === "open" && <button type="button" className="secondary-btn" disabled={busy} onClick={() => act(() => cancelWaste(lot.lot_id))}>{t("waste.cancel")}</button>}
              {lot.status === "collected" && <button type="button" className="primary-btn" disabled={busy} onClick={() => act(() => wastePaid(lot.lot_id))}>{t("waste.gotMoney")}</button>}
            </li>
          ))}
        </ul>
      </section>
    </>
  );
}
