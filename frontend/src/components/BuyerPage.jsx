import { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { fetchBuyer, saveBuyer } from "../api";
import { shortDate, SprayRisk } from "./SprayRisk";
import WasteMarket from "./WasteMarket";

// A cell that starts with = + - or @ would run as a formula in a spreadsheet.
const cell = (value) => `"${String(value ?? "").replace(/^[=+\-@\t\r]/, "'$&").replace(/"/g, '""')}"`;

function download(farmers, label) {
  const rows = [["Farmer", "Status", "Crop", "Medicine", "Sprayed on", "Told on", "Acres", "Harvest from", "Entries removed", "Source"]];
  for (const f of farmers) {
    for (const s of f.sprays.length ? f.sprays : [{}]) {
      rows.push([f.name, label(s.status || f.risk), s.crop, s.product, s.sprayed_on, s.told_on, s.acres, s.harvest_from, f.removed, "Told by the farmer, not tested"]);
    }
  }
  const url = URL.createObjectURL(new Blob(["\ufeff", rows.map((r) => r.map(cell).join(",")).join("\n")], { type: "text/csv" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "spray-record.csv";
  link.click();
  URL.revokeObjectURL(url);
}

export default function BuyerPage() {
  const { t } = useTranslation();
  const [data, setData] = useState(null);
  const [name, setName] = useState("");
  const [avoid, setAvoid] = useState("");
  const [error, setError] = useState("");
  const [saved, setSaved] = useState(false);

  const load = useCallback(() => fetchBuyer().then((d) => {
    setData(d);
    if (d.buyer) { setName(d.buyer.name); setAvoid(d.buyer.avoid.join(", ")); }
  }).catch((e) => setError(e.message)), []);
  useEffect(() => { load(); }, [load]);

  const save = async (event) => {
    event.preventDefault();
    setError(""); setSaved(false);
    try {
      await saveBuyer({ name, avoid: avoid.split(",").map((a) => a.trim()).filter(Boolean) });
      setSaved(true);
      await load();
    } catch (e) { setError(e.message); }
  };

  const farmers = data?.farmers || [];
  const count = (risk) => farmers.filter((f) => f.risk === risk).length;

  return (
    <>
      <section className="panel-card">
        <h2>{t("buyer.title")}</h2>
        {data?.buyer && <p>{t("buyer.code")} <strong>{data.buyer.code}</strong></p>}
        <form onSubmit={save} className="case-form">
          <div className="form-group">
            <label htmlFor="b-name">{t("buyer.name")}</label>
            <input id="b-name" required minLength={2} maxLength={80} value={name} onChange={(e) => setName(e.target.value)} />
          </div>
          <div className="form-group">
            <label htmlFor="b-avoid">{t("buyer.avoid")}</label>
            <input id="b-avoid" maxLength={1000} placeholder="acephate, fipronil" value={avoid} onChange={(e) => setAvoid(e.target.value)} />
          </div>
          <button type="submit" className="primary-btn">{t("buyer.save")}</button>
          {saved && <span role="status"> {t("buyer.saved")}</span>}
        </form>
        {error && <p className="error-banner" role="alert">{error}</p>}
      </section>

      {data?.buyer && (
        <section className="panel-card">
          <div className="section-head">
            <h2>{t("buyer.farmers", { count: farmers.length })}</h2>
            <button type="button" className="secondary-btn" disabled={!farmers.length}
              onClick={() => download(farmers, (risk) => t(`sprays.risk.${risk}`))}>{t("buyer.download")}</button>
          </div>
          <p className="muted">{t("buyer.note")}</p>
          {!farmers.length && <p>{t("buyer.none")}</p>}
          {farmers.length > 0 && (
            <p>{["avoid", "check", "waiting", "empty", "no_warning"].filter(count).map((r) => `${t(`sprays.risk.${r}`)}: ${count(r)}`).join(" · ")}</p>
          )}
          <ul className="case-history">
            {farmers.map((f) => (
              <li key={f.farmer_id}>
                <div className="section-head"><strong>{f.name}</strong><SprayRisk risk={f.risk} /></div>
                {f.sprays.map((s, i) => (
                  <p key={i}>
                    {s.product}, {s.crop}, {shortDate(s.sprayed_on)}
                    {s.status === "avoid" && ` (${t("sprays.risk.avoid")})`}
                    {s.waiting && ` · ${t("sprays.harvestFrom", { day: shortDate(s.harvest_from) })}`}
                  </p>
                ))}
                {f.removed > 0 && <p className="muted">{t("buyer.removed", { count: f.removed })}</p>}
              </li>
            ))}
          </ul>
        </section>
      )}
      {data?.buyer && <WasteMarket />}
    </>
  );
}
