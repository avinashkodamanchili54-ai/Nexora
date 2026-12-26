import { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { fetchWasteMarket, offerWaste, weighWaste } from "../api";
import { LotLine, rupees } from "./WastePage";

function Ask({ label, button, start, min, max, onSend }) {
  const [value, setValue] = useState(start ?? "");
  return (
    <form className="case-buttons" onSubmit={(e) => { e.preventDefault(); onSend(Number(value)); }}>
      <input type="number" required min={min} max={max} step="any" aria-label={label} placeholder={label} value={value} onChange={(e) => setValue(e.target.value)} />
      <button type="submit" className="primary-btn">{button}</button>
    </form>
  );
}

export default function WasteMarket() {
  const { t } = useTranslation();
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const load = useCallback(() => fetchWasteMarket().then(setData).catch((e) => setError(e.message)), []);
  useEffect(() => { load(); }, [load]);
  const act = async (work) => {
    setError("");
    let failed = "";
    try { await work(); } catch (e) { failed = e.message; }
    await load();
    if (failed) setError(failed);
  };
  const owed = (data?.deals || []).reduce((sum, d) => sum + (d.commission || 0), 0);

  return (
    <section className="panel-card">
      <h2>{t("waste.market")}</h2>
      {data && <p className="muted">{t("waste.fee", { percent: data.commission * 100 })}</p>}
      {error && <p className="error-banner" role="alert">{error}</p>}
      {data && !data.lots.length && <p>{t("waste.noLots")}</p>}
      <ul className="case-history">
        {(data?.lots || []).map((lot) => (
          <li key={lot.lot_id}>
            <LotLine lot={lot} />
            <Ask key={lot.my_price} label={t("waste.yourPrice")} button={t("waste.offer")} start={lot.my_price} min={100} max={50000}
              onSend={(price) => act(() => offerWaste(lot.lot_id, price))} />
          </li>
        ))}
      </ul>
      {data?.deals.length > 0 && (
        <>
          <h3>{t("waste.deals")}</h3>
          <p><strong>{t("waste.owed", { amount: rupees(owed) })}</strong></p>
          <ul className="case-history">
            {data.deals.map((d) => (
              <li key={d.lot_id}>
                <LotLine lot={d} />
                <p>{d.name}, {d.phone} · {t("waste.perTonne", { price: rupees(d.price) })}</p>
                <p className="muted">{t(`waste.status.${d.status}`)}{d.weighed_tonnes ? ` · ${d.weighed_tonnes} ${t("waste.tonnes")} = ${rupees(d.amount)} + ${rupees(d.commission)}` : ""}</p>
                {d.status === "agreed" && <Ask label={t("waste.weight")} button={t("waste.collected")} min={0.01} max={5000}
                  onSend={(tonnes) => window.confirm(t("waste.weightAsk", { tonnes })) && act(() => weighWaste(d.lot_id, tonnes))} />}
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  );
}
