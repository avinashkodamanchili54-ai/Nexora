import { useState } from "react";
import { useTranslation } from "react-i18next";
import { fetchKvkNear } from "../api";

/**
 * Where to find a real person, reachable without a photo.
 *
 * The same details appear after an uncertain scan, but a farmer who simply wants the number
 * should not have to photograph a leaf and hope the model is unsure to get it. A farmer told to
 * "ask an expert" without being told who asks the input shop instead.
 *
 * No centre in ICAR's tables carries a telephone number, so none is shown. The Kisan Call Centre
 * is the number that can actually be rung, and it is always offered - including when the district
 * cannot be worked out at all.
 */
export default function KvkFinder() {
  const { t } = useTranslation();
  const [data, setData] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [open, setOpen] = useState(false);
  const [district, setDistrict] = useState("");

  const load = async (place = "") => {
    setBusy(true);
    setError("");
    try {
      setData(await fetchKvkNear(place ? { place } : {}));
      setOpen(true);
    } catch {
      setError(t("kvk.failed", "Could not load centres just now. Please try again."));
    } finally {
      setBusy(false);
    }
  };

  const centres = data?.centres || [];
  const call = data?.call_centre;

  return (
    <section className="panel-card kvk-finder">
      <h3>🏛️ {t("kvk.title", "Who can look at my crop")}</h3>
      <p className="muted">
        {t("kvk.intro", "A Krishi Vigyan Kendra is a free government centre where an officer will look at your crop.")}
      </p>

      {!open ? (
        <button type="button" className="primary-btn" disabled={busy} onClick={() => load()}>
          {busy ? t("kvk.loading", "Looking…") : t("kvk.find", "Find my centre")}
        </button>
      ) : null}

      {error ? (
        <p role="alert">
          {error}{" "}
          <button type="button" className="secondary-btn" onClick={() => load(district)}>
            {t("evidence.retry", "Try again")}
          </button>
        </p>
      ) : null}

      {open && data ? (
        <>
          {centres.length ? (
            centres.slice(0, 2).map((c) => (
              <p key={`${c.district}-${c.address}`} className="kvk-centre">
                <strong>{t("fieldCheck.kvkName", "Krishi Vigyan Kendra")}, {c.district}</strong>
                <br />
                {c.address}
                {c.pin ? ` – ${c.pin}` : ""}
              </p>
            ))
          ) : null}

          {data.note ? <p className="muted">{data.note}</p> : null}

          {call ? (
            <p>
              <a href={`tel:${String(call.number).replace(/-/g, "")}`}>
                📞 {call.name}: {call.number}
              </a>
              {/* Hours and languages matter more than the number: a farmer who rings at
                  11 p.m. and gets nothing concludes the whole thing does not work. */}
              {call.note ? <><br /><small className="muted">{call.note}</small></> : null}
            </p>
          ) : null}

          <label className="kvk-lookup">
            {t("kvk.another", "Look up another district")}
            <span className="kvk-lookup-row">
              <input
                type="text"
                value={district}
                disabled={busy}
                placeholder={t("kvk.district", "District")}
                onChange={(e) => setDistrict(e.target.value)}
                onKeyDown={(e) => { if (e.key === "Enter" && district.trim()) load(district.trim()); }}
              />
              <button
                type="button"
                className="secondary-btn"
                disabled={busy || !district.trim()}
                onClick={() => load(district.trim())}
              >
                {t("kvk.search", "Search")}
              </button>
            </span>
          </label>
        </>
      ) : null}
    </section>
  );
}
