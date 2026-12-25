import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { findPlots, searchPlotVillages } from "../api";

/**
 * Finds where a farm is from its village and OLD survey number, with no GPS (Andhra Pradesh).
 * A survey number is an area with many people's land, not the farmer's own field, so only its middle point is used.
 *
 * The map has the numbers from before the resurvey. A new LPM number typed here could show another
 * farmer's plot, so the farmer says which kind it is first, and only an old one is searched.
 * Every match is shown, and nothing is used until the farmer says "my farm is here".
 *
 * `request` is a search the voice agent has already made; the answer goes back through `onAnswer`.
 */
export default function PlotFinder({ token, request, onShow, onConfirm, onAnswer }) {
  const { t } = useTranslation();
  const [kind, setKind] = useState("");
  const [villageText, setVillageText] = useState("");
  const [villages, setVillages] = useState([]);
  const [place, setPlace] = useState(null);
  const [number, setNumber] = useState("");
  const [found, setFound] = useState(null);
  const [selected, setSelected] = useState(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const resultRef = useRef(null);
  const latest = useRef(0); // a slow answer to an earlier search must not replace a newer one

  const show = (result, plot) => {
    setFound(result);
    setSelected(plot);
    onShow(result?.plots || [], plot);
  };

  const clear = () => {
    latest.current += 1;
    setBusy(false);
    setMessage("");
    show(null, null);
  };

  const run = async (work) => {
    clear();
    const mine = latest.current;
    setBusy(true);
    try {
      const result = await work();
      return mine === latest.current ? result : null;
    } catch (err) {
      if (mine === latest.current) setMessage(err.message);
      return null;
    } finally {
      if (mine === latest.current) setBusy(false);
    }
  };

  const search = async (where, surveyNumber) => {
    const result = await run(() => findPlots({ ...where, survey_number: surveyNumber, number_type: "old" }, token));
    if (!result) return;
    if (result.plots.length) {
      show(result, result.plots.length === 1 ? result.plots[0] : null);
    } else {
      setMessage(`${t("plot.notFound")} ${result.nearest?.length ? `${t("plot.nearest")} ${result.nearest.join(", ")}` : ""}`);
    }
  };

  useEffect(() => {
    if (!request) return;
    const where = { village: request.village, mandal: request.mandal, district: request.district };
    setKind("old");
    setVillages([]);
    setVillageText(where.village);
    setPlace(where);
    setNumber(request.survey_number);
    search(where, request.survey_number);
  }, [request]); // eslint-disable-line react-hooks/exhaustive-deps

  // The outline and the yes button must be on screen together before the farmer answers.
  useEffect(() => {
    if (found) resultRef.current?.scrollIntoView({ block: "start" });
  }, [found]);

  const findVillage = async (event) => {
    event.preventDefault();
    setPlace(null);
    setVillages([]);
    const result = await run(() => searchPlotVillages(villageText.trim(), token));
    if (!result) return;
    setVillages(result);
    if (!result.length) setMessage(t("plot.noVillage"));
  };

  const reject = () => {
    clear();
    setMessage(t("plot.rejected"));
    onAnswer?.({ rejected: true });
  };

  const confirm = () => {
    onConfirm(selected, place);
    clear();
    setMessage(t(request ? "plot.confirmedAgent" : "plot.confirmed"));
    onAnswer?.({ confirmed: true, plot_id: selected.id });
  };

  return (
    <section className="plot-finder" aria-label={t("plot.title")}>
      <h3>{t("plot.title")}</h3>
      <p className="muted">{t("plot.intro")}</p>

      <fieldset className="plot-kind">
        <legend>{t("plot.which")}</legend>
        {["old", "new", "unsure"].map((value) => (
          <label key={value}>
            <input type="radio" name="plot-kind" checked={kind === value}
                   onChange={() => { setKind(value); clear(); }} />
            {t(`plot.kind.${value}`)}
          </label>
        ))}
      </fieldset>

      {kind === "new" || kind === "unsure" ? <p role="status">{t(`plot.cannot.${kind}`)}</p> : null}

      {kind === "old" ? (
        <>
          <form onSubmit={findVillage} className="input-row">
            <input value={villageText} minLength={2} maxLength={80} required
                   onChange={(e) => { setVillageText(e.target.value); setPlace(null); setVillages([]); clear(); }}
                   placeholder={t("plot.village")} aria-label={t("plot.village")} />
            <button type="submit" className="secondary-btn" disabled={busy}>{t("plot.findVillage")}</button>
          </form>

          {villages.length && !place ? (
            <div className="place-choices" role="group" aria-label={t("plot.chooseVillage")}>
              <strong>{t("plot.chooseVillage")}</strong>
              {villages.map((v) => (
                <button key={`${v.district}|${v.mandal}|${v.village}`} type="button" className="chip-btn"
                        onClick={() => setPlace(v)}>
                  {v.village}, {v.mandal}, {v.district}
                </button>
              ))}
            </div>
          ) : null}

          {place ? (
            <form onSubmit={(e) => { e.preventDefault(); search(place, number.trim()); }} className="input-row">
              <span><strong>{place.village}</strong>, {place.mandal}</span>
              <input value={number} maxLength={30} required autoComplete="off"
                     onChange={(e) => { setNumber(e.target.value); clear(); }}
                     placeholder={t("plot.number")} aria-label={t("plot.number")} />
              <button type="submit" className="primary-btn" disabled={busy}>{t("plot.show")}</button>
            </form>
          ) : null}
        </>
      ) : null}

      {busy ? <p className="muted" role="status">{t("plot.searching")}</p> : null}
      {message ? <p role="status">{message}</p> : null}

      {found ? (
        <div className="plot-result" ref={resultRef} role="group" aria-label={t("plot.check")}>
          <strong>{t("plot.check")}</strong>
          {found.plots.length > 1 ? (
            <div className="place-choices">
              <span>{t("plot.several")}</span>
              {found.plots.map((p) => (
                <button key={p.id} type="button" aria-pressed={selected?.id === p.id}
                        className={`chip-btn ${selected?.id === p.id ? "active" : ""}`} onClick={() => show(found, p)}>
                  {p.label}
                </button>
              ))}
            </div>
          ) : <p>{t("plot.areaOf", { number: found.plots[0].label })}</p>}
          <div className="btn-group">
            <button type="button" className="primary-btn" onClick={confirm} disabled={!selected}>{t("plot.yes")}</button>
            <button type="button" className="secondary-btn" onClick={reject}>{t("plot.no")}</button>
          </div>
          <p className="muted">{t("plot.credit", { source: found.source })}</p>
        </div>
      ) : null}
    </section>
  );
}
