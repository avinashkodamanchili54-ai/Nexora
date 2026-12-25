import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { fetchDiseases } from "../api";

// Half of the list has only a filler sentence made from the disease's name, and healthy leaves are not a problem.
const useful = (d) => !d.symptoms[0]?.startsWith("Visible ") && !/healthy|^normal$/.test(d.disease_id);

export default function DiseaseLibrary({ onAskExpert }) {
  const { t } = useTranslation();
  const [diseases, setDiseases] = useState(null);
  const [error, setError] = useState("");
  const [query, setQuery] = useState("");

  useEffect(() => {
    fetchDiseases().then((all) => setDiseases(all.filter(useful))).catch((e) => setError(e.message));
  }, []);

  const q = query.trim().toLowerCase();
  const shown = (diseases || []).filter((d) => [d.name, d.crop, ...d.symptoms].some((s) => s.toLowerCase().includes(q)));

  return (
    <section className="panel-card">
      <div className="section-head">
        <div>
          <h2>{t("library.title")}</h2>
          <p className="muted">{t("library.intro")}</p>
        </div>
        <div className="form-group">
          <label htmlFor="library-search">{t("library.search")}</label>
          <input id="library-search" type="search" value={query} onChange={(e) => setQuery(e.target.value)} />
        </div>
      </div>
      {error && <p className="error-banner" role="alert">{error}</p>}
      {!diseases && !error && <p className="muted" role="status">{t("cases.loading")}</p>}
      {diseases && shown.length === 0 && <p>{t("library.none")}</p>}
      <ul className="case-history">
        {shown.map((d) => (
          <li key={d.disease_id}>
            <details>
              <summary><strong>{d.name}</strong> <span className="muted">· {d.crop}</span></summary>
              <h4>{t("library.signs")}</h4>
              <ul>{d.symptoms.map((s) => <li key={s}>{s}</li>)}</ul>
              <h4>{t("library.prevent")}</h4>
              <ul>{d.preventions.map((s) => <li key={s}>{s}</li>)}</ul>
              {d.do_not_do?.length > 0 && <><h4>{t("library.avoid")}</h4><ul>{d.do_not_do.map((s) => <li key={s}>{s}</li>)}</ul></>}
            </details>
          </li>
        ))}
      </ul>
      <button type="button" className="secondary-btn" onClick={onAskExpert}>{t("cases.newTitle")}</button>
    </section>
  );
}
