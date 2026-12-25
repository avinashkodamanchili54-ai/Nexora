import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { fetchMyFarms } from "../api";

/** The farms saved for this login, by voice, by phone or on the page. It reloads when the agent saves one. */
export default function SavedFarms() {
  const { t } = useTranslation();
  const [farms, setFarms] = useState(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let active = true;
    const load = () => fetchMyFarms()
      .then((list) => { if (active) { setFarms(list); setFailed(false); } })
      .catch(() => active && setFailed(true));
    load();
    window.addEventListener("nexora:farm-saved", load);
    return () => { active = false; window.removeEventListener("nexora:farm-saved", load); };
  }, []);

  return (
    <section className="card profile-section" aria-live="polite">
      <h3>{t("savedFarms.title")}</h3>
      {failed && <p className="muted">{t("savedFarms.failed")}</p>}
      {!failed && farms?.length === 0 && <p className="muted">{t("savedFarms.none")}</p>}
      {farms?.length > 0 && (
        <ul>
          {farms.map((f) => (
            <li key={f.farmer_id}>
              {[f.village, f.survey_number && `${t("land.survey_number")} ${f.survey_number}`,
                f.saved_acres && `${f.saved_acres} ${t("savedFarms.acres")}`].filter(Boolean).join(" · ")}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
