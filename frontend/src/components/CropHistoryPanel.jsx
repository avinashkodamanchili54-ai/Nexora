import { useTranslation } from "react-i18next";
import { verifyScanEntry } from "../api";

export default function CropHistoryPanel({
  history,
  onHistoryUpdated,
  onClear,
  canVerify = false,
}) {
  const { t, i18n } = useTranslation();
  const handleVerify = async (scanId) => {
    const updated = await verifyScanEntry(scanId, {
      expert_status: "Verified by KVK",
      follow_up_note: "Reviewed and confirmed for field action.",
    });
    onHistoryUpdated(updated);
  };

  return (
    <div className="stack-layout">
      <section className="panel-card">
        <div className="section-head">
          <div>
            <h2>{t("tabs.history")}</h2>
          </div>
          {history.length > 0 ? (
            <button type="button" className="secondary-btn" onClick={onClear}>
              {t("simple.clear")}
            </button>
          ) : null}
        </div>

        {history.length === 0 ? (
          <p className="muted">{t("simple.noHistory")}</p>
        ) : (
          <ul className="check-list">
            {history.map((item) => {
              const confirmed = item.expert_status === "Verified by KVK";
              return (
                <li key={item.scan_id}>
                  <span><strong>{item.disease_name}</strong>
                    <small className="muted">{new Date(item.timestamp).toLocaleString(i18n.language, { dateStyle: "medium", timeStyle: "short" })}</small></span>
                  <span className={`sev-badge ${confirmed ? "sev-none" : "sev-mod"}`}>{t(confirmed ? "simple.confirmed" : "simple.photoOnly")}</span>
                  {canVerify && !confirmed && (
                    <button type="button" className="secondary-btn" onClick={() => handleVerify(item.scan_id)}>Mark verified</button>
                  )}
                </li>
              );
            })}
          </ul>
        )}
      </section>
    </div>
  );
}
