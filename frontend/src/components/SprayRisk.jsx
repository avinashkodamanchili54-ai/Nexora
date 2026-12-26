import { useTranslation } from "react-i18next";

const LOOK = { avoid: "sev-high", check: "sev-mod", waiting: "sev-mod", empty: "sev-mod", no_warning: "sev-none" };

export const shortDate = (iso) => new Date(`${iso}T00:00:00`).toLocaleDateString("en-IN", { dateStyle: "medium" });

export function SprayRisk({ risk }) {
  const { t } = useTranslation();
  return <span className={`sev-badge ${LOOK[risk]}`}>{t(`sprays.risk.${risk}`)}</span>;
}
