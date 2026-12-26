import { useTranslation } from "react-i18next";
import { useAuth } from "../context/AuthContext";
import { useAlerts } from "../context/AlertsContext";
import KvkFinder from "../components/KvkFinder";

const TILES = [
  { id: "scanner", icon: "📸", color: "tile-green" },
  { id: "farm", icon: "🗺️", color: "tile-teal" },
  { id: "radar", icon: "🌦️", color: "tile-sky" },
  { id: "mycases", icon: "👩‍🌾", color: "tile-blue" },
  { id: "history", icon: "📋", color: "tile-amber" },
  { id: "__alerts__", icon: "🔔", color: "tile-purple" },
];

export default function HomeDashboard({ weather, onNavigate, onOpenAlerts }) {
  const { t } = useTranslation();
  const { user } = useAuth();
  const { unreadCount } = useAlerts();

  const farm = user?.farm_profile || {};
  const firstName = (user?.name || "Farmer").split(" ")[0];
  const today = new Date().toLocaleDateString("en-IN", { weekday: "long", day: "numeric", month: "long" });

  const handleTile = (id) => {
    if (id === "__alerts__") { onOpenAlerts(); return; }
    onNavigate(id);
  };

  return (
    <div className="home-dashboard">
      {/* Welcome banner */}
      <div className="dashboard-banner">
        <div className="dashboard-greeting">
          <span className="greeting-wave">🌾</span>
          <div>
            <h2>{t("home.welcome")}, {firstName}!</h2>
            <p className="greeting-date">{today}</p>
          </div>
        </div>
        <div className="dashboard-meta">
          {weather?.available && <span className="crop-badge">🌤️ {weather.temperature_c}°C · 💧 {weather.humidity_percent}%</span>}
          <span className="crop-badge">{user?.crop_type || "Paddy (Rice)"}</span>
          {farm.growth_stage && <span className="stage-badge">{farm.growth_stage}</span>}
          {unreadCount > 0 && (
            <button className="alert-banner-btn" onClick={onOpenAlerts} aria-label={`${unreadCount} alerts`}>
              🔔 {unreadCount} {t("nav.alerts")}
            </button>
          )}
        </div>
      </div>

      <button type="button" className="ask-sakhi" onClick={() => onNavigate("assistant")}>
        <span aria-hidden="true">🎤</span>
        <span><strong>{t("chat.homeTitle")}</strong><small>{t("chat.homeText")}</small></span>
      </button>

      {/* Quick-action tiles */}
      <div className="tiles-grid" role="list">
        {TILES.map((tile) => (
          <button
            key={tile.id}
            role="listitem"
            type="button"
            className={`feature-tile ${tile.color}`}
            onClick={() => handleTile(tile.id)}
          >
            <span className="tile-icon" aria-hidden="true">{tile.icon}</span>
            <span className="tile-label">{tile.id === "__alerts__" ? t("nav.alerts") : t(`tabs.${tile.id}`)}</span>
            {tile.id === "__alerts__" && unreadCount > 0 && (
              <span className="tile-badge">{unreadCount}</span>
            )}
          </button>
        ))}
      </div>

      {/* Who to ask, without needing a photo first */}
      <KvkFinder />

      {/* Crop info strip */}
      {farm.location && (
        <div className="farm-strip">
          <span>📍 {farm.location}</span>
          {farm.acreage && <span>· {farm.acreage} ac</span>}
          {farm.variety && <span>· {farm.variety}</span>}
        </div>
      )}
    </div>
  );
}

