import { useCallback, useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";

// What the server sends when the farmer has given no sowing date.
const STAGE_UNKNOWN = "Sowing date not given";
import { AuthProvider, useAuth } from "./context/AuthContext";
import { AlertsProvider } from "./context/AlertsContext";
import {
  clearScanHistory,
  fetchInitialDashboard,
  fetchRegionalResource,
  fetchWeatherAlert,
  predictLeafScan,
  fetchDatabaseHealth,
} from "./api";
import AlertsPanel from "./components/AlertsPanel";
import NewAlertBanner from "./components/NewAlertBanner";
import CallAgentPage from "./components/CallAgentPage";
import SakhiAgent from "./components/SakhiAgent";
import CropHistoryPanel from "./components/CropHistoryPanel";
import DiseaseLibrary from "./components/DiseaseLibrary";
import ExpertCasesPage from "./components/ExpertCasesPage";
import { farmCenter } from "./constants";
import FarmSatellitePage from "./components/FarmSatellitePage";
import SprayDiaryPage from "./components/SprayDiaryPage";
import WastePage from "./components/WastePage";
import BuyerPage from "./components/BuyerPage";
import MyCasesPage from "./components/MyCasesPage";
import Navbar from "./components/Navbar";
import RiskRadarPage from "./components/RiskRadarPage";
import RootCausePanel from "./components/RootCausePanel";
import SmartLeafScannerPanel from "./components/SmartLeafScannerPanel";
import HomeDashboard from "./pages/HomeDashboard";
import LoginPage from "./pages/LoginPage";
import ProfilePage from "./pages/ProfilePage";
import SavedFarms from "./components/SavedFarms";
import RegisterPage from "./pages/RegisterPage";

// ─── Page routing ─────────────────────────────────────────────────────────────
const AUTH_PAGES = new Set(["login", "register"]);
const VALID_PAGES = new Set(["dashboard", "home", "farm", "radar", "scanner", "rootcause", "assistant", "call", "history", "mycases", "sprays", "waste", "buyer", "library", "cases", "profile"]);

function getPageFromHash() {
  const raw = window.location.hash.replace(/^#\/?/, "").trim();
  if (AUTH_PAGES.has(raw)) return raw;
  return VALID_PAGES.has(raw) ? raw : "dashboard";
}

// ─── Main authenticated shell ─────────────────────────────────────────────────
function AppShell() {
  const { user, loading, logout } = useAuth();
  const { i18n, t } = useTranslation();
  const [currentLang, setCurrentLang] = useState(() => localStorage.getItem("nexora_lang") || user?.preferred_language || "en");
  const [page, setPageState] = useState(getPageFromHash);
  const [alertsOpen, setAlertsOpen] = useState(false);

  useEffect(() => {
    const handleLanguageChanged = (lng) => {
      setCurrentLang(lng);
    };
    i18n.on("languageChanged", handleLanguageChanged);
    return () => {
      i18n.off("languageChanged", handleLanguageChanged);
    };
  }, [i18n]);

  const handleLanguageSelect = (code) => {
    i18n.changeLanguage(code);
    localStorage.setItem("nexora_lang", code);
    setCurrentLang(code);
  };

  const setPage = (p) => {
    window.location.hash = `#/${p}`;
    setPageState(p);
    setAlertsOpen(false);
    if (p !== "mycases") setCaseText("");
  };

  useEffect(() => {
    const onHashChange = () => {
      const p = getPageFromHash();
      setPageState(p);
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  // Redirect logic
  useEffect(() => {
    if (loading) return;
    if (!user && !AUTH_PAGES.has(page)) setPage("login");
    if (user && AUTH_PAGES.has(page)) setPage("dashboard");
  }, [user, loading, page]);

  // A plot the voice agent found, waiting for the farmer's yes or no on the farm page.
  const [plotRequest, setPlotRequest] = useState(null);
  const plotAnswer = useRef(null);
  const answerPlot = useCallback((answer) => {
    plotAnswer.current?.(answer);
    plotAnswer.current = null;
    setPlotRequest(null);
  }, []);
  const confirmPlot = (details) => new Promise((resolve) => {
    plotAnswer.current?.({ cancelled: true });
    plotAnswer.current = resolve;
    setPlotRequest(details);
    setPage("farm");
  });
  useEffect(() => {
    if (page !== "farm") answerPlot({ cancelled: true });
  }, [page, answerPlot]);

  // Farm profile from user
  const farmProfile = {
    farmer_id: user?.user_id || "local-01",
    name: user?.name || "Farmer",
    phone: user?.phone || "",
    preferred_language: currentLang || user?.preferred_language || "en",
    location: user?.farm_profile?.location || "India",
    crop: user?.crop_type || "Paddy (Rice)",
    variety: user?.farm_profile?.variety || "",
    acreage: user?.farm_profile?.acreage || 1,
    sowing_date: user?.farm_profile?.sowing_date || "",
    ...farmCenter(user?.farm_profile?.center_lat, user?.farm_profile?.center_lon),
    boundary_coords: user?.farm_profile?.boundary_coords || [],
    days_after_sowing: user?.farm_profile?.days_after_sowing ?? null,
    growth_stage: user?.farm_profile?.growth_stage || STAGE_UNKNOWN,
  };

  const [weatherAlert, setWeatherAlert] = useState(null);
  const [regionalResource, setRegionalResource] = useState(null);
  const [outbreaks, setOutbreaks] = useState([]);
  // Scan history lives in the database, not in this browser. A copy here went stale as soon as the
  // farmer used another phone, and it outlived signing out on a shared one.
  const [history, setHistory] = useState([]);
  // One honest banner when the records cannot be reached, instead of each page failing on its own
  // with a different message. Checked once on load; the pages still report their own errors.
  const [dbDown, setDbDown] = useState(false);
  useEffect(() => {
    let active = true;
    fetchDatabaseHealth()
      .then((health) => { if (active) setDbDown(health?.ok === false); })
      .catch(() => { if (active) setDbDown(true); });
    return () => { active = false; };
  }, []);

  const [scanLoading, setScanLoading] = useState(false);
  const [scanError, setScanError] = useState("");
  const [scanResult, setScanResult] = useState(null);
  const [scanPreviewUrl, setScanPreviewUrl] = useState("");
  const [caseText, setCaseText] = useState(""); // what a leaf scan passes on to a new expert case
  const [selectedScanCrop, setSelectedScanCrop] = useState(farmProfile.crop || "Paddy (Rice)");

  useEffect(() => {
    if (user) {
      const userCrop = user.crop_type || farmProfile.crop || "Paddy (Rice)";
      setSelectedScanCrop(userCrop);
    }
  }, [user?.crop_type]);

  useEffect(() => {
    if (!user) return;
    let active = true;
    fetchInitialDashboard({
      location: farmProfile.location, lat: farmProfile.center_lat, lon: farmProfile.center_lon,
      crop: farmProfile.crop, growthStage: farmProfile.growth_stage,
    }).then((data) => {
      if (!active) return;
      setWeatherAlert(data.weather);
      setRegionalResource(data.regionalResource);
      setOutbreaks(data.outbreaks);
      setHistory(data.history);
    }).catch(() => null);
    return () => { active = false; };
  }, [user?.user_id]);

  const handleFarmUpdated = async (profile) => {
    const [alert, regional] = await Promise.all([
      fetchWeatherAlert({ location: profile.location, lat: profile.center_lat, lon: profile.center_lon, crop: profile.crop, growthStage: profile.growth_stage }).catch(() => null),
      fetchRegionalResource(profile.location).catch(() => null),
    ]);
    if (alert) setWeatherAlert(alert);
    if (regional) setRegionalResource(regional);
  };

  // Every finished photo check, from the scanner page or the chat.
  const rememberScan = (res, file) => {
    setScanResult(res);
    setScanPreviewUrl(URL.createObjectURL(file));
    setHistory((prev) => [{
      scan_id: res.scan_id, timestamp: new Date().toISOString(), filename: file.name,
      crop_mode: res.crop_mode, disease_id: res.disease_id, disease_name: res.disease_name,
      confidence: res.confidence, severity: res.severity, language: res.language,
      quality_score: res.image_quality.quality_score, expert_status: "Pending Review",
    }, ...prev]);
  };

  const askExpertAbout = (res) => {
    setCaseText(t("cases.fromScan", { name: res.disease_name }));
    setPage("mycases");
  };

  const handleScan = async (imageFiles) => {
    const files = Array.isArray(imageFiles) ? imageFiles : imageFiles ? [imageFiles] : [];
    if (!files.length) { setScanError("Please select or capture at least one leaf image."); return; }
    setScanLoading(true); setScanError("");
    try {
      const activeCrop = selectedScanCrop || farmProfile.crop || "Paddy (Rice)";
      const isPaddy = activeCrop.toLowerCase().includes("paddy") || activeCrop.toLowerCase().includes("rice");
      const activeMode = isPaddy ? "paddy" : "general";

      const res = await predictLeafScan({
        imageFiles: files,
        language: farmProfile.preferred_language,
        cropMode: activeMode,
        cropName: activeCrop,
        growthStage: farmProfile.growth_stage,
        humidityPercent: weatherAlert?.humidity_percent ?? null,
      });
      rememberScan(res, files[0]);
      setPage("rootcause");
    } catch (err) {
      // 503 means the server has no model loaded. It is not a failed scan and it is not a
      // diagnosis: say so in the farmer's language rather than showing a server message.
      // 422 with a reason means the photo itself cannot be read, so the model was never
      // asked. That is a retake instruction, not an error: tell the farmer what to change.
      const reason = err.status === 422 ? err.detail?.reason : null;
      setScanError(
        reason
          ? t(`scan.capture.${reason}`, err.detail?.message || "Please take the photo again.")
          : err.status === 503
          ? t("scan.unavailable", "Leaf diagnosis is not available right now. The disease model is not loaded on the server, so no diagnosis has been guessed. Please try again later.")
          : err.message || "Scan failed."
      );
    } finally { setScanLoading(false); }
  };

  const handleHistoryUpdated = (updated) =>
    setHistory((prev) => prev.map((h) => h.scan_id === updated.scan_id ? updated : h));

  const handleClearHistory = async () => {
    await clearScanHistory().catch(() => null);
    setHistory([]);
  };

  if (loading) {
    return (
      <div className="splash-screen">
        <div className="splash-logo">🌾</div>
        <p>Krishi Sakhi…</p>
      </div>
    );
  }

  // ── Auth pages (no navbar) ──────────────────────────────────────────────────
  if (page === "login") return <LoginPage onNavigate={setPage} />;
  if (page === "register") return <RegisterPage onNavigate={setPage} />;
  if (!user) return <LoginPage onNavigate={setPage} />;

  // ── Authenticated shell ─────────────────────────────────────────────────────
  const appTab = ["home", "farm", "radar", "scanner", "rootcause", "assistant", "call", "history", "mycases", "sprays", "waste", "buyer", "library", "cases"].includes(page) ? page : "home";

  return (
    <div className="app-shell">
      {dbDown && <div className="db-banner" role="status">{t("agent.dbDown")}</div>}
      <Navbar
        activeTab={appTab}
        onSelectTab={setPage}
        currentLang={currentLang}
        onSelectLanguage={handleLanguageSelect}
        onOpenAlerts={() => setAlertsOpen((v) => !v)}
        onOpenProfile={() => setPage("profile")}
      />

      {!alertsOpen && <NewAlertBanner onOpen={() => setAlertsOpen(true)} />}
      {alertsOpen && (
        <>
          <div className="alerts-backdrop" onClick={() => setAlertsOpen(false)} aria-hidden="true" />
          <AlertsPanel onClose={() => setAlertsOpen(false)} onNavigate={setPage} />
        </>
      )}

      {/* Profile page — full screen, no tabs */}
      {page === "assistant" ? null : page === "profile" ? (
        <main className="main-content">
          <SavedFarms />
          <ProfilePage onNavigate={setPage} />
        </main>
      ) : (
        <main className="main-content">
          <div className="tab-stage" key={page}>
            {(page === "dashboard" || page === "home") && (
              <HomeDashboard weather={weatherAlert} onNavigate={setPage} onOpenAlerts={() => setAlertsOpen(true)} />
            )}
            {page === "farm" && <SavedFarms />}
            {page === "farm" && (
              <FarmSatellitePage farmProfile={farmProfile} onFarmUpdated={handleFarmUpdated} uiLanguage={currentLang}
                plotRequest={plotRequest} onPlotAnswer={answerPlot} />
            )}
            {page === "radar" && (
              <RiskRadarPage farmProfile={farmProfile} weatherAlert={weatherAlert} regionalResource={regionalResource}
                outbreaks={outbreaks} onOutbreakAdded={(sig) => setOutbreaks((p) => [sig, ...p])} selectedLanguage={currentLang} />
            )}
            {page === "scanner" && (
              <SmartLeafScannerPanel
                language={currentLang}
                selectedCrop={selectedScanCrop}
                onSelectedCropChange={setSelectedScanCrop}
                onScan={handleScan}
                loading={scanLoading}
                error={scanError}
                scanResult={scanResult}
              />
            )}
            {page === "rootcause" && (
              <RootCausePanel key={scanResult?.scan_id} scanResult={scanResult} scanPreviewUrl={scanPreviewUrl}
                regionalResource={regionalResource} selectedLanguage={currentLang}
                onAskAssistant={() => setPage("assistant")}
                onAskExpert={() => askExpertAbout(scanResult)} />
            )}
            {page === "call" && <CallAgentPage initialLang={currentLang} />}
            {page === "mycases" && (
              <MyCasesPage farmProfile={farmProfile} land={user.farm_profile?.land || {}} suggestion={caseText} language={currentLang} />
            )}
            {page === "sprays" && <SprayDiaryPage crop={farmProfile.crop} language={currentLang} />}
            {page === "waste" && (
              <WastePage crop={farmProfile.crop} place={user.farm_profile?.land?.village || user.farm_profile?.location || ""} language={currentLang} />
            )}
            {page === "buyer" && (user.is_buyer ? <BuyerPage /> : <section className="panel-card"><p>{t("buyer.closed")}</p></section>)}
            {page === "library" && <DiseaseLibrary onAskExpert={() => setPage("mycases")} />}
            {page === "cases" && (user.is_expert ? <ExpertCasesPage /> : (
              <section className="panel-card"><p>Only an agriculture expert can open farmer cases.</p></section>
            ))}
            {page === "history" && (
              <CropHistoryPanel history={history} onHistoryUpdated={handleHistoryUpdated} onClear={handleClearHistory} canVerify={Boolean(user.is_expert)} />
            )}
          </div>
        </main>
      )}

      {/* Always here, so the conversation continues when the farmer opens another page. */}
      <SakhiAgent
        full={page === "assistant"}
        language={currentLang}
        onNavigate={setPage}
        onConfirmPlot={confirmPlot}
        onScanned={rememberScan}
        onShowResult={(res, url) => { setScanResult(res); setScanPreviewUrl(url); setPage("rootcause"); }}
        onAskExpert={askExpertAbout}
        cropName={farmProfile.crop}
        growthStage={farmProfile.growth_stage}
        humidityPercent={weatherAlert?.humidity_percent ?? null}
      />
    </div>
  );
}

// ─── Root with providers ──────────────────────────────────────────────────────
export default function App() {
  return (
    <AuthProvider>
      <AlertsProviderWrapper />
    </AuthProvider>
  );
}

function AlertsProviderWrapper() {
  return (
    <AlertsProvider>
      <AppShell />
    </AlertsProvider>
  );
}
