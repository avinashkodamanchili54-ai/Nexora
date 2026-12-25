import { useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  fetchDiseaseReports,
  fetchForecastingReport,
  playRegionalSpeech,
  reportOutbreakSignal,
  sendAssistantMessage,
  stopRegionalSpeech,
  transcribeVoiceBlob,
} from "../api";
import { LANGUAGES } from "../constants";

const NO_DATA = "No data";
const show = (value, unit = "") => (value === null || value === undefined ? NO_DATA : `${value}${unit}`);
const CONDITION_BADGE = { "Rain likely": "sev-high", Hot: "sev-mod", Windy: "sev-mod", "Some rain possible": "sev-mod" };

export default function RiskRadarPage({
  farmProfile,
  weatherAlert,
  regionalResource,
  outbreaks,
  onOutbreakAdded,
  selectedLanguage,
}) {
  const hasWeather = Boolean(weatherAlert?.available);
  const [outbreakText, setOutbreakText] = useState("");
  const [summaryText, setSummaryText] = useState("");
  const [summaryLoading, setSummaryLoading] = useState(false);
  const [forecastData, setForecastData] = useState(null);
  const [forecastLoading, setForecastLoading] = useState(false);
  const [forecastError, setForecastError] = useState("");
  const [forecastView, setForecastView] = useState("weather"); // 'weather' or 'climate'
  const [riskTab, setRiskTab] = useState("baseline");
  const [confirmedReports, setConfirmedReports] = useState([]);

  const handleLoadConfirmedRisks = async () => {
    setRiskTab("confirmed");
    try {
      const data = await fetchDiseaseReports(10);
      setConfirmedReports(data.reports || []);
    } catch {
      setConfirmedReports([]);
    }
  };

  const handleLoadForecasting = async () => {
    setForecastLoading(true);
    setForecastError("");
    try {
      const data = await fetchForecastingReport({
        location: farmProfile.location,
        lat: farmProfile.center_lat,
        lon: farmProfile.center_lon,
        crop: farmProfile.crop,
        growthStage: farmProfile.growth_stage,
      });
      if (!data.available) {
        setForecastData(null);
        // The weather box below already shows this message when current weather is missing too.
        setForecastError(hasWeather ? data.message : "");
        return;
      }
      setForecastData(data);
    } catch (err) {
      setForecastError(err.message || "Failed to load forecasting report.");
    } finally {
      setForecastLoading(false);
    }
  };
  const [speaking, setSpeaking] = useState(false);
  const [recording, setRecording] = useState(false);
  const mediaRecorderRef = useRef(null);

  const handleGenerateSummary = async (customQuestion) => {
    setSummaryLoading(true);
    try {
      const prompt =
        customQuestion ||
        (hasWeather
          ? `Current weather: ${weatherAlert.advisory} Give practical field-care tips for ${farmProfile.crop} (${farmProfile.growth_stage}) in ${farmProfile.location}. Do not give disease risk percentages.`
          : `Current weather is not available. Give general field-care tips for ${farmProfile.crop} (${farmProfile.growth_stage}) without describing the weather.`);
      const res = await sendAssistantMessage({
        message: prompt,
        language: selectedLanguage,
        farmer_name: farmProfile.name,
        crop: farmProfile.crop,
        growth_stage: farmProfile.growth_stage,
        location: farmProfile.location,
      });
      setSummaryText(res.reply);
    } finally {
      setSummaryLoading(false);
    }
  };

  const toggleSpeakSummary = () => {
    const text = summaryText || weatherAlert?.advisory;
    if (!text) return;
    if (speaking) {
      stopRegionalSpeech();
      setSpeaking(false);
      return;
    }
    setSpeaking(true);
    playRegionalSpeech(text, selectedLanguage, () => setSpeaking(false));
  };

  const handleVoiceQuestion = async () => {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (SpeechRec) {
      const rec = new SpeechRec();
      const l = LANGUAGES.find((item) => item.code === selectedLanguage);
      rec.lang = l ? l.speechLang : "en-IN";
      rec.onresult = (evt) => {
        const spoken = evt.results?.[0]?.[0]?.transcript;
        if (spoken) handleGenerateSummary(spoken);
      };
      rec.start();
      return;
    }

    if (recording && mediaRecorderRef.current) {
      mediaRecorderRef.current.stop();
      setRecording(false);
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) return;
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const chunks = [];
    const recorder = new MediaRecorder(stream);
    recorder.ondataavailable = (e) => chunks.push(e.data);
    recorder.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      const blob = new Blob(chunks, { type: "audio/webm" });
      const res = await transcribeVoiceBlob(blob, selectedLanguage).catch(() => null);
      if (res?.transcript) handleGenerateSummary(res.transcript);
    };
    mediaRecorderRef.current = recorder;
    recorder.start();
    setRecording(true);
  };

  const handleReportOutbreak = async (e) => {
    e.preventDefault();
    if (!outbreakText.trim()) return;
    const sig = await reportOutbreakSignal({
      location: farmProfile.location,
      crop: farmProfile.crop,
      symptom_summary: outbreakText.trim(),
      severity: "High",
    });
    onOutbreakAdded(sig);
    setOutbreakText("");
  };

  return (
    <div className="stack-layout">
      <section className="panel-card">
        <div className="section-head">
          <div>
            <h2>Field Weather &amp; Crop Care</h2>
            <p className="muted">
              {hasWeather
                ? `${weatherAlert.source} · ${weatherAlert.location} · ${farmProfile.crop} (${farmProfile.growth_stage})`
                : `${farmProfile.crop} (${farmProfile.growth_stage})`}
            </p>
          </div>
        </div>

        <div className="gemini-voice-bar">
          <div className="btn-group">
            <button
              type="button"
              className="primary-btn"
              disabled={summaryLoading}
              onClick={() => handleGenerateSummary()}
            >
              {summaryLoading ? "Preparing tips..." : "AI Crop Care Tips"}
            </button>
            <button
              type="button"
              className="secondary-btn"
              disabled={forecastLoading}
              onClick={handleLoadForecasting}
            >
              {forecastLoading ? "Loading forecast..." : "7-Day Forecast"}
            </button>
            <button type="button" className="voice-btn" onClick={toggleSpeakSummary}>
              {speaking ? "Stop Audio" : "Listen Summary (TTS)"}
            </button>
            <button
              type="button"
              className={`mic-icon-btn ${recording ? "recording" : ""}`}
              onClick={handleVoiceQuestion}
              aria-label="Ask Risk Radar by voice"
              title="Ask Risk Radar by voice (STT)"
            >
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
                <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z" />
                <path d="M19 10v2a7 7 0 0 1-14 0v-2" />
                <line x1="12" y1="19" x2="12" y2="23" />
                <line x1="8" y1="23" x2="16" y2="23" />
              </svg>
            </button>
          </div>
          {summaryText ? (
            <div className="speech-summary-card chat-markdown">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>{summaryText}</ReactMarkdown>
            </div>
          ) : null}
          {forecastError ? <p className="error-text">{forecastError}</p> : null}
          {forecastData ? (
            <div className="speech-summary-card" style={{ marginTop: "0.75rem", background: "var(--card-bg, #1e293b)", borderRadius: "12px", padding: "1.2rem", border: "1px solid var(--border-color, #334155)" }}>
              {/* Header with Weather vs Climate Switch */}
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem", marginBottom: "1rem" }}>
                <div>
                  <h3 style={{ margin: 0, color: "#f1f5f9", fontSize: "1.1rem", display: "flex", alignItems: "center", gap: "0.5rem" }}>
                    <span>🌤️</span> 7-Day Forecast &amp; Previous 30 Days
                  </h3>
                  <small style={{ color: "#94a3b8" }}>{forecastData.location} · {farmProfile.crop} ({farmProfile.growth_stage})</small>
                </div>
                {/* Switch Button */}
                <div style={{ display: "inline-flex", background: "rgba(0,0,0,0.3)", padding: "3px", borderRadius: "8px", border: "1px solid rgba(255,255,255,0.1)" }}>
                  <button
                    type="button"
                    style={{
                      padding: "6px 14px",
                      borderRadius: "6px",
                      border: "none",
                      cursor: "pointer",
                      fontSize: "0.85rem",
                      fontWeight: 600,
                      background: forecastView === "weather" ? "#10b981" : "transparent",
                      color: forecastView === "weather" ? "#fff" : "#94a3b8",
                      transition: "all 0.2s ease"
                    }}
                    onClick={() => setForecastView("weather")}
                  >
                    ⛅ Weather Forecast (7-Day)
                  </button>
                  <button
                    type="button"
                    style={{
                      padding: "6px 14px",
                      borderRadius: "6px",
                      border: "none",
                      cursor: "pointer",
                      fontSize: "0.85rem",
                      fontWeight: 600,
                      background: forecastView === "climate" ? "#3b82f6" : "transparent",
                      color: forecastView === "climate" ? "#fff" : "#94a3b8",
                      transition: "all 0.2s ease"
                    }}
                    onClick={() => setForecastView("climate")}
                  >
                    📅 Previous 30 Days
                  </button>
                </div>
              </div>

              {/* Weather App Style Interactive Graph */}
              {forecastView === "weather" ? (
                <div style={{ marginBottom: "1.2rem" }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.5rem" }}>
                    <span style={{ fontSize: "0.9rem", fontWeight: 600, color: "#38bdf8" }}>📈 7-Day Temperature (°C) &amp; Rain Probability (%) Curve</span>
                    <span style={{ fontSize: "0.8rem", color: "#94a3b8" }}>Max Temp (Orange) · Min Temp (Blue) · Rain % (Cyan bars)</span>
                  </div>

                  {/* SVG Line & Bar Chart */}
                  <div style={{ width: "100%", overflowX: "auto", background: "rgba(15, 23, 42, 0.6)", borderRadius: "8px", padding: "10px 4px" }}>
                    <svg viewBox="0 0 700 210" style={{ width: "100%", minWidth: "550px", height: "200px" }}>
                      <defs>
                        <linearGradient id="rainBarGrad" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="0%" stopColor="#06b6d4" stopOpacity="0.8" />
                          <stop offset="100%" stopColor="#0284c7" stopOpacity="0.2" />
                        </linearGradient>
                      </defs>

                      {/* Grid lines */}
                      {[40, 80, 120, 160].map((y) => (
                        <line key={y} x1="30" y1={y} x2="680" y2={y} stroke="rgba(255,255,255,0.07)" strokeDasharray="4 4" />
                      ))}

                      {/* Render Bars for Rain Probability */}
                      {forecastData.weekly_forecast?.map((day, idx) => {
                        const x = 50 + idx * 90;
                        const barHeight = Math.max(4, ((day.rain_prob_pct ?? 0) / 100) * 110);
                        const y = 170 - barHeight;
                        return (
                          <g key={`bar-${idx}`}>
                            <rect
                              x={x + 10}
                              y={y}
                              width="28"
                              height={barHeight}
                              rx="4"
                              fill="url(#rainBarGrad)"
                            />
                            <text x={x + 24} y={y - 6} textAnchor="middle" fill="#38bdf8" fontSize="11" fontWeight="bold">
                              {show(day.rain_prob_pct, "%")}
                            </text>
                            <text x={x + 24} y="195" textAnchor="middle" fill="#94a3b8" fontSize="11">
                              {day.date.slice(5)}
                            </text>
                          </g>
                        );
                      })}

                      {/* Render Max Temp Line */}
                      {(() => {
                        const points = forecastData.weekly_forecast?.map((d, i) => {
                          const x = 50 + i * 90 + 24;
                          // Scale temp (range 15-45C mapped to y: 140 to 30)
                          const y = 150 - ((d.temp_max_c - 15) / 30) * 120;
                          return { x, y, temp: d.temp_max_c };
                        }).filter((p) => p.temp !== null) || [];

                        const minPoints = forecastData.weekly_forecast?.map((d, i) => {
                          const x = 50 + i * 90 + 24;
                          const y = 150 - ((d.temp_min_c - 15) / 30) * 120;
                          return { x, y, temp: d.temp_min_c };
                        }).filter((p) => p.temp !== null) || [];

                        const maxPath = points.map((p, i) => `${i === 0 ? "M" : "L"}${p.x},${p.y}`).join(" ");
                        const minPath = minPoints.map((p, i) => `${i === 0 ? "M" : "L"}${p.x},${p.y}`).join(" ");

                        return (
                          <>
                            {/* Max Temp Line */}
                            <path d={maxPath} fill="none" stroke="#f97316" strokeWidth="3" strokeLinecap="round" />
                            {points.map((p, i) => (
                              <g key={`max-dot-${i}`}>
                                <circle cx={p.x} cy={p.y} r="4.5" fill="#f97316" stroke="#fff" strokeWidth="1.5" />
                                <text x={p.x} y={p.y - 8} textAnchor="middle" fill="#fb923c" fontSize="11" fontWeight="bold">
                                  {p.temp}°
                                </text>
                              </g>
                            ))}

                            {/* Min Temp Line */}
                            <path d={minPath} fill="none" stroke="#60a5fa" strokeWidth="2.5" strokeDasharray="3 3" strokeLinecap="round" />
                            {minPoints.map((p, i) => (
                              <g key={`min-dot-${i}`}>
                                <circle cx={p.x} cy={p.y} r="3.5" fill="#3b82f6" stroke="#fff" strokeWidth="1" />
                                <text x={p.x} y={p.y + 16} textAnchor="middle" fill="#93c5fd" fontSize="10">
                                  {p.temp}°
                                </text>
                              </g>
                            ))}
                          </>
                        );
                      })()}
                    </svg>
                  </div>
                </div>
              ) : (
                /* Climate View */
                <div style={{ marginBottom: "1.2rem" }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.5rem" }}>
                    <span style={{ fontSize: "0.9rem", fontWeight: 600, color: "#60a5fa" }}>📊 Previous 30 Days vs Next 7 Days</span>
                  </div>
                  <div className="weather-metrics-grid" style={{ marginTop: "0.5rem" }}>
                    <div className="metric-tile" style={{ borderLeft: "4px solid #3b82f6" }}>
                      <span>Average High, Previous 30 Days</span>
                      <strong>{show(forecastData.recent?.avg_max_temp_c, "°C")}</strong>
                      <small className="muted">Recent weather, not a long-term average</small>
                    </div>
                    <div className="metric-tile" style={{ borderLeft: "4px solid #f97316" }}>
                      <span>Change in Average High</span>
                      <strong>{forecastData.recent?.temp_change_c > 0 ? "+" : ""}{show(forecastData.recent?.temp_change_c, "°C")}</strong>
                      <small className="muted">Next 7 days vs previous 30 days</small>
                    </div>
                    <div className="metric-tile" style={{ borderLeft: "4px solid #06b6d4" }}>
                      <span>Rain, Previous 30 Days</span>
                      <strong>{show(forecastData.recent?.total_rain_mm, " mm")}</strong>
                      <small className="muted">Total</small>
                    </div>
                    <div className="metric-tile" style={{ borderLeft: "4px solid #10b981" }}>
                      <span>Rain, Next 7 Days</span>
                      <strong>{show(forecastData.recent?.week_total_rain_mm, " mm")}</strong>
                      <small className="muted">Forecast total</small>
                    </div>
                  </div>
                </div>
              )}

              <div style={{ borderLeft: "3px solid #10b981", paddingLeft: "10px", margin: "10px 0" }}>
                <p style={{ margin: 0, fontSize: "0.9rem", color: "#f1f5f9" }}>{forecastData.summary}</p>
                {forecastData.notes?.map((note) => (
                  <p key={note} style={{ margin: "0.35rem 0 0", fontSize: "0.85rem", color: "#fcd34d" }}>{note}</p>
                ))}
              </div>

              {/* 7-Day Day-by-Day Cards */}
              <div className="spray-grid" style={{ marginTop: "1rem" }}>
                {forecastData.weekly_forecast?.map((day) => (
                  <div key={day.date} className="spray-card" style={{ textAlign: "center" }}>
                    <strong style={{ display: "block", fontSize: "0.85rem" }}>{day.date}</strong>
                    <div style={{ margin: "4px 0", fontSize: "1.05rem", fontWeight: 700, color: "#fb923c" }}>
                      {show(day.temp_max_c, "°")} <span style={{ fontSize: "0.85rem", color: "#93c5fd", fontWeight: 400 }}>/ {show(day.temp_min_c, "°")}</span>
                    </div>
                    <div style={{ fontSize: "0.8rem", color: "#38bdf8" }}>🌧️ {show(day.rain_prob_pct, "%")} ({show(day.rain_mm, " mm")})</div>
                    <div style={{ fontSize: "0.8rem", color: "#94a3b8" }}>💨 {show(day.wind_kmh, " km/h")}</div>
                    <span className={`sev-badge ${CONDITION_BADGE[day.condition] || "sev-none"}`} style={{ marginTop: "0.35rem", display: "inline-block", fontSize: "0.75rem" }}>
                      {day.condition}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          ) : null}
        </div>

        <div className="btn-group" style={{ marginTop: "0.75rem", marginBottom: "0.75rem" }}>
          <button
            type="button"
            className={riskTab === "baseline" ? "primary-btn" : "secondary-btn"}
            onClick={() => setRiskTab("baseline")}
          >
            Current Weather
          </button>
          <button
            type="button"
            className={riskTab === "confirmed" ? "primary-btn" : "secondary-btn"}
            onClick={handleLoadConfirmedRisks}
          >
            Confirmed Diagnosis Risks (LLM + DB)
          </button>
        </div>

        {riskTab === "confirmed" ? (
          <div className="speech-summary-card" style={{ marginBottom: "1rem" }}>
            <strong>Confirmed Field Disease Reports (Saved in Supabase)</strong>
            {confirmedReports.length === 0 ? (
              <p className="muted" style={{ marginTop: "0.4rem" }}>
                No confirmed LLM diagnoses saved yet. Use "Ask LLM to Distinguish" on the Scan Leaf page to confirm and save a diagnosis.
              </p>
            ) : (
              <div className="spray-grid" style={{ marginTop: "0.5rem" }}>
                {confirmedReports.map((rep) => (
                  <div key={rep.id} className="spray-card">
                    <strong>{rep.disease_name}</strong>
                    <span>Crop: {rep.crop_name}</span>
                    <span>Confidence: {Math.round((rep.confidence || 0) * 100)}%</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        ) : null}

        {weatherAlert && !hasWeather ? (
          <div className="reminder-box" role="status">
            <strong>{weatherAlert.message}</strong>
          </div>
        ) : null}

        {hasWeather ? (
          <>
            <div className="weather-metrics-grid">
              <div className="metric-tile">
                <span>Temperature</span>
                <strong>{weatherAlert.temperature_c}°C</strong>
              </div>
              <div className="metric-tile">
                <span>Humidity</span>
                <strong>{weatherAlert.humidity_percent}%</strong>
              </div>
              <div className="metric-tile">
                <span>Rainfall</span>
                <strong>{show(weatherAlert.precipitation_mm, " mm")}</strong>
              </div>
              <div className="metric-tile">
                <span>Wind Speed</span>
                <strong>{show(weatherAlert.wind_kmh, " km/h")}</strong>
              </div>
            </div>

            <div className="reminder-box">
              <p>{weatherAlert.recommended_action}</p>
            </div>

            {weatherAlert.spray_windows?.length ? (
              <div className="spray-planner">
                <h4>5-Day Spray Weather</h4>
                <p className="muted">A guide from forecast rain and wind only. Always follow the product label.</p>
                <div className="spray-row">
                  {weatherAlert.spray_windows.map((d) => (
                    <div key={d.date} className={`spray-day spray-${d.status.toLowerCase()}`}>
                      <strong>{d.date.slice(5)}</strong>
                      <span>{d.status}</span>
                      <small>{show(d.rain_mm, " mm")} · {show(d.wind_kmh, " km/h")}</small>
                    </div>
                  ))}
                </div>
              </div>
            ) : null}
          </>
        ) : null}
      </section>

      <div className="two-col-layout">
        {regionalResource ? (
          <section className="panel-card regional-card">
            <h3>Regional Agricultural Support ({regionalResource.region})</h3>
            <p className="muted">
              <strong>{regionalResource.helpline_name}:</strong> {regionalResource.helpline_number}
            </p>
            <p className="muted">
              <strong>Local Center:</strong> {regionalResource.local_center}
            </p>
            <p className="tip-text">{regionalResource.safety_note}</p>
          </section>
        ) : null}

        <section className="panel-card">
          <h3>Community Outbreak Signals</h3>
          <form onSubmit={handleReportOutbreak} className="input-row">
            <input
              type="text"
              value={outbreakText}
              onChange={(e) => setOutbreakText(e.target.value)}
              placeholder="Report leaf symptoms nearby..."
            />
            <button type="submit" className="secondary-btn">
              Report
            </button>
          </form>

          {outbreaks.length === 0 ? <p className="muted">No reports yet.</p> : null}
          <ul className="outbreak-list">
            {outbreaks.slice(0, 5).map((o) => (
              <li key={o.signal_id}>
                <strong>{o.location}</strong> ({o.crop}): {o.symptom_summary}
              </li>
            ))}
          </ul>
        </section>
      </div>
    </div>
  );
}
