import { useCallback, useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import useVoiceAgent, { VOICE_STATES } from "../hooks/useVoiceAgent";
import { changeSpeechRate, predictLeafScan, stopRegionalSpeech } from "../api";
import { CROP_PRESETS } from "../constants";
import LiveCamera from "../voice/LiveCamera";
import { photoWish, readCommand } from "../voice/commands";

const isPaddy = (crop) => /paddy|rice/i.test(crop || "");

const tappedJustNow = () => Boolean(navigator.userActivation?.isActive);

/**
 * Take or upload a leaf photo, inside the chat. `card.mode` is "camera" (the live camera, which opens by itself),
 * "upload" (the photo chooser, which a browser opens by itself only just after a tap or a key press) or "buttons".
 */
function PhotoCard({ card, crop, camera, onPhoto, onClose, onAgain, onDetails, onExpert, onChange, onCameraFail, onAdvice }) {
  const { t } = useTranslation();
  const chooser = useRef(null);
  const opened = useRef(false);
  const usual = CROP_PRESETS.some((c) => c.value === crop) ? crop : CROP_PRESETS[0].value;
  const chosen = card.crop || usual;
  const pick = (event) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (file) onPhoto(card.id, file, chosen);
  };

  useEffect(() => {
    if (card.status !== "waiting" || !card.openChooser || opened.current) return;
    opened.current = true;   // once: React runs this twice in development
    onChange(card.id, { openChooser: false });
    if (tappedJustNow()) chooser.current?.click();
  }, [card, onChange]);
  useEffect(() => { if (!card.openChooser) opened.current = false; }, [card.openChooser]);   // "upload" may be asked again

  if (card.status === "closed") return <p className="sakhi-note">{t("chat.photoClosed")}</p>;
  return (
    <div className="sakhi-card">
      {card.url && <img src={card.url} alt={t("chat.yourPhoto")} />}
      {card.status === "waiting" && (
        <>
          <strong>{t("chat.photoTitle")}</strong>
          <label className="sakhi-crop">{t("chat.crop")}
            <select value={chosen} onChange={(e) => onChange(card.id, { crop: e.target.value })}>
              {CROP_PRESETS.map((c) => <option key={c.value} value={c.value}>{c.icon} {c.label}</option>)}
            </select>
          </label>
          {card.mode === "camera" && (
            <LiveCamera handle={camera} onPhoto={(file) => onPhoto(card.id, file, chosen)}
              onFail={(why) => onCameraFail(card.id, why)} onAdvice={onAdvice} />
          )}
          <div className="sakhi-buttons">
            {card.mode === "camera" ? (
              <button type="button" className="primary-btn" onClick={() => camera.current?.()}>📷 {t("voice.takeNow")}</button>
            ) : card.mode === "upload" ? (
              <button type="button" className="secondary-btn" onClick={() => onChange(card.id, { mode: "camera" })}>📷 {t("voice.openCamera")}</button>
            ) : (
              <label className="primary-btn">📷 {t("chat.takePhoto")}
                <input className="sr-only" type="file" accept="image/*" capture="environment" onChange={pick} />
              </label>
            )}
            <label className={card.mode === "upload" ? "primary-btn sakhi-big" : "secondary-btn"}>🖼️ {t("chat.upload")}
              <input ref={chooser} className="sr-only" type="file" accept="image/*" onChange={pick} />
            </label>
            <button type="button" className="sakhi-link" onClick={() => onClose(card.id)}>{t("chat.cancel")}</button>
          </div>
        </>
      )}
      {card.status === "checking" && <p className="sakhi-note" role="status">{t("chat.checking")}</p>}
      {card.status === "refused" && (
        <>
          <strong>{t("chat.photoUnclear")}</strong>
          <p>{card.reason ? t(`scan.capture.${card.reason}`, card.message) : card.message}</p>
          <div className="sakhi-buttons"><button type="button" className="primary-btn" onClick={onAgain}>{t("chat.again")}</button></div>
        </>
      )}
      {card.status === "done" && (
        <>
          <span className="sakhi-note">{t(card.result.low_confidence ? "chat.notSure" : "chat.looksLike")}</span>
          <strong className="sakhi-result">{card.result.disease_name}</strong>
          <div className="sakhi-buttons">
            <button type="button" className="secondary-btn" onClick={() => onDetails(card.result, card.url)}>{t("chat.details")}</button>
            <button type="button" className="secondary-btn" onClick={() => onExpert(card.result)}>{t("tabs.mycases")}</button>
            <button type="button" className="sakhi-link" onClick={onAgain}>{t("chat.again")}</button>
          </div>
        </>
      )}
    </div>
  );
}

/** Shown all the time in voice mode, on every page, so it is always clear when the microphone is on. */
function VoiceBar({ agent, onStop }) {
  const { t } = useTranslation();
  return (
    <div className={`sakhi-voice ${agent.state}`} role="status">
      <span className="sakhi-dot" aria-hidden="true" />
      <div>
        <strong>{t(`agent.status.${agent.state === VOICE_STATES.IDLE ? "listening" : agent.state}`)}</strong>
        <small>{agent.transcript || t("voice.hint")}</small>
      </div>
      {agent.state === VOICE_STATES.SPEAKING && (
        <button type="button" className="secondary-btn" onClick={agent.startListening}>{t("voice.speakNow")}</button>
      )}
      <button type="button" className="primary-btn" onClick={onStop}>{t("voice.stop")}</button>
    </div>
  );
}

/**
 * Krishi Sakhi: the one agent of the app. It is always mounted, so the conversation survives a change of page. It fills
 * the Krishi Sakhi page (`full`); on other pages it is a round button, or a short strip while it guides the farmer there.
 *
 * It carries out what the server cannot: the photo card, opening a page, and showing a plot on the map. The agent never
 * decides what a photo shows; /api/predict does.
 */
export default function SakhiAgent({ full, language, onNavigate, onConfirmPlot, onScanned, onShowResult, onAskExpert,
                                     cropName = "", growthStage = "", humidityPercent = null }) {
  const { t, i18n } = useTranslation();
  const [typed, setTyped] = useState("");
  const [guiding, setGuiding] = useState(false);   // the agent opened this page, so its last words stay in view
  const [voiceOn, setVoiceOn] = useState(() => localStorage.getItem("sakhi_voice") !== "off");
  const waiting = useRef(new Map());               // photo card id -> what hands its outcome back to the agent
  const agentRef = useRef(null);
  const camera = useRef(null);                     // takes the photo now, while the live camera is on
  const wish = useRef("");                         // "upload" when the farmer asked for that instead of the camera
  const hinted = useRef({ at: 0, count: 0 });
  const announce = useRef(false);                  // say hello in the new language once it has loaded

  const closeCard = useCallback((id) => {
    const answer = waiting.current.get(id);
    waiting.current.delete(id);
    if (answer) agentRef.current.change(id, { status: "closed" });
    answer?.(null);
  }, []);

  const handleAction = useCallback(async (action) => {
    if (action.kind === "open_camera") {
      [...waiting.current.keys()].forEach(closeCard);   // one open card at a time
      onNavigate("assistant");
      const mode = wish.current === "upload" ? "upload" : "camera";
      wish.current = "";
      hinted.current = { at: Date.now(), count: 0 };
      const id = agentRef.current.add({ from: "photo", status: "waiting", mode, openChooser: mode === "upload" });
      return new Promise((resolve) => waiting.current.set(id, resolve));
    }
    if (action.kind === "open_page") {
      const page = action.details?.opening;
      if (!page) return { error: "That screen could not be opened." };
      setGuiding(true);
      onNavigate(page);
      return { opened: page };
    }
    if (action.kind === "confirm_plot") {
      setGuiding(true);
      const answer = await onConfirmPlot(action.details);   // resolves when the farmer taps yes or no on the map
      if (!answer?.cancelled) onNavigate("assistant");   // they may have opened another page themselves
      return answer;
    }
    return { error: `The app does not know how to do '${action.kind}'.` };
  }, [closeCard, onConfirmPlot, onNavigate]);

  /** What to say when the photo card opens: the camera and the chooser need different help. */
  const phrase = useCallback((reply) => {
    if (reply.action?.kind !== "open_camera") return "";
    if (wish.current === "upload") return t(tappedJustNow() ? "voice.pickerOpen" : "voice.touchUpload");
    return `${reply.reply} ${t("voice.sayTake")}`;
  }, [t]);

  const lastPhoto = () => [...agentRef.current.messages].reverse().find((m) => m.from === "photo");
  const tell = (words) => { agentRef.current.add({ from: "agent", text: words }); agentRef.current.say(words); };
  const startVoice = () => {
    localStorage.setItem("sakhi_handsfree", "on");
    agentRef.current.startVoiceMode(t("voice.greeting"));
  };
  const stopVoice = () => {
    localStorage.removeItem("sakhi_handsfree");
    agentRef.current.leaveVoiceMode(t("voice.stopped"));
  };

  /** Carry out a short command, spoken or typed. False means it is not one, so the agent should answer. */
  const obey = (text) => {
    const now = agentRef.current;
    const card = lastPhoto();
    const open = card?.status === "waiting";
    const command = readCommand(text, { question: Boolean(now.awaitingYesNo), card: card?.status || "", live: Boolean(camera.current) });
    if (!command) {
      wish.current = photoWish(text);
      return false;
    }
    const { name, value } = command;
    if (name === "take") camera.current?.();
    else if (name === "repeat") now.repeat();
    else if (name === "slower" || name === "faster") { changeSpeechRate(name === "slower" ? -0.15 : 0.15); now.repeat(); }
    else if (name === "voice") { if (now.handsFree) now.say(t("voice.greeting"), { aside: true }); else startVoice(); }
    else if (name === "stop") { if (now.handsFree) stopVoice(); else stopRegionalSpeech(); }
    else if (name === "cancel") { closeCard(card.id); now.say(t("voice.cancelled"), { aside: true }); }
    else if (name === "crop") { now.change(card.id, { crop: value }); now.say(t("voice.ok"), { aside: true }); }
    else if (name === "camera") { now.change(card.id, { mode: "camera" }); now.say(t("voice.sayTake"), { aside: true }); }
    else if (name === "upload" && open) {
      const direct = tappedJustNow();
      now.change(card.id, { mode: "upload", openChooser: direct });
      now.say(t(direct ? "voice.pickerOpen" : "voice.touchUpload"), { aside: true });
    } else if (name === "photo") { wish.current = ""; now.send(t("chat.askPhoto")); }
    else if (name === "back") { setGuiding(false); onNavigate(full ? "home" : "assistant"); now.say(t("voice.ok"), { aside: true }); }
    else if (name === "page") { onNavigate(value); tell(t("voice.opened", { page: t(value === "profile" ? "nav.profile" : `tabs.${value}`) })); }
    else if (name === "language") {
      if (value === language) { now.speakIn(value); tell(t("voice.language")); }
      else {
        now.hold();
        announce.current = true;
        localStorage.setItem("nexora_lang", value);
        i18n.changeLanguage(value);
      }
    }
    return true;
  };

  const agent = useVoiceAgent({ language, onAction: handleAction, onHeard: obey, phrase, farewell: t("voice.timeout"), voiceOn });
  agentRef.current = agent;
  const ask = (text) => { if (!obey(text)) agent.send(text); };

  useEffect(() => {
    if (!announce.current) return;
    announce.current = false;
    tell(i18n.t("voice.language"));
  }, [language]); // eslint-disable-line react-hooks/exhaustive-deps

  // A farmer who cannot read must hear why listening stopped.
  useEffect(() => {
    if (agent.error === "voice.micBlocked" || agent.error === "voice.noListen") agentRef.current.say(t(agent.error), { aside: true });
  }, [agent.error, t]);

  // A farmer who used voice mode before gets it back with the one tap that opened this page.
  useEffect(() => {
    if (!full || agentRef.current.handsFree || localStorage.getItem("sakhi_handsfree") !== "on" || !tappedJustNow()) return;
    navigator.permissions?.query({ name: "microphone" })
      .then((mic) => { if (mic.state === "granted" && !agentRef.current.handsFree) startVoice(); })
      .catch(() => null);
  }, [full]); // eslint-disable-line react-hooks/exhaustive-deps

  const cameraFailed = (id, why) => {
    agent.change(id, { mode: "buttons" });
    agent.say(t(why === "blocked" ? "voice.blocked" : "voice.off"), { aside: true });
  };
  /** Spoken help for the camera, only in voice mode, not too often, and never while the farmer is speaking. */
  const cameraAdvice = (advice) => {
    const now = agentRef.current;
    if (!now.handsFree || advice === "good" || now.transcript || now.state !== VOICE_STATES.LISTENING) return;
    if (hinted.current.count >= 4 || Date.now() - hinted.current.at < 9000) return;
    hinted.current.count += 1;
    now.say(t(`voice.${advice}`), { aside: true });
    hinted.current.at = Date.now();
  };

  const checkPhoto = async (id, file, crop) => {
    const answer = waiting.current.get(id);
    if (!answer) return;
    waiting.current.delete(id);
    agent.hold();
    agent.change(id, { status: "checking", url: URL.createObjectURL(file) });
    try {
      const result = await predictLeafScan({
        imageFiles: [file], language, cropMode: isPaddy(crop) ? "paddy" : "general", cropName: crop, growthStage,
        humidityPercent, explain: false,
      });
      agent.change(id, { status: "done", result });
      onScanned(result, file);
      answer({ diagnosed: true, disease_id: result.disease_id, disease_name: result.disease_name,
               low_confidence: result.low_confidence, scan_id: result.scan_id });
    } catch (err) {
      const refused = err?.status === 422;   // the photo cannot be read, so no disease was guessed
      const message = err?.status === 503 ? t("scan.unavailable") : err.detail?.message || err?.message || t("chat.failed");
      agent.change(id, { status: "refused", reason: refused ? err.detail?.reason : "", message });
      agentRef.current.say(refused && err.detail?.reason ? t(`scan.capture.${err.detail.reason}`, message) : message);
      answer(null);   // the card already says what to do, so the farmer does not wait for the agent
    }
  };

  const { prepare } = agent;
  useEffect(() => {
    if (!full) return;
    setGuiding(false);
    prepare().catch(() => null);   // an error shows when the farmer asks something
  }, [full, prepare]);

  const tail = useRef(null);
  useEffect(() => {
    if (full) tail.current?.scrollTo({ top: tail.current.scrollHeight, behavior: "smooth" });
  }, [full, agent.messages, agent.transcript, agent.awaitingYesNo, agent.state]);

  const askPhoto = () => { wish.current = ""; agent.send(t("chat.askPhoto")); };
  const listening = agent.state === VOICE_STATES.LISTENING;

  if (!full) {
    const last = [...agent.messages].reverse().find((m) => m.from === "agent");
    if (agent.handsFree) {
      return (
        <aside className="sakhi-strip">
          {last && <p aria-live="polite">{last.text}</p>}
          <VoiceBar agent={agent} onStop={stopVoice} />
        </aside>
      );
    }
    return guiding && last ? (
      <aside className="sakhi-strip" aria-live="polite">
        <p>{last.text}</p>
        <div className="sakhi-buttons">
          <button type="button" className="primary-btn" onClick={() => onNavigate("assistant")}>{t("chat.back")}</button>
          <button type="button" className="sakhi-link" onClick={() => setGuiding(false)}>{t("agent.close")}</button>
        </div>
      </aside>
    ) : (
      <button type="button" className="sakhi-open" onClick={() => onNavigate("assistant")}>🎤 {t("tabs.assistant")}</button>
    );
  }

  return (
    <main className="main-content">
      <section className="sakhi">
        <header className="sakhi-head">
          <h2>{t("tabs.assistant")}</h2>
          <button type="button" className="sakhi-link" aria-pressed={voiceOn || agent.handsFree} onClick={() => {
            const on = voiceOn || agent.handsFree;
            localStorage.setItem("sakhi_voice", on ? "off" : "on");
            if (on) agent.leaveVoiceMode();   // also stops what is being said
            setVoiceOn(!on);
          }}>{voiceOn || agent.handsFree ? "🔊" : "🔇"} {t(voiceOn || agent.handsFree ? "chat.voiceOn" : "chat.voiceOff")}</button>
          {agent.messages.length > 0 && (
            <button type="button" className="sakhi-link" onClick={() => {
              [...waiting.current.keys()].forEach(closeCard);
              agent.reset();
            }}>{t("chat.new")}</button>
          )}
        </header>
        {!agent.languageChecked && <p className="sakhi-note">{t("agent.unchecked")}</p>}

        <div className="sakhi-messages" ref={tail} aria-live="polite">
          {agent.messages.length === 0 && (
            <div className="sakhi-welcome">
              <p>{t("chat.welcome")}</p>
              {agent.supported && !agent.handsFree && (
                <button type="button" className="sakhi-start" onClick={startVoice}>🎙️ {t("voice.start")}</button>
              )}
              {["askPhoto", "askWeather", "askField", "askExpert"].map((key) => (
                <button key={key} type="button" disabled={agent.isBusy} onClick={() => agent.send(t(`chat.${key}`))}>{t(`chat.${key}`)}</button>
              ))}
            </div>
          )}
          {agent.messages.map((m) => (m.from === "photo" ? (
            <PhotoCard key={m.id} card={m} crop={cropName} camera={camera} onChange={agent.change}
              onCameraFail={cameraFailed} onAdvice={cameraAdvice} onPhoto={checkPhoto} onClose={closeCard} onAgain={askPhoto}
              onDetails={onShowResult} onExpert={onAskExpert} />
          ) : <p key={m.id} className={`sakhi-msg sakhi-${m.from}`}>{m.text}</p>))}
          {agent.transcript && !agent.handsFree && <p className="sakhi-msg sakhi-farmer sakhi-heard">{agent.transcript}</p>}
          {agent.isBusy && <p className="sakhi-msg sakhi-agent sakhi-note">{t("agent.status.thinking")}</p>}
          {agent.awaitingYesNo && !agent.isBusy && (
            <div className="sakhi-buttons">
              <button type="button" className="primary-btn" onClick={() => agent.send(t("agent.yes"))}>{t("agent.yes")}</button>
              <button type="button" className="secondary-btn" onClick={() => agent.send(t("agent.no"))}>{t("agent.no")}</button>
            </div>
          )}
          {agent.error && <p className="error-text" role="alert">{agent.error.startsWith("voice.") ? t(agent.error) : agent.error}</p>}
        </div>

        {agent.handsFree ? <VoiceBar agent={agent} onStop={stopVoice} /> : agent.supported && agent.messages.length > 0 && (
          <button type="button" className="sakhi-link" onClick={startVoice}>🎙️ {t("voice.start")}</button>
        )}
        <form className="sakhi-input" onSubmit={(event) => {
          event.preventDefault();
          if (!typed.trim() || agent.isBusy) return;
          ask(typed);
          setTyped("");
        }}>
          <button type="button" className="sakhi-round" onClick={askPhoto} disabled={agent.isBusy}
            aria-label={t("chat.photoTitle")} title={t("chat.photoTitle")}>📷</button>
          <input value={typed} onChange={(event) => setTyped(event.target.value)}
            placeholder={listening ? t("agent.status.listening") : t("agent.typeHere")} aria-label={t("agent.typeHere")} />
          {typed.trim() ? (
            <button type="submit" className="primary-btn" disabled={agent.isBusy}>{t("agent.send")}</button>
          ) : !agent.handsFree && (
            <button type="button" className={`sakhi-round sakhi-mic ${listening ? "live" : ""}`}
              onClick={listening ? agent.stopListening : agent.startListening} disabled={agent.isBusy || !agent.supported}
              aria-label={t("agent.speak")} title={agent.supported ? t("agent.speak") : t("agent.noMic")}>{listening ? "■" : "🎤"}</button>
          )}
        </form>
        {!agent.supported && <p className="sakhi-note">{t("agent.noMic")}</p>}
      </section>
    </main>
  );
}
