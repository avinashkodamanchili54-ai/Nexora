import { useEffect, useRef, useState } from "react";
import { callApi, playRegionalSpeech, stopRegionalSpeech } from "../api";
import { useAuth } from "../context/AuthContext";

// Tamil and Kannada are not offered: the safety messages and checks do not cover them yet.
const LANGUAGES = [["te", "తెలుగు"], ["hi", "हिन्दी"], ["en", "English"]];

const TEXT = {
  en: {
    title: "Call Krishi Sakhi", intro: "Ask anything about your farm. This is a computer assistant and it can be wrong.",
    language: "Language", start: "Start call", end: "End call", connecting: "Connecting…", listening: "Listening. Speak now.",
    thinking: "Thinking…", speaking: "Speaking…", ready: "Tap Speak to ask a question.", speak: "Speak", done: "Done speaking",
    type: "Or type your question", send: "Send", repeat: "Repeat", change: "Change language", help: "Kisan Call Centre",
    noMic: "The microphone is not available. Allow it in your browser, or type your question.", you: "You",
  },
  te: {
    title: "కృషి సఖికి కాల్ చేయండి", intro: "మీ పొలం గురించి ఏదైనా అడగండి. ఇది కంప్యూటర్ సహాయకురాలు, పొరపాటు పడవచ్చు.",
    language: "భాష", start: "కాల్ ప్రారంభించండి", end: "కాల్ ముగించండి", connecting: "కలుపుతోంది…", listening: "వింటున్నాను. మాట్లాడండి.",
    thinking: "ఆలోచిస్తున్నాను…", speaking: "మాట్లాడుతున్నాను…", ready: "ప్రశ్న అడగడానికి మాట్లాడు నొక్కండి.", speak: "మాట్లాడు", done: "చెప్పడం అయింది",
    type: "లేదా మీ ప్రశ్న టైప్ చేయండి", send: "పంపు", repeat: "మళ్ళీ చెప్పు", change: "భాష మార్చు", help: "కిసాన్ కాల్ సెంటర్",
    noMic: "మైక్రోఫోన్ అందుబాటులో లేదు. బ్రౌజర్‌లో అనుమతించండి, లేదా టైప్ చేయండి.", you: "మీరు",
  },
  hi: {
    title: "कृषि सखी को कॉल करें", intro: "अपने खेत के बारे में कुछ भी पूछें। यह कंप्यूटर सहायक है और गलती कर सकती है।",
    language: "भाषा", start: "कॉल शुरू करें", end: "कॉल खत्म करें", connecting: "जोड़ रहे हैं…", listening: "सुन रही हूँ। बोलिए।",
    thinking: "सोच रही हूँ…", speaking: "बोल रही हूँ…", ready: "सवाल पूछने के लिए बोलें दबाएँ।", speak: "बोलें", done: "बोल चुके",
    type: "या अपना सवाल लिखें", send: "भेजें", repeat: "फिर सुनाएँ", change: "भाषा बदलें", help: "किसान कॉल सेंटर",
    noMic: "माइक्रोफ़ोन उपलब्ध नहीं है। ब्राउज़र में अनुमति दें, या लिखकर पूछें।", you: "आप",
  },
};

const MAX_RECORDING_MS = 25000; // the speech service accepts 30 seconds
const SILENCE_MS = 1600;
const NO_SPEECH_MS = 8000;
const SPEECH_LEVEL = 0.02;

export default function CallAgentPage({ initialLang }) {
  const { token } = useAuth();
  const [lang, setLang] = useState(TEXT[initialLang] ? initialLang : "te");
  const [sessionId, setSessionId] = useState(null);
  const [state, setState] = useState("idle"); // idle | connecting | listening | thinking | speaking | ready
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [error, setError] = useState("");
  const live = useRef({ run: 0, sessionId: null }); // run changes when the call ends, so late answers are ignored
  const recording = useRef(null);
  const listEnd = useRef(null);
  const t = TEXT[lang];

  const stopRecording = (discard) => {
    const active = recording.current;
    if (!active) return;
    recording.current = null;
    active.discard = discard;
    if (active.recorder.state !== "inactive") active.recorder.stop();
  };

  const hangUp = () => {
    const id = live.current.sessionId;
    live.current = { run: live.current.run + 1, sessionId: null };
    stopRecording(true);
    stopRegionalSpeech();
    if (id) callApi(`${id}/end`, token, {}).catch(() => {});
  };

  useEffect(() => hangUp, []); // leaving the page ends the call
  useEffect(() => { listEnd.current?.scrollIntoView({ block: "nearest" }); }, [messages]);

  const speak = (body, run) => {
    setMessages((prev) => [...prev, { role: "assistant", text: body.reply }]);
    setLang(body.language);
    setState("speaking");
    playRegionalSpeech(body.reply, body.language, () => {
      if (live.current.run === run) listen(run);
    });
  };

  const ask = async (request, run) => {
    setState("thinking");
    setError("");
    try {
      const body = await request;
      if (live.current.run !== run) return;
      if (body.heard) setMessages((prev) => [...prev, { role: "user", text: body.heard }]);
      speak(body, run);
    } catch (err) {
      if (live.current.run !== run) return;
      setError(err.message);
      setState("ready");
    }
  };

  const listen = async (run) => {
    stopRegionalSpeech();
    setError("");
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
    } catch {
      if (live.current.run === run) { setError(TEXT[lang].noMic); setState("ready"); }
      return;
    }
    if (live.current.run !== run) { stream.getTracks().forEach((track) => track.stop()); return; }

    const type = ["audio/webm", "audio/mp4", "audio/ogg"].find((m) => MediaRecorder.isTypeSupported(m));
    const recorder = new MediaRecorder(stream, type ? { mimeType: type } : undefined);
    const active = { recorder, discard: false, heardSpeech: false };
    const chunks = [];
    const audioContext = new AudioContext();
    const analyser = audioContext.createAnalyser();
    audioContext.createMediaStreamSource(stream).connect(analyser);
    const samples = new Float32Array(analyser.fftSize);
    const startedAt = Date.now();
    let lastSound = startedAt;

    const timer = setInterval(() => {
      analyser.getFloatTimeDomainData(samples);
      const level = Math.sqrt(samples.reduce((sum, v) => sum + v * v, 0) / samples.length);
      const now = Date.now();
      if (level > SPEECH_LEVEL) { active.heardSpeech = true; lastSound = now; }
      const quiet = now - lastSound > (active.heardSpeech ? SILENCE_MS : NO_SPEECH_MS);
      if (quiet || now - startedAt > MAX_RECORDING_MS) stopRecording(!active.heardSpeech);
    }, 100);

    recorder.ondataavailable = (e) => chunks.push(e.data);
    recorder.onstop = () => {
      clearInterval(timer);
      stream.getTracks().forEach((track) => track.stop());
      audioContext.close();
      if (live.current.run !== run) return;
      if (active.discard) { setState((s) => (s === "listening" ? "ready" : s)); return; }
      const form = new FormData();
      form.append("audio", new Blob(chunks, { type: recorder.mimeType }), "speech");
      ask(callApi(`${live.current.sessionId}/voice`, token, form), run);
    };
    recording.current = active;
    recorder.start();
    setState("listening");
  };

  const startCall = async () => {
    const run = live.current.run + 1;
    live.current = { run, sessionId: null };
    setMessages([]);
    setError("");
    setState("connecting");
    try {
      const body = await callApi("start", token, { language: lang });
      if (live.current.run !== run) { callApi(`${body.session_id}/end`, token, {}).catch(() => {}); return; }
      live.current.sessionId = body.session_id;
      setSessionId(body.session_id);
      speak(body, run);
    } catch (err) {
      if (live.current.run !== run) return;
      setError(err.message);
      setState("idle");
    }
  };

  const endCall = () => { hangUp(); setSessionId(null); setState("idle"); };

  const interrupt = () => { stopRecording(true); stopRegionalSpeech(); };

  const pressKey = (key) => { interrupt(); ask(callApi(`${sessionId}/key`, token, { key }), live.current.run); };

  const sendText = (e) => {
    e.preventDefault();
    const text = input.trim();
    if (!text) return;
    interrupt();
    setInput("");
    setMessages((prev) => [...prev, { role: "user", text }]);
    ask(callApi(`${sessionId}/turn`, token, { text }), live.current.run);
  };

  const busy = state === "thinking" || state === "connecting";

  return (
    <section className="panel-card call-page" lang={lang}>
      <div className="section-head">
        <div>
          <h2>{t.title}</h2>
          <p className="muted">{t.intro}</p>
        </div>
        {!sessionId && (
          <div className="field">
            <label htmlFor="call-lang">{t.language}</label>
            <select id="call-lang" value={lang} onChange={(e) => setLang(e.target.value)} disabled={busy}>
              {LANGUAGES.map(([code, label]) => <option key={code} value={code}>{label}</option>)}
            </select>
          </div>
        )}
      </div>

      {error && <p className="error-text" role="alert">{error}</p>}

      {!sessionId ? (
        <button type="button" className="primary-btn call-main-btn" onClick={startCall} disabled={busy}>
          {state === "connecting" ? t.connecting : t.start}
        </button>
      ) : (
        <>
          <p className={`call-status ${state}`} role="status">{t[state] || t.ready}</p>
          <div className="chat-window">
            {messages.map((m, i) => (
              <div key={i} className={`chat-bubble ${m.role}`}>
                <span className="chat-sender">{m.role === "user" ? t.you : "Krishi Sakhi"}</span>
                <p className="chat-para">{m.text}</p>
              </div>
            ))}
            <div ref={listEnd} />
          </div>
          <div className="call-controls">
            {state === "listening" ? (
              <button type="button" className="primary-btn" onClick={() => stopRecording(false)}>{t.done}</button>
            ) : (
              <button type="button" className="primary-btn" disabled={busy} onClick={() => listen(live.current.run)}>{t.speak}</button>
            )}
            <button type="button" className="call-key" disabled={busy} onClick={() => pressKey("*")}><b>*</b> {t.repeat}</button>
            <button type="button" className="call-key" disabled={busy} onClick={() => pressKey("#")}><b>#</b> {t.change}</button>
            <button type="button" className="call-key" disabled={busy} onClick={() => pressKey("0")}><b>0</b> {t.help}</button>
            <button type="button" className="call-key call-end" onClick={endCall}>{t.end}</button>
          </div>
          <form className="input-row" onSubmit={sendText}>
            <input type="text" value={input} maxLength={1000} onChange={(e) => setInput(e.target.value)}
              placeholder={t.type} aria-label={t.type} />
            <button type="submit" className="primary-btn" disabled={busy || !input.trim()}>{t.send}</button>
          </form>
        </>
      )}
    </section>
  );
}
