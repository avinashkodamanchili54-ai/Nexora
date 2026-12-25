import { useCallback, useEffect, useRef, useState } from "react";
import { LANGUAGES } from "../constants";
import {
  endAgentSession,
  sendAgentActionResult,
  sendAgentTurn,
  speakInBrowser,
  startAgentSession,
  stopRegionalSpeech,
} from "../api";
import recordOnce from "../voice/record";

/**
 * The voice agent: listen, send, speak, and carry out what the agent asks the browser to do.
 *
 * In voice mode (`handsFree`) it listens again by itself after every answer, until the farmer says stop or a minute
 * passes in silence. Everything heard goes to `onHeard` first, where short commands are answered without the server.
 *
 * Two rules the rest of the app depends on:
 *
 * 1. **The microphone is off while the agent is speaking.** Browser speech recognition hears the
 *    speakers, so without this the agent answers itself in a loop that a farmer cannot interrupt.
 * 2. **A client action is carried out and reported back.** The agent pauses mid-turn, the browser
 *    opens the camera or the page, and the outcome goes to /action-result so the agent can say
 *    what happened. This is what lets "check my crop" end in a real diagnosis.
 *
 * Recognition for Telugu, Tamil and Kannada is real in Chrome but uneven, and absent in some
 * browsers altogether. `supported` says which, and the chat always offers typing as an equal way
 * in rather than as a fallback after a failure.
 */

const STATES = { IDLE: "idle", LISTENING: "listening", THINKING: "thinking", SPEAKING: "speaking" };

// Said when the server cannot be reached at all. A farmer who is speaking rather than reading
// hears silence otherwise, and `fetch` fails with "Failed to fetch", which is English and means
// nothing to anyone. It is kept here rather than in the translation files because a hook has no
// `t`, and a message about the server being unreachable must not itself depend on a fetch.
const CANNOT_REACH = {
  en: "I cannot reach the server right now. Please check your connection and try again.",
  te: "\u0c07\u0c2a\u0c4d\u0c2a\u0c41\u0c21\u0c41 \u0c38\u0c30\u0c4d\u0c35\u0c30\u0c4d\u200c\u0c28\u0c3f \u0c1a\u0c47\u0c30\u0c41\u0c15\u0c4b\u0c32\u0c47\u0c15\u0c2a\u0c4b\u0c24\u0c41\u0c28\u0c4d\u0c28\u0c3e\u0c28\u0c41. \u0c2e\u0c40 \u0c07\u0c02\u0c1f\u0c30\u0c4d\u0c28\u0c46\u0c1f\u0c4d \u0c1a\u0c42\u0c38\u0c3f \u0c2e\u0c33\u0c4d\u0c32\u0c40 \u0c2a\u0c4d\u0c30\u0c2f\u0c24\u0c4d\u0c28\u0c3f\u0c02\u0c1a\u0c02\u0c21\u0c3f.",
  hi: "\u092e\u0948\u0902 \u0905\u092d\u0940 \u0938\u0930\u094d\u0935\u0930 \u0924\u0915 \u0928\u0939\u0940\u0902 \u092a\u0939\u0941\u0901\u091a \u092a\u093e \u0930\u0939\u0940 \u0939\u0942\u0901\u0964 \u0905\u092a\u0928\u093e \u0915\u0928\u0947\u0915\u094d\u0936\u0928 \u0926\u0947\u0916\u0915\u0930 \u092b\u093f\u0930 \u0915\u094b\u0936\u093f\u0936 \u0915\u0930\u0947\u0902\u0964",
  ta: "\u0b87\u0baa\u0bcd\u0baa\u0bcb\u0ba4\u0bc1 \u0b9a\u0bc7\u0bb5\u0bc8\u0baf\u0bbe\u0bb3\u0bb0\u0bc8 \u0b85\u0ba3\u0bc1\u0b95 \u0bae\u0bc1\u0b9f\u0bbf\u0baf\u0bb5\u0bbf\u0bb2\u0bcd\u0bb2\u0bc8. \u0b89\u0b99\u0bcd\u0b95\u0bb3\u0bcd \u0b87\u0ba3\u0bc8\u0baa\u0bcd\u0baa\u0bc8\u0b9a\u0bcd \u0b9a\u0bb0\u0bbf\u0baa\u0bbe\u0bb0\u0bcd\u0ba4\u0bcd\u0ba4\u0bc1 \u0bae\u0bc0\u0ba3\u0bcd\u0b9f\u0bc1\u0bae\u0bcd \u0bae\u0bc1\u0baf\u0bb1\u0bcd\u0b9a\u0bbf\u0b95\u0bcd\u0b95\u0bb5\u0bc1\u0bae\u0bcd.",
  kn: "\u0cb8\u0ca6\u0ccd\u0caf\u0c95\u0ccd\u0c95\u0cc6 \u0cb8\u0cb0\u0ccd\u0cb5\u0cb0\u0ccd \u0cb8\u0c82\u0caa\u0cb0\u0ccd\u0c95\u0cbf\u0cb8\u0cb2\u0cc1 \u0cb8\u0cbe\u0ca7\u0ccd\u0caf\u0cb5\u0cbe\u0c97\u0cc1\u0ca4\u0ccd\u0ca4\u0cbf\u0cb2\u0ccd\u0cb2. \u0ca8\u0cbf\u0cae\u0ccd\u0cae \u0cb8\u0c82\u0caa\u0cb0\u0ccd\u0c95 \u0caa\u0cb0\u0cbf\u0cb6\u0cc0\u0cb2\u0cbf\u0cb8\u0cbf \u0cae\u0ca4\u0ccd\u0ca4\u0cc6 \u0caa\u0ccd\u0cb0\u0caf\u0ca4\u0ccd\u0ca8\u0cbf\u0cb8\u0cbf.",
};

/** The voice for a text, by its letters. A Telugu sentence may hold English medicine names, so any Telugu letter decides. */
const voiceFor = (text) => (/[\u0c00-\u0c7f]/.test(text) ? "te" : /[\u0900-\u097f]/.test(text) ? "hi"
  : /[\u0b80-\u0bff]/.test(text) ? "ta" : /[\u0c80-\u0cff]/.test(text) ? "kn" : "en");

function recognitionClass() {
  if (typeof window === "undefined") return null;
  return window.SpeechRecognition || window.webkitSpeechRecognition || null;
}

const canRecord = () => Boolean(navigator.mediaDevices?.getUserMedia && window.MediaRecorder);
const SILENCE = 60000;   // voice mode ends after this long without a word

let nextId = 0;
const withId = (item) => ({ id: (nextId += 1), ...item });

export default function useVoiceAgent({ language, onAction, onHeard, phrase, farewell = "", voiceOn = true }) {
  const [state, setState] = useState(STATES.IDLE);
  const [transcript, setTranscript] = useState("");
  const [messages, setMessages] = useState([]);
  const [error, setError] = useState("");
  const [languageChecked, setLanguageChecked] = useState(true);
  const [awaitingYesNo, setAwaitingYesNo] = useState("");

  const [handsFree, setHandsFree] = useState(false);
  const [listens, setListens] = useState(0);   // changes when listening ends, so voice mode knows to listen again

  const ear = useRef(null);          // { cancel, finish } of what is listening now
  const earRun = useRef(0);          // changes when listening is cancelled, so its late events are ignored
  const recording = useRef(false);   // the browser's own recognition does not work here: record and ask the server
  const hastyEnds = useRef(0);
  const free = useRef(false);        // handsFree, for code that runs between two renders
  const lastActive = useRef(0);
  const lastSaid = useRef("");
  const latest = useRef({});
  latest.current = { onHeard, phrase, farewell };
  const sessionRef = useRef("");
  const starting = useRef(null);
  const sessionLanguage = useRef(language);
  const tongue = useRef(language);   // what the farmer speaks now. It may differ from the language of the page.
  const mounted = useRef(true);

  const supported = Boolean(recognitionClass()) || canRecord();

  useEffect(() => {
    mounted.current = true;   // React may run this twice in development; without it every reply is dropped
    return () => {
      mounted.current = false;
      free.current = false;
      earRun.current += 1;
      ear.current?.cancel();
      stopRegionalSpeech();
      if (sessionRef.current) endAgentSession(sessionRef.current);
      sessionRef.current = "";
      starting.current = null;
    };
  }, []);

  const add = useCallback((item) => {
    const made = withId(item);
    setMessages((prev) => [...prev, made]);
    return made.id;
  }, []);
  const change = useCallback((id, patch) => {
    setMessages((prev) => prev.map((m) => (m.id === id ? { ...m, ...patch } : m)));
  }, []);

  const closeEar = useCallback(() => {
    earRun.current += 1;
    ear.current?.cancel();
    ear.current = null;
  }, []);

  const stopListening = useCallback(() => ear.current?.finish(), []);

  /** Speak. `aside` is a passing hint: "say it again" repeats the last real answer, not the hint. */
  const say = useCallback((text, { aside = false } = {}) => {
    closeEar();
    setTranscript("");
    if (text && !aside) lastSaid.current = text;
    if (!text || !(voiceOn || free.current)) { setState(STATES.IDLE); return; }
    setState(STATES.SPEAKING);
    speakInBrowser(text, voiceFor(text), () => {
      lastActive.current = Date.now();
      if (mounted.current) setState((now) => (now === STATES.SPEAKING ? STATES.IDLE : now));
    });
  }, [closeEar, voiceOn]);

  // Some browsers never report the end of speech, and another part of the app may stop it. Voice mode must not wait forever.
  useEffect(() => {
    if (state !== STATES.SPEAKING) return undefined;
    const synth = window.speechSynthesis;
    const until = Date.now() + 10000 + lastSaid.current.length * 200;
    let quiet = 0;
    const timer = setInterval(() => {
      quiet = synth?.speaking || synth?.pending ? 0 : quiet + 1;
      if (quiet < 3 && Date.now() < until) return;
      stopRegionalSpeech();
      lastActive.current = Date.now();
      setState((now) => (now === STATES.SPEAKING ? STATES.IDLE : now));
    }, 500);
    return () => clearInterval(timer);
  }, [state]);

  /** The app is working on something, such as a photo: do not listen until something is said. */
  const hold = useCallback(() => {
    closeEar();
    setTranscript("");
    setState(STATES.THINKING);
  }, [closeEar]);

  /** One reply from the agent: show it, speak it, and do whatever it asked the browser to do. */
  const handle = useCallback(async (reply) => {
    if (!mounted.current || !reply) return;
    setLanguageChecked(reply.language_checked !== false);
    setAwaitingYesNo(reply.confirm || "");
    if (reply.language) tongue.current = reply.language;   // listen in the language that was answered in
    // The page's own phrases are in the page's language, so they are used only when that is the one spoken.
    const ours = latest.current.phrase?.(reply);
    const words = (tongue.current === sessionLanguage.current && ours) || reply.reply || ours;
    if (words) add({ from: "agent", text: words });
    say(words);
    if (!reply.action) return;

    // The card or page opens at once, while the reply is still being spoken.
    let outcome;
    try {
      outcome = await onAction?.(reply.action);
    } catch (err) {
      outcome = { error: String(err?.message || "The app could not do that.") };
    }
    if (!mounted.current || !outcome) return;   // nothing to report, such as a closed photo card
    hold();
    try {
      await handle(await sendAgentActionResult(sessionRef.current, reply.action.tool_call_id, outcome));
    } catch (err) {
      setError(err?.message || "Could not reach the assistant.");
      setState(STATES.IDLE);
    }
  }, [add, hold, onAction, say]);

  /** Opened early, so the first question does not wait for it. Two callers share one request. */
  const ensureSession = useCallback(() => {
    if (sessionRef.current) return Promise.resolve(sessionRef.current);
    if (!starting.current) {
      const request = startAgentSession(language).then((started) => {
        if (starting.current !== request) {   // the language changed or the page closed meanwhile
          endAgentSession(started.session_id);
          return ensureSessionRef.current();
        }
        sessionRef.current = started.session_id;
        starting.current = null;
        setLanguageChecked(started.language_checked !== false);
        return started.session_id;
      }).catch((err) => {
        if (starting.current === request) starting.current = null;
        throw err;
      });
      starting.current = request;
    }
    return starting.current;
  }, [language]);
  const ensureSessionRef = useRef(ensureSession);
  ensureSessionRef.current = ensureSession;

  // A conversation speaks one language, so a new language starts a new one. The chat stays on screen.
  useEffect(() => {
    if (sessionLanguage.current === language) return;
    sessionLanguage.current = language;
    tongue.current = language;
    if (sessionRef.current) endAgentSession(sessionRef.current);
    sessionRef.current = "";
    starting.current = null;
    setAwaitingYesNo("");
    closeEar();
    stopRegionalSpeech();
    setState(STATES.IDLE);
  }, [closeEar, language]);

  const send = useCallback(async (text) => {
    const clean = (text || "").trim();
    if (!clean) return;
    stopRegionalSpeech();
    setError("");
    add({ from: "farmer", text: clean });
    hold();
    try {
      let reply;
      try {
        reply = await sendAgentTurn(await ensureSession(), clean, tongue.current);
      } catch (err) {
        if (err?.status !== 404) throw err;
        // The server forgets a conversation after half an hour or a restart. Start again and ask once more.
        sessionRef.current = "";
        reply = await sendAgentTurn(await ensureSession(), clean, tongue.current);
      }
      await handle(reply);
    } catch (err) {
      if (!mounted.current) return;
      // parseResponse attaches a status to an HTTP error. Nothing attached means fetch itself
      // failed: the server is down or the phone is offline. Say that in the farmer's own language
      // and say it aloud, so a voice user is not left listening to nothing.
      const unreachable = !err?.status;
      const message = unreachable
        ? (CANNOT_REACH[tongue.current] || CANNOT_REACH.en)
        : (err?.message || CANNOT_REACH.en);
      setError(message);
      say(CANNOT_REACH[tongue.current] || CANNOT_REACH.en, { aside: true });   // aloud, in the farmer's language, whatever went wrong
    }
  }, [add, ensureSession, handle, hold, say]);

  const leaveVoiceMode = useCallback((parting = "") => {
    if (parting) say(parting, { aside: true });
    else { closeEar(); stopRegionalSpeech(); setState(STATES.IDLE); }
    free.current = false;
    setHandsFree(false);
    setTranscript("");
  }, [closeEar, say]);

  const startListening = useCallback(() => {
    const Recognition = recognitionClass();
    closeEar();
    stopRegionalSpeech();
    setError("");
    const mine = earRun.current;
    const current = () => mounted.current && mine === earRun.current;
    const began = Date.now();

    const heard = (text) => {
      if (!current()) return;
      closeEar();
      hastyEnds.current = 0;
      lastActive.current = Date.now();
      setTranscript("");
      setState(STATES.IDLE);
      setListens((n) => n + 1);
      if (!latest.current.onHeard?.(text)) send(text);
    };
    const ended = (reason) => {
      if (!current()) return;
      closeEar();
      setTranscript("");
      setState(STATES.IDLE);
      const nobodySpoke = !reason || reason === "no-speech" || reason === "aborted";
      hastyEnds.current = Date.now() - began < 700 ? hastyEnds.current + 1 : 0;
      const broken = !nobodySpoke || hastyEnds.current >= 3;
      if (broken && reason !== "not-allowed" && reason !== "audio-capture" && !recording.current && canRecord()) {
        recording.current = true;   // the browser's own service is missing: record from now on
        hastyEnds.current = 0;
        if (!free.current) setError("voice.noSpeech");
      } else if (broken) {
        leaveVoiceMode();
        setError(reason === "not-allowed" || reason === "service-not-allowed" ? "voice.micBlocked" : "voice.noListen");
      } else if (reason === "no-speech" && !free.current) {
        setError("voice.noSpeech");
      }
      setListens((n) => n + 1);
    };

    if (recording.current || !Recognition) {
      if (!canRecord()) { ended("audio-capture"); return; }
      ear.current = recordOnce(tongue.current, {
        onStart: () => current() && setState(STATES.LISTENING),
        onSending: () => current() && setState(STATES.THINKING),
        onText: heard,
        onError: ended,
      });
      return;
    }

    const recognition = new Recognition();
    recognition.lang = (LANGUAGES.find((l) => l.code === tongue.current) || {}).speechLang || "en-IN";
    recognition.interimResults = true;
    recognition.continuous = false;   // one utterance at a time, so a pause means "your turn"
    recognition.maxAlternatives = 1;
    recognition.onstart = () => current() && setState(STATES.LISTENING);
    recognition.onresult = (event) => {
      if (!current()) return;
      let text = "";
      for (let i = event.resultIndex; i < event.results.length; i += 1) text += event.results[i][0].transcript;
      setTranscript(text);
      if (event.results[event.results.length - 1].isFinal) heard(text);
    };
    recognition.onerror = (event) => ended(event.error);
    recognition.onend = () => ended("");
    ear.current = {
      cancel: () => { try { recognition.abort(); } catch { /* already stopped */ } },
      finish: () => { try { recognition.stop(); } catch { /* already stopped */ } },
    };
    try { recognition.start(); } catch { ended("audio-capture"); }
  }, [closeEar, leaveVoiceMode, send]);

  const startVoiceMode = useCallback((greeting) => {
    free.current = true;
    hastyEnds.current = 0;
    lastActive.current = Date.now();
    setHandsFree(true);
    setError("");
    say(greeting, { aside: true });
  }, [say]);

  // The loop: whenever nothing is happening, listen. A page in the background neither listens nor speaks.
  const [away, setAway] = useState(document.hidden);
  useEffect(() => {
    const look = () => setAway(document.hidden);
    document.addEventListener("visibilitychange", look);
    return () => document.removeEventListener("visibilitychange", look);
  }, []);
  useEffect(() => {
    if (!handsFree || !away) return;
    if (state === STATES.LISTENING) { closeEar(); setState(STATES.IDLE); }
  }, [away, closeEar, handsFree, state]);
  useEffect(() => {
    if (!handsFree || away || state !== STATES.IDLE) return undefined;
    const timer = setTimeout(() => {
      if (Date.now() - lastActive.current > SILENCE) leaveVoiceMode(latest.current.farewell);
      else startListening();
    }, 300);
    return () => clearTimeout(timer);
  }, [away, handsFree, leaveVoiceMode, listens, startListening, state]);

  const reset = useCallback(() => {
    closeEar();
    stopRegionalSpeech();
    setMessages([]);
    setTranscript("");
    setError("");
    setAwaitingYesNo("");
    setState(STATES.IDLE);
    if (sessionRef.current) {
      endAgentSession(sessionRef.current);
    }
    sessionRef.current = "";
    starting.current = null;
  }, [closeEar]);

  return {
    state, transcript, messages, error, supported, languageChecked, awaitingYesNo,
    speakIn: (code) => { tongue.current = code; },
    startListening, stopListening, send, reset, add, change, prepare: ensureSession,
    handsFree, startVoiceMode, leaveVoiceMode, say, hold, repeat: () => say(lastSaid.current),
    isBusy: state === STATES.THINKING,   // while it speaks the farmer may interrupt: that stops the voice first
  };
}

export { STATES as VOICE_STATES };
