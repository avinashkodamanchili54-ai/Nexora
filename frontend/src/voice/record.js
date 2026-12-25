import { transcribeVoiceBlob } from "../api";

/**
 * One spoken sentence, for browsers whose own speech recognition is missing or cannot reach its service.
 * Recording ends after a short silence. Nothing is sent when nobody spoke.
 * Returns { cancel, finish }: finish sends what was said so far.
 */
export default function recordOnce(language, { onStart, onSending, onText, onError }) {
  let stream, audio, timer, recorder, over = false;
  const finish = () => {
    clearInterval(timer);
    stream?.getTracks().forEach((track) => track.stop());
    audio?.close().catch(() => null);
  };
  const fail = (reason) => { if (!over) { over = true; finish(); onError(reason); } };

  (async () => {
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
    } catch (err) {
      fail(err?.name === "NotAllowedError" ? "not-allowed" : "audio-capture");
      return;
    }
    if (over) { finish(); return; }
    audio = new AudioContext();
    const meter = audio.createAnalyser();
    meter.fftSize = 1024;
    audio.createMediaStreamSource(stream).connect(meter);
    const wave = new Float32Array(meter.fftSize);
    recorder = new MediaRecorder(stream);
    const parts = [];
    recorder.ondataavailable = (event) => parts.push(event.data);
    recorder.onstop = async () => {
      finish();
      if (over) return;
      onSending();
      try {
        const heard = await transcribeVoiceBlob(new Blob(parts, { type: recorder.mimeType }), language);
        if (!over) { over = true; (heard?.transcript || "").trim() ? onText(heard.transcript.trim()) : onError("no-speech"); }
      } catch { fail("network"); }
    };
    recorder.start();
    onStart();

    const began = Date.now();
    let quiet = 0.004, spoken = 0, lastVoice = 0;
    timer = setInterval(() => {
      meter.getFloatTimeDomainData(wave);
      const level = Math.sqrt(wave.reduce((sum, v) => sum + v * v, 0) / wave.length);
      const now = Date.now();
      if (level > Math.max(0.012, quiet * 3)) { spoken += 1; lastVoice = now; } else quiet = quiet * 0.95 + level * 0.05;
      const talked = spoken >= 4;   // about 0.4 seconds of voice, so a click or a bump is not a sentence
      if ((talked && now - lastVoice > 1200) || now - began > 15000) {
        clearInterval(timer);
        if (talked) recorder.stop(); else fail("no-speech");
      } else if (!talked && now - began > 8000) fail("no-speech");
    }, 100);
  })().catch(() => fail("audio-capture"));

  return {
    cancel: () => { over = true; finish(); if (recorder?.state === "recording") recorder.stop(); },
    finish: () => { clearInterval(timer); if (recorder?.state === "recording") recorder.stop(); else fail("aborted"); },
  };
}
