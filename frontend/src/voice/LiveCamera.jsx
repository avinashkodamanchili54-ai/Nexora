import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { FRAME, judgeFrame } from "./frame";

const LOOK_EVERY = 400, GOOD_FRAMES = 4, OFF_AFTER = 90000;

/**
 * The camera inside the chat. Unlike the phone's own camera app, a browser lets this open without a tap.
 * It takes the photo by itself once the leaf is clear and still, or at once when `handle.current()` is called.
 * The camera is switched off whenever this leaves the screen.
 */
export default function LiveCamera({ handle, onPhoto, onFail, onAdvice }) {
  const { t } = useTranslation();
  const video = useRef(null);
  const box = useRef(null);
  const [advice, setAdvice] = useState("");
  const calls = useRef({});
  calls.current = { onPhoto, onFail, onAdvice };

  useEffect(() => {
    let over = false, stream, timer, off, before = null, good = 0, looks = 0;
    const small = document.createElement("canvas");
    small.width = small.height = FRAME;
    const pen = small.getContext("2d", { willReadFrequently: true });
    pen.imageSmoothingQuality = "high";

    const close = () => {
      over = true;
      clearInterval(timer);
      clearTimeout(off);
      stream?.getTracks().forEach((track) => track.stop());
      if (handle.current === take) handle.current = null;
    };
    const fail = (why) => { if (!over) { close(); calls.current.onFail(why); } };
    const take = () => {
      const seen = video.current;
      if (over || !seen?.videoWidth) return false;
      const photo = document.createElement("canvas");
      photo.width = seen.videoWidth;
      photo.height = seen.videoHeight;
      photo.getContext("2d").drawImage(seen, 0, 0);
      close();
      photo.toBlob((blob) => (blob ? calls.current.onPhoto(new File([blob], "leaf.jpg", { type: "image/jpeg" }))
        : calls.current.onFail("off")), "image/jpeg", 0.92);
      return true;
    };
    const look = () => {
      const seen = video.current;
      if (!seen?.videoWidth) return;
      pen.drawImage(seen, 0, 0, FRAME, FRAME);
      const found = judgeFrame(pen.getImageData(0, 0, FRAME, FRAME).data, before);
      before = found.gray;
      looks += 1;
      good = found.advice === "good" ? good + 1 : 0;
      setAdvice(found.advice);
      if (good >= GOOD_FRAMES && looks > 6) take();
      else calls.current.onAdvice(found.advice);
    };
    const hidden = () => { if (document.hidden) fail("off"); };

    (async () => {
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: false, video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 960 } },
        });
      } catch { fail("blocked"); return; }
      if (over) { stream.getTracks().forEach((track) => track.stop()); return; }
      video.current.srcObject = stream;
      video.current.play().catch(() => null);
      handle.current = take;
      timer = setInterval(look, LOOK_EVERY);
      off = setTimeout(() => fail("off"), OFF_AFTER);
    })().catch(() => fail("blocked"));

    document.addEventListener("visibilitychange", hidden);
    box.current.closest(".sakhi-card")?.scrollIntoView({ block: "end" });
    return () => { document.removeEventListener("visibilitychange", hidden); close(); };
  }, [handle]);

  return (
    <div className="sakhi-camera" ref={box}>
      <video ref={video} autoPlay playsInline muted aria-label={t("voice.camera")} />
      {advice && <p className={advice === "good" ? "good" : ""}>{t(`voice.${advice}`)}</p>}
    </div>
  );
}
