/**
 * Judges one camera frame with the same sums and limits as the server's photo check (image_quality_service.py and
 * MIN_FOLIAGE_RATIO, MIN_IMAGE_SHARPNESS in config.py). It only guides the farmer: the server still decides.
 */
export const FRAME = 256;
const FOLIAGE = 0.8, SHARP = 150, DARK = 45, MOVING = 8;

export function judgeFrame(rgba, before = null, size = FRAME) {
  const gray = new Float32Array(size * size);
  let foliage = 0, light = 0, across = 0, down = 0, moved = 0;
  for (let i = 0; i < gray.length; i += 1) {
    const r = rgba[i * 4], g = rgba[i * 4 + 1], b = rgba[i * 4 + 2];
    gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    light += gray[i];
    if ((g > b + 8 && g >= r - 18 && g > 35) || (r > g && g > b + 10 && r > 55 && r < 220)) foliage += 1;
    if (i % size) across += (gray[i] - gray[i - 1]) ** 2;
    if (i >= size) down += (gray[i] - gray[i - size]) ** 2;
    if (before) moved += Math.abs(gray[i] - before[i]);
  }
  const steps = size * (size - 1);
  const measured = { light: light / gray.length, foliage: foliage / gray.length, sharp: (across + down) / steps,
                     moved: before ? moved / gray.length : 255 };
  let advice = "good";
  if (measured.light < DARK) advice = "dark";
  else if (measured.foliage < FOLIAGE) advice = "closer";
  else if (measured.moved > MOVING || measured.sharp < SHARP) advice = "steady";
  return { ...measured, advice, gray };
}
