// Labels are numeric data, not display colors. Never round-trip them through canvas.
export async function decodeMask(blob: Blob, width: number, height: number) {
  const invalid = () => new Error("Invalid label image: expected an 8-bit grayscale mask matching the plan");
  const bytes = new Uint8Array(await blob.arrayBuffer());
  const view = new DataView(bytes.buffer);
  const signature = [137, 80, 78, 71, 13, 10, 26, 10];
  if (signature.some((v, i) => bytes[i] !== v)) throw invalid();
  const chunks: Uint8Array<ArrayBuffer>[] = [];
  let header = false, ended = false;
  for (let offset = 8; offset + 12 <= bytes.length;) {
    const length = view.getUint32(offset);
    const end = offset + 12 + length;
    if (end > bytes.length) throw invalid();
    const type = String.fromCharCode(...bytes.subarray(offset + 4, offset + 8));
    const data = bytes.subarray(offset + 8, end - 4);
    let crc = 0xffffffff;
    for (const byte of bytes.subarray(offset + 4, end - 4)) {
      crc ^= byte;
      for (let k = 0; k < 8; k++) crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0);
    }
    if ((~crc >>> 0) !== view.getUint32(end - 4)) throw invalid();
    if (type === "IHDR") {
      if (header || offset !== 8 || length !== 13 ||
          view.getUint32(offset + 8) !== width || view.getUint32(offset + 12) !== height ||
          data[8] !== 8 || data[9] !== 0 || data[10] !== 0 || data[11] !== 0 || data[12] !== 0)
        throw invalid();
      header = true;
    } else if (type === "IDAT") {
      if (!header) throw invalid();
      chunks.push(data);
    } else if (type === "IEND") {
      if (length !== 0 || end !== bytes.length) throw invalid();
      ended = true;
      break;
    } else if ((bytes[offset + 4] & 32) === 0) throw invalid();
    offset = end;
  }
  if (!header || !ended || !chunks.length || width < 1 || height < 1) throw invalid();
  const expected = (width + 1) * height;
  const rows = new Uint8Array(expected);
  const reader = new Blob(chunks).stream().pipeThrough(new DecompressionStream("deflate")).getReader();
  let count = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (count + value.length > expected) { await reader.cancel(); throw invalid(); }
      rows.set(value, count);
      count += value.length;
    }
  } finally { reader.releaseLock(); }
  if (count !== expected) throw invalid();
  const labels = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    const row = y * (width + 1);
    const filter = rows[row];
    if (filter > 4) throw invalid();
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      const left = x ? labels[i - 1] : 0;
      const up = y ? labels[i - width] : 0;
      const upperLeft = x && y ? labels[i - width - 1] : 0;
      let predictor = 0;
      if (filter === 1) predictor = left;
      if (filter === 2) predictor = up;
      if (filter === 3) predictor = Math.floor((left + up) / 2);
      if (filter === 4) {
        const p = left + up - upperLeft;
        const a = Math.abs(p - left), b = Math.abs(p - up), c = Math.abs(p - upperLeft);
        predictor = a <= b && a <= c ? left : b <= c ? up : upperLeft;
      }
      const label = (rows[row + x + 1] + predictor) & 255;
      if (label > 4) throw invalid();
      labels[i] = label;
    }
  }
  return labels;
}
