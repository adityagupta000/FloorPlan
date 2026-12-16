import assert from "node:assert/strict";
import test from "node:test";
import { deflateSync } from "node:zlib";
import { decodeMask } from "./decode-mask";
import { encodeMask } from "./jobs";

function fixture(rows: number[], colorType = 0) {
  const uint = (n: number) => { const b = Buffer.alloc(4); b.writeUInt32BE(n); return b; };
  const chunk = (name: string, data: Buffer) => {
    const body = Buffer.concat([Buffer.from(name), data]);
    let crc = 0xffffffff;
    for (const byte of body) {
      crc ^= byte;
      for (let k = 0; k < 8; k++) crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0);
    }
    return Buffer.concat([uint(data.length), body, uint(~crc >>> 0)]);
  };
  const compressed = deflateSync(Buffer.from(rows));
  return new Blob([Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk("IHDR", Buffer.concat([uint(3), uint(5), Buffer.from([8, colorType, 0, 0, 0])])),
    chunk("IDAT", compressed.subarray(0, 5)),
    chunk("IDAT", compressed.subarray(5)),
    chunk("IEND", Buffer.alloc(0)),
  ])]);
}

// Five rows encoded with None, Sub, Up, Average and Paeth respectively.
const rows = [0, 0, 1, 4, 1, 4, 254, 254, 2, 255, 1, 3, 3, 0, 1, 1, 4, 3, 254, 0];
test("decodes all PNG filters and split IDAT chunks without canvas", async () => {
  assert.deepEqual([...await decodeMask(fixture(rows), 3, 5)], [0,1,4, 4,2,0, 3,3,3, 1,3,4, 4,2,3]);
});
test("round trips every class through the mask upload encoder", async () => {
  const labels = Uint8Array.from({ length: 91 * 73 }, (_, i) => i % 5);
  assert.deepEqual(await decodeMask(await encodeMask(labels, 91, 73), 91, 73), labels);
});
test("rejects mismatched dimensions, color PNGs, invalid classes and filters", async () => {
  await assert.rejects(decodeMask(fixture(rows), 4, 5));
  await assert.rejects(decodeMask(fixture(rows, 2), 3, 5));
  await assert.rejects(decodeMask(fixture([0, 255, ...rows.slice(2)]), 3, 5));
  await assert.rejects(decodeMask(fixture([5, ...rows.slice(1)]), 3, 5));
});
test("rejects corrupted, truncated and oversized pixel data", async () => {
  const bytes = new Uint8Array(await fixture(rows).arrayBuffer());
  bytes[45] ^= 1;
  await assert.rejects(decodeMask(new Blob([bytes]), 3, 5));
  await assert.rejects(decodeMask(fixture(rows).slice(0, -5), 3, 5));
  await assert.rejects(decodeMask(fixture(rows.slice(0, -1)), 3, 5));
  await assert.rejects(decodeMask(fixture([...rows, 0]), 3, 5));
});
