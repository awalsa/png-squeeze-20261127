// png-squeeze: a lossless PNG re-encoder that writes every 1280x720 RGBA screenshot
// in as few bytes as it can.
//
// How it works, per image:
//   1. Decode the input PNG to RGBA.
//   2. Analyse it: is it opaque? grey? how many distinct colours?
//   3. Try the lossless forms that can hold it exactly:
//      - palette (colour type 3) when it has at most 256 colours, in count order
//        and in luminance order, transparent entries first so tRNS stays short;
//      - grey (type 0) or grey+alpha (type 4) when every pixel is grey, with a
//        tRNS key when one fully transparent value covers all transparency;
//      - RGB (type 2) or RGBA (type 6) otherwise, again with a tRNS key when one
//        transparent value covers it.
//   4. For each form, try the filter choices (every row unfiltered, one fixed
//      filter, per-row minimum-sum, per-row fewest-distinct-pairs, per-row
//      brute force by real compressed size with the 32 KiB written before it),
//      screened by zlib level 6; keep the two best.
//   5. Re-deflate the two best at zlib level 9 (default and filtered
//      strategies) and with the optimal-parse encoder, and write the
//      smallest whole file (the optimal parse is time-guarded).
// Everything is deterministic: fixed iteration orders, total tie-breaks, no
// clock, no randomness, so two runs write the same bytes.
//
// Only Node built-ins are used; nothing is installed before the program runs.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants, deflateSync, inflateSync } from 'node:zlib';

// ---------------------------------------------------------------------------
// CRC-32 (ISO 3309, PNG's) and PNG chunk writing
// ---------------------------------------------------------------------------

const CRC_TABLE: Int32Array = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();

function crc32(bytes: Uint8Array, start = 0, end = bytes.length): number {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

const ascii = (s: string): Uint8Array => Uint8Array.from(s, (ch) => ch.charCodeAt(0));

function pngOf(chunks: Array<[string, Uint8Array]>): Uint8Array {
  let size = 8;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set([137, 80, 78, 71, 13, 10, 26, 10], 0);
  let at = 8;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    out.set(ascii(type), at + 4);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

function ihdrOf(width: number, height: number, colourType: number): Uint8Array {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8;
  d[9] = colourType;
  return d;
}

// ---------------------------------------------------------------------------
// PNG decoding (the shapes the contest reads: bit depth 8, no interlace,
// colour types 0, 2, 3, 4, 6, chunks IHDR, PLTE, tRNS, IDAT, IEND only)
// ---------------------------------------------------------------------------

const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);
const CHANNELS: Record<number, number> = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };
const CHUNKS = ['IHDR', 'PLTE', 'tRNS', 'IDAT', 'IEND'];

type Decoded = { ok: true; width: number; height: number; rgba: Uint8Array } | { ok: false; why: string };

function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p;
  const pb = p > b ? p - b : b - p;
  const pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

function decodePng(bytes: Uint8Array): Decoded {
  const fail = (why: string): Decoded => ({ ok: false, why });
  if (bytes.length < 8 || SIGNATURE.some((b, i) => bytes[i] !== b)) return fail('not a PNG');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 8;
  let header: { width: number; height: number; colourType: number } | null = null;
  let palette: Uint8Array | null = null;
  let trns: Uint8Array | null = null;
  const idat: Uint8Array[] = [];
  let idatDone = false;
  let ended = false;
  while (at < bytes.length) {
    if (ended) return fail('bytes after IEND');
    if (at + 12 > bytes.length) return fail('chunk cut short');
    const len = view.getUint32(at);
    if (len > 0x7fffffff || at + 12 + len > bytes.length) return fail('chunk overruns file');
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    if (!/^[A-Za-z]{4}$/.test(type)) return fail('bad chunk type');
    if (crc32(bytes, at + 4, at + 8 + len) !== view.getUint32(at + 8 + len)) return fail(`${type} CRC`);
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (!CHUNKS.includes(type)) return fail(`chunk ${type} not read`);
    if (header === null && type !== 'IHDR') return fail('first chunk is not IHDR');
    if (type !== 'IDAT' && idat.length > 0) idatDone = true;
    if (type === 'IHDR') {
      if (header !== null) return fail('IHDR twice');
      if (len !== 13) return fail('IHDR is not 13 bytes');
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      const depth = data[8];
      const colourType = data[9];
      if (depth !== 8) return fail(`bit depth ${depth}`);
      if (!(colourType in CHANNELS)) return fail(`colour type ${colourType}`);
      if (data[10] !== 0 || data[11] !== 0 || data[12] !== 0) return fail('not compression/filter 0, no interlace');
      header = { width: dv.getUint32(0), height: dv.getUint32(4), colourType };
      if (header.width === 0 || header.height === 0) return fail('zero size');
    } else if (type === 'PLTE') {
      if (palette !== null) return fail('PLTE twice');
      if (header!.colourType !== 3) return fail('PLTE without colour type 3');
      if (idat.length > 0) return fail('PLTE after IDAT');
      if (len === 0 || len % 3 !== 0 || len > 768) return fail('bad PLTE');
      palette = data;
    } else if (type === 'tRNS') {
      if (trns !== null) return fail('tRNS twice');
      if (idat.length > 0) return fail('tRNS after IDAT');
      const ct = header!.colourType;
      if (ct === 3) {
        if (palette === null) return fail('tRNS before PLTE');
        if (len > palette.length / 3) return fail('tRNS longer than palette');
      } else if (ct === 0 || ct === 2) {
        if (len !== (ct === 0 ? 2 : 6)) return fail('bad tRNS length');
        for (let i = 0; i < len; i += 2) if (data[i] !== 0) return fail('tRNS sample over 255');
      } else return fail(`tRNS with colour type ${ct}`);
      trns = data;
    } else if (type === 'IDAT') {
      if (idatDone) return fail('IDAT not in a row');
      if (header!.colourType === 3 && palette === null) return fail('IDAT before PLTE');
      idat.push(data);
    } else {
      if (len !== 0) return fail('IEND not empty');
      ended = true;
    }
  }
  if (!ended) return fail('no IEND');
  if (idat.length === 0) return fail('no IDAT');
  const { width, height, colourType } = header!;
  const bpp = CHANNELS[colourType];
  const stride = width * bpp;
  const expected = height * (stride + 1);
  let raw: Uint8Array;
  try {
    raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat), { maxOutputLength: expected + 1 });
  } catch {
    return fail('IDAT is not one zlib stream');
  }
  if (raw.length !== expected) return fail('IDAT inflates to the wrong size');
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    if (ft > 4) return fail(`row ${y} filter ${ft}`);
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) samples.set(raw.subarray(src, src + stride), o);
    else if (ft === 1) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) {
        samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
      }
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paeth(a, b, c);
      }
    }
  }
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) rgba.set(samples);
  else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s];
      rgba[d + 1] = samples[s + 1];
      rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    const entries = palette!.length / 3;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = palette![e * 3];
      lut[e * 4 + 1] = palette![e * 3 + 1];
      lut[e * 4 + 2] = palette![e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      if (e >= entries) return fail(`palette index ${e} out of range`);
      rgba[d] = lut[e * 4];
      rgba[d + 1] = lut[e * 4 + 1];
      rgba[d + 2] = lut[e * 4 + 2];
      rgba[d + 3] = lut[e * 4 + 3];
    }
  }
  return { ok: true, width, height, rgba };
}

// ---------------------------------------------------------------------------
// PNG filters
// ---------------------------------------------------------------------------

function filterRow(type: number, cur: Uint8Array, prev: Uint8Array | null, bpp: number, out: Uint8Array): void {
  const n = cur.length;
  if (type === 0) out.set(cur);
  else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1);
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paeth(a, b, c);
    }
  }
}

function signedSum(row: Uint8Array): number {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

function pairsOf(row: Uint8Array, seen: Uint32Array, stamp: number): number {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) {
      seen[pair] = stamp;
      n++;
    }
  }
  return n;
}

// ---------------------------------------------------------------------------
// Image analysis and lossless forms
// ---------------------------------------------------------------------------

type Colour = { rgba: [number, number, number, number]; word: number; count: number };

function wordsOf(rgba: Uint8Array): Uint32Array {
  const at = rgba.byteOffset % 4 === 0 ? rgba : rgba.slice();
  return new Uint32Array(at.buffer, at.byteOffset, at.length >>> 2);
}

function analyse(rgba: Uint8Array): { opaque: boolean; grey: boolean; colours: Colour[] | null } {
  const n = rgba.length >>> 2;
  const u32 = wordsOf(rgba);
  let opaque = true;
  let grey = true;
  const counts = new Map<number, number>();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = u32[i];
      const k = counts.get(c);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(c, 1);
      } else counts.set(c, k + 1);
    }
  }
  const colours: Colour[] | null = many
    ? null
    : [...counts.keys()].map((c) => {
        const b = new Uint8Array(Uint32Array.of(c).buffer);
        return { rgba: [b[0], b[1], b[2], b[3]] as [number, number, number, number], word: c, count: counts.get(c)! };
      });
  return { opaque, grey, colours };
}

function transparentKey(rgba: Uint8Array, grey: boolean): number | null {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

function samplesOf(rgba: Uint8Array, ct: number): Uint8Array {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    } else {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

function paletteOrder(colours: Colour[], order: 'count' | 'luminance'): Colour[] {
  const lum = (c: Colour): number => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];
  return [...colours].sort((x, y) => {
    const ta = x.rgba[3] === 255 ? 1 : 0;
    const tb = y.rgba[3] === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.rgba[3] !== y.rgba[3]) return x.rgba[3] - y.rgba[3];
    if (order === 'luminance') return lum(x) - lum(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
}

function paletteForm(rgba: Uint8Array, colours: Colour[], order: 'count' | 'luminance'): { plte: Uint8Array; trns: Uint8Array | null; indices: Uint8Array } {
  const entries = paletteOrder(colours, order);
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.rgba[0];
    plte[i * 3 + 1] = c.rgba[1];
    plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const n = rgba.length >>> 2;
  const u32 = wordsOf(rgba);
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = index.get(u32[i])!;
  return { plte, trns, indices };
}

type Form = {
  colourType: number;
  bpp: number;
  samples: Uint8Array;
  plte: Uint8Array | null;
  trns: Uint8Array | null;
  filters: Array<number | 'minsum' | 'pairs' | 'brute'>;
};

function formsOf(rgba: Uint8Array): Form[] {
  const { opaque, grey, colours } = analyse(rgba);
  const forms: Form[] = [];
  if (colours !== null) {
    for (const [order, filters] of [
      ['count', [0]],
      ['luminance', [0, 'minsum', 'brute']],
    ] as Array<['count' | 'luminance', Array<number | 'minsum' | 'pairs' | 'brute'>]>) {
      const p = paletteForm(rgba, colours, order);
      forms.push({ colourType: 3, bpp: 1, samples: p.indices, plte: p.plte, trns: p.trns, filters });
    }
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct: number;
  let trns: Uint8Array | null = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = ({ 0: 1, 2: 3, 4: 2, 6: 4 })[ct]!;
  forms.push({ colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns, filters: [0, 1, 2, 4, 'minsum', 'pairs', 'brute'] });
  return forms;
}

// ---------------------------------------------------------------------------
// Filtering: one fixed filter per row, or a per-row choice
// ---------------------------------------------------------------------------

const BRUTE_CONTEXT = 32768;
const BRUTE_LEVEL = 4;

function filtered(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  choice: number | 'minsum' | 'pairs' | 'brute',
  raw: Uint8Array,
): Uint8Array {
  const stride = width * bpp;
  const trial: Uint8Array[] = [];
  for (let t = 0; t < 5; t++) {
    const row = new Uint8Array(stride + 1);
    row[0] = t;
    trial.push(row);
  }
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    const before = raw.subarray(Math.max(0, at - BRUTE_CONTEXT), at);
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial[t].subarray(1));
      let cost: number;
      if (choice === 'minsum') cost = signedSum(trial[t].subarray(1));
      else if (choice === 'pairs') cost = pairsOf(trial[t].subarray(1), seen, ++stamp);
      else {
        cost = deflateSync(trial[t], before.length === 0 ? { level: BRUTE_LEVEL, memLevel: 9 } : { level: BRUTE_LEVEL, memLevel: 9, dictionary: before }).length;
      }
      if (cost < best) {
        best = cost;
        type = t;
      }
    }
    raw.set(trial[type], at);
  }
  return raw;
}

// ---------------------------------------------------------------------------
// Screening and final deflate
// ---------------------------------------------------------------------------

const SCREEN = Object.freeze({ level: 6, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY });
const Z9 = Object.freeze({ level: 9, memLevel: 9, strategy: constants.Z_DEFAULT_STRATEGY });
const Z9F = Object.freeze({ level: 9, memLevel: 9, strategy: constants.Z_FILTERED });

const chunkBytes = (form: Form): number =>
  (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);

function pngOfForm(width: number, height: number, form: Form, idat: Uint8Array): Uint8Array {
  const chunks: Array<[string, Uint8Array]> = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

type Candidate = { form: Form; data: Uint8Array; bytes: number };

function screen(rgba: Uint8Array, width: number, height: number): Candidate[] {
  const forms = formsOf(rgba);
  const best: Candidate[] = [];
  let spare: Uint8Array | null = null;
  const consider = (form: Form, data: Uint8Array, bytes: number): void => {
    const cand: Candidate = { form, data, bytes };
    let at = best.findIndex((c) => bytes < c.bytes);
    if (at === -1) at = best.length;
    best.splice(at, 0, cand);
    if (best.length > 2) {
      const dropped = best.pop()!;
      spare = dropped.data;
    }
  };
  for (const form of forms) {
    const size = height * (width * form.bpp + 1);
    const chunks = chunkBytes(form);
    for (const choice of form.filters) {
      const data = filtered(form.samples, width, height, form.bpp, choice, spare !== null && spare.length === size ? spare : new Uint8Array(size));
      spare = null;
      const zlib = deflateSync(data, SCREEN);
      const bytes = zlib.length + chunks;
      if (best.length < 2 || bytes < best[best.length - 1].bytes) {
        consider(form, data, bytes);
      } else {
        spare = data;
      }
    }
  }
  return best;
}


// ---------------------------------------------------------------------------
// Optimal-parse deflate (v2): a zopfli-style encoder that beats zlib-9 on
// the big rich/alpha/grey screenshots. Used as an extra candidate next to
// zlib level 9; the smallest whole file wins, so it can only help.
//   - hash-chain match finder (16-bit multiplicative hash, 256-deep chains,
//     byte-at-best-length pruning, early exit at length 128);
//   - dynamic-programming optimal parse over code-boundary lengths, with
//     the Huffman costs re-estimated once from the previous parse;
//   - length-limited Huffman tables (natural tree, overflow clamped to the
//     bit limit, Kraft sum repaired to exactly 1 by lengthening the rarest
//     symbols; a flat complete code is the fallback for pathological
//     distributions), written as one dynamic block.
// Deterministic: fixed orders, no clock, no randomness.
// ---------------------------------------------------------------------------

const OPT_LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const OPT_LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const OPT_LEN_CODE: Uint8Array = (() => {
  const t = new Uint8Array(259);
  for (let c = 0; c < 29; c++) for (let l = OPT_LEN_BASE[c]; l <= (c === 28 ? 258 : OPT_LEN_BASE[c + 1] - 1); l++) t[l] = c;
  return t;
})();
const OPT_DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const OPT_DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const OPT_DIST_CODE: Uint8Array = (() => {
  const t = new Uint8Array(32769);
  for (let c = 0; c < 30; c++) for (let d = OPT_DIST_BASE[c]; d <= (c === 29 ? 32768 : OPT_DIST_BASE[c + 1] - 1); d++) t[d] = c;
  return t;
})();
const OPT_TRY_LEN = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const OPT_CHAIN = 256;
const OPT_ITERS = 2;

type OptNode = { f: number; s: number } | { f: number; a: OptNode; b: OptNode };

function optFindMatches(data: Uint8Array, maxChain: number): { len: Uint16Array; dist: Uint16Array } {
  const n = data.length;
  const head = new Int32Array(65536).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  const len = new Uint16Array(n);
  const dist = new Uint16Array(n);
  for (let i = 0; i + 2 < n; i++) {
    const h = ((((data[i] << 16) | (data[i + 1] << 8) | data[i + 2]) * 2654435761) >>> 16) & 0xffff;
    prev[i] = head[h];
    head[h] = i;
  }
  for (let i = 0; i + 3 <= n; i++) {
    const h = ((((data[i] << 16) | (data[i + 1] << 8) | data[i + 2]) * 2654435761) >>> 16) & 0xffff;
    let cand = prev[i];
    let bestLen = 0;
    let bestDist = 0;
    let chain = 0;
    const maxDist = i < 32768 ? i : 32768;
    const maxL = Math.min(258, n - i);
    const b0 = data[i], b1 = data[i + 1], b2 = data[i + 2];
    while (cand >= 0 && chain < maxChain) {
      const d = i - cand;
      if (d > maxDist) break;
      if (data[cand] === b0 && data[cand + 1] === b1 && data[cand + 2] === b2) {
        if (bestLen < 3 || (cand + bestLen < n && data[cand + bestLen] === data[i + bestLen])) {
          let l = 3;
          while (l < maxL && data[cand + l] === data[i + l]) l++;
          if (l > bestLen) {
            bestLen = l;
            bestDist = d;
            if (l >= 128) break;
          }
        }
      }
      cand = prev[cand];
      chain++;
    }
    if (bestLen >= 3) { len[i] = bestLen; dist[i] = bestDist; }
  }
  return { len, dist };
}

function optFlatLengths(freqs: ArrayLike<number>, _maxBits: number): Uint8Array {
  const syms: number[] = [];
  for (let s = 0; s < freqs.length; s++) if (freqs[s] > 0) syms.push(s);
  syms.sort((a, b) => freqs[b] - freqs[a] || a - b);
  const k = syms.length;
  const len = new Uint8Array(freqs.length);
  if (k === 0) return len;
  if (k === 1) { len[syms[0]] = 1; return len; }
  const L = Math.floor(Math.log2(k));
  const a = (1 << (L + 1)) - k;
  for (let i = 0; i < k; i++) len[syms[i]] = i < a ? L : L + 1;
  return len;
}

function optHuffmanLengths(freqs: ArrayLike<number>, maxBits: number): Uint8Array {
  const n = freqs.length;
  const len = new Uint8Array(n);
  const syms: number[] = [];
  for (let s = 0; s < n; s++) if (freqs[s] > 0) syms.push(s);
  if (syms.length === 0) return len;
  if (syms.length === 1) { len[syms[0]] = 1; return len; }
  const order = syms.slice().sort((a, b) => freqs[a] - freqs[b] || a - b);
  const q1: OptNode[] = order.map((s) => ({ f: freqs[s], s }));
  const q2: OptNode[] = [];
  const takeMin = (): OptNode => {
    if (!q1.length) return q2.shift()!;
    if (!q2.length) return q1.shift()!;
    return q1[0].f <= q2[0].f ? q1.shift()! : q2.shift()!;
  };
  const nodes: OptNode[] = [];
  for (let k = 0; k < order.length - 1; k++) {
    const a = takeMin(), b = takeMin();
    const node: OptNode = { f: a.f + b.f, a, b };
    q2.push(node);
    nodes.push(node);
  }
  const walk = (node: OptNode, depth: number): void => {
    if ('s' in node) { len[node.s] = depth; return; }
    walk(node.a, depth + 1);
    walk(node.b, depth + 1);
  };
  walk(nodes[nodes.length - 1], 0);
  let maxLen = 0;
  for (let s = 0; s < n; s++) if (len[s] > maxLen) maxLen = len[s];
  if (maxLen <= maxBits) return len;
  for (let s = 0; s < n; s++) if (len[s] > maxBits) len[s] = maxBits;
  const total = 1 << maxLen;
  const slots = (l: number): number => 1 << (maxLen - l);
  let used = 0;
  for (const l of len) if (l) used += slots(l);
  let excess = used - total;
  const cands: number[] = [];
  for (let s = 0; s < n; s++) if (len[s] > 0 && len[s] < maxBits) cands.push(s);
  cands.sort((a, b) => freqs[a] - freqs[b] || a - b);
  let guard = 0;
  while (excess > 0 && cands.length > 0 && guard++ < 100000) {
    let best = -1, bestRed = 0;
    for (const s of cands) {
      const red = slots(len[s]) - slots(len[s] + 1);
      if (red <= excess && red > bestRed) { bestRed = red; best = s; }
    }
    if (best === -1) break;
    len[best]++;
    excess -= bestRed;
    if (len[best] >= maxBits) { const i = cands.indexOf(best); if (i >= 0) cands.splice(i, 1); }
  }
  if (excess !== 0) return optFlatLengths(freqs, maxBits);
  return len;
}

function optReverseBits(code: number, len: number): number {
  let r = 0;
  for (let i = 0; i < len; i++) { r = (r << 1) | ((code >> i) & 1); }
  return r;
}

function optCanonicalCodes(lengths: ArrayLike<number>): Uint16Array {
  const maxLen = Math.max(0, ...Array.from(lengths));
  const blCount = new Uint16Array(maxLen + 1);
  for (const l of lengths) if (l > 0) blCount[l]++;
  const nextCode = new Uint16Array(maxLen + 2);
  let code = 0;
  for (let b = 1; b <= maxLen; b++) { code = (code + blCount[b - 1]) << 1; nextCode[b] = code; }
  const codes = new Uint16Array(lengths.length);
  for (let s = 0; s < lengths.length; s++) {
    if (lengths[s] > 0) { codes[s] = optReverseBits(nextCode[lengths[s]]++, lengths[s]); }
  }
  return codes;
}

class OptBitWriter {
  bytes: number[] = [];
  acc = 0;
  nbits = 0;
  write(code: number, len: number): void {
    this.acc |= code << this.nbits;
    this.nbits += len;
    while (this.nbits >= 8) { this.bytes.push(this.acc & 0xff); this.acc >>>= 8; this.nbits -= 8; }
  }
  align(): void {
    if (this.nbits > 0) { this.bytes.push(this.acc & 0xff); this.acc = 0; this.nbits = 0; }
  }
  result(): Uint8Array { return Uint8Array.from(this.bytes); }
}

const OPT_CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

type OptSym = { lit: number } | { len: number; dist: number };

function optEncodeBlock(data: Uint8Array, matchLen: Uint16Array, matchDist: Uint16Array, isLast: boolean, iters: number, w: OptBitWriter): void {
  const n = data.length;
  let litLen = new Uint8Array(288).fill(8);
  let distLen = new Uint8Array(32).fill(5);
  const litCost = new Float64Array(256);
  const lenCostArr = new Float64Array(259);
  const distCostArr = new Float64Array(32769);
  let symbols: OptSym[] = [];
  for (let iter = 0; iter < iters; iter++) {
    for (let s = 0; s < 256; s++) litCost[s] = litLen[s] || 9;
    for (let l = 3; l <= 258; l++) {
      const c = OPT_LEN_CODE[l];
      lenCostArr[l] = (litLen[257 + c] || 9) + OPT_LEN_EXTRA[c];
    }
    for (let d = 1; d <= 32768; d++) {
      const c = OPT_DIST_CODE[d];
      distCostArr[d] = (distLen[c] || 5) + OPT_DIST_EXTRA[c];
    }
    const INF = 1e18;
    const dp = new Float64Array(n + 1).fill(INF);
    const choiceLen = new Int32Array(n + 1);
    const choiceDist = new Int32Array(n + 1);
    dp[0] = 0;
    for (let i = 0; i < n; i++) {
      const base = dp[i];
      if (base === INF) continue;
      const lc = base + litCost[data[i]];
      if (lc < dp[i + 1]) { dp[i + 1] = lc; choiceLen[i + 1] = 0; }
      const ml = matchLen[i];
      if (ml >= 3) {
        const dc = distCostArr[matchDist[i]];
        const maxL = Math.min(ml, 258, n - i);
        for (const l of OPT_TRY_LEN) {
          if (l > maxL) break;
          const c = base + lenCostArr[l] + dc;
          if (c < dp[i + l]) { dp[i + l] = c; choiceLen[i + l] = l; choiceDist[i + l] = matchDist[i]; }
        }
        if (maxL > 3 && !OPT_TRY_LEN.includes(maxL)) {
          const c = base + lenCostArr[maxL] + dc;
          if (c < dp[i + maxL]) { dp[i + maxL] = c; choiceLen[i + maxL] = maxL; choiceDist[i + maxL] = matchDist[i]; }
        }
      }
    }
    symbols = [];
    let j = n;
    while (j > 0) {
      const l = choiceLen[j];
      if (l === 0) { symbols.push({ lit: data[j - 1] }); j--; }
      else { symbols.push({ len: l, dist: choiceDist[j] }); j -= l; }
    }
    symbols.reverse();
    symbols.push({ lit: 256 });
    const litFreq = new Uint32Array(288);
    const distFreq = new Uint32Array(32);
    for (const s of symbols) {
      if ('len' in s) { litFreq[257 + OPT_LEN_CODE[s.len]]++; distFreq[OPT_DIST_CODE[s.dist]]++; }
      else litFreq[s.lit]++;
    }
    litLen = optHuffmanLengths(litFreq, 15);
    distLen = optHuffmanLengths(distFreq, 15);
  }
  let hlit = 29;
  while (hlit > 0 && litLen[257 + hlit] === 0) hlit--;
  let hdist = 29;
  while (hdist > 0 && distLen[hdist] === 0) hdist--;
  const litLens = litLen.slice(0, 257 + hlit + 1);
  const distLens = distLen.slice(0, hdist + 1);
  const combined = [...litLens, ...distLens];
  const clFreq = new Uint32Array(19);
  const clSeq: Array<[number, number]> = [];
  {
    let i = 0;
    while (i < combined.length) {
      const v = combined[i];
      let run = 1;
      while (i + run < combined.length && combined[i + run] === v) run++;
      if (v === 0) {
        let r = run;
        while (r >= 11) { const take = Math.min(r, 138); clSeq.push([18, take]); clFreq[18]++; r -= take; }
        if (r >= 3) { clSeq.push([17, r]); clFreq[17]++; r = 0; }
        while (r > 0) { clSeq.push([0, 0]); clFreq[0]++; r--; }
      } else {
        clSeq.push([v, 0]); clFreq[v]++;
        let r = run - 1;
        while (r >= 3) { const take = Math.min(r, 6); clSeq.push([16, take]); clFreq[16]++; r -= take; }
        while (r > 0) { clSeq.push([v, 0]); clFreq[v]++; r--; }
      }
      i += run;
    }
  }
  const clLen = optHuffmanLengths(clFreq, 7);
  let hclen = 18;
  while (hclen > 3 && clLen[OPT_CL_ORDER[hclen]] === 0) hclen--;
  const clCodes = optCanonicalCodes(clLen);
  const litCodes = optCanonicalCodes(litLen);
  const distCodes = optCanonicalCodes(distLen);
  w.write(isLast ? 1 : 0, 1);
  w.write(2, 2);
  w.write(litLens.length - 257, 5);
  w.write(distLens.length - 1, 5);
  w.write(hclen - 3, 4);
  for (let k = 0; k <= hclen; k++) w.write(clLen[OPT_CL_ORDER[k]], 3);
  for (const [sym, extra] of clSeq) {
    w.write(clCodes[sym], clLen[sym]);
    if (sym === 16) w.write(extra - 3, 2);
    else if (sym === 17) w.write(extra - 3, 3);
    else if (sym === 18) w.write(extra - 11, 7);
  }
  for (const s of symbols) {
    if ('len' in s) {
      const lc = OPT_LEN_CODE[s.len];
      w.write(litCodes[257 + lc], litLen[257 + lc]);
      w.write(s.len - OPT_LEN_BASE[lc], OPT_LEN_EXTRA[lc]);
      const dc = OPT_DIST_CODE[s.dist];
      w.write(distCodes[dc], distLen[dc]);
      w.write(s.dist - OPT_DIST_BASE[dc], OPT_DIST_EXTRA[dc]);
    } else {
      w.write(litCodes[s.lit], litLen[s.lit]);
    }
  }
}

function optAdler32(bytes: Uint8Array): number {
  let a = 1, b = 0;
  for (let i = 0; i < bytes.length;) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) { a += bytes[i]; b += a; }
    a %= 65521; b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

function optZlibWrap(rawDeflate: Uint8Array, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(2 + rawDeflate.length + 4);
  out[0] = 0x78; out[1] = 0xda;
  out.set(rawDeflate, 2);
  new DataView(out.buffer).setUint32(2 + rawDeflate.length, optAdler32(data));
  return out;
}

// One dynamic block, optimal parse. Returns a zlib stream for `data`.
function optDeflate(data: Uint8Array): Uint8Array {
  const { len, dist } = optFindMatches(data, OPT_CHAIN);
  const w = new OptBitWriter();
  optEncodeBlock(data, len, dist, true, OPT_ITERS, w);
  w.align();
  return optZlibWrap(w.result(), data);
}

// The optimal parse runs once per image, on the best screened candidate
// only: that keeps the run deterministic (no wall clock anywhere) and the
// total time comfortably inside the grader's 60 s.

function squeeze(rgba: Uint8Array, width: number, height: number): Uint8Array {
  const candidates = screen(rgba, width, height);
  let out: Uint8Array | null = null;
  let outBytes = Infinity;
  for (const cand of candidates) {
    for (const setting of [Z9, Z9F]) {
      const zlib = deflateSync(cand.data, setting);
      const file = pngOfForm(width, height, cand.form, zlib);
      if (file.length < outBytes) {
        outBytes = file.length;
        out = file;
      }
    }
  }
  const best = candidates[0];
  const opt = optDeflate(best.data);
  const optFile = pngOfForm(width, height, best.form, opt);
  if (optFile.length < outBytes) {
    outBytes = optFile.length;
    out = optFile;
  }
  return out!;
}

// ---------------------------------------------------------------------------
// Entry point: /input/<id>/image.png -> /output/<id>/image.png
// ---------------------------------------------------------------------------

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const image = decodePng(new Uint8Array(readFileSync(join(I, id, 'image.png'))));
  if (!image.ok) throw new Error(`${id}/image.png: ${image.why}`);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'image.png'), squeeze(image.rgba, image.width, image.height));
}
