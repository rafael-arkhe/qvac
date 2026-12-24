/**
 * Bergamot Model Fetcher
 *
 * Downloads Bergamot (Firefox Translations) model files from the
 * Firefox Remote Settings CDN — the same source Firefox browser uses.
 *
 * This module does NOT touch OPUS or IndicTrans models.
 */

/* eslint-disable @typescript-eslint/no-require-imports -- Bare modules expose CommonJS export shapes. */
import fs = require("bare-fs");
import path = require("bare-path");
/* eslint-enable @typescript-eslint/no-require-imports */

// ============================================================================
// Firefox Remote Settings CDN
// ============================================================================

const FIREFOX_RECORDS_URL =
  "https://firefox.settings.services.mozilla.com/v1/buckets/main/collections/translations-models/records";
const FIREFOX_ATTACHMENT_BASE =
  "https://firefox-settings-attachments.cdn.mozilla.net";
const MODULE_NOT_FOUND_CODE = "MODULE_NOT_FOUND";
const MISSING_MODULE_PATTERN =
  /^(?:MODULE_NOT_FOUND:\s*)?Cannot find (?:module|package) ['"]([^'"]+)['"]/;

function missingModuleSpecifier(error: Error): string | undefined {
  return MISSING_MODULE_PATTERN.exec(error.message)?.[1];
}

function isMissingModuleError(error: unknown, moduleName: string): boolean {
  return (
    error instanceof Error &&
    "code" in error &&
    error.code === MODULE_NOT_FOUND_CODE &&
    missingModuleSpecifier(error) === moduleName
  );
}

interface FirefoxAttachment {
  location?: string;
  filename?: string;
  hash?: string;
  size?: number;
}

interface FirefoxRecord {
  fromLang?: string;
  toLang?: string;
  name?: string;
  attachment?: FirefoxAttachment;
}

// Minimal surface of `bare-fetch` used here. The shipped bare-fetch typings
// omit the `redirect`/`follow` options this module relies on, so we describe
// only what we call and resolve the module lazily via require().
export interface BergamotFetchHeaders {
  get(name: string): string | null;
}

export interface BergamotFetchResponse {
  ok: boolean;
  status: number;
  headers?: BergamotFetchHeaders;
  body?: AsyncIterable<Uint8Array> | null;
  arrayBuffer(): Promise<ArrayBuffer>;
  json(): Promise<unknown>;
}

export type BergamotFetch = (
  url: string,
  options?: { redirect?: string; follow?: number },
) => Promise<BergamotFetchResponse>;

export interface BergamotDownloadOptions {
  /** Custom fetch implementation (defaults to `bare-fetch`). */
  fetch?: BergamotFetch;
  /** Maximum allowed byte size for each downloaded model file. */
  maxFileBytes?: number;
}

/** Default maximum size (128 MiB) for a single downloaded Bergamot model artifact. */
export const DEFAULT_MAX_FILE_BYTES = 128 * 1024 * 1024;

function loadBareFetch(): BergamotFetch {
  try {
    const loadModule: (id: string) => unknown = require;
    return loadModule("bare-fetch") as BergamotFetch;
  } catch (error) {
    if (!isMissingModuleError(error, "bare-fetch")) throw error;
    throw new Error(
      "Install bare-fetch to download Bergamot translation models",
      { cause: error },
    );
  }
}

/** Filenames expected for a Bergamot language pair. */
export interface BergamotFileNames {
  modelName: string;
  srcVocabName: string;
  dstVocabName: string;
  lexName: string;
}

// ============================================================================
// Helpers
// ============================================================================

// Firefox Remote Settings uses BCP 47 language tags (`zh-Hans`) while QVAC
// and Mozilla's `firefox-translations-models` repo use ISO 639-1 short codes
// (`zh`). Without normalization, the record filter below silently fails for
// Chinese pairs: the only mismatch in the current catalog. Keep the mapping
// narrow — add entries only when a concrete Firefox record requires it.
const BCP47_LANG_ALIASES: Record<string, string> = Object.freeze({
  zh: "zh-Hans",
});

export function normalizeBcp47Lang(lang: string): string {
  return BCP47_LANG_ALIASES[lang] || lang;
}

/**
 * Returns expected Bergamot model filenames for a language pair.
 * CJK target languages (zh, ja, ko) use separate src/trg vocabs.
 */
export function getBergamotFileNames(
  srcLang: string,
  dstLang: string,
): BergamotFileNames {
  const pair = `${srcLang}${dstLang}`;
  const cjk = ["zh", "ja", "ko"];
  const separateVocab =
    cjk.includes(dstLang) ||
    (cjk.includes(srcLang) && dstLang === "en" && srcLang !== "en");

  return {
    modelName: `model.${pair}.intgemm.alphas.bin`,
    srcVocabName: separateVocab ? `srcvocab.${pair}.spm` : `vocab.${pair}.spm`,
    dstVocabName: separateVocab ? `trgvocab.${pair}.spm` : `vocab.${pair}.spm`,
    lexName: `lex.50.50.${pair}.s2t.bin`,
  };
}

/**
 * Checks whether a directory already contains a valid Bergamot model
 * (at minimum an .intgemm model file and a .spm vocab file).
 */
export function hasBergamotModelFiles(dir: string): boolean {
  try {
    const files = fs.readdirSync(dir);
    return (
      files.some((f) => f.includes(".intgemm")) &&
      files.some((f) => f.endsWith(".spm"))
    );
  } catch {
    return false;
  }
}

// ============================================================================
// Download via Firefox Remote Settings CDN
// ============================================================================

// Minimum plausible size (bytes) for a completed Bergamot artifact.
// Real files are 800KB+ (vocab) to 30MB+ (intgemm). Anything under 1KB is
// either a stub or a truncated/failed download and should be re-fetched.
const MIN_VALID_FILE_BYTES = 1024;

/**
 * Returns true if `destPath` already exists as a non-trivially-sized file.
 * Used to skip re-downloads across invocations (per pivot sub-test) and
 * across duplicate records within a single invocation (Firefox's records
 * collection has production + dev variants sharing the same filename).
 */
function _isDownloadedFile(destPath: string): boolean {
  try {
    const stat = fs.statSync(destPath);
    return stat.isFile() && stat.size >= MIN_VALID_FILE_BYTES;
  } catch {
    return false;
  }
}

const SHA256_HEX_PATTERN = /^[0-9a-f]{64}$/i;

const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
  0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
  0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
  0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
  0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
  0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
  0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
  0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
  0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

/**
 * Resolves a downloaded artifact filename inside `destDir`, rejecting path
 * traversal, path separators, absolute paths, and null bytes.
 */
export function resolveBergamotDestPath(
  destDir: string,
  filename: string,
): string {
  if (
    !filename ||
    filename === "." ||
    filename === ".." ||
    filename.includes("\0") ||
    filename.includes("/") ||
    filename.includes("\\") ||
    path.basename(filename) !== filename
  ) {
    throw new Error(`Unsafe Bergamot artifact filename: ${filename}`);
  }

  const resolvedDir = path.resolve(destDir);
  const resolvedDest = path.resolve(resolvedDir, filename);
  const rel = path.relative(resolvedDir, resolvedDest);
  if (
    !rel ||
    rel === "." ||
    rel === ".." ||
    rel.startsWith("..") ||
    path.isAbsolute(rel) ||
    rel.includes("/") ||
    rel.includes("\\")
  ) {
    throw new Error(
      `Path traversal detected for Bergamot artifact filename: ${filename}`,
    );
  }
  return resolvedDest;
}

function buildAttachmentUrl(location: string): string {
  if (
    !location ||
    location.includes("\0") ||
    location.includes("\\") ||
    location.startsWith("/") ||
    location.includes("://")
  ) {
    throw new Error(`Unsafe Firefox attachment location: ${location}`);
  }

  const segments = location.split("/");
  if (segments.some((seg) => seg === "" || seg === "." || seg === "..")) {
    throw new Error(`Unsafe Firefox attachment location: ${location}`);
  }

  return `${FIREFOX_ATTACHMENT_BASE}/${location}`;
}

function parseExpectedSha256(
  hash: string | undefined,
  filename: string,
): string {
  const normalized = typeof hash === "string" ? hash.trim().toLowerCase() : "";
  if (!SHA256_HEX_PATTERN.test(normalized)) {
    throw new Error(
      `Missing or invalid SHA-256 hash for Bergamot artifact: ${filename}`,
    );
  }
  return normalized;
}

function resolveMaxFileBytes(maxFileBytes: number | undefined): number {
  if (maxFileBytes === undefined) return DEFAULT_MAX_FILE_BYTES;
  if (!Number.isSafeInteger(maxFileBytes) || maxFileBytes <= 0) {
    throw new RangeError("maxFileBytes must be a positive safe integer");
  }
  return maxFileBytes;
}

/**
 * Computes lowercase hexadecimal SHA-256 digest of `bytes`.
 */
export function sha256Hex(bytes: Uint8Array): string {
  const bitLength = bytes.length * 8;
  const padded = new Uint8Array(((bytes.length + 9 + 63) >> 6) << 6);
  padded.set(bytes);
  padded[bytes.length] = 0x80;
  const view = new DataView(padded.buffer);
  view.setUint32(padded.length - 8, Math.floor(bitLength / 0x100000000));
  view.setUint32(padded.length - 4, bitLength >>> 0);

  const hash = new Uint32Array([
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c,
    0x1f83d9ab, 0x5be0cd19,
  ]);
  const w = new Uint32Array(64);
  const rotr = (x: number, n: number): number => (x >>> n) | (x << (32 - n));

  for (let offset = 0; offset < padded.length; offset += 64) {
    for (let i = 0; i < 16; i++) w[i] = view.getUint32(offset + i * 4);
    for (let i = 16; i < 64; i++) {
      const s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >>> 3);
      const s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >>> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    let [a, b, c, d, e, f, g, h] = hash;
    for (let i = 0; i < 64; i++) {
      const t1 =
        (h +
          (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) +
          ((e & f) ^ (~e & g)) +
          SHA256_K[i] +
          w[i]) |
        0;
      const t2 =
        ((rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) +
          ((a & b) ^ (a & c) ^ (b & c))) |
        0;
      h = g;
      g = f;
      f = e;
      e = (d + t1) | 0;
      d = c;
      c = b;
      b = a;
      a = (t1 + t2) | 0;
    }
    hash[0] += a;
    hash[1] += b;
    hash[2] += c;
    hash[3] += d;
    hash[4] += e;
    hash[5] += f;
    hash[6] += g;
    hash[7] += h;
  }

  return Array.from(hash, (word) => word.toString(16).padStart(8, "0")).join(
    "",
  );
}

function _isVerifiedDownloadedFile(
  destPath: string,
  expectedHash: string,
  maxFileBytes: number,
  expectedSize?: number,
): boolean {
  if (!_isDownloadedFile(destPath)) return false;
  try {
    const stat = fs.statSync(destPath);
    if (stat.size > maxFileBytes) return false;
    if (expectedSize !== undefined && stat.size !== expectedSize) return false;
    const raw = fs.readFileSync(destPath);
    const bytes = typeof raw === "string" ? Buffer.from(raw) : raw;
    return sha256Hex(bytes) === expectedHash;
  } catch {
    return false;
  }
}

async function readResponseBytesWithLimit(
  response: BergamotFetchResponse,
  maxFileBytes: number,
  url: string,
): Promise<Buffer> {
  const rawContentLength = response.headers?.get("content-length");
  if (rawContentLength !== null && rawContentLength !== undefined) {
    const trimmed = rawContentLength.trim();
    if (/^\d+$/.test(trimmed)) {
      const declaredLength = Number(trimmed);
      if (declaredLength > maxFileBytes) {
        throw new Error(
          `Download from ${url} exceeds maxFileBytes limit (${declaredLength} > ${maxFileBytes})`,
        );
      }
    }
  }

  if (response.body && Symbol.asyncIterator in response.body) {
    const chunks: Buffer[] = [];
    let totalBytes = 0;
    for await (const chunk of response.body) {
      const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
      totalBytes += buf.byteLength;
      if (totalBytes > maxFileBytes) {
        throw new Error(
          `Download from ${url} exceeds maxFileBytes limit (${totalBytes} > ${maxFileBytes})`,
        );
      }
      chunks.push(buf);
    }
    return Buffer.concat(chunks, totalBytes);
  }

  const buffer = await response.arrayBuffer();
  if (buffer.byteLength > maxFileBytes) {
    throw new Error(
      `Download from ${url} exceeds maxFileBytes limit (${buffer.byteLength} > ${maxFileBytes})`,
    );
  }
  return Buffer.from(buffer);
}

/**
 * Downloads a single file from a URL to a local path.
 * Follows redirects via bare-fetch, enforces `maxFileBytes`, and verifies SHA-256
 * before writing to disk.
 */
async function downloadFile(
  url: string,
  destPath: string,
  fetchFn: BergamotFetch,
  expectedHash: string,
  maxFileBytes: number,
  expectedSize?: number,
): Promise<number> {
  if (expectedSize !== undefined) {
    if (!Number.isSafeInteger(expectedSize) || expectedSize < 0) {
      throw new Error(`Invalid attachment size for ${url}: ${expectedSize}`);
    }
    if (expectedSize > maxFileBytes) {
      throw new Error(
        `Attachment ${url} exceeds maxFileBytes limit (${expectedSize} > ${maxFileBytes})`,
      );
    }
  }

  if (
    _isVerifiedDownloadedFile(destPath, expectedHash, maxFileBytes, expectedSize)
  ) {
    return fs.statSync(destPath).size;
  }

  const response = await fetchFn(url, { redirect: "follow", follow: 5 });
  if (!response.ok) {
    throw new Error(`HTTP ${response.status} downloading ${url}`);
  }
  const bytes = await readResponseBytesWithLimit(response, maxFileBytes, url);
  if (expectedSize !== undefined && bytes.byteLength !== expectedSize) {
    throw new Error(
      `Size mismatch downloading ${url}: expected ${expectedSize} bytes, got ${bytes.byteLength}`,
    );
  }

  const actualHash = sha256Hex(bytes);
  if (actualHash !== expectedHash) {
    throw new Error(
      `SHA-256 mismatch downloading ${url}: expected ${expectedHash}, got ${actualHash}`,
    );
  }

  fs.writeFileSync(destPath, bytes);
  return bytes.byteLength;
}

/**
 * Downloads Bergamot model files from Mozilla's Firefox Remote Settings CDN.
 * This is the same source Firefox itself uses for translation models.
 */
export async function downloadBergamotFromFirefox(
  srcLang: string,
  dstLang: string,
  destDir: string,
  options?: BergamotDownloadOptions,
): Promise<string> {
  const maxFileBytes = resolveMaxFileBytes(options?.maxFileBytes);
  const fetch = options?.fetch ?? loadBareFetch();

  console.log(
    `[bergamot-fetcher] Downloading ${srcLang}-${dstLang} from Firefox Remote Settings CDN...`,
  );

  const res = await fetch(FIREFOX_RECORDS_URL);
  if (!res.ok)
    throw new Error(`Failed to fetch Firefox model records: HTTP ${res.status}`);
  const body = (await res.json()) as { data?: FirefoxRecord[] };
  const records = body.data || [];

  const fromLangMatch = normalizeBcp47Lang(srcLang);
  const toLangMatch = normalizeBcp47Lang(dstLang);

  const pairRecords = records.filter(
    (r) =>
      r.fromLang === fromLangMatch && r.toLang === toLangMatch && r.attachment,
  );

  if (pairRecords.length === 0) {
    throw new Error(
      `No Firefox Translations model found for ${srcLang}-${dstLang}. ` +
        "Check https://github.com/mozilla/firefox-translations-models for supported pairs.",
    );
  }

  fs.mkdirSync(destDir, { recursive: true });

  // Firefox's translations-models collection exposes multiple variants per
  // language pair (production + dev/beta), several of which share the same
  // `filename`. Without dedup we'd download (and overwrite) the same file
  // 2–3× per invocation — a real case observed on Samsung Device Farm: a
  // `runPivotBergamot` test spent 20 min redundantly re-fetching ~30MB
  // .intgemm variants and timed out. Process one filename per invocation,
  // taking the first matching record.
  const seenFilenames = new Set<string>();
  for (const record of pairRecords) {
    const att = record.attachment;
    if (!att || !att.location) continue;

    const filename = record.name || att.filename || path.basename(att.location);
    if (seenFilenames.has(filename)) continue;
    seenFilenames.add(filename);

    const dest = resolveBergamotDestPath(destDir, filename);
    const url = buildAttachmentUrl(att.location);
    const expectedHash = parseExpectedSha256(att.hash, filename);

    if (_isVerifiedDownloadedFile(dest, expectedHash, maxFileBytes, att.size)) {
      const existingMB = fs.statSync(dest).size / 1024 / 1024;
      console.log(
        `[bergamot-fetcher]   ✓ ${filename} (${existingMB.toFixed(1)}MB, cached)`,
      );
      continue;
    }

    console.log(`[bergamot-fetcher]   Downloading ${filename}...`);
    const bytes = await downloadFile(
      url,
      dest,
      fetch,
      expectedHash,
      maxFileBytes,
      att.size,
    );
    console.log(
      `[bergamot-fetcher]   ✓ ${filename} (${(bytes / 1024 / 1024).toFixed(1)}MB)`,
    );
  }

  if (!hasBergamotModelFiles(destDir)) {
    throw new Error(
      "Firefox CDN download incomplete — missing model or vocab files",
    );
  }

  console.log(`[bergamot-fetcher] Firefox CDN download complete → ${destDir}`);
  return destDir;
}

// ============================================================================
// Public API
// ============================================================================

/**
 * Ensures Bergamot model files are present in destDir for a given language pair.
 *
 *   1. If model files already exist in destDir → returns immediately
 *   2. Downloads from Firefox Remote Settings CDN
 *
 * @param srcLang  Source language code (e.g. 'en')
 * @param dstLang  Target language code (e.g. 'it')
 * @param destDir  Directory to store model files
 * @returns Resolved path to the model directory
 */
export async function ensureBergamotModelFiles(
  srcLang: string,
  dstLang: string,
  destDir: string,
  options?: BergamotDownloadOptions,
): Promise<string> {
  if (hasBergamotModelFiles(destDir)) {
    console.log(`[bergamot-fetcher] Model already available at ${destDir}`);
    return destDir;
  }

  return await downloadBergamotFromFirefox(srcLang, dstLang, destDir, options);
}
