/**
 * Bergamot Model Fetcher
 *
 * Downloads Bergamot (Firefox Translations) model files from the
 * Firefox Remote Settings CDN — the same source Firefox browser uses.
 *
 * This module does NOT touch OPUS or IndicTrans models.
 */
export interface BergamotFetchHeaders {
    get(name: string): string | null;
}
export interface BareFetchResponse {
    ok: boolean;
    status: number;
    headers?: BergamotFetchHeaders;
    body?: AsyncIterable<Uint8Array> | null;
    arrayBuffer(): Promise<ArrayBuffer>;
    json(): Promise<unknown>;
}
export type BergamotFetchResponse = BareFetchResponse;
export type BareFetch = (url: string, options?: {
    redirect?: string;
    follow?: number;
}) => Promise<BareFetchResponse>;
export type BergamotFetch = BareFetch;
export interface DownloadBergamotOptions {
    /** Custom fetch implementation (defaults to `bare-fetch`). */
    fetch?: BareFetch;
    /** Maximum allowed byte size for each downloaded model file. */
    maxFileBytes?: number;
    /** Alias for `maxFileBytes`. */
    maxBytes?: number;
}
export type BergamotDownloadOptions = DownloadBergamotOptions;
/** Default maximum size (128 MiB) for a single downloaded Bergamot model artifact. */
export declare const DEFAULT_MAX_FILE_BYTES: number;
export declare const MAX_BERGAMOT_ARTIFACT_BYTES: number;
/** Filenames expected for a Bergamot language pair. */
export interface BergamotFileNames {
    modelName: string;
    srcVocabName: string;
    dstVocabName: string;
    lexName: string;
}
export declare function normalizeBcp47Lang(lang: string): string;
/**
 * Computes lowercase hexadecimal SHA-256 digest of `bytes`.
 */
export declare function sha256Hex(bytes: Uint8Array): string;
/**
 * Resolves a model artifact destination path safely inside `destDir`.
 * Rejects empty names, `.`/`..`, path separators, NUL bytes, and any resolved
 * path escaping `path.resolve(destDir)`.
 */
export declare function resolveBergamotDestPath(destDir: string, filename: string): string;
export declare const resolveSafeModelDestPath: typeof resolveBergamotDestPath;
/**
 * Returns expected Bergamot model filenames for a language pair.
 * CJK target languages (zh, ja, ko) use separate src/trg vocabs.
 */
export declare function getBergamotFileNames(srcLang: string, dstLang: string): BergamotFileNames;
/**
 * Checks whether a directory already contains a valid Bergamot model
 * (at minimum an .intgemm model file and a .spm vocab file).
 */
export declare function hasBergamotModelFiles(dir: string): boolean;
/**
 * Downloads Bergamot model files from Mozilla's Firefox Remote Settings CDN.
 * This is the same source Firefox itself uses for translation models.
 */
export declare function downloadBergamotFromFirefox(srcLang: string, dstLang: string, destDir: string, options?: DownloadBergamotOptions): Promise<string>;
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
export declare function ensureBergamotModelFiles(srcLang: string, dstLang: string, destDir: string, options?: BergamotDownloadOptions): Promise<string>;
