declare module "bare-path" {
  export function join(...paths: string[]): string;
  export function dirname(path: string): string;
  export function basename(path: string): string;
  export function resolve(...paths: string[]): string;
  export function relative(from: string, to: string): string;
  export function isAbsolute(path: string): boolean;
}

// The IndicTrans pre/post-processor ships as untyped runtime JavaScript under
// `third-party/`. Declare a narrow surface so the TypeScript wrapper can keep
// requiring it without pulling the vendored sources into the build.
declare module "*/indic-processor" {
  export class IndicProcessor {
    preprocessBatch(texts: string[], srcLang: string, dstLang: string): string[];
    postprocessBatch(texts: string[], dstLang: string): string[];
  }
}
