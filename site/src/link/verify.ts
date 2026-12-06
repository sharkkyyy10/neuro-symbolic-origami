// Merchant signatures: Ed25519 via WebCrypto where available, else the pinned @noble/curves.
import { F_SIGNED } from "./codec";

export type Verdict = "valid" | "invalid" | "unsigned" | "no-key";

async function webcrypto(pub: Uint8Array, sig: Uint8Array, msg: Uint8Array): Promise<boolean | null> {
  try {
    const key = await crypto.subtle.importKey("raw", pub as BufferSource, { name: "Ed25519" }, false, [
      "verify",
    ]);
    return await crypto.subtle.verify({ name: "Ed25519" }, key, sig as BufferSource, msg as BufferSource);
  } catch (e) {
    if (e instanceof DOMException && e.name === "NotSupportedError") return null;
    if (e instanceof Error && /Unrecognized|not supported|NotSupported/i.test(e.message)) return null;
    return false;
  }
}

export async function verify(payload: Uint8Array, publicKey: Uint8Array | null): Promise<Verdict> {
  if (payload.length < 66 || !((payload[1] ?? 0) & F_SIGNED)) return "unsigned";
  if (!publicKey) return "no-key";
  if (publicKey.length !== 32) return "invalid";
  const sig = payload.subarray(payload.length - 64);
  const msg = payload.subarray(0, payload.length - 64);
  let ok = await webcrypto(publicKey, sig, msg);
  if (ok === null) {
    const { ed25519 } = await import("@noble/curves/ed25519.js");
    try {
      ok = ed25519.verify(sig, msg, publicKey);
    } catch {
      ok = false;
    }
  }
  return ok ? "valid" : "invalid";
}
