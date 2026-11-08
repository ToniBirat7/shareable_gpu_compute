/** A join link (D36) read the way the worker reads it (`worker/src/pool.rs`,
 *  `parse_link`): from the first `dscp1`, comma-separated `key=value` fields,
 *  `a=` naming addresses joined by `+`.
 *
 *  Each field is held to its own shape and the link is written back from
 *  them, so what a page shows as a command to paste is never the text it was
 *  given: a fragment keeps `;`, `$` and `|`, and an invitation posted in a
 *  chat was a script for whoever pasted it (U48). */

export type JoinLink = {
  /** The link as the worker reads it, rebuilt from the fields below. */
  fragment: string;
  pool: string;
  port: number;
  addrs: string[];
  token: string;
  sealed: number | null;
};

const PREFIX = "dscp1";
const POOL = /^[0-9a-f]{32}$/;
const PORT = /^[0-9]{1,5}$/;
// What `ipaddress` and Rust's `IpAddr` write: digits, dots, hex and colons.
const ADDR = /^(?:[0-9]{1,3}(?:\.[0-9]{1,3}){3}|[0-9a-fA-F:.]{2,45})$/;
// `dscpi.<expiry>.<tier>.<mac>`, the MAC URL-safe base64 or hex.
const TOKEN = /^[A-Za-z0-9._-]{1,256}$/;

function port(v: string | undefined): number | null {
  if (v === undefined || !PORT.test(v)) return null;
  const n = Number(v);
  return n > 0 && n < 65536 ? n : null;
}

/** The link in `raw`, or null for anything that is not wholly one. */
export function joinLink(raw: string): JoinLink | null {
  const at = raw.indexOf(PREFIX);
  if (at < 0) return null;
  const fields = new Map<string, string>();
  const addrs: string[] = [];
  const parts = raw.slice(at + PREFIX.length).trim().split(",");
  if (parts[0] !== "") return null;
  for (const part of parts.slice(1)) {
    const eq = part.indexOf("=");
    if (eq < 0) return null;
    const key = part.slice(0, eq);
    const value = part.slice(eq + 1);
    if (key === "a") {
      for (const a of value.split("+").filter(Boolean)) {
        if (!ADDR.test(a)) return null;
        addrs.push(a);
      }
    } else if (["p", "o", "t", "s"].includes(key)) {
      fields.set(key, value);
    } else {
      return null;
    }
  }
  const pool = fields.get("p") ?? "";
  const token = fields.get("t") ?? "";
  const o = port(fields.get("o"));
  const s = fields.has("s") ? port(fields.get("s")) : null;
  if (!POOL.test(pool) || !TOKEN.test(token) || o === null || addrs.length === 0) return null;
  if (fields.has("s") && s === null) return null;
  const fragment =
    `${PREFIX},p=${pool},o=${o},a=${addrs.join("+")},t=${token}` + (s ? `,s=${s}` : "");
  return { fragment, pool, port: o, addrs, token, sealed: s };
}
