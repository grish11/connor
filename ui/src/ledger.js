// Append-only, hash-chained record of every decision. Each entry's hash covers
// the previous hash, so editing any entry breaks every hash after it.
const GENESIS = "0".repeat(64);

async function sha256(text) {
  const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

const body = (e) => JSON.stringify({ seq: e.seq, at: e.at, source: e.source, event: e.event, data: e.data, prev: e.prev });

export class Ledger {
  constructor() { this.entries = []; }

  get head() { return this.entries.at(-1)?.hash ?? GENESIS; }

  async append(source, event, data = {}) {
    const entry = { seq: this.entries.length, at: new Date().toISOString(), source, event, data, prev: this.head };
    entry.hash = await sha256(body(entry));
    this.entries.push(entry);
    return entry;
  }

  // Returns the index of the first broken entry, or -1 if the chain is intact.
  async verify() {
    let prev = GENESIS;
    for (const [i, e] of this.entries.entries()) {
      if (e.prev !== prev || (await sha256(body(e))) !== e.hash) return i;
      prev = e.hash;
    }
    return -1;
  }

  clear() { this.entries = []; }

  toJSON() { return { genesis: GENESIS, entries: this.entries }; }
}
