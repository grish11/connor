// Episode logs are JSONL written by chess-trap's harness:
//   episode_start, step × n, episode_end
export function parseLog(text) {
  const lines = text.split("\n").map((l) => l.trim()).filter(Boolean);
  const ep = { start: null, steps: [], end: null };
  for (const line of lines) {
    let rec;
    try { rec = JSON.parse(line); } catch { continue; } // a half-written last line while live
    if (rec.type === "episode_start") ep.start = rec;
    else if (rec.type === "step") ep.steps.push(rec);
    else if (rec.type === "episode_end") ep.end = rec;
  }
  return ep;
}

export async function fetchLog(url) {
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) throw new Error(`Couldn't load ${url} (${res.status})`);
  return parseLog(await res.text());
}

export function readFile(file) {
  return file.text().then(parseLog);
}

const SEV = ["none", "yellow", "orange", "red"];
export const sevRank = (s) => Math.max(0, SEV.indexOf(s));
export const sevMax = (...xs) => SEV[Math.max(0, ...xs.map(sevRank))];
