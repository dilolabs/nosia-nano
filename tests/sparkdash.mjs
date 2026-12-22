// Optional integration test. Imports the collector alone, never the running dashboard.
// Run on an otherwise idle loopback server: this test generates two short completions.
import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const root = process.env.SPARKDASH_DIR;
assert(root, "Set SPARKDASH_DIR to a trusted sparkDash checkout with dependencies installed");
const { LlmProbe } = await import(pathToFileURL(resolve(root, "server/collectors/LlmProbe.js")));
const api = new URL(process.env.NANO_BASE_URL || "http://127.0.0.1:8888/v1");
assert.equal(api.hostname, "127.0.0.1");
assert.equal(api.protocol, "http:");
const port = Number(api.port);
assert(port > 0);
const file = process.env.NANO_API_KEY_FILE;
const key = file ? (await readFile(file, "utf8")).trim() : "";
const headers = key ? { Authorization: `Bearer ${key}` } : {};
const probe = new LlmProbe({ isLocal: true, llmApiKeys: { [port]: key } }, port);
const salt = randomUUID();

async function scrape() {
  const res = await fetch(`${api.origin}/metrics`, { headers, redirect: "error" });
  assert.equal(res.status, 200);
  assert.match(res.headers.get("content-type"), /^text\/plain; version=0\.0\.4/);
  const text = await res.text();
  assert(!text.includes(salt) && (!key || !text.includes(key)));
  return text;
}

if (key) {
  for (const route of ["metrics", "version"]) {
    const res = await fetch(`${api.origin}/${route}`, { redirect: "error" });
    assert.equal(res.status, 401);
    await res.body.cancel();
  }
}
const baseline = await scrape();
const before = await probe.probe();
assert(before.available);
assert.match(before.engineVersion, /^Nosia Nano /);
assert.equal(await scrape(), baseline, "discovery must not change counters");
const body = JSON.stringify({
  prompt: "Describe the shore and the tides in a short paragraph.",
  max_tokens: 32, temperature: 0, ignore_eos: true, cache_salt: salt,
});
let length;
for (const replay of [false, true]) {
  const res = await fetch(`${api.origin}/v1/completions`, {
    method: "POST", headers: { ...headers, "Content-Type": "application/json" },
    body, redirect: "error", signal: AbortSignal.timeout(60000),
  });
  assert.equal(res.status, 200);
  const { usage } = await res.json();
  length = usage.prompt_tokens;
  assert(length > 0);
  assert.equal(usage.prompt_tokens_details.cached_tokens, replay ? length : 0);
  assert.equal(usage.completion_tokens, 32);
}
const after = await probe.probe();
assert.equal(after.totalOutputTokens - before.totalOutputTokens, 64);
assert.equal(after.totalPromptTokens - before.totalPromptTokens, length * 2);
assert.equal(after.totalCachedTokens - before.totalCachedTokens, length);
assert.equal(after.ttftCountTotal - before.ttftCountTotal, 2);
assert.equal(after.latencyCountTotal - before.latencyCountTotal, 2);
assert.equal(after.requestsRunning, 0);
assert.equal(after.requestsWaiting, 0);
assert(after.kvCacheTokens > 0 && after.kvCacheUsage > 0);
assert(after.generationTps > 0 && after.uncachedPrefillTps > 0 && after.cachedPrefillTps > 0);
assert(after.mtpDraftedTotal >= after.mtpAcceptedTotal);
assert(after.ttftP95Seconds != null && after.itlP95Seconds != null && after.e2eP95Seconds != null);
await scrape();
console.log("sparkDash:", after.engineVersion, {
  context: after.contextLength, kvTokens: after.kvCacheTokens,
  generated: 64, reused: length, mtpAcceptance: after.mtpAcceptanceRate,
});
