// The DOM of a page after its scripts have run, from a headless Chromium
// driven over the DevTools protocol. No dependency: Node's own WebSocket.
//
//   node tests/integration/dom.mjs <chromium> <profile> <url> [<text>] [<ms>] [<width>] [<expr>] [<script>]
//
// Prints the DOM as soon as <text> is in it, else after <ms> (20000) with
// whatever it holds. <text> may be several lines, each of which must be there:
// a page fills from several requests, and waiting for one of them and then
// asserting on another is a race. With <width>, the page is laid out in a
// window that wide (a phone, say); with <expr>, what is printed is that
// expression's value, as JSON, instead of the DOM, which is how a layout is
// measured; a promise is awaited. <script> is a file run in the page first,
// such as a rule engine the expression then calls. `chromium --dump-dom --virtual-time-budget` cannot do this for a
// page that keeps an event stream open: virtual time does not advance while a
// request is pending, and that one never ends.
import { spawn } from "node:child_process";
import { existsSync, readFileSync, rmSync } from "node:fs";
import { join } from "node:path";

const [browser, profile, url, text = "", ms = "20000", width = "", expr = "", script = ""] = process.argv.slice(2);
const sleep = (t) => new Promise((r) => setTimeout(r, t));
const deadline = Date.now() + Number(ms);
const wanted = text.split("\n").filter(Boolean);

// Where Chromium writes the port it chose; a stale one from the last run in
// this profile would name a browser that is gone.
const portFile = join(profile, "DevToolsActivePort");
rmSync(portFile, { force: true });
const chrome = spawn(
  browser,
  // No component updates or background fetches: a page test needs neither,
  // and each launch left a url_fetcher folder in TMPDIR, 900 a run of the file.
  ["--headless", "--disable-gpu", "--no-first-run", "--disable-component-update",
   "--disable-background-networking", `--user-data-dir=${profile}`, "--remote-debugging-port=0", "about:blank"],
  { stdio: "ignore" },
);
const exited = new Promise((r) => chrome.on("exit", r));
// Exits once the browser has: killed and left at once, it never removed the
// url_fetcher folder it keeps in TMPDIR.
const done = async (code) => {
  chrome.kill("SIGTERM");
  await Promise.race([exited, sleep(5000)]);
  process.exit(code);
};

let port = "";
for (let i = 0; !port; i++) {
  if (existsSync(portFile)) port = readFileSync(portFile, "utf8").split("\n")[0];
  else if (i > 300) done(2);
  else await sleep(100);
}
const page = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find((t) => t.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener("open", r, { once: true }));
let next = 0;
const waiting = new Map();
ws.addEventListener("message", (e) => {
  const m = JSON.parse(e.data);
  waiting.get(m.id)?.(m.result);
  waiting.delete(m.id);
});
const send = (method, params = {}) =>
  new Promise((r) => {
    waiting.set(++next, r);
    ws.send(JSON.stringify({ id: next, method, params }));
  });

if (width) {
  await send("Emulation.setDeviceMetricsOverride", { width: Number(width), height: 860, deviceScaleFactor: 1, mobile: false });
}
await send("Page.navigate", { url });
let dom = "";
for (;;) {
  await sleep(250);
  const got = await send("Runtime.evaluate", { expression: "document.documentElement.outerHTML", returnByValue: true });
  dom = got?.result?.value ?? "";
  if ((wanted.length && wanted.every((w) => dom.includes(w))) || Date.now() > deadline) break;
}
if (script) await send("Runtime.evaluate", { expression: readFileSync(script, "utf8") });
if (expr) {
  const got = await send("Runtime.evaluate", {
    expression: `Promise.resolve(${expr}).then((v) => JSON.stringify(v))`, returnByValue: true, awaitPromise: true,
  });
  dom = got?.result?.value ?? "null";
}
process.stdout.write(dom);
// Closed rather than killed, so that what the page stored is on disk.
const { webSocketDebuggerUrl } = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
const root = new WebSocket(webSocketDebuggerUrl);
await new Promise((r) => root.addEventListener("open", r, { once: true }));
root.send(JSON.stringify({ id: 1, method: "Browser.close" }));
await Promise.race([exited, sleep(10000)]);
done(0);
