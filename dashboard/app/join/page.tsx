"use client";

/** Connect a machine: three steps and one honest paragraph.
 *
 *  This is the only page in the product a student sees before they have decided
 *  anything, so it is the only place the consent text can go. It says what is
 *  recorded **and what is not**, in the second person, above the button rather
 *  than behind a link - a policy document nobody opens is not consent, it is
 *  paperwork about consent.
 *
 *  The code carries no authority. Claiming one associates this browser with a
 *  device that has **already enrolled**; it grants no ability to act as that
 *  machine, and the worker token remains the only thing that can heartbeat or
 *  upload. That is why this page can be open and why the failure of a wrong
 *  code is uninteresting.
 *
 *  **It is also where a join link lands** (D36). An invitation is a link to
 *  this page with everything a machine needs in its fragment, so that opening
 *  it on a machine with nothing installed says what to do: install, then hand
 *  the same link to `dscp join`. The fragment never leaves the browser.
 */

import { useRouter } from "next/navigation";
import { useCallback, useEffect, useState } from "react";

import { Card, Page } from "@/components/ui";
import { rememberDevice, V1 } from "@/lib/orchestrator";

// The alphabet the orchestrator generates from, minus everything that is read
// wrongly off a terminal: 0/O and 1/I/L. Repeated here rather than fetched
// because it is a keystroke filter, and a filter that needed a round trip would
// be a filter that does not run while somebody is typing.
const ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789";

const INSTALL =
  "curl -fsSL https://raw.githubusercontent.com/ToniBirat7/" +
  "shareable_gpu_compute/master/scripts/install.sh | sh";

function Command({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <div className="mt-2 flex items-start gap-2">
      {/* Wrapped, not scrolled. A command with its middle off the edge of a
          box is one somebody copies half of, and this is the first thing
          they do. */}
      <code
        className="min-w-0 flex-1 whitespace-pre-wrap break-all rounded-[var(--radius-tile)]
                   border border-[var(--line)] bg-[var(--surface-2)] px-2.5 py-2
                   text-[11.5px] leading-relaxed text-[var(--ink-2)]"
      >
        {text}
      </code>
      <button
        type="button"
        className="btn btn-ghost shrink-0"
        onClick={() => {
          void navigator.clipboard?.writeText(text);
          setCopied(true);
          window.setTimeout(() => setCopied(false), 1600);
        }}
      >
        {copied ? "Copied" : "Copy"}
      </button>
    </div>
  );
}

function Step({ n, title, children }: { n: number; title: string; children: React.ReactNode }) {
  return (
    <li className="flex gap-3.5">
      <span
        className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-full
                   border border-[var(--line-strong)] text-[11px] font-semibold text-[var(--ink-2)]"
        aria-hidden
      >
        {n}
      </span>
      <div className="min-w-0 flex-1">
        <h3 className="text-[13.5px] font-semibold text-[var(--ink)]">{title}</h3>
        <div className="mt-1.5 text-[12.5px] leading-relaxed text-[var(--ink-2)]">{children}</div>
      </div>
    </li>
  );
}

export default function Join() {
  const router = useRouter();
  const [code, setCode] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  // The whole address, when this page was opened from a join link.
  const [invited, setInvited] = useState("");
  const [pool, setPool] = useState("");

  // Uppercased and filtered as it is typed, so `gpu7x2k` off a screen becomes
  // the code somebody meant. The orchestrator normalises too - this is for the
  // person, not for the parser.
  const onType = (raw: string) => {
    const body = raw
      .toUpperCase()
      .replace(/^GPU-?/, "")
      .split("")
      .filter((c) => ALPHABET.includes(c))
      .slice(0, 4)
      .join("");
    setCode(body);
    setError("");
  };

  const claim = useCallback(async (body: string) => {
    setBusy(true);
    setError("");
    try {
      const r = await fetch(`${V1}/pair/claim`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ code: `GPU-${body}` }),
      });
      if (!r.ok) {
        // One message for expired, already claimed and never existed, because
        // the orchestrator gives one answer for all three on purpose: telling
        // them apart tells a guesser which half of a guess was right.
        setError(
          r.status === 429
            ? "Too many tries. Wait a minute and go again."
            : "That code is not usable. Codes last five minutes and work once - the worker will print a fresh one.",
        );
        return;
      }
      const got = (await r.json()) as { device_id: string };
      rememberDevice(got.device_id);
      router.push("/me");
    } catch {
      setError("The coordinator did not answer. Is it running?");
    } finally {
      setBusy(false);
    }
  }, [router]);

  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    if (code.length !== 4 || busy) return;
    void claim(code);
  };

  // `/join?code=GPU-7X2K` is what the desktop app opens (D31): the person has
  // already chosen to connect this browser by clicking there, so the code is
  // claimed rather than left for them to retype. Read after mount, as `/me`
  // reads localStorage, so the page renders the same on the server.
  useEffect(() => {
    const given = new URLSearchParams(window.location.search).get("code");
    if (!given) return;
    const body = given.toUpperCase().replace(/^GPU-?/, "");
    if (body.length === 4 && body.split("").every((c) => ALPHABET.includes(c))) {
      setCode(body);
      void claim(body);
    }
  }, [claim]);

  // Read after mount, like the code above. The fragment is the invitation:
  // it stays in this browser and is shown back as the command to run.
  useEffect(() => {
    if (!window.location.hash.startsWith("#dscp1,")) return;
    setInvited(window.location.href);
    fetch(`${V1}/pool`)
      .then((r) => (r.ok ? r.json() : null))
      .then((p: { name?: string } | null) => setPool(p?.name ?? ""))
      .catch(() => {});
  }, []);

  return (
    <Page
      eyebrow={invited ? "You have been invited" : "Connect a machine"}
      title={invited && pool ? `Lend your GPU to ${pool}` : "Lend your GPU to the department"}
      lede="Your machine trains a share of a model while you are not using it, and stops the moment you need it back. Nothing here asks for an account."
    >
      <div className="grid gap-5 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)]">
        {invited ? (
        <Card title="Three steps" delay={40}>
          <ol className="flex flex-col gap-5">
            <Step n={1} title="Install the program">
              <p>Paste this into a terminal. It checks the download&rsquo;s signature before it installs anything.</p>
              <Command text={INSTALL} />
            </Step>
            <Step n={2} title="Join with the link you opened">
              <p>
                It finds the pool, checks it is the one this link names, and gives your machine a
                key of its own. There is no address to type and nothing secret is kept.
              </p>
              <Command text={`dscp join ${invited}`} />
              {/* The desktop app registers `dscp://`, and fills its Join card with
                  what follows; the person still presses Join there. */}
              <p className="text-[11.5px] leading-relaxed text-[var(--ink-muted)]">
                Installed the desktop app instead?{" "}
                <a href={`dscp://join/${invited.split("#")[1] ?? ""}`}
                   className="focusable font-semibold text-[var(--ink-2)] underline decoration-[var(--line)] underline-offset-2 hover:text-[var(--ink)]">
                  Open this invitation in it
                </a>.
              </p>
            </Step>
            <Step n={3} title="Let it work when you are not">
              <p>
                Start it now with <span className="font-semibold text-[var(--ink)]">dscp agent</span>,
                or have it start whenever you log in:
              </p>
              <Command text="dscp service install" />
            </Step>
          </ol>
        </Card>
        ) : (
        <Card title="Three steps" delay={40}>
          <ol className="flex flex-col gap-5">
            <Step n={1} title="Install the worker">
              <p>Paste this into a terminal. It checks the download&rsquo;s signature before it installs anything.</p>
              <Command text={INSTALL} />
            </Step>

            <Step n={2} title="Read the code it prints">
              <p>
                On its first run the worker prints a short code like{" "}
                <span className="font-semibold text-[var(--ink)]">GPU-7X2K</span>. It lasts five
                minutes and works once.
              </p>
            </Step>

            <Step n={3} title="Type it here">
              <form onSubmit={submit} className="mt-1">
                <label htmlFor="code" className="overline">
                  Pairing code
                </label>
                <div className="mt-2 flex flex-wrap items-center gap-2">
                  <div className="flex items-center gap-1.5">
                    <span className="text-[15px] font-semibold text-[var(--ink-3)]">GPU-</span>
                    <input
                      id="code"
                      value={code}
                      onChange={(e) => onType(e.target.value)}
                      autoComplete="off"
                      autoCapitalize="characters"
                      spellCheck={false}
                      inputMode="text"
                      placeholder="7X2K"
                      aria-describedby={error ? "code-error" : undefined}
                      aria-invalid={!!error}
                      className="w-[7.5ch] rounded-[var(--radius-tile)] border border-[var(--line-strong)]
                                 bg-[var(--surface-2)] px-2.5 py-2 text-[17px] font-semibold
                                 tracking-[0.18em] text-[var(--ink)] outline-none
                                 placeholder:font-normal placeholder:text-[var(--ink-muted)]
                                 focus-visible:border-[var(--signal)]"
                    />
                  </div>
                  <button type="submit" className="btn btn-primary" disabled={code.length !== 4 || busy}>
                    {busy ? "Connecting..." : "Connect"}
                  </button>
                </div>
                {error && (
                  <p id="code-error" role="alert" className="mt-2.5 text-[12px] leading-relaxed text-[var(--crit)]">
                    {error}
                  </p>
                )}
              </form>
            </Step>
          </ol>
        </Card>
        )}

        {/* Above the button, in the second person, and not behind a link. */}
        <Card title="What this records about your machine" delay={90}>
          <div className="flex flex-col gap-3 text-[12.5px] leading-relaxed text-[var(--ink-2)]">
            <p>
              Your machine makes a key the first time it runs, and keeps the private half. That key
              is how the coordinator knows it is the same laptop tomorrow - not your name, and not
              an account.
            </p>
            <div>
              <div className="overline">Recorded</div>
              <ul className="mt-1.5 flex list-disc flex-col gap-1 pl-4">
                <li>Your GPU model, its memory, and your CPU model and core count.</li>
                <li>
                  A <span className="text-[var(--ink)]">one-way hash</span> of a few system
                  identifiers, so an operator can tell two records apart.
                </li>
                <li>When your machine was attached, and which runs it worked on.</li>
              </ul>
            </div>
            <div>
              <div className="overline">Not recorded</div>
              <ul className="mt-1.5 flex list-disc flex-col gap-1 pl-4">
                <li>No network or MAC addresses.</li>
                <li>No files, no browsing, nothing else running on your machine.</li>
                <li>No name, no email, no account.</li>
              </ul>
            </div>
            <p>
              The hash stays on this department&rsquo;s coordinator and is sent nowhere else. You
              can stop at any time by quitting the worker; anything it had finished still counts.
            </p>
          </div>
        </Card>
      </div>
    </Page>
  );
}
