# The participant service: a device, its sessions, and the person looking at them

The part of the requirement that does not exist at all today.
A student brings a laptop, contributes compute for a few hours, closes it, comes back on Thursday,
and expects to see what they did and to rejoin what they were part of.

Written 2026-09-07.
Status: **built** (D24, D26, D31, D36), following `ELASTIC_PARTICIPATION.md` and `../research/EXTERNAL_REVIEW_2026-09-07.md`.
`DECISIONS.md` remains the authority.

---

## 1. What exists, and what the gap actually is

The orchestrator serves 86 routes across 5 credential roles (anyone, joining, device, person, owner) and a full operator dashboard.
It has an auth layer with five credential kinds (anyone, joining, device, person, owner as defined in `tests/integration/test_route_owners.py`).
It has a credit ledger that meters verified work per `node_id` and durable `device_id`.

Session and identity persistence answer every participant question:

| question a participant would ask | answerable today |
|---|---|
| is this the same laptop as last Tuesday? | **yes** - Ed25519 device key persists in `$DSCP_HOME/identity.json` (D24) |
| what did I contribute, ever? | **yes** - credits are recorded against durable `device_id` across sessions |
| when was I attached, and for how long? | **yes** - `sessions` table records attach, detach, and duration |
| which jobs did my machine work on? | **yes** - `session_jobs` groups jobs by session |
| how do I join? | **yes** - one-click join link or QR code via coordinator join page (D36) |

`node_id` is the whole of identity, and it is a string somebody typed.
Two machines can claim the same one; the same machine can claim two.
That is fine for a three-machine pool run by one person and it is not a product.

---

## 2. Identity: the key is the identity, the fingerprint is a hint

**Decided scope: device-only. No accounts, no SSO, no `User` table.**
A person is, for now, whoever holds the device. That is enough to answer every question in the
table above, and it postpones the question that has a real institutional cost.

### The three layers, in order of authority

1. **An Ed25519 keypair, generated on the device at first run, private half never leaving it.**
   This is the identity. `device_id` is `blake2b(public_key)`, 16 bytes, hex.
   Everything - credits, sessions, history - hangs off it.
2. **A hardware fingerprint**, computed at enrolment and recorded *beside* the key.
   It is metadata: it lets an operator see that two device records are probably one laptop, and it
   is the input to Sybil-resistance heuristics. It is never the thing that authorises anything.
3. **`node_id`**, which stays exactly what it is - a human-readable label for the fleet view.
   It becomes a display name, not a credential.

**Why this ordering and not the other one.**
A fingerprint is a claim a machine makes about itself, and anything a worker computes, a worker can
fabricate. A private key held in the OS keystore is the only part of the scheme the identified
thing cannot forge. The external review proposed the fingerprint as primary with a fuzzy 70%
component match promoting a partial match to the same record - which is a way to inherit a stranger's
credit balance by matching three attributes out of five. With the key primary, the laptop that
changed its GPU still holds the key that proves who it is, and the fuzzy match has nothing to do.

### What the fingerprint hashes

```
DSCP-HWID-V1
os:<linux|windows|macos>
machine_id:<*>       linux /etc/machine-id, windows MachineGuid, macos IOPlatformUUID
chassis_uuid:<*>     SMBIOS product UUID where readable without root
gpu_uuid:<*>         NVML GPU UUID
cpu:<model>/<cores>
```

MAC addresses are deliberately excluded: they change with a dock or a new network card, and on
several platforms they are randomised per network, so they make the identity brittle in exchange
for nothing.

**The privacy constraint is a design constraint.** The fingerprint is a stable cross-context
identifier for a student's personal machine. It must be stored as a hash, never displayed to
anyone but the device's own holder and an operator, and never sent anywhere but this orchestrator.
That belongs in the enrolment UI as plain text a student reads before they click, not in a policy
document nobody opens.

### Resuming across a network change

A laptop that wakes on a different subnet keeps its identity because its key has not changed:

```
POST /devices/challenge   { device_id }        -> { nonce, expires_in }
POST /devices/resume      { device_id, signature over "DSCP-RESUME-V1:<nonce>:<device_id>" }
                                               -> { worker_token, active_assignment | null }
```

Single-use nonce, short TTL, refused on reuse. This replaces the current situation, where a worker
that restarts re-registers with the enrolment secret and is issued a fresh token with no way to
tell it apart from a new machine.

### Pairing a device to a browser

The best idea in the external review, and it is what makes any of this usable by a student:

1. The student opens the portal and clicks **Connect a machine**.
2. The worker, on first run, prints a short code: `GPU-7X2K`.
3. The student types the code into the portal.
4. The orchestrator binds that device to the browser's session, and from then on the portal shows
   that device's history.

The code is short-lived, single-use, and rate-limited. It carries no authority of its own: it only
associates a device that has already enrolled with a browser that is already looking.

---

## 3. The data model

SQLite, in the orchestrator's existing database. One coordinator, per the decision already taken.
Four tables, and the two that matter are `devices` and `sessions`.

```sql
CREATE TABLE devices (
    device_id     TEXT PRIMARY KEY,    -- blake2b(pubkey), hex
    public_key    BLOB NOT NULL,       -- ed25519, 32 bytes
    fingerprint   TEXT NOT NULL,       -- blake2b of the canonical HWID block
    node_id       TEXT NOT NULL,       -- display label, may change
    display_name  TEXT,                -- "Alice's laptop", set from the portal
    tier          TEXT NOT NULL,
    gpu_name      TEXT,
    vram_total_mb INTEGER,
    first_seen    REAL NOT NULL,
    last_seen     REAL NOT NULL
);

CREATE TABLE sessions (
    session_id    TEXT PRIMARY KEY,
    device_id     TEXT NOT NULL REFERENCES devices(device_id),
    started_at    REAL NOT NULL,
    ended_at      REAL,                -- NULL while attached
    end_reason    TEXT,                -- detached | yielded | timed_out | evicted | shutdown
    peak_vram_mb  INTEGER,
    steps         INTEGER NOT NULL DEFAULT 0,
    tokens        INTEGER NOT NULL DEFAULT 0,
    credits       REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE session_jobs (              -- a session can span jobs, a job spans sessions
    session_id    TEXT NOT NULL REFERENCES sessions(session_id),
    job_id        TEXT NOT NULL,
    group_id      INTEGER NOT NULL,
    joined_at     REAL NOT NULL,
    left_at       REAL,
    PRIMARY KEY (session_id, job_id, group_id)
);

CREATE TABLE pairings (                  -- short-lived, swept
    code          TEXT PRIMARY KEY,
    device_id     TEXT NOT NULL REFERENCES devices(device_id),
    created_at    REAL NOT NULL,
    claimed_at    REAL
);
```

`credit_entries` already exists and is keyed by `node_id`; it gains a `device_id` column so
history can be grouped by the thing that is durable rather than by the label.

**A session is the unit the requirement actually names.** "I was here from 10 to 3" is a session.
"I left on day 2 and came back on day 4" is two sessions on one device across one job. Every
number a participant sees is an aggregate over sessions, which is why this table is the one that
has to be right.

---

## 4. New routes

Additive. Nothing existing changes shape.

| method | path | purpose | auth |
|---|---|---|---|
| POST | `/api/v1/devices/enrol` | first contact: public key + fingerprint + capabilities, returns `device_id` and a worker token | enrolment secret |
| POST | `/api/v1/devices/challenge` | issue a single-use nonce | open, rate-limited |
| POST | `/api/v1/devices/resume` | prove the key, get a token and any live assignment | signature |
| POST | `/api/v1/devices/{id}/pair` | mint a pairing code | worker token |
| POST | `/api/v1/pair/claim` | a browser redeems `GPU-7X2K` | open, rate-limited |
| GET | `/api/v1/devices` | fleet, but keyed by device rather than by `node_id` | open |
| GET | `/api/v1/devices/{id}` | one device: hardware, current session, lifetime totals | open |
| GET | `/api/v1/devices/{id}/sessions` | paged session history | open |
| GET | `/api/v1/devices/{id}/credits` | earned, verified, spent, by session | open |
| GET | `/api/v1/jobs/{id}/participants` | which devices are in this job now, and which were | open |

`GET /workers` stays exactly as it is. The operator view keeps working; the participant view is a
second projection of the same facts.

---

## 5. The web application

### What it is for, and who is looking

Two audiences with almost no overlap, and the mistake would be one interface for both:

- **A participant** wants to know: is my machine working, what has it done, is it costing me
  anything, and how do I stop. They look for thirty seconds at a time, often on a phone, and they
  are not going to read a manual.
- **An operator** wants the console that already exists: the fleet, the plan, the ledger, the
  dispatcher. That is the current dashboard and it is good. It stays.

So: **two surfaces, one design language, one codebase.**

### The design language already exists and is worth keeping

The dashboard is not a generic template and should not be replaced by one. It has a considered
system in `dashboard/app/globals.css`: a full dark palette plus a separately authored light palette
selected by `data-theme`, IBM Plex Mono for UI and data, Space Grotesk for display, an eight-colour
categorical scale for stages, and two signature motifs - the **span bar** and the two-part
**gauge**.

The span bar is the reason this is worth extending rather than restarting. It already means "who
holds which layers"; it means, unchanged, "which windows this group leased", "which hours this
device was attached", and "which share of a job's work each device did". The lease ledger and the
session table both produce exactly the data that motif consumes.

What the participant surface adds to it:

- **A light-first default for the participant routes.** The console is dark because it is watched
  for hours in a lab. A student opening a link on a phone in daylight gets the light palette, which
  is already authored and currently reachable only by a toggle. The toggle stays and the preference
  is remembered.
- **One number per screen, large.** A participant screen answers one question. Everything else is
  supporting detail, and the type scale should say so.
- **State, never a spinner.** Attached, idle, yielded, hibernating, disconnected. Each has a colour
  already defined (`--good`, `--warn`, `--hot`, `--crit`, `--ink-muted`) and each needs a sentence
  of plain English, not a status code. "Paused: you are on battery" beats `YIELDED`.
- **Motion only where it carries meaning.** A step landing, a session opening or closing, a group
  joining. `--ease-out-quint` is defined and used; nothing decorative.

### Information architecture

```
/                      the console (operator)          existing, unchanged
  /fleet  /jobs  /ledger                               existing, unchanged

/join                  connect a machine               new: install, pair, consent
/me                    this browser's paired devices   new: the participant home
  /me/device?id=                                     one machine: live state, sessions, totals
  /me/sessions/[id]                                    one session: what it did, minute by minute
/runs                  what the pool is training       new: public, read-only, no identity
  /runs/view?job=                                        one run: progress, participants, topology
```

`/runs` is deliberately public and identity-free. It is the page a lecturer puts on a projector,
and the page that makes somebody want to join.

### The screens that carry the requirement

**`/join`** - three steps on one page, no account. Download the installer, run it, type the code
you see. Beside it, in plain text: what the fingerprint records, that it never leaves this
orchestrator, and how to remove the device. This is the consent surface and it should read like one.

**`/me/device?id=`** - the answer to "what did my laptop do".
Live state at the top with one large number (credits earned, or steps contributed).
Then a **session timeline**: a horizontal band per day, filled where the device was attached,
which is the span bar again with time on the axis. Then a table of sessions, newest first, each
with duration, job, steps, tokens, credits, and why it ended.

**`/runs/view?job=`** - the run as a living thing.
Loss curve (Recharts is already here). Progress against target steps, and next to it, honestly,
**progress against wall-clock at the current duty cycle**, because a run that has 40 hours of
compute left has two weeks of calendar left and hiding that helps nobody.
A participants strip showing every device that has contributed, present ones lit, absent ones dimmed
with "last seen Tuesday".
A topology view: groups as columns, stages as cells, the outer-sync barrier as the thing they meet
at. `React Flow` is what the external review proposed for this; the existing grid plus the
categorical stage colours may well be enough, and that is a decision to take with a real
three-group run on screen rather than in advance.

**Hibernation has to be visible.** When the pool empties, the run does not fail and the UI must not
imply it did. `/runs/view?job=` says: *"Hibernating since 17:04. 4,180 steps done, 12,000 to go.
Resumes when a machine attaches."* That single sentence is most of the reassurance the whole
feature exists to provide.

### What is built (2026-09-07)

`/runs` and `/runs/view?job=` exist. They need no identity and no new endpoint, so they were
buildable ahead of everything else in this document, and they are the half of the surface that
makes somebody want to join.

The motif is the **run rule**: the whole run drawn end to end, filled to where it has got, with a
hairline tick at every outer sync and a warm notch where it picked itself up after losing a
machine. It is deliberately not a progress bar. A progress bar says "nearly there"; this says
"here is the whole distance, here is where we are, and here is every time the pool changed
underneath it", which is the honest shape of a run on this pool.

Two things were found by building it rather than by specifying it:

- **The API could not say how long a run is meant to be.** `stages[].steps` carries the number and
  only once a trainer has reported it, so a planned job had no denominator and the rule drew itself
  full. `steps` is now on the job payload.
- **The shell was unusable below about 700 px**, where the operator rail took half the viewport.
  The console assumed a lab monitor; this surface is opened on a phone in a corridor. The rail is
  now a desktop column with a strip for narrow screens.

Session timeline, attendance, and participant pages under `/me` and `/join` were built following the landing of device identity and session tracking.

### Technical choices

Keep: Next.js 16 App Router, React 19 (14 and 18 until 2026-10-14), Tailwind 3 with tokens in CSS custom properties, SWR,
Recharts, `lucide-react`, the standalone Docker output, the `/api/daemon` rewrite proxy.

Add, and only these:

- **Server components for anything static or paged** (session lists, run history). The current
  dashboard is `"use client"` throughout because every view is live; a history page is not, and
  paying for hydration on it is a waste.
- **SSE for live state**, replacing polling on the participant surface. Nine SWR polls between 2 and
  8 seconds is defensible for one operator on a LAN; it is not defensible for twenty phones, and the
  orchestrator is a 7 GB laptop. One `GET /events` stream per client, `text/event-stream`, from
  FastAPI. This stays in Python: the external review's Rust gateway is a third language for a load
  nobody has measured.
- **A small component layer**, hand-built on the existing tokens. Not shadcn: it would bring
  Radix, `class-variance-authority` and a second styling idiom into a codebase that has one
  coherent one already, and would make the result look like every other dashboard.

Rejected, with reasons, so they are not re-proposed: a Rust Axum SSE gateway (unmeasured load, third
language), Prisma and a relational service database (contradicts one-coordinator-and-SQLite),
accounts and SSO (out of the chosen scope; additive later).

### Accessibility and quality bar

This is a real product for real students, so the bar is the same as any other:
keyboard reachable in full, visible focus, contrast checked in **both** palettes, live regions
announcing state changes rather than only colouring them, no meaning carried by colour alone
(the health chips need a shape or a word as well), respects `prefers-reduced-motion`, and readable
at 320 px because it will be opened on a phone in a corridor.

---

## 6. What this does not answer

- **Whether a person is ever a first-class entity.** Device-only is the chosen scope. The moment
  two students share a laptop, or one student has three, the model needs a person. The schema above
  is shaped so that a `people` table and a nullable `owner_id` on `devices` is additive.
- **Whether the portal is reachable from outside the campus network.** Everything above assumes the
  private network the requirement describes. Exposing it is D8's relay question.
- **What happens to a device's credits when it is deleted.** Deleting the record deletes the
  history; anonymising it keeps the pool's totals honest. Not decided.
