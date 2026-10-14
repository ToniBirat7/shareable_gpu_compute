# Security

## Reporting a problem

Use GitHub's private reporting on this repository: **Security**, then **Report a vulnerability**.
Please do not open a public issue for something that lets one machine read, alter or impersonate another.
Say which version (`dscp-worker status` prints it), what you did, and what happened.
You will get an answer, and a fix is released as a new signed version; there are no patches to old ones.

Only the latest release is supported.
Every machine in a pool runs one version, so the fix for a pool is upgrading all of it.

## What this is built for

**One premise.** A department, a lab, an office: machines on a network run by somebody, lending GPUs to each other.
It is not built to be reached from the internet, and nothing here should be read as saying it can be.
Put the coordinator's port behind the premise's own network, not on a public address.

**The people in the pool are mostly trusted, and the software does not rely on that more than it must.**
The sections below say what is checked and what is taken on trust.

## What is checked

- **Who may join.**
  A machine joins with an invitation its pool's owner made, which expires and fixes whether it is a contributor or an anchor, or with the pool's shared secret on a fleet an administrator set up.
  With neither set, a coordinator started from the binary is never open: it makes its own secrets on first start.
  One started by hand with no secret is open, says so at startup, and reports it at `/health`.
- **Which machine is which.**
  Each machine holds an Ed25519 key, and its identity is the hash of the public half.
  It proves the key by signing a single-use nonce.
  The token it is given is bound to its name, so a token taken from one machine cannot act as another.
- **Which pool is which.**
  A pool has a key too.
  A joining machine has whoever answers sign a nonce and checks the key against the id in its invitation, at joining and at every start.
- **Who may run and stop jobs.**
  Submitting, cancelling, evicting and downloading a result need the operator token.
  The web page gets it from a link whose fragment a browser sends to no server.
- **Between two stages of a job.**
  Both ends prove a value derived from the job before a tensor is read, in both directions.
  Frames carry a checksum, and tensors are never unpickled.
- **What gets installed.**
  Releases are signed with Ed25519.
  `install.sh` and `upgrade` verify the signature over the checksums and the checksum of the binary before anything is replaced, and the public key is in the installer and in the binary.
  A machine on another version than its pool's replaces itself with the release its coordinator holds (since 2026-10-08), under the same check: a coordinator can choose which signed release, not supply an unsigned one.
- **What a contributor's machine is asked to do.**
  It runs the trainer that ships inside the signed binary, on model weights and data the coordinator names.
  It does not run code a job submits.
- **Who may call each route.**
  Every route the coordinator serves is in one table with the credential it takes: none, a joining machine's, a machine's token, a person's key, or the owner's token (`tests/integration/test_route_owners.py`).
  A route added without a row fails the tests, and so does one answered to nobody or to the wrong kind of credential.
- **What it is built from.**
  `scripts/ops/audit.sh`, run by `verify.sh`, checks the Python, Rust and desktop npm trees against the public advisory databases and fails on any advisory.
  Two are passed with their reason written beside them (`worker/.cargo/audit.toml`): both in the DNS resolver, in code this program does not reach.
- **What reads a stranger's bytes.**
  The frame reader, the tensor manifest, a JSON frame, the probe's hello and the join link are each given thousands of damaged inputs on every run of the tests (`tests/unit/test_wire_fuzz.py`, and two tests in `worker/src/`).
  Each must answer with a value or with its own refusal, and never read more than its bound.
  Those inputs are seeded mutations of valid ones, which found two ways a peer's frame could end a stage with a traceback.
  Since 2026-10-08 the Python readers (the frame, a JSON frame, the hello, a sealed frame and the join link) are also given to a coverage-guided fuzzer on every run of `verify.sh` (`scripts/ops/fuzz.py`, 15 s a target).
  The Rust readers (a join link, a pool's proof and word, the probe's hello, a weights file, a certificate, a request to a machine standing to coordinate) have the same since 2026-10-14, run by hand because it needs a nightly toolchain (`scripts/ops/fuzz_rust.sh`).
  Neither shows there is no third.

- **What a machine says to its pool.**
  A coordinator started from the binary answers on a second port over TLS, with a certificate that is the pool's own key signed by itself.
  A machine that joined holds the pool's id, which is the hash of that key, and accepts that key and no other: no authority, no name to match, nothing to click through (`worker/src/pin.rs`).
  A join link names the port, so the invitation in it, the machine's token and everything it then fetches or reports go sealed; a machine that joined before moves over the first time it sees the pool say so, and does not go back to the clear.

- **What two machines say to each other during a job.**
  Stages prove to each other at connect that they hold the job's token, without sending it, and each offers a key made for that connection.
  Every frame after that is sealed with ChaCha20-Poly1305 under what the two keys make: an activation, a gradient, a label or a decoded token cannot be read from the network, and one that is changed, replayed, dropped or moved does not open and ends the link.
  The keys are thrown away with the connection, so learning a job's token afterwards does not open a recording of it.
  The weights that groups on one switch exchange directly are sealed the same way, in numbered pieces, under a key made from the token for that one file.
  The page shows a link that is not sealed, and the machine says why (`links-unsealed`).

## What is not

- **A link is sealed only when both ends can.**
  A runtime built before 2026-10-05 has no cipher. The worker adds it at its next start without rebuilding the runtime; a machine that cannot fetch it still takes work, its links are in the clear, and the job's page says `not encrypted` beside each of them.
  Nobody in the path can cause that: each end's offer is under its proof, and a greeting with the offer taken out fails.
  A pool with no secret (`dscp coordinator` always has one; a hand-run orchestrator may not) has no token, so no greeting and no seal.
- **A file between two groups is sealed with a key of its own** (since 2026-10-08).
  Each end offers an X25519 key for that file, the receiver's answer is proved by the job's token, and the file is sealed under what the two make, so somebody who records it and later learns the token cannot open it.
- **What a machine sends the coordinator at an outer sync is as private as the control plane**: sealed where the pool has a sealed port, plain where it has not.
- **The desktop app reads a sealed pool sealed** (since 2026-10-08), on the key its agent pinned, or the pool's when no agent runs, with the worker's own check (`worker/src/pin.rs`, compiled into the app).
- **The web page is not sealed.**
  A browser cannot check a certificate against a pool's id, so the page is served over plain HTTP, and the owner's token typed into it crosses the network as it is.
  The page says so in its header (`not encrypted`) when it was reached across a network.
  Use the page from the coordinator's own machine, or give the coordinator a certificate for it (`reference/DEPLOYMENT.md`, *The page over HTTPS*), when the network is not one you trust.
  With one, the page is also served over HTTPS on the port two above the coordinator's, the header says `encrypted`, and `dscp coordinator link` prints the address a browser accepts.
  A join code typed with `--at` is exchanged for its link in the clear as well; a link is not.
- **Every machine of a pool holds a copy of the pool's state.**
  That is what lets one of them stand in for a coordinator that is gone, and it means a machine you let in can read what the coordinator's database holds: the machines and their public keys, every job and its settings, what a generating job produced, the ledger, and the digests of people's keys (not the keys).
  It also holds the weights of every unfinished job as of its last outer close, and the point each resumes from.
  It does not hold join codes, the pool's private key, the enrolment secret or the owner's token.
  A machine that could stand in also holds the pool's signed word that it may, good for seven days. Refusing a machine stops it being given another; the one it holds runs out by itself. With it, and with nobody else's ballot, a person at that machine can take over a pool whose coordinator has stopped answering (`dscp coordinator takeover`). Its own agent follows it; no other machine does without a majority of the roster the pool signed, so what a machine you refused can do in those seven days is coordinate itself.
  While a pool's coordinator is silent, a machine that could stand in answers on the pool's port in the clear, to anyone, with what it would coordinate with and how many ballots it holds. It takes a ballot only under the key of a machine in the roster the pool signed, and each machine gives one a term, so a machine on the network that is not in the pool can ask and cannot vote. A machine in the pool can refuse to vote, or vote for itself; it cannot vote twice.
  The machine that made the pool takes it back with `dscp coordinator reclaim`. The stand-in hands over its database only to a request signed by the pool's key in the last two minutes, sealed so that only that machine can read it.
  A machine elected this way starts coordinating without anyone at it saying so. That is the point, and it means the machines you let in as ones that could stand in are the machines that can come to coordinate your pool while you are away.
- **Reading is open.**
  Anyone who can reach the coordinator can read which machines are in the pool, the jobs and their progress, what a generating job produced, and the credit ledger, with no credential.
  The web page reads these before anybody signs in. Only changing something, fetching weights or data, and talking to a served model need one.
- **The dashboard's build tool has open advisories.**
  Every Next.js 14 release has advisories that only a new major clears. They concern a Next server; a pool serves the static export from the coordinator's own port, which has none. Somebody running `next dev` or `next start` on a shared network is exposed to them.
- **Activations can leak training data.**
  A machine holding a stage sees the activations that cross it, and text can be partly reconstructed from them.
  This is why the first version is for public training data, and why a job can be restricted to anchors (D12).
  Do not train on private data across machines you would not show that data to.
- **A member can waste the pool's time.**
  One machine may make 6000 requests of the API in a minute (`DSCP_MACHINE_RPM`; 0 is no limit) and is answered `429` past that, so a loop on one machine does not starve the others.
  That is a ceiling on asking, not on what is asked for: nothing limits the jobs a machine's owner may run, or the disk a corpus takes.
  Spot checks catch a machine that reports work it did not do, after the fact and not always.
- **A refusal holds against a key, not a person.**
  `dscp coordinator refuse <machine>` puts a machine out and refuses its key and its name from then on (evicting alone only revokes a token, and the key buys another).
  A refused person who makes a new key and still holds an invitation that has not run out, or the shared secret, joins as a machine nobody has seen.
  Invitations expire for this reason; change the secret if they knew it.
- **The shared secret, where it is used, is one secret.**
  A machine that leaves with it can rejoin until it is changed.
  Invitations exist so that people are not handed it.
- **Keys are files.**
  A machine's key, the pool's key and the coordinator's secrets are files with mode 0600, not entries in an operating system keystore.
  Anything running as that user can read them.
- **The coordinator is trusted by everyone.**
  It names the weights, the data and the peers.
  Whoever controls it controls what every contributor's GPU runs within the trainer's limits, and sees every result.
  It also says which version the pool runs, so it can move a machine to an older signed release, with whatever that release did not yet fix; on a pool that is not sealed, so can whoever sits between them.
- **A built corpus is trusted as far as the machine that built it.**
  One machine tokenises a job's dataset and the others train on that file.
  The digest sent with it shows the transfer was whole, not that the builder tokenised what the job named.
  This is the trust already placed in a machine that contributes a gradient to an average.
  A job restricted to anchors (D12) can still be handed a corpus that a contributor built for an earlier job on the same dataset.

## What is recorded about a contributing machine

Its GPU and CPU model, a one-way hash of a few system identifiers, when it was attached and which jobs it worked on.
No MAC or network addresses in the fingerprint, no files, no names, no accounts.
Nothing is sent anywhere but the pool's own coordinator: there is no telemetry.

The details, and the reasons, are in [`docs/reference/API.md`](docs/reference/API.md) (*Authentication*), [`docs/DECISIONS.md`](docs/DECISIONS.md) (D12, D24, D36) and [`docs/reference/DEPLOYMENT.md`](docs/reference/DEPLOYMENT.md) (*Signing*).
