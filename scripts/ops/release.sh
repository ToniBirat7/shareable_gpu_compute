#!/usr/bin/env bash
# Build the release artefacts students actually download.
#
#   ./scripts/ops/release.sh              # build into dist/
#   ./scripts/ops/release.sh v0.1.0       # build, then print the publish command
#   ./scripts/ops/release.sh keygen       # create the pool's release-signing key
#   DSCP_RELEASE_RUN=<id> ./scripts/ops/release.sh v0.1.0
#                                         # with every other platform, from a
#                                         # release-build run of this commit
#
# Publishing is deliberately not automated. It is the one step here that is
# visible to other people, and it should be a decision someone makes rather than
# something a build script did.
#
# ── why the checksum is not the security control ─────────────────────────────
#
# SHA256SUMS is served from the same GitHub release as the binary. Whoever can
# replace one can replace the other, so on its own it detects a truncated
# download and nothing else. That is worth having and is not authentication.
#
# The signature is. `SHA256SUMS.sig` is an Ed25519 signature over SHA256SUMS,
# and the public key is compiled into `dscp-worker` (so it can verify its own
# upgrades with no network trust at all) and embedded in `install.sh` (so the
# first install has something to check against before any binary exists).
#
# This is Syncthing's pattern, and it is here rather than a paid code-signing
# certificate because the paid options do not solve this problem: Microsoft
# stated in 2024 that an EV certificate no longer bypasses SmartScreen, and
# SmartScreen reputation needs hundreds of clean installs from a wide audience,
# which a few-hundred-machine department rollout will never organically reach.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

VERSION="${1:-}"
DIST="dist"
TARGET="x86_64-unknown-linux-gnu"
ASSET="dscp-worker-x86_64-unknown-linux"

# The private half never enters the repository. Default is outside the checkout
# on purpose: a key inside a working tree gets committed eventually.
SIGNING_KEY="${DSCP_SIGNING_KEY:-$HOME/.dscp-signing/release.key}"
PUB_PEM="scripts/release-key.pub"     # committed; public, and meant to be
PUB_HEX="worker/release-key.hex"      # the same key, as the 32 raw bytes Rust embeds
PUB_SIG="worker/release-key.selftest.sig"   # proof the two halves are a pair

# Signed at keygen and checked by `cargo test`. The public key and the private
# key can drift apart in exactly one way that nothing else catches - somebody
# rotates the key on the build machine and does not commit the public half - and
# the first symptom is every student's `upgrade` rejecting every release. A
# signature over a fixed string, committed beside the key, turns that into a
# failing test on the machine that caused it.
SELFTEST_STRING="dscp release key self-test"

# ── keygen ───────────────────────────────────────────────────────────────────
# Writes the public half to all three places that need it in one go, because the
# failure mode of keeping them in sync by hand is a binary that rejects every
# signature the build machine produces, discovered by a student.
if [ "$VERSION" = "keygen" ]; then
  if [ -f "$SIGNING_KEY" ]; then
    echo "refusing to overwrite $SIGNING_KEY" >&2
    echo "Every binary already shipped verifies against this key alone. Move it" >&2
    echo "aside deliberately if you really mean to rotate." >&2
    exit 1
  fi
  mkdir -p "$(dirname "$SIGNING_KEY")"
  chmod 700 "$(dirname "$SIGNING_KEY")"
  ( umask 077 && openssl genpkey -algorithm ed25519 -out "$SIGNING_KEY" )
  openssl pkey -in "$SIGNING_KEY" -pubout -out "$PUB_PEM"
  # An Ed25519 SubjectPublicKeyInfo is 44 DER bytes: a 12-byte prefix then the
  # key. `tail -c 32` is the whole extraction.
  openssl pkey -in "$SIGNING_KEY" -pubout -outform DER | tail -c 32 \
    | od -An -tx1 | tr -d ' \n' > "$PUB_HEX"
  printf '\n' >> "$PUB_HEX"
  # Via a file, not a pipe: `-rawin` has to know the length up front and
  # reports a pipe as "unable to determine file size for oneshot operation".
  selftest_tmp=$(mktemp)
  printf '%s\n' "$SELFTEST_STRING" > "$selftest_tmp"
  openssl pkeyutl -sign -inkey "$SIGNING_KEY" -rawin -in "$selftest_tmp" -out "$PUB_SIG"
  rm -f "$selftest_tmp"
  python3 scripts/ops/embed_key.py "$PUB_PEM" scripts/install.sh
  echo "==> key created"
  echo "    private  $SIGNING_KEY   (back this up; it is not recoverable)"
  echo "    public   $PUB_PEM, $PUB_HEX, and inline in scripts/install.sh"
  echo
  echo "Commit the three public copies. Losing the private half does not break"
  echo "anything already installed - it means no future release can be signed by"
  echo "the key those installs trust, so every machine needs reinstalling by hand."
  exit 0
fi

# Statically linked, on purpose. A dynamically linked binary built here needs
# the glibc it was built against, and this machine has 2.44, which is newer than
# essentially every laptop it would be handed to. Static costs about 1 MB and
# removes the entire question.
#
# It also creates one: static glibc loads its NSS modules with dlopen at
# runtime, so name resolution segfaults. That is why the worker resolves through
# hickory rather than through getaddrinfo. Verified by watching it core-dump
# before the fix and work after it.
export RUSTFLAGS="-C target-feature=+crt-static"

# The dashboard, as static files, before the binary: `worker/build.rs` packs
# `dashboard/out` into it, and `dscp-worker coordinator` serves those pages
# from the orchestrator's own port (D36). A release without them would be a
# coordinator with no web page, which a debug build may be and a release may
# not.
echo "==> exporting the dashboard"
command -v npm >/dev/null 2>&1 || { echo "npm is needed to build the pages a release carries" >&2; exit 1; }
(
  cd dashboard
  [ -d node_modules ] || npm ci --no-audit --no-fund
  rm -rf out
  DSCP_EXPORT=1 npx next build >/dev/null
) || { echo "the dashboard's static export failed; run 'DSCP_EXPORT=1 npx next build' in dashboard/ to see why" >&2; exit 1; }
[ -f dashboard/out/index.html ] || { echo "the export wrote no dashboard/out/index.html" >&2; exit 1; }

echo "==> building $TARGET (static)"
(cd worker && cargo build --release --target "$TARGET")

# Ask cargo where it put things rather than guessing. This repo's
# .cargo/config.toml redirects target-dir to an external drive to keep the
# system disk free, so every guess here was wrong and the script reported "no
# binary produced" immediately after a build that had just succeeded.
TARGET_DIR=$(cd worker && cargo metadata --format-version 1 --no-deps   | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')
BIN="$TARGET_DIR/$TARGET/release/dscp-worker"
[ -f "$BIN" ] || { echo "cargo built nothing at $BIN" >&2; exit 1; }

# A dynamic binary would mean RUSTFLAGS did not take, and it would run perfectly
# on this machine and fail on every other one. Worth failing the build over.
LINKAGE=$(ldd "$BIN" 2>&1 || true)
if ! printf '%s' "$LINKAGE" | grep -q "statically linked"; then
  echo "refusing to ship a dynamically linked binary:" >&2
  printf '%s\n' "$LINKAGE" >&2
  exit 1
fi

mkdir -p "$DIST"
cp "$BIN" "$DIST/$ASSET"
chmod +x "$DIST/$ASSET"
cp scripts/install.sh "$DIST/install.sh"
# The Windows installer carries the key as the 32 bytes the binary does
# (D40), filled in here from the committed copy rather than kept as a fourth.
key_hex=$(tr -d ' \n' < "$PUB_HEX")
printf '%s' "$key_hex" | grep -Eq '^[0-9a-f]{64}$' || { echo "$PUB_HEX is not a 32-byte key" >&2; exit 1; }
sed "s/__DSCP_RELEASE_KEY_HEX__/$key_hex/" scripts/install.ps1 > "$DIST/install.ps1"
grep -q "'$key_hex'" "$DIST/install.ps1" || { echo "the key did not land in install.ps1" >&2; exit 1; }

# Every other platform (D40) comes from a `release-build` run in CI, named
# by DSCP_RELEASE_RUN, and only when that run built this very commit: a
# binary from another commit would be signed as this release and run a
# different version beside it (one version per pool).
OTHERS=()
if [ -n "${DSCP_RELEASE_RUN:-}" ]; then
  built=$(gh run view "$DSCP_RELEASE_RUN" --repo ToniBirat7/shareable_gpu_compute \
    --json headSha,conclusion,workflowName --jq '"\(.workflowName) \(.conclusion) \(.headSha)"')
  [ "$built" = "release-build success $(git rev-parse HEAD)" ] || {
    echo "run $DSCP_RELEASE_RUN is not a finished release-build of $(git rev-parse HEAD): $built" >&2; exit 1; }
  fetched=$(mktemp -d)
  gh run download "$DSCP_RELEASE_RUN" --repo ToniBirat7/shareable_gpu_compute -p 'dscp-worker-*' -D "$fetched"
  for f in "$fetched"/dscp-worker-*/dscp-worker-*; do
    cp "$f" "$DIST/"; OTHERS+=("$(basename "$f")")
  done
  rm -rf "${fetched:?}"
  [ "${#OTHERS[@]}" -eq 5 ] || { echo "run $DSCP_RELEASE_RUN gave ${#OTHERS[@]} binaries, not 5" >&2; exit 1; }
  chmod +x "$DIST"/dscp-worker-*
fi

# The desktop package (D31) rides the same signature when it has been built.
# It embeds this worker, so build it after this script, copy the .deb into
# dist/ as dscp-desktop_<v>_amd64.deb, and run this script again.
#
# Its worker must be this pass's to the byte. A desktop agent that takes its
# pool over runs that binary as the coordinator, and a coordinator serves its
# release to the pool (`release::mirror`) only when SHA256SUMS names it. The
# dashboard export is reproducible (its build id is the commit), so a rebuild
# at the same commit is the same binary; a .deb from another commit is not.
for deb in "$DIST"/dscp-desktop_*.deb; do
  [ -f "$deb" ] || continue
  member=$(ar t "$deb" | grep '^data\.tar')
  case "$member" in
    *.gz) unpack=(gzip -dc) ;; *.xz) unpack=(xz -dc) ;; *.zst) unpack=(zstd -dc) ;; *) unpack=(cat) ;;
  esac
  inner=$(ar p "$deb" "$member" | "${unpack[@]}" | tar -xOf - usr/bin/dscp-worker | sha256sum | cut -d' ' -f1)
  [ "$inner" = "$(sha256sum "$DIST/$ASSET" | cut -d' ' -f1)" ] || {
    echo "$(basename "$deb") carries a worker that is not this pass's $ASSET." >&2
    echo "Rebuild it from this commit: desktop/scripts/sidecar.sh --no-build, then npx tauri build --bundles deb." >&2
    exit 1; }
done
(cd "$DIST" && sha256sum "$ASSET" ${OTHERS[@]+"${OTHERS[@]}"} install.sh install.ps1 $(ls dscp-desktop_* 2>/dev/null) > SHA256SUMS)

# ── sign ─────────────────────────────────────────────────────────────────────
# Only SHA256SUMS is signed. It names every asset by digest, so one signature
# covers all of them and adding an asset later needs no new signing step.
#
# A missing key is not an error here: a local build to test a change should not
# need the pool's release identity. It *is* an error at publish time, below.
rm -f "$DIST/SHA256SUMS.sig"
SIGNED=no
if [ -f "$SIGNING_KEY" ]; then
  openssl pkeyutl -sign -inkey "$SIGNING_KEY" -rawin \
    -in "$DIST/SHA256SUMS" -out "$DIST/SHA256SUMS.sig"
  # Verify against the *committed* public key rather than against the private
  # one we just signed with. Signing with a key nothing shipped trusts produces
  # a signature that verifies perfectly here and nowhere else, and this is the
  # only place that can catch it.
  if openssl pkeyutl -verify -pubin -inkey "$PUB_PEM" -rawin \
       -in "$DIST/SHA256SUMS" -sigfile "$DIST/SHA256SUMS.sig" >/dev/null 2>&1; then
    SIGNED=yes
  else
    echo "signed with $SIGNING_KEY, but $PUB_PEM does not verify it." >&2
    echo "The build machine's key and the key shipped in the binary and the" >&2
    echo "installer are different keys. Re-run keygen, or restore the right one." >&2
    exit 1
  fi
  # The binary has to carry the same key, or `dscp-worker upgrade` rejects
  # everything this script will ever produce.
  if ! cmp -s <(openssl pkey -in "$SIGNING_KEY" -pubout -outform DER | tail -c 32 | od -An -tx1 | tr -d ' \n') \
              <(tr -d ' \n' < "$PUB_HEX"); then
    echo "$PUB_HEX does not match $SIGNING_KEY; re-run keygen" >&2
    exit 1
  fi
  # And the fixture `cargo test` checks, so a stale one is caught here rather
  # than by a test failure on somebody else's machine.
  selftest_tmp=$(mktemp)
  printf '%s\n' "$SELFTEST_STRING" > "$selftest_tmp"
  if ! openssl pkeyutl -verify -pubin -inkey "$PUB_PEM" -rawin \
         -in "$selftest_tmp" -sigfile "$PUB_SIG" >/dev/null 2>&1; then
    rm -f "$selftest_tmp"
    echo "$PUB_SIG is stale; re-run keygen" >&2
    exit 1
  fi
  rm -f "$selftest_tmp"
fi

echo "==> $DIST"
ls -lh "$DIST"
echo
echo "    size    $(du -h "$DIST/$ASSET" | cut -f1)"
echo "    linkage $(ldd "$DIST/$ASSET" 2>&1 | head -1 | tr -d '\t')"
if [ "$SIGNED" = yes ]; then
  echo "    signed  yes, and verified against $PUB_PEM"
else
  echo "    signed  NO - no key at $SIGNING_KEY (fine for a local build)"
fi

# Proof it runs at all before anyone downloads it, and says the version it is
# published as: a machine checks what it installs against what it asked for
# (S23), so a build that says another version is a release nobody can install.
# This one can fail the build, which `doctor || true` never could.
echo "==> smoke test"
said=$("$DIST/$ASSET" version 2>&1) || { echo "the build does not start: $said" >&2; exit 1; }
if [ -n "$VERSION" ] && [ "$said" != "dscp-worker ${VERSION#v}" ]; then
  echo "the build says \"$said\", not dscp-worker ${VERSION#v}: bump worker/Cargo.toml" >&2
  exit 1
fi
echo "    $said"
# `doctor` touches storage, the GPU and the runtime: said, not judged, since
# a build machine need have none of them.
smoke_home=$(mktemp -d)
DSCP_HOME="$smoke_home" "$DIST/$ASSET" doctor | sed 's/^/    /' || true
rm -rf "$smoke_home"

if [ -n "$VERSION" ]; then
  # An unsigned publish is the one thing this script will not help with. The
  # installer refuses an unsigned release, so publishing one produces a download
  # that fails for every student who runs the documented command - and the
  # obvious way out of that is telling them to set DSCP_INSECURE=1, which is how
  # a pool ends up permanently unverified.
  if [ "$SIGNED" != yes ]; then
    echo >&2
    echo "refusing to print publish instructions for an unsigned build." >&2
    echo "No key at $SIGNING_KEY. Create the pool's key once with:" >&2
    echo >&2
    echo "  ./scripts/ops/release.sh keygen" >&2
    exit 1
  fi
  # Every file the signed list names, so nothing is published unsigned and
  # nothing signed is left out (install.sh among them: the install command
  # below fetches it from the release, and the public repository holds no source).
  ASSETS=$(awk '{printf "%s ", $2}' "$DIST/SHA256SUMS")
  cat <<NEXT

Ready. To publish, run this yourself:

  cd "$DIST" && gh release create $VERSION $ASSETS SHA256SUMS SHA256SUMS.sig \\
     --repo ToniBirat7/dscp \\
     --title "$VERSION" --notes "dscp-worker $VERSION"

Then a student installs with:

  curl -fsSL https://github.com/ToniBirat7/dscp/releases/latest/download/install.sh | sh
NEXT
fi
