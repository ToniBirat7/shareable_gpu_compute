#!/usr/bin/env bash
# What the desktop package does to a machine's firewall (ZERO_SETUP 4.5).
#
#   ./tests/integration/test_firewall_pkg.sh
#
# The scripts run as root inside dpkg and rpm, where nobody reads their output
# and a mistake is either a port left closed or an install that fails. Run here
# against stand-ins for `ufw` and `firewall-cmd` that record what they were
# asked, in each state a real machine can be in.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

PKG="desktop/src-tauri/linux"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK:?}"' EXIT
PASS=0
FAIL=0

ok()  { PASS=$((PASS + 1)); printf '  ok    %s\n' "$1"; }
bad() { FAIL=$((FAIL + 1)); printf '  FAIL  %s\n' "$1"; [ -n "${2:-}" ] && printf '%s\n' "$2"; }
check() { if [ "$2" = "$3" ]; then ok "$1"; else bad "$1" "    wanted: $3
    got:    $2"; fi; }

# A machine with the firewalls named in $1 installed, in the state $2.
machine() {
  rm -rf "${WORK:?}/bin" "${WORK:?}/asked"
  mkdir -p "$WORK/bin"
  : > "$WORK/asked"
  for tool in sh grep; do ln -s "$(command -v "$tool")" "$WORK/bin/$tool"; done
  case "$1" in *ufw*)
    cat > "$WORK/bin/ufw" <<EOF
#!/bin/sh
[ "\$1" = status ] && { echo "Status: $2"; exit 0; }
echo "ufw \$*" >> "$WORK/asked"
EOF
    chmod +x "$WORK/bin/ufw" ;;
  esac
  case "$1" in *firewalld*)
    cat > "$WORK/bin/firewall-cmd" <<EOF
#!/bin/sh
[ "\$1" = --state ] && { [ "$2" = active ]; exit; }
echo "firewall-cmd \$*" >> "$WORK/asked"
EOF
    chmod +x "$WORK/bin/firewall-cmd" ;;
  esac
}

run() { PATH="$WORK/bin" sh "$PKG/$1" "${@:2}"; echo "exit $?" >> "$WORK/asked"; }
asked() { tr '\n' ';' < "$WORK/asked"; }

echo "installing"
machine "" active; run postinst.sh configure
check "no firewall: nothing is touched" "$(asked)" "exit 0;"

machine "ufw firewalld" inactive; run postinst.sh configure
check "firewalls installed and off: nothing is opened" "$(asked)" "exit 0;"

machine ufw active; run postinst.sh configure
check "ufw on: the profile is allowed" "$(asked)" "ufw allow DSCP;exit 0;"

machine firewalld active; run postinst.sh 1
check "firewalld on: the service is added and loaded" "$(asked)" \
  "firewall-cmd --permanent --add-service=dscp;firewall-cmd --reload;exit 0;"

echo "removing"
machine ufw active; run prerm.sh remove
check "dpkg remove takes the ufw rule back" "$(asked)" "ufw delete allow DSCP;exit 0;"

machine firewalld active; run prerm.sh 0
check "rpm erase takes the firewalld service back" "$(asked)" \
  "firewall-cmd --permanent --remove-service=dscp;firewall-cmd --reload;exit 0;"

machine "ufw firewalld" active; run prerm.sh upgrade
check "a dpkg upgrade leaves the rule" "$(asked)" "exit 0;"
machine "ufw firewalld" active; run prerm.sh 1
check "an rpm upgrade leaves the rule" "$(asked)" "exit 0;"

echo "what is opened"
# The range is written in four places. The worker's is the one that is true.
lo="$(sed -n 's/^const DATA_PORT: u16 = \([0-9]*\);.*/\1/p' worker/src/main.rs)"
lo=$((lo - 1)); hi=$((lo + 21))
# First contact (worker/src/discovery.rs): the cable query on the coordinator's
# port over UDP, and mDNS on its own.
coord="$(sed -n 's/^pub const PORT: u16 = \([0-9]*\);.*/\1/p' worker/src/coordinator.rs)"
mdns="$(sed -n 's/^const MDNS_PORT: u16 = \([0-9]*\);.*/\1/p' worker/src/discovery.rs)"
check "the ufw profile opens the worker's ports and first contact" \
  "$(sed -n 's/^ports=//p' "$PKG/dscp.ufw")" "$lo:$hi/tcp|$coord/udp|$mdns/udp"
check "the firewalld service opens the worker's ports" \
  "$(sed -n 's/.*protocol="tcp" port="\([0-9-]*\)".*/\1/p' "$PKG/dscp.firewalld.xml")" "$lo-$hi"
check "the firewalld service opens first contact" \
  "$(sed -n 's/.*protocol="udp" port="\([0-9-]*\)".*/\1/p' "$PKG/dscp.firewalld.xml" | paste -sd' ')" "$coord $mdns"
check "the ufw profile is the one the scripts name" "$(sed -n '1p' "$PKG/dscp.ufw")" "[DSCP]"
for f in dscp.ufw dscp.firewalld.xml postinst.sh prerm.sh; do
  n="$(grep -c "\"linux/$f\"" desktop/src-tauri/tauri.conf.json)"
  check "$f is in both packages" "$n" "2"
done

printf '\n%d passed, %d failed\n' "$PASS" "$FAIL"
[ "$FAIL" -eq 0 ]
