#!/bin/sh
# D28, 4.5: a stage that listens has to be reached, and a firewall that is on
# closes it by default. The package is the one step that already runs as root,
# so it opens DSCP's own ports where a firewall is active, and nothing where
# none is. Never a reason for an install to fail.
if command -v ufw >/dev/null 2>&1 && ufw status 2>/dev/null | grep -q "^Status: active"; then
  ufw allow DSCP >/dev/null 2>&1 || true
fi
if command -v firewall-cmd >/dev/null 2>&1 && firewall-cmd --state >/dev/null 2>&1; then
  firewall-cmd --permanent --add-service=dscp >/dev/null 2>&1 \
    && firewall-cmd --reload >/dev/null 2>&1 || true
fi
exit 0
