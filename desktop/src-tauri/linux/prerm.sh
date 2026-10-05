#!/bin/sh
# Take back what postinst.sh opened, while the profiles it names still exist.
# Only when the package is going: dpkg says `remove`, rpm says 0, and an
# upgrade (dpkg `upgrade`, rpm 1) keeps the rule the new version just added.
case "${1:-}" in
  remove|purge|0) ;;
  *) exit 0 ;;
esac
if command -v ufw >/dev/null 2>&1 && ufw status 2>/dev/null | grep -q "^Status: active"; then
  ufw delete allow DSCP >/dev/null 2>&1 || true
fi
if command -v firewall-cmd >/dev/null 2>&1 && firewall-cmd --state >/dev/null 2>&1; then
  firewall-cmd --permanent --remove-service=dscp >/dev/null 2>&1 \
    && firewall-cmd --reload >/dev/null 2>&1 || true
fi
exit 0
