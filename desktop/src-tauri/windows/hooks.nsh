; D28: a bare cable is an "Unidentified network" in Windows' Public profile,
; which blocks inbound connections by default, so the stage that listens would
; never be reached over it. One rule for the worker program, added by the
; installer, which is the only step that already runs as administrator.
; Unverified: no Windows build has been run yet (docs/design/DESKTOP_APP.md).
!macro NSIS_HOOK_POSTINSTALL
  nsExec::ExecToLog 'netsh advfirewall firewall add rule name="DSCP worker" dir=in action=allow program="$INSTDIR\dscp-worker.exe" enable=yes profile=any'
!macroend

!macro NSIS_HOOK_PREUNINSTALL
  nsExec::ExecToLog 'netsh advfirewall firewall delete rule name="DSCP worker"'
!macroend
