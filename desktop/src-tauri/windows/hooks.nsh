; D28: a bare cable is an "Unidentified network" in Windows' Public profile,
; which blocks inbound connections by default, so the stage that listens would
; never be reached over it. One rule, added by the installer, which is the only
; step that already runs as administrator.
; By port, the block the .deb's ufw and firewalld profiles open, not by
; program: the trainer and the peer sync listen from Python, not from
; dscp-worker.exe. Deleted first, so a reinstall does not add a second.
; The first card's block only, as on Linux: a second card's moves up by 30.
; Unverified: no Windows build has been run yet (docs/design/DESKTOP_APP.md).
!macro NSIS_HOOK_POSTINSTALL
  nsExec::ExecToLog 'netsh advfirewall firewall delete rule name="DSCP worker"'
  Pop $0
  nsExec::ExecToLog 'netsh advfirewall firewall add rule name="DSCP worker" dir=in action=allow protocol=TCP localport=47599-47620 enable=yes profile=any'
  Pop $0
  ; And UDP, as the Linux profiles do: the coordinator answers a cable and
  ; mDNS on 47615 and 5353, which no TCP rule lets in.
  nsExec::ExecToLog 'netsh advfirewall firewall add rule name="DSCP worker" dir=in action=allow protocol=UDP localport=47615,5353 enable=yes profile=any'
  Pop $0
!macroend

!macro NSIS_HOOK_PREUNINSTALL
  nsExec::ExecToLog 'netsh advfirewall firewall delete rule name="DSCP worker"'
  Pop $0
!macroend
