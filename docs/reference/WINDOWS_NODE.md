# A Windows laptop as a test node

How a Windows machine with an NVIDIA card is made reachable from node-a for testing: SSH over the tailnet and over a direct cable, everything of DSCP on one data drive.
Written from node-b (`desktop-9f8d44g`, GTX 1650 Ti 4 GB, Windows 11), set up on 2026-11-08.

## What Tailscale does and does not do here

Tailscale's own SSH server (`tailscale up --ssh`) runs on Linux and macOS only.
On Windows the tailnet carries the connection and Windows' built-in OpenSSH Server answers it.
So "SSH over Tailscale" to a Windows machine is: Tailscale installed and logged in, plus OpenSSH Server, plus a key.

## On the Windows machine, once, in an administrator PowerShell

1. **Tailscale.** Install it from tailscale.com, log in to the same tailnet as node-a, and note the address it shows (`tailscale ip -4`; node-b is `100.121.29.124`).
2. **OpenSSH Server.**
   ```powershell
   Add-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0
   Start-Service sshd
   Set-Service sshd -StartupType Automatic
   ```
   Automatic start is right on a test node; the no-autostart rule is node-a's only.
3. **The key.** For a user in the Administrators group (node-b's `prabe` is), OpenSSH reads `C:\ProgramData\ssh\administrators_authorized_keys`, not the user's own `.ssh` folder, and ignores the file unless only SYSTEM and Administrators can read it:
   ```powershell
   Add-Content C:\ProgramData\ssh\administrators_authorized_keys '<node-a public key, one line>'
   icacls C:\ProgramData\ssh\administrators_authorized_keys /inheritance:r /grant 'Administrators:F' /grant 'SYSTEM:F'
   ```
   A user outside Administrators uses `C:\Users\<name>\.ssh\authorized_keys` instead.
4. **Passwords off**, once a key works: in `C:\ProgramData\ssh\sshd_config` set `PasswordAuthentication no`, then `Restart-Service sshd`.
5. **The shell.** OpenSSH starts `cmd.exe` unless told otherwise. node-b uses PowerShell:
   ```powershell
   New-ItemProperty HKLM:\SOFTWARE\OpenSSH -Name DefaultShell -Value C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe -PropertyType String -Force
   ```
   Commands sent from node-a are then PowerShell: separate them with `;`, never `&` or `&&` (Windows PowerShell 5.1 has neither).
6. **The cable.** A direct cable has no DHCP, so both ends take a link-local `169.254.x.y` address by themselves, and Windows files the network as unidentified.
   Make it Private so its firewall profile is the trusted one:
   ```powershell
   Set-NetConnectionProfile -InterfaceAlias Ethernet -NetworkCategory Private
   ```
7. **DSCP's ports.** The coordinator, the agent and the trainers listen inside TCP 47599-47650 (47599-47620 for the coordinator and the first card, a block of 22 per further card).
   One rule, for the cable, the LAN and the tailnet only:
   ```powershell
   New-NetFirewallRule -Name dscp-tests -DisplayName "DSCP (cable, LAN, tailnet)" -Direction Inbound -Protocol TCP -LocalPort 47599-47650 -RemoteAddress 169.254.0.0/16,192.168.0.0/16,100.64.0.0/10 -Action Allow -Profile Any
   ```
   Pool discovery also uses UDP on the coordinator's port; add the same rule with `-Protocol UDP -LocalPort 47615` on a machine that will run a coordinator.
8. **Power.** A laptop that sleeps on AC power drops out of a night's run: `powercfg /change standby-timeout-ac 0`.
   node-b's is already 0.
9. **One drive.** Everything of DSCP lives under `D:\Shareable-GPU`: `bin\` for the binary, `home\` as `DSCP_HOME` (runtime, models, corpora, caches), `tmp\` for TEMP and TMP.
   Nothing is written to `C:`.
   Every command run for DSCP sets the three first:
   ```powershell
   $env:DSCP_HOME='D:\Shareable-GPU\home'; $env:TEMP='D:\Shareable-GPU\tmp'; $env:TMP='D:\Shareable-GPU\tmp'
   ```

## On node-a

`~/.ssh/config`, one entry per path:

```
Host win
    HostName 100.121.29.124
    User prabe
    IdentityFile ~/.ssh/id_ed25519

Host win-cable
    HostName 169.254.237.120
    User prabe
    IdentityFile ~/.ssh/id_ed25519
```

`ssh win 'nvidia-smi'` answers over the tailnet from anywhere; `ssh win-cable` only while the cable is in.
Files go with `scp file win:D:/Shareable-GPU/bin/` (forward slashes work).

## Checking it

- `ssh win 'hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv'`
- `ssh win 'Get-NetAdapter | ? Status -eq Up | ft Name,LinkSpeed'`: the cable at 1 Gbps, Wi-Fi, Tailscale.
- Throughput over the cable: measured on 2026-11-08 at 939 to 947 Mbps over TCP, 2.2 ms round trip, so the link runs at line rate.
- Node-a to node-b on 2026-11-09, one TCP stream for 8 s each: cable 915 Mbps (2.5 ms), Wi-Fi 152 Mbps (3.1 ms), tailnet 47 Mbps (5.4 ms).
  The tailnet path is direct, but it rides Wi-Fi over IPv6 inside WireGuard, so stage traffic between these two belongs on the cable.

## node-a's own firewall

node-a runs ufw, which dropped inbound DSCP ports on the cable and on Wi-Fi while the tailnet passed: node-b could be dialled but could not dial node-a's coordinator except over Tailscale.
The cable was opened with `sudo ufw allow in on enp3s0` (2026-11-09).
Wi-Fi stays closed unless opened the same way for DSCP's ports only: `sudo ufw allow in on wlp4s0 to any port 47599:47650 proto tcp`.

node-a's cable address comes from a NetworkManager profile, `dscp-cable` (`ipv4.method link-local`), with `autoconnect` off.
When the cable drops, even for a second (the other end's adapter disabled, a plug pulled), NetworkManager takes the profile down and does not bring it back, so `enp3s0` stays up with no address until `nmcli connection up dscp-cable`.
Turning `autoconnect` on would fix that, and it would also bring the profile up at boot, which is the owner's call on node-a.

## Cutting the cable under a run

node-b's adapter is cut and restored over the tailnet: `Disable-NetAdapter -Name Ethernet -Confirm:$false`, then `Enable-NetAdapter`.
Four things decide whether such a test shows anything (2026-11-09):

- Check the run is on the cable first: each stage's `links` in `GET /jobs/{id}` says `via wired`. A run on the tunnel is untouched by the cut and proves nothing; one such run was first read as a re-dial.
- Restore node-a's address after every cut (`nmcli connection up dscp-cable`, above), or the next run plans over the tunnel.
- A probe made while the cable was down measured the tunnel, and that path is dialled first until a probe re-measures the pair, ten idle minutes later (BACKLOG D103). `GET /workers/links` shows what each pair was last measured over.
- A stage has no in-run re-dial: the cut fails it, and the job resumes from its last checkpoint (D97). A cut before the first one, at step 20 by default, fails the job.
