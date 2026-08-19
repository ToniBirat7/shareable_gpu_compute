---
type: synthesis
title: "Security Model Findings"
domain: security-model
created: 2026-06-11
---

# Security Model Domain Findings

## Key finding

The subprocess sandbox is bypassable via __subclasses__() traversal (same CVE class as CVE-2024-28397); unsigned DHT capability records enable trivial Sybil/fake-hardware attacks; intermediate-node activation poisoning is feasible per published 88-90% reconstruction research; and the /node/stop endpoint is unauthenticated.

## Threat model

| # | Threat | Attack Vector | DSCP Surface | Phase 1 LAN Risk | Phase 2 Public Risk |
|---|--------|---------------|--------------|-----------------|---------------------|
| T1 | Fake hardware capability | Unsigned DHT store | registry.py advertise_capabilities | Low (known peers) | Critical |
| T2 | Sybil identity flooding | Zero-cost peer-ID creation | Hivemind DHT routing table | Low (LAN) | High |
| T3 | Activation poisoning | Malicious peer substitutes tensor in pipeline | runner.py encode/decode_tensor, no HMAC | Medium (any LAN peer) | Critical |
| T4 | Prompt reconstruction | Intermed

## Minimum viable security

["T5-PARTIAL: Replace subprocess.run([sys.executable, '-c', script]) with a restricted invocation that passes --no-site --no-user-site and prefixes the script with a builtins wipe + __builtins__ = {} guard. This does not fully neutralize the __subclasses__ attack but eliminates the lowest-effort variants and buys time until gVisor is wired.", 'T3-MVP: Add a per-job HMAC-SHA256 tag to every TaskResult. Both nodes share a session key derived from a pre-shared secret in config (DSCP_CLUSTER_SECRET env var). Verify before consuming any activation tensor. Cost: ~10 lines in runner.py.', 'T7-MVP: Ad

## Synthesis

## DSCP Security Model — Phase 1 / Phase 2 Synthesis

### Context

DSCP splits LLM inference across untrusted consumer nodes over a Hivemind DHT. The threat surface is structurally different from a single-server deployment: activations, model weights, and control signals cross process and host boundaries at every inference step. The research backdrop is hostile — prompt reconstruction from intermediate activations is now a published, reproducible attack (arxiv 2503.09022, 2503.09291, ACM CCS 2025), and Python application-level sandboxing is categorically broken against the `__subclasses__()` traversal technique confirmed in CVE-2024-28397/39205.

---

### Threat Model (Phase 1 LAN vs Phase 2 Public)

See threat table above. Short summary: on a **2-node LAN test with known, trusted operators**, T1/T2/T8 are negligible because both peers are the same human. **T3, T5, T6, and T7 remain live risks even on a trusted LAN** because they require only one malicious or compromised model cache, one exploit against the sandbox, or one misconfigured firewall to pivot from the test bench to the operator's host machine.

---

### Phase 1 Minimum Viable Security (before issue #7/#8 lands real inference)

Five targeted fixes costing under 60 lines of code total:

1. **Sandbox hardening (T5-partial):** Prefix every sandboxed script with `__builtins__ = {}` and invoke with `--no-site --no-user-site`. Does not stop a determined attacker with seccomp-bypass skills, but eliminates opportunistic import-chain escapes.

2. **Activation HMAC (T3):** Add `DSCP_CLUSTER_SECRET` to `config.py`. In `runner.py`, HMAC-SHA256-tag each `TaskResult.output_tensor_b64` before transmission; verify on receipt. Silent tensor substitution by a rogue intermediate node becomes detectable.

3. **API bearer token (T7):** Gate `/node/stop` and `/inference` behind a static token check. Default empty = accept only loopback connections (bind FastAPI to `127.0.0.1` when token is unset).

4. **Model hash pinning (T6-partial):** Extend `SUPPORTED_MODELS` in `loader.py` with a `sha256_index` field. After `from_pretrained()`, verify the safetensors index hash before loading weights. Blocks cache-poisoning RCE without requiring a full supply-chain audit.

5. **CORS lockdown (T8):** Change `allow_origins=["*"]` to `["http://localhost:3000"]`.

---

### Deferred to Phase 2 (before public deployment)

| Item | Reason deferred |
|------|----------------|
| gVisor/seccomp for sandbox.py | Requires kernel config and ops complexity; overkill for 2-node LAN | 
| Ed25519-signed DHT capability records | Needs key management infrastructure not yet designed |
| Sybil-resistant peer identity (stake or PoW) | Requires tokenomics / incentive layer (Phase 3 scope) |
| Encrypted activation transport (TLS peer-to-peer) | Requires PKI or noise protocol; acceptable on LAN |
| Full differential privacy defense against prompt inversion | Sigma=1 Gaussian noise only drops accuracy from 88% to 79%; real defense requires architecture changes or prompt-oblivious inference routing |
| Rate limiting and request authentication on all API routes | Needs user identity model not yet defined |

---

### Key Judgment: Is subprocess.run sufficient for Phase 1?

**Yes, with the partial hardening above, for a trusted-operator 2-node LAN test.** The attack that breaks it (full `__subclasses__()` traversal to `subprocess.Popen`) requires the attacker to control the *script string* passed to `run_isolated()`. In Phase 1 that string is generated by DSCP's own code, not user input. The actual risk window opens in Phase 2 when arbitrary model code from third-party repos may be executed. At that point, gVisor or a Linux user-namespace jail becomes a hard requirement, not an option.

## Phase 1 controls

| Control | File | Priority |
|---------|------|----------|
| setrlimit | daemon/execution/sandbox.py | HIGH |
| subprocess timeout | daemon/execution/sandbox.py | HIGH |
| non-root UID | daemon/execution/sandbox.py | HIGH |
| stripped env vars | daemon/execution/sandbox.py | MEDIUM |
| HMAC tensor auth | daemon/execution/runner.py | Phase 2 |

## Checklist

- [x] sandbox.py vulnerability class identified
- [x] Tier 1 controls documented
- [x] Activation poisoning threat documented
- [x] Sybil resistance documented
- [x] Phase 1: trusted-peers-only + Tier 1 sandbox
