//! This machine's own name for itself, and the key that proves it (D24).
//!
//! `DSCP_NODE_ID` is a label somebody typed into an environment file. Two
//! machines can carry the same one and one machine can carry two, so every
//! credit and every hour attached hangs off a string with no owner.
//!
//! **The key is the identity.** `device_id` is `blake2b(public_key)`, which
//! means it is derived rather than assigned: this worker knows what it is called
//! before any orchestrator has heard of it, and two orchestrators reach the same
//! answer. The hardware fingerprint sits beside it as metadata and authorises
//! nothing - it is a claim this machine makes about itself, and anything a
//! worker computes a worker can fabricate.
//!
//! Both numbers are defined in `daemon/models/identity.py` and reproduced here.
//! That is a duplication with teeth: two implementations that disagreed about
//! the canonical block would be two devices for one laptop, so the block is
//! written out in full on both sides and `tests/unit/test_identity.py` pins the
//! bytes.
//!
//! **The private half is a file with mode 0600, and that is not the OS
//! keystore the design asks for.** A keystore means gnome-keyring, DPAPI and
//! the macOS Keychain - three platform integrations - and until they exist this
//! says so rather than implying a protection it does not have: anything running
//! as this user can read the key, and on a shared lab account that is everyone
//! with an account.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use ed25519_dalek::{Signer, SigningKey};

/// Kept identical to `identity.RESUME_PREFIX`. The version is inside the signed
/// bytes so a scheme that ever needs a second one cannot accept the first's.
pub const RESUME_PREFIX: &str = "DSCP-RESUME-V1";

/// Kept identical to `identity.HWID_PREFIX`, and the field order below to
/// `identity.HWID_FIELDS`. Order is part of the definition.
pub const HWID_PREFIX: &str = "DSCP-HWID-V1";

use crate::hashid::blake16;
pub use crate::hashid::device_id;

/// The canonical text a fingerprint is the hash of.
///
/// Every field is present even when it is empty: a laptop with no readable
/// chassis UUID must not hash to a different device than the same laptop after
/// a BIOS update made it readable.
///
/// MAC addresses are deliberately absent. They change with a dock and are
/// randomised per network on several platforms, so they buy brittleness and
/// nothing else.
pub fn hwid_block(facts: &HwFacts) -> String {
    format!(
        "{HWID_PREFIX}\nos:{}\nmachine_id:{}\nchassis_uuid:{}\ngpu_uuid:{}\ncpu:{}\n",
        facts.os, facts.machine_id, facts.chassis_uuid, facts.gpu_uuid, facts.cpu
    )
}

pub fn fingerprint(facts: &HwFacts) -> String {
    blake16(hwid_block(facts).as_bytes())
}

/// What a device signs to prove it still holds its key.
pub fn resume_message(nonce: &str, device: &str) -> Vec<u8> {
    format!("{RESUME_PREFIX}:{nonce}:{device}").into_bytes()
}

#[derive(Debug, Default, Clone)]
pub struct HwFacts {
    pub os: String,
    pub machine_id: String,
    pub chassis_uuid: String,
    pub gpu_uuid: String,
    pub cpu: String,
}

/// This machine's identity: a key that persists, and what it is called.
pub struct Identity {
    key: SigningKey,
    pub device_id: String,
}

impl Identity {
    /// Load the key beside `$DSCP_HOME`, or make one on first run.
    ///
    /// **Written before it is used**, so a key that cannot be persisted is an
    /// error rather than an identity that lasts until this process exits - a
    /// device that enrolled under a key it then forgot is a second device
    /// tomorrow, and the credit from today belongs to nobody.
    pub fn load_or_create(home: &Path) -> Result<Self, String> {
        let path = key_path(home);
        if let Ok(raw) = fs::read(&path) {
            if let Some(bytes) = raw.get(..32).and_then(|b| <[u8; 32]>::try_from(b).ok()) {
                let key = SigningKey::from_bytes(&bytes);
                let id = device_id(&key.verifying_key().to_bytes());
                return Ok(Self { key, device_id: id });
            }
            // Short: the first write stopped part of the way, a crash or a full
            // disk, before the key was ever returned, so nothing enrolled with
            // it. Every start refused it from then on and never made another,
            // and the machine's identity was gone for good (W22).
            eprintln!("  {} holds {} bytes, not a key; making a new one", path.display(), raw.len());
        }
        let mut seed = [0u8; 32];
        getrandom::getrandom(&mut seed).map_err(|e| format!("no entropy: {e}"))?;
        let key = SigningKey::from_bytes(&seed);
        write_private(&path, &seed)?;
        let id = device_id(&key.verifying_key().to_bytes());
        Ok(Self { key, device_id: id })
    }

    pub fn public_key_hex(&self) -> String {
        hex::encode(self.key.verifying_key().to_bytes())
    }

    pub fn sign_hex(&self, message: &[u8]) -> String {
        hex::encode(self.key.sign(message).to_bytes())
    }
}

pub fn key_path(home: &Path) -> PathBuf {
    home.join("identity").join("device.key")
}

/// 0600 before a byte goes in, not after.
///
/// Creating the file and then tightening it leaves a window in which the key is
/// world-readable, and the window is exactly as long as the write - which on a
/// shared lab filesystem is long enough.
///
/// And whole, or not at all: written beside, synced, then renamed. Written in
/// place, a first run stopped part of the way left a short key (W22).
fn write_private(path: &Path, seed: &[u8; 32]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let part = path.with_extension("key.part");
    let _ = fs::remove_file(&part);
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut fh = opts.open(&part).map_err(|e| format!("{}: {e}", part.display()))?;
    fh.write_all(seed).map_err(|e| format!("{}: {e}", part.display()))?;
    fh.sync_all().map_err(|e| format!("{}: {e}", part.display()))?;
    drop(fh);
    fs::rename(&part, path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(())
}

/// What this machine can say about itself, best effort.
///
/// Every one of these is absent on some platform or without root, and absent is
/// the empty string rather than a guess: a fingerprint that varied with whether
/// a file happened to be readable would identify a permission, not a laptop.
pub fn probe_hardware(gpu_uuid: String) -> HwFacts {
    HwFacts {
        os: std::env::consts::OS.to_string(),
        machine_id: read_trimmed("/etc/machine-id")
            .or_else(|| read_trimmed("/var/lib/dbus/machine-id"))
            .unwrap_or_default(),
        chassis_uuid: read_trimmed("/sys/class/dmi/id/product_uuid").unwrap_or_default(),
        gpu_uuid,
        cpu: cpu_model(),
    }
}

fn read_trimmed(path: &str) -> Option<String> {
    fs::read_to_string(path).ok().map(|s| s.trim().to_string())
}

fn cpu_model() -> String {
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0);
    let model = fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|text| {
            text.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split_once(':'))
                .map(|(_, v)| v.trim().to_string())
        })
        .unwrap_or_default();
    format!("{model}/{cores}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_device_is_named_by_its_key() {
        let dir = tempdir("named");
        let one = Identity::load_or_create(&dir).expect("first run");
        let again = Identity::load_or_create(&dir).expect("second run");
        assert_eq!(one.device_id, again.device_id, "the key was not persisted");
        assert_eq!(one.public_key_hex(), again.public_key_hex());
        assert_eq!(one.device_id.len(), 32);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_key_cut_short_by_a_crash_is_made_again_not_refused_forever() {
        // Written in place, a first run stopped part of the way left a short
        // file, and every start after said "not a 32-byte key" and never made
        // another (W22).
        let dir = tempdir("short");
        fs::create_dir_all(key_path(&dir).parent().unwrap()).unwrap();
        fs::write(key_path(&dir), [7u8; 5]).unwrap();
        let made = Identity::load_or_create(&dir).expect("a short key is no key");
        assert_eq!(fs::read(key_path(&dir)).unwrap().len(), 32);
        assert!(!key_path(&dir).with_extension("key.part").exists());
        let again = Identity::load_or_create(&dir).expect("second run");
        assert_eq!(made.device_id, again.device_id, "the new key was not kept");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn two_machines_are_two_devices() {
        let a = tempdir("a");
        let b = tempdir("b");
        let one = Identity::load_or_create(&a).expect("a");
        let two = Identity::load_or_create(&b).expect("b");
        assert_ne!(one.device_id, two.device_id);
        fs::remove_dir_all(&a).ok();
        fs::remove_dir_all(&b).ok();
    }

    #[test]
    fn the_private_key_is_not_readable_by_anyone_else() {
        let dir = tempdir("mode");
        Identity::load_or_create(&dir).expect("first run");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(key_path(&dir)).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600, "the device key is readable by others");
        }
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_canonical_block_is_the_one_the_orchestrator_hashes() {
        // Pinned against `daemon/models/identity.py`. Two implementations that
        // disagreed here would be two devices for one laptop.
        let facts = HwFacts {
            os: "linux".into(),
            machine_id: "abc".into(),
            chassis_uuid: String::new(),
            gpu_uuid: "GPU-1234".into(),
            cpu: "Ryzen/16".into(),
        };
        assert_eq!(
            hwid_block(&facts),
            "DSCP-HWID-V1\nos:linux\nmachine_id:abc\nchassis_uuid:\n\
             gpu_uuid:GPU-1234\ncpu:Ryzen/16\n"
        );
    }

    #[test]
    fn a_signature_is_over_the_nonce_and_the_device_together() {
        let dir = tempdir("sign");
        let me = Identity::load_or_create(&dir).expect("key");
        let msg = resume_message("cafe", &me.device_id);
        assert_eq!(String::from_utf8(msg.clone()).unwrap(), format!("DSCP-RESUME-V1:cafe:{}", me.device_id));
        assert_eq!(me.sign_hex(&msg).len(), 128);
        fs::remove_dir_all(&dir).ok();
    }

    /// The same two numbers `tests/unit/test_identity.py` pins, computed here.
    ///
    /// The block being identical text is necessary and not sufficient: these are
    /// what the orchestrator actually stores, so a blake2b that differed in
    /// digest size or encoding would still pass the text comparison and give one
    /// laptop two identities.
    #[test]
    fn the_digests_are_the_ones_the_orchestrator_computes() {
        let facts = HwFacts {
            os: "linux".into(),
            machine_id: "abc".into(),
            chassis_uuid: String::new(),
            gpu_uuid: "GPU-1234".into(),
            cpu: "Ryzen/16".into(),
        };
        assert_eq!(fingerprint(&facts), "4e18173427320ca9f44a02facd5162c7");

        let sk = SigningKey::from_bytes(&[7u8; 32]);
        assert_eq!(
            hex::encode(sk.verifying_key().to_bytes()),
            "ea4a6c63e29c520abef5507b132ec5f9954776aebebe7b92421eea691446d22c"
        );
        assert_eq!(device_id(&sk.verifying_key().to_bytes()), "3fc6400554884a5a14367e32e3e46885");
    }

    fn tempdir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("dscp-identity-{tag}-{}", std::process::id()));
        fs::remove_dir_all(&dir).ok();
        fs::create_dir_all(&dir).expect("temp dir");
        dir
    }
}
