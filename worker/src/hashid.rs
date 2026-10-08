//! How a public key is named: `blake2b`, 16 bytes, hex. A device's id and a
//! pool's id are both this, of their key.
//!
//! On its own so the desktop app checks a pool's certificate with this file
//! and `pin.rs` themselves (`desktop/src-tauri/src/main.rs`), not a copy.

use blake2::digest::{Update, VariableOutput};
use blake2::Blake2bVar;

/// `blake2b`, 16 bytes, hex. The same digest size the orchestrator uses.
pub fn blake16(bytes: &[u8]) -> String {
    let mut h = Blake2bVar::new(16).expect("16 is a valid blake2b length");
    h.update(bytes);
    let mut out = [0u8; 16];
    h.finalize_variable(&mut out).expect("16 bytes out");
    hex::encode(out)
}

/// What a key is named: a machine's, as the orchestrator will name it, or a
/// pool's.
pub fn device_id(public_key: &[u8; 32]) -> String {
    blake16(public_key)
}
