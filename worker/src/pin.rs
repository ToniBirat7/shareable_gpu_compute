//! TLS to a pool, checked against the pool's own key (ZERO_SETUP 4.15).
//!
//! A machine that joined holds its pool's id, and the id is the hash of the
//! pool's public key. The coordinator's certificate is that key, signed by
//! itself. So the check is one comparison and needs nothing else: no
//! authority, no name in the certificate, no date. A certificate for any
//! other key is refused whatever it says about itself, which is what makes
//! this stronger than a campus certificate and not weaker.

use std::sync::Arc;

use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{verify_tls12_signature, verify_tls13_signature, WebPkiSupportedAlgorithms};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::server::ParsedCertificate;
use rustls::{DigitallySignedStruct, Error, SignatureScheme};

use crate::hashid;

/// How an Ed25519 key is written in a certificate: this, then its 32 bytes.
const ED25519: [u8; 12] = [0x30, 0x2a, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x03, 0x21, 0x00];

/// The Ed25519 key a certificate is for, or a refusal if it is for any other
/// kind: a pool's key is never anything else.
fn key_of(cert: &CertificateDer<'_>) -> Result<[u8; 32], Error> {
    let spki = ParsedCertificate::try_from(cert)?.subject_public_key_info();
    spki.as_ref()
        .strip_prefix(&ED25519)
        .and_then(|key| key.try_into().ok())
        .ok_or_else(|| Error::General("the certificate is not for a pool's key".into()))
}

/// A certificate as whoever answered on the pool's port presented it.
#[cfg(fuzzing)]
pub fn fuzz(data: &[u8]) {
    let _ = key_of(&CertificateDer::from(data));
}

#[derive(Debug)]
struct Pinned {
    pool_id: String,
    algs: WebPkiSupportedAlgorithms,
}

impl ServerCertVerifier for Pinned {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, Error> {
        if hashid::device_id(&key_of(end_entity)?) != self.pool_id {
            return Err(Error::General(
                "whoever answered is a different pool from the one this machine was given".into(),
            ));
        }
        Ok(ServerCertVerified::assertion())
    }

    // That the far end holds the key, not just its certificate, is what the
    // handshake's signature proves, and it is checked as any TLS client would.
    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        verify_tls12_signature(message, cert, dss, &self.algs)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        verify_tls13_signature(message, cert, dss, &self.algs)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        vec![SignatureScheme::ED25519]
    }
}

/// A TLS client that talks to pool `pool_id` and to nobody else.
pub fn config(pool_id: &str) -> Result<rustls::ClientConfig, String> {
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let algs = provider.signature_verification_algorithms;
    Ok(rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("no TLS versions to offer: {e}"))?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(Pinned { pool_id: pool_id.to_string(), algs }))
        .with_no_client_auth())
}

#[cfg(test)]
mod tests {
    use super::*;

    // A certificate `Pool.certificate()` made (`daemon/models/pool.py`), and
    // the id of the pool it was made for.
    const CERT: &str = include_str!("../pin.selftest.hex");
    const POOL_ID: &str = include_str!("../pin.selftest.id");

    fn cert() -> CertificateDer<'static> {
        CertificateDer::from(hex::decode(CERT.trim()).unwrap())
    }

    fn check(pool_id: &str, cert: &CertificateDer<'_>) -> Result<ServerCertVerified, Error> {
        let algs = rustls::crypto::ring::default_provider().signature_verification_algorithms;
        Pinned { pool_id: pool_id.into(), algs }.verify_server_cert(
            cert,
            &[],
            &ServerName::try_from("10.0.0.1").unwrap(),
            &[],
            UnixTime::now(),
        )
    }

    #[test]
    fn the_pools_own_certificate_is_accepted_and_no_other_pools_is() {
        assert!(check(POOL_ID.trim(), &cert()).is_ok());
        let other = "0123456789abcdef0123456789abcdef";
        assert!(check(other, &cert()).unwrap_err().to_string().contains("different pool"));
    }

    #[test]
    fn what_is_not_a_certificate_for_a_pools_key_is_refused() {
        assert!(check(POOL_ID.trim(), &CertificateDer::from(vec![0u8; 40])).is_err());
        let mut cut = hex::decode(CERT.trim()).unwrap();
        cut.truncate(cut.len() / 2);
        assert!(check(POOL_ID.trim(), &CertificateDer::from(cut)).is_err());
    }
}
