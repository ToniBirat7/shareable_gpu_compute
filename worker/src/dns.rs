//! Every name this program turns into addresses, through hickory.
//!
//! Not glibc's `getaddrinfo`: the release binary is static, static glibc
//! dlopens its NSS modules at runtime, and they are not in the binary, so the
//! first hostname core-dumps (`Cargo.toml`, the reqwest line). reqwest's own
//! `hickory-dns` feature did this until 2026-11-18, and pinned hickory 0.25,
//! whose advisories have no fix there; `http()` hands reqwest this resolver
//! instead, on the hickory this crate names.

use std::net::{IpAddr, SocketAddr};
use std::sync::{Arc, OnceLock};

use hickory_resolver::TokioResolver;

/// A client builder that resolves through hickory. The only way a client is
/// made here; a test below holds every other file to it.
pub fn http() -> reqwest::blocking::ClientBuilder {
    reqwest::blocking::Client::builder().dns_resolver(Arc::new(Hickory::default()))
}

/// reqwest's resolver: one hickory resolver, built on first use inside the
/// client's own runtime, which it registers with.
#[derive(Default, Clone)]
struct Hickory {
    resolver: Arc<OnceLock<Option<TokioResolver>>>,
}

impl reqwest::dns::Resolve for Hickory {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let held = self.resolver.clone();
        Box::pin(async move {
            let resolver = held
                .get_or_init(|| TokioResolver::builder_tokio().ok()?.build().ok())
                .as_ref()
                .ok_or("this machine's DNS configuration could not be read")?;
            let found = resolver.lookup_ip(name.as_str()).await?;
            let addrs: reqwest::dns::Addrs =
                Box::new(found.into_iter().map(|ip| SocketAddr::new(ip, 0)).collect::<Vec<_>>().into_iter());
            Ok(addrs)
        })
    }
}

/// Every address `host` names, for code that is not async: a runtime for the
/// length of one lookup, with the resolver built inside it.
pub fn lookup(host: &str) -> Vec<IpAddr> {
    let Ok(rt) = tokio::runtime::Builder::new_current_thread().enable_all().build() else {
        return Vec::new();
    };
    rt.block_on(async {
        let Some(resolver) = TokioResolver::builder_tokio().ok().and_then(|b| b.build().ok()) else {
            return Vec::new();
        };
        resolver.lookup_ip(host).await.map(|got| got.iter().collect()).unwrap_or_default()
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_client_is_built_with_this_resolver() {
        // A client built any other way resolves through getaddrinfo, which the
        // static release cannot do: it core-dumps on the first hostname.
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
        let mut stray = Vec::new();
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|e| e != "rs") || path.ends_with("dns.rs") {
                continue;
            }
            let text = std::fs::read_to_string(&path).unwrap();
            for (n, line) in text.lines().enumerate() {
                if line.contains(concat!("Client::", "builder()")) || line.contains(concat!("Client::", "new()")) {
                    stray.push(format!("{}:{}", path.display(), n + 1));
                }
            }
        }
        assert!(stray.is_empty(), "clients built without `dns::http()`: {stray:?}");
    }

    #[test]
    fn an_address_is_its_own_answer_and_a_client_resolves_a_name() {
        // `localhost` needs no network, and comes from the hosts file hickory reads.
        assert!(super::lookup("localhost").iter().any(|ip| ip.is_loopback()));
        let srv = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = srv.local_addr().unwrap().port();
        std::thread::spawn(move || {
            use std::io::{Read, Write};
            let (mut s, _) = srv.accept().unwrap();
            let mut buf = [0u8; 1024];
            let _ = s.read(&mut buf);
            let _ = s.write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok");
        });
        let http = super::http().build().unwrap();
        let got = http.get(format!("http://localhost:{port}/")).send().unwrap().text().unwrap();
        assert_eq!(got, "ok");
    }
}
