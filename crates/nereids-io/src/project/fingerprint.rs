use ring::digest::{Context, Digest, SHA256};
use std::io::Read;

pub(super) fn hex(hash: Digest) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(64);
    for byte in hash.as_ref() {
        write!(out, "{byte:02x}").unwrap();
    }
    out
}

pub(super) fn digest(mut input: impl Read) -> std::io::Result<String> {
    let mut hash = Context::new(&SHA256);
    let mut bytes = vec![0; 128 * 1024];
    loop {
        let n = input.read(&mut bytes)?;
        if n == 0 {
            return Ok(hex(hash.finish()));
        }
        hash.update(&bytes[..n]);
    }
}

impl super::SuppliedUnit {
    pub fn fingerprint(path: &std::path::Path) -> Option<String> {
        std::fs::File::open(path).and_then(digest).ok()
    }

    pub fn matches_file(&self) -> bool {
        self.sha256.is_some() && self.sha256 == Self::fingerprint(&self.path)
    }
}
