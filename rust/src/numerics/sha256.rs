//! SHA-256 (FIPS 180-4) — a dependency-free, `unsafe`-free implementation.
//!
//! Added for the GOLDEN-FIXTURE harness (`crate::cli::golden`): a frozen fixture must carry a
//! content digest of every input it was minted against, so the verifier can tell "the QUESTION
//! changed" (fixture stale) apart from "the ANSWER changed" (engine regressed).  FNV-1a
//! (`engine::trajectory_fnv1a`) is the right tool for a cheap per-move tripwire but is not a
//! content-addressing hash; a 64-bit non-cryptographic digest over a whole model file is not a
//! basis for "these bytes are the bytes I was minted against".
//!
//! ## Why in-crate rather than a dependency
//! The digests must agree with the ones the mint path computes in Node
//! (`crypto.createHash('sha256')`), and SHA-256 is specified exactly — so an independent
//! implementation AGREEING with Node is itself a cross-check, whereas pulling `sha2` would add a
//! dependency to the wasm build for a test-tier concern.  The standard FIPS vectors are pinned
//! below, and the golden harness's first `verify` re-computes every digest the mint wrote in Node,
//! so a defect here cannot pass silently.
//!
//! Pure integer arithmetic (no floats, no transcendentals) ⇒ no `detm`/libm seam, and bit-identical
//! on every target by construction.

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Streaming SHA-256 state.  `update` any number of times, then `hex()`.
pub struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Sha256 {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total: 0,
        }
    }

    pub fn update(&mut self, data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u64);
        let mut i = 0;
        // Top off a partial block first.
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            i = take;
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while i + 64 <= data.len() {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[i..i + 64]);
            self.compress(&block);
            i += 64;
        }
        if i < data.len() {
            let rest = data.len() - i;
            self.buf[..rest].copy_from_slice(&data[i..]);
            self.buf_len = rest;
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for t in 0..16 {
            w[t] = u32::from_be_bytes([
                block[4 * t],
                block[4 * t + 1],
                block[4 * t + 2],
                block[4 * t + 3],
            ]);
        }
        for t in 16..64 {
            let s0 = w[t - 15].rotate_right(7) ^ w[t - 15].rotate_right(18) ^ (w[t - 15] >> 3);
            let s1 = w[t - 2].rotate_right(17) ^ w[t - 2].rotate_right(19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16]
                .wrapping_add(s0)
                .wrapping_add(w[t - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = self.h;
        for t in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[t])
                .wrapping_add(w[t]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        let add = [a, b, c, d, e, f, g, hh];
        for i in 0..8 {
            self.h[i] = self.h[i].wrapping_add(add[i]);
        }
    }

    /// Finalise and return the lowercase 64-char hex digest.
    pub fn hex(mut self) -> String {
        let bits = self.total.wrapping_mul(8);
        self.update_raw_pad(bits);
        let mut s = String::with_capacity(64);
        for word in self.h {
            for b in word.to_be_bytes() {
                s.push(char::from_digit((b >> 4) as u32, 16).unwrap());
                s.push(char::from_digit((b & 0xf) as u32, 16).unwrap());
            }
        }
        s
    }

    fn update_raw_pad(&mut self, bits: u64) {
        // 0x80 then zeros to 56 mod 64, then the 64-bit big-endian bit length.
        let mut pad: Vec<u8> = vec![0x80];
        let rem = (self.buf_len + 1) % 64;
        let zeros = if rem <= 56 { 56 - rem } else { 120 - rem };
        pad.extend(std::iter::repeat_n(0u8, zeros));
        pad.extend_from_slice(&bits.to_be_bytes());
        // `update` would re-count these into `total`; `total` is already captured in `bits`.
        let saved = self.total;
        self.update(&pad);
        self.total = saved;
    }
}

/// One-shot: `sha256_hex(b"abc")` → `"ba7816bf..."`.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    h.hex()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The FIPS 180-4 / NIST CAVS vectors.  These are the ONLY thing standing between the golden
    /// harness and a digest that is self-consistent but wrong (which would make every `input_digest`
    /// agree with itself and disagree with the Node-side mint).
    #[test]
    fn sha256_matches_the_published_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // 1,000,000 × 'a' — exercises the multi-block streaming path and the >2^20-bit length field.
        let mut h = Sha256::new();
        for _ in 0..1000 {
            h.update(&[b'a'; 1000]);
        }
        assert_eq!(
            h.hex(),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    /// Chunking must not change the digest — the golden harness streams a file in one `update` but
    /// the canonical-bundle digest streams many small ones.
    #[test]
    fn sha256_is_chunking_invariant() {
        let data: Vec<u8> = (0..300u32).map(|i| (i % 251) as u8).collect();
        let one = sha256_hex(&data);
        for chunk in [1usize, 7, 63, 64, 65, 128] {
            let mut h = Sha256::new();
            for part in data.chunks(chunk) {
                h.update(part);
            }
            assert_eq!(h.hex(), one, "chunk size {chunk}");
        }
    }
}
