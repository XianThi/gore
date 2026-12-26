//! Encryption key recovery.
//!
//! The Godot exporter embeds the 256 bit PCK encryption key inside the game binary.
//! Recovering it is a matter of finding the right 32 bytes in the binary; the only hard
//! part is telling a real key from 11 million random windows.
//!
//! This module uses the pack itself as an oracle: the file table is encrypted with
//! AES-256-CFB and starts with the length of the first file path, so decrypting the
//! first blocks with a candidate key produces either a plausible path header or garbage.
//! That turns the search into a cheap, parallel filter with a definitive final check
//! (the MD5 of the decrypted table).

use std::ops::Range;

use anyhow::Context;
use rayon::prelude::*;

use crate::crypto::{self, KEY_LEN};
use crate::pck::Pck;

/// Strictness of the plaintext filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    /// The first path must look like a real path (path characters, not starting with a
    /// separator). This is what an exported pack produces.
    Strict,
    /// The first path must use path characters only.
    Loose,
    /// The first path must be printable ASCII.
    Weak,
    /// The first path may contain any non-control bytes, including UTF-8 (a pack whose first
    /// file has an accented or non-Latin name). This is the loosest structural filter: it
    /// leans almost entirely on the file-table length field and the final MD5 verification.
    Utf8,
}
/// A candidate key that decrypts an encrypted **file** (not the directory table)
/// is verified definitively via the plaintext MD5 stored in the pack entry.
#[derive(Debug, Clone)]
struct FileVerify {
    expected_md5: [u8; 16],
    /// Plaintext byte length, so trailing AES block padding can be trimmed
    /// before the MD5 comparison.
    plaintext_len: usize,
}
/// Knows what a decrypted file table header must look like.
#[derive(Debug, Clone)]
pub struct Oracle {
    iv: [u8; crypto::IV_LEN],
    /// First blocks of the encrypted file table.
    ct: Vec<u8>,
    /// `Some` → file-content mode (`test` is definitive via MD5).
    /// `None` → file-table mode (structural check plus the caller's verification).
    file: Option<FileVerify>,
}

impl Oracle {
    /// Builds the oracle from the encrypted file table of a pack.
    pub fn new(dir_data: &[u8]) -> Option<Oracle> {
        let (blob, _) = crypto::EncryptedBlob::parse(dir_data)?;
        Some(Oracle {
            iv: blob.iv,
            ct: blob.ciphertext,
            file: None,
        })
    }

    /// Builds the oracle from the encrypted content of one file entry.
    ///
    /// `raw` must be the whole encrypted blob as stored in the pack:
    /// `md5(16) || plaintext length (u64) || iv(16) || ciphertext`. Both the plaintext
    /// length and the MD5 are read from that header, so the pack entry's `size` may follow
    /// either convention (Godot writes the plaintext length, some tools and delta packs
    /// write the on-disk length). `entry_md5` is used only when the header MD5 is all
    /// zeros, which happens for a few hand-built packs.
    pub fn from_file(raw: &[u8], entry_md5: [u8; 16]) -> Option<Oracle> {
        let (blob, _) = crypto::EncryptedBlob::parse(raw)?;
        if blob.plaintext_len == 0 {
            return None;
        }
        let expected_md5 = if blob.plaintext_md5.iter().any(|&b| b != 0) {
            blob.plaintext_md5
        } else if entry_md5.iter().any(|&b| b != 0) {
            entry_md5
        } else {
            return None;
        };
        Some(Oracle {
            iv: blob.iv,
            ct: blob.ciphertext,
            file: Some(FileVerify {
                expected_md5,
                plaintext_len: blob.plaintext_len as usize,
            }),
        })
    }

    /// True when the oracle verifies file content instead of the file table.
    pub fn is_file_mode(&self) -> bool {
        self.file.is_some()
    }

    /// Tests whether `key` decrypts the file table into a plausible path header.
    pub fn test(&self, key: &[u8; KEY_LEN], tier: Tier) -> Option<u8> {
        if let Some(f) = &self.file {
            return self.test_file(key, f, tier);
        }
        self.test_table(key, tier)
    }
    /// Decrypts the first blocks of the table with `key` and checks the structure.
    ///
    /// Returns the score of the match (higher is better) or `None` when the plaintext
    /// cannot be a file table header.
    fn test_table(&self, key: &[u8; KEY_LEN], tier: Tier) -> Option<u8> {
        if self.ct.len() < 32 {
            return None;
        }
        // First block: [u32 path_len][path bytes...]
        let ks0 = crypto::aes_encrypt_block(key, &self.iv);
        let mut pt0 = [0u8; 16];
        for i in 0..16 {
            pt0[i] = self.ct[i] ^ ks0[i];
        }
        let len = u32::from_le_bytes(pt0[0..4].try_into().ok()?);
        if !(4..=1 << 20).contains(&len) || len % 4 != 0 {
            return None;
        }
        let path_bytes = (len as usize - 4).min(12);
        let path = &pt0[4..4 + path_bytes];
        // Per-byte validity depends on the tier: UTF-8 allows high bytes, the rest require
        // path characters.
        let byte_ok = |b: u8| match tier {
            Tier::Utf8 => b >= 0x20, // any printable or high byte, no control characters
            _ => is_path_byte(b),
        };
        for &b in path {
            if !byte_ok(b) {
                return None;
            }
        }
        match tier {
            Tier::Strict => {
                // A real path never starts with a separator or a control character.
                if !is_path_start(pt0[4]) {
                    return None;
                }
                Some(4)
            }
            Tier::Loose => Some(3),
            Tier::Weak => {
                for &b in path {
                    if !(0x20..=0x7e).contains(&b) {
                        return None;
                    }
                }
                Some(2)
            }
            Tier::Utf8 => Some(1),
        }
    }

    /// Decrypts the first block of a file with `key`, then the whole file, and checks the MD5.
    ///
    /// The first block is a gate: pack contents are text (`.gd`, `.json`, `.tres`, `.tscn`) or a
    /// known binary header, so a wrong key is rejected for the price of one AES block instead of
    /// a whole CFB pass plus a hash. Without it the file oracle would cost more per candidate
    /// than the table oracle, which matters when the key is only ever stored as 32 raw bytes.
    fn test_file(&self, key: &[u8; KEY_LEN], f: &FileVerify, tier: Tier) -> Option<u8> {
        // Only the first tier assumes text: pack contents are mostly scripts and text
        // resources, so a wrong key usually produces control bytes or NULs at once. The looser
        // tiers run without the gate, so an encrypted binary asset that starts with arbitrary
        // bytes cannot hide the key.
        let first = f.plaintext_len.min(16).min(self.ct.len());
        if tier == Tier::Strict && first > 0 {
            // Only the real plaintext bytes: the tail of the block is CFB padding, which is a
            // run of NULs for every key and would reject the true one.
            let block = crypto::cfb_decrypt(&self.ct[..16.min(self.ct.len())], key, &self.iv);
            let head = &block[..first];
            let text = head
                .iter()
                .all(|&b| (0x20..=0x7e).contains(&b) || b >= 0x80 || b == b'\n' || b == b'\t');
            let known = head.starts_with(b"GDSC")
                || head.starts_with(b"RSRC")
                || head.starts_with(b"GDRE")
                || head.starts_with(&[0x89, b'P', b'N', b'G'])
                || head.starts_with(&[0x1f, 0x8b, 0x08, 0x00]);
            if !text && !known {
                return None;
            }
        }
        let plain = crypto::cfb_decrypt(&self.ct, key, &self.iv);
        let plain = plain.get(..f.plaintext_len)?;
        (crypto::md5(plain) == f.expected_md5).then_some(100)
    }
}

/// Builds a file-content oracle from an already opened pack.
///
/// Packs whose directory is stored in the clear (`dir_encrypted() == false`) still encrypt
/// individual files; without a key the file table is readable, so one of those files can be
/// used as the oracle. The smallest such file is picked so every candidate key costs one
/// short AES-CFB pass plus one MD5 instead of a whole table parse.
///
/// The blob is read straight from the pack. Its offset is `data_offset` (entry offsets are
/// relative to the file base, not to the start of the pack — the single most common way this
/// oracle is built wrong) and its length comes from the 40 byte blob header, because the pack
/// entry's `size` may be either the plaintext length or the on-disk length.
pub fn oracle_for_pack(pack_data: &[u8], pck: &Pck) -> anyhow::Result<Option<Oracle>> {
    let entry = pck
        .entries
        .iter()
        .filter(|e| e.encrypted() && !e.removed() && e.size > 0)
        .min_by_key(|e| e.size);
    let Some(entry) = entry else {
        return Ok(None);
    };

    let start = pck.data_offset(entry) as usize;
    let head_end = start
        .checked_add(crypto::EncryptedBlob::HEADER_SIZE)
        .context("encrypted entry offset overflowed")?;
    let head = pack_data.get(start..head_end).with_context(|| {
        format!(
            "encrypted entry `{}` starts past the end of the pack (offset {start})",
            entry.path
        )
    })?;
    let header = crypto::EncryptedBlob::parse_header(head)
        .with_context(|| format!("entry `{}` has no encrypted-blob header", entry.path))?;
    let raw = pack_data
        .get(start..start + header.total_len())
        .with_context(|| format!("encrypted blob of `{}` is truncated", entry.path))?;

    Ok(Oracle::from_file(raw, entry.md5))
}


#[inline]
fn is_path_start(b: u8) -> bool {
    matches!(b, b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'.' | b'_')
}

#[inline]
fn is_path_byte(b: u8) -> bool {
    matches!(b, b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'.' | b'_' | b'/' | b':' | b'-' | b' ')
}

/// A key candidate found in a binary.
#[derive(Debug, Clone)]
pub struct KeyHit {
    /// Offset inside the scanned file.
    pub offset: u64,
    pub key: [u8; KEY_LEN],
    pub score: u8,
}

/// Size of the slices the scan is cut into so every CPU core gets work.
///
/// The key search is overwhelmingly dominated by the whole-file passes, which are a single
/// `Range` covering the entire binary. Iterating that range on one thread leaves every other
/// core idle, so the range is split into chunks of this size (with a `KEY_LEN - 1` overlap so
/// a key straddling a chunk boundary is still seen) and the chunks are run in parallel.
const CHUNK: usize = 1 << 20; // 1 MiB

/// How many distinct byte values a window must have to be worth an AES probe, in the passes
/// where the cheap pre-filter is enabled. A real AES-256 key is 32 random bytes, so it has
/// close to 32 distinct values; long runs of zeros or repeated padding (most of `.rodata`)
/// are rejected before the expensive key schedule. The exhaustive final passes disable this
/// so even a degenerate key (all zeros, a repeated byte) is still found.
const MIN_DISTINCT_BYTES: usize = 12;

/// True when the 32 byte window has enough distinct values to plausibly be a random key.
#[inline]
fn passes_prefilter(win: &[u8]) -> bool {
    let mut seen = [false; 256];
    let mut distinct = 0usize;
    for &b in win {
        if !seen[b as usize] {
            seen[b as usize] = true;
            distinct += 1;
            if distinct >= MIN_DISTINCT_BYTES {
                return true;
            }
        }
    }
    false
}

/// Cuts `ranges` into parallel-friendly chunks of at most [`CHUNK`] bytes, each overlapping
/// the next by `KEY_LEN - 1` so no candidate key is missed at a boundary.
fn chunks(ranges: &[Range<usize>], data_len: usize) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    for range in ranges {
        let start = range.start;
        let end = range.end.min(data_len);
        if end < start + KEY_LEN {
            continue;
        }
        let mut off = start;
        while off + KEY_LEN <= end {
            let chunk_end = (off + CHUNK).min(end);
            out.push(off..chunk_end);
            if chunk_end == end {
                break;
            }
            // Step back so a key spanning the cut is covered by the next chunk too.
            off = chunk_end - (KEY_LEN - 1);
        }
    }
    out
}

/// Sweeps one chunk, calling `accept` on every window that passes the structural oracle (and
/// the pre-filter, when enabled). Returns the first accepted hit.
#[inline]
fn sweep_chunk(
    data: &[u8],
    oracle: &Oracle,
    chunk: &Range<usize>,
    step: usize,
    tier: Tier,
    prefilter: bool,
    accept: &impl Fn(&[u8; KEY_LEN]) -> bool,
) -> Option<KeyHit> {
    let end = chunk.end.min(data.len());
    let mut off = chunk.start;
    while off + KEY_LEN <= end {
        let win = &data[off..off + KEY_LEN];
        if !prefilter || passes_prefilter(win) {
            let mut key = [0u8; KEY_LEN];
            key.copy_from_slice(win);
            if let Some(score) = oracle.test(&key, tier) {
                if accept(&key) {
                    return Some(KeyHit {
                        offset: off as u64,
                        key,
                        score,
                    });
                }
            }
        }
        off += step;
    }
    None
}

/// Scans `data` for a 32 byte window that decrypts the file table into a plausible path.
///
/// `ranges` restricts the search to interesting regions of the file (data sections).
/// `step` is the distance between candidate offsets: `8` is a good first pass because
/// data blobs are usually aligned, `1` is the exhaustive pass.
pub fn scan(
    data: &[u8],
    oracle: &Oracle,
    ranges: &[Range<usize>],
    step: usize,
    tier: Tier,
) -> Option<KeyHit> {
    let step = step.max(1);
    let chunks = chunks(ranges, data.len());
    chunks
        .par_iter()
        .find_map_any(|chunk| sweep_chunk(data, oracle, chunk, step, tier, false, &|_| true))
}

/// Same as [`scan`], but every candidate that passes the structural filter is confirmed by
/// `verify` (which must decrypt the real file table). Only a true key can pass that check,
/// so the result is guaranteed to be correct.
///
/// `prefilter` skips low-entropy windows before the AES probe; leave it off for the final
/// exhaustive pass so a degenerate key is never missed.
pub fn scan_verified(
    data: &[u8],
    oracle: &Oracle,
    ranges: &[Range<usize>],
    step: usize,
    tier: Tier,
    prefilter: bool,
    verify: &(impl Fn(&[u8; KEY_LEN]) -> bool + Sync),
) -> Option<KeyHit> {
    let step = step.max(1);
    let chunks = chunks(ranges, data.len());
    chunks
        .par_iter()
        .find_map_any(|chunk| sweep_chunk(data, oracle, chunk, step, tier, prefilter, verify))
}

/// A key written as 64 ASCII hex characters, the form many builds embed instead of raw bytes.
pub const HEX_KEY_LEN: usize = KEY_LEN * 2;

#[inline]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Parses a 64 byte ASCII hex window into a key (`None` if any byte is not a hex digit).
#[inline]
fn hex_window_key(win: &[u8]) -> Option<[u8; KEY_LEN]> {
    let mut key = [0u8; KEY_LEN];
    for (i, byte) in key.iter_mut().enumerate() {
        let hi = hex_val(win[i * 2])?;
        let lo = hex_val(win[i * 2 + 1])?;
        *byte = (hi << 4) | lo;
    }
    Some(key)
}

/// Sweeps one chunk for hex encoded keys. Cheaper than the raw sweep per window (the hex
/// digit test rejects almost every offset without an AES probe), so it runs first.
#[inline]
fn sweep_hex_chunk(
    data: &[u8],
    oracle: &Oracle,
    chunk: &Range<usize>,
    step: usize,
    tier: Tier,
    verify: &impl Fn(&[u8; KEY_LEN]) -> bool,
) -> Option<KeyHit> {
    let end = chunk.end.min(data.len());
    let mut off = chunk.start;
    while off + HEX_KEY_LEN <= end {
        if let Some(key) = hex_window_key(&data[off..off + HEX_KEY_LEN]) {
            if let Some(score) = oracle.test(&key, tier) {
                if verify(&key) {
                    return Some(KeyHit {
                        offset: off as u64,
                        key,
                        score,
                    });
                }
            }
        }
        off += step;
    }
    None
}

/// Scans `data` for a 32 byte key stored as a 64 character ASCII hex string.
///
/// Copying the key as text out of a decompiled script, a config file or a `.wasm` data
/// segment is at least as common as embedding the raw 32 bytes, and the two forms are
/// indistinguishable to the raw sweep: this pass parses each hex window and reverts to the
/// same oracle, so nothing else has to change.
pub fn scan_hex(
    data: &[u8],
    oracle: &Oracle,
    ranges: &[Range<usize>],
    step: usize,
    tier: Tier,
    verify: &(impl Fn(&[u8; KEY_LEN]) -> bool + Sync),
) -> Option<KeyHit> {
    let step = step.max(1);
    let chunks = hex_chunks(ranges, data.len());
    chunks
        .par_iter()
        .find_map_any(|chunk| sweep_hex_chunk(data, oracle, chunk, step, tier, verify))
}

/// Same as [`chunks`], but overlapping by `HEX_KEY_LEN - 1` for the wider hex windows.
fn hex_chunks(ranges: &[Range<usize>], data_len: usize) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    for range in ranges {
        let start = range.start;
        let end = range.end.min(data_len);
        if end < start + HEX_KEY_LEN {
            continue;
        }
        let mut off = start;
        while off + HEX_KEY_LEN <= end {
            let chunk_end = (off + CHUNK).min(end);
            out.push(off..chunk_end);
            if chunk_end == end {
                break;
            }
            off = chunk_end - (HEX_KEY_LEN - 1);
        }
    }
    out
}

/// Tries a list of passwords, using the two ways Godot derives a key from a password.
pub fn try_passwords(oracle: &Oracle, passwords: &[String]) -> Option<KeyHit> {
    for password in passwords {
        let mut candidates: Vec<[u8; KEY_LEN]> = Vec::new();
        // 1) md5(password) as 32 ASCII hex characters (FileAccessEncrypted::open_and_parse_password).
        candidates.push(crypto::key_from_password(password));
        // 2) The password itself, zero padded to 32 bytes.
        let mut padded = [0u8; KEY_LEN];
        let bytes = password.as_bytes();
        let n = bytes.len().min(KEY_LEN);
        padded[..n].copy_from_slice(&bytes[..n]);
        candidates.push(padded);
        // 3) A 64 character hex password used verbatim as the key.
        if let Some(key) = crypto::parse_hex_key(password) {
            candidates.push(key);
        }
        for key in candidates {
            for tier in [Tier::Strict, Tier::Loose, Tier::Weak, Tier::Utf8] {
                if let Some(score) = oracle.test(&key, tier) {
                    return Some(KeyHit {
                        offset: 0,
                        key,
                        score,
                    });
                }
            }
        }
    }
    None
}

/// A small built-in word list, used when no `--wordlist` is given.
pub const DEFAULT_PASSWORDS: &[&str] = &[
    "godot",
    "godotengine",
    "godot4",
    "godot3",
    "encryption",
    "encrypt",
    "password",
    "secret",
    "test",
    "key",
    "admin",
    "123456",
    "12345678",
    "qwerty",
    "letmein",
    "abc123",
    "0000000000000000000000000000000000000000000000000000000000000000",
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a synthetic encrypted file table so the oracle can be tested end to end.
    fn synthetic_table(path: &str) -> (Vec<u8>, [u8; KEY_LEN]) {
        let key = [0x42u8; KEY_LEN];
        let mut path_bytes = path.as_bytes().to_vec();
        let pad = (4 - (path_bytes.len() % 4)) % 4;
        path_bytes.extend(std::iter::repeat(0u8).take(pad));
        let mut plain = Vec::new();
        plain.extend_from_slice(&(path_bytes.len() as u32).to_le_bytes());
        plain.extend_from_slice(&path_bytes);

        let iv = [0x11u8; 16];
        // Godot pads the plaintext to a multiple of 16 before encrypting it.
        let mut padded = plain.clone();
        while padded.len() % 16 != 0 {
            padded.push(0);
        }
        let ct = crypto::cfb_encrypt(&padded, &key, &iv);
        let mut blob = Vec::new();
        blob.extend_from_slice(&crypto::md5(&plain));
        blob.extend_from_slice(&(plain.len() as u64).to_le_bytes());
        blob.extend_from_slice(&iv);
        blob.extend_from_slice(&ct);
        (blob, key)
    }

    #[test]
    fn oracle_accepts_the_right_key_only() {
        let (blob, key) = synthetic_table("res://icon.svg");
        let oracle = Oracle::new(&blob).unwrap();
        assert!(oracle.test(&key, Tier::Strict).is_some());
        assert!(oracle.test(&[0u8; KEY_LEN], Tier::Weak).is_none());
    }

    #[test]
    fn finds_a_key_hidden_in_a_blob() {
        let (blob, key) = synthetic_table("res://levels/mirraxis/mirraxis.tscn");
        let oracle = Oracle::new(&blob).unwrap();
        let mut data = vec![0xAAu8; 4096];
        data[1234..1234 + KEY_LEN].copy_from_slice(&key);
        let range = 0..data.len();
        let hit = scan(
            &data,
            &oracle,
            std::slice::from_ref(&range),
            1,
            Tier::Strict,
        )
        .unwrap();
        assert_eq!(hit.offset, 1234);
        assert_eq!(hit.key, key);
    }

    #[test]
    fn utf8_tier_accepts_a_non_ascii_first_path() {
        // A pack whose first file has an accented name: the stricter tiers reject it, the
        // UTF-8 tier does not.
        // The non-ASCII bytes fall within the first path bytes the oracle inspects.
        let (blob, key) = synthetic_table("res://áéíóú.tscn");
        let oracle = Oracle::new(&blob).unwrap();
        assert!(oracle.test(&key, Tier::Strict).is_none());
        assert!(oracle.test(&key, Tier::Weak).is_none());
        assert!(oracle.test(&key, Tier::Utf8).is_some());
    }

    #[test]
    fn finds_a_key_straddling_a_chunk_boundary() {
        // The whole-file passes are cut into CHUNK-sized slices; a key sitting across a cut
        // must still be found thanks to the overlap.
        let (blob, key) = synthetic_table("res://main.tscn");
        let oracle = Oracle::new(&blob).unwrap();
        let off = CHUNK - 16; // straddles the first/second chunk boundary
        let mut data = vec![0x00u8; CHUNK + 4096];
        data[off..off + KEY_LEN].copy_from_slice(&key);
        let range = 0..data.len();
        let hit = scan(
            &data,
            &oracle,
            std::slice::from_ref(&range),
            1,
            Tier::Strict,
        )
        .unwrap();
        assert_eq!(hit.offset as usize, off);
        assert_eq!(hit.key, key);
    }

    #[test]
    fn prefilter_rejects_low_entropy_but_keeps_real_keys() {
        assert!(!passes_prefilter(&[0u8; KEY_LEN]));
        assert!(!passes_prefilter(&[0xABu8; KEY_LEN]));
        assert!(passes_prefilter(&[
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
            24, 25, 26, 27, 28, 29, 30, 31
        ]));
    }
}
