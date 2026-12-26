//! Extraction of the pack contents to disk.

use std::collections::HashSet;
use std::fs;
use std::path::{Component, Path, PathBuf};

use anyhow::{bail, Context, Result};
use rayon::prelude::*;

use crate::crypto::{self, KEY_LEN};
use crate::pck::{Pck, PckEntry};

/// Result of an extraction run.
#[derive(Debug, Default, Clone)]
pub struct ExtractStats {
    pub written: usize,
    pub skipped: usize,
    pub decrypted: usize,
    /// Files whose gzip wrapper was removed because [`ExtractOptions::gunzip`] was set.
    pub decompressed: usize,
    pub checksum_errors: Vec<String>,
}

/// Decompresses a gzip stream, or `None` when the bytes are not a valid one.
fn gunzip(raw: &[u8]) -> Option<Vec<u8>> {
    use std::io::Read;
    let mut out = Vec::new();
    flate2::read::GzDecoder::new(raw).read_to_end(&mut out).ok()?;
    Some(out)
}

/// Turns a `res://` style path into a safe relative path.
pub fn safe_relative_path(raw: &str) -> Option<PathBuf> {
    let mut path = PathBuf::new();
    if let Some(rest) = raw.strip_prefix("res://") {
        for part in rest.split('/') {
            if part.is_empty() {
                continue;
            }
            path.push(part);
        }
    } else if let Some(rest) = raw.strip_prefix("user://") {
        path.push("@@user@@");
        for part in rest.split('/') {
            if part.is_empty() {
                continue;
            }
            path.push(part);
        }
    } else {
        for part in raw.split('/') {
            if part.is_empty() {
                continue;
            }
            path.push(part);
        }
    }
    // Reject anything that tries to escape the output directory.
    for component in path.components() {
        match component {
            Component::Normal(_) => {}
            _ => return None,
        }
    }
    if path.as_os_str().is_empty() {
        None
    } else {
        Some(path)
    }
}

/// Decodes a single entry's bytes: decrypting the `FileAccessEncrypted` blob when the entry
/// is encrypted, or slicing the plaintext out of the pack otherwise. Returns the bytes,
/// whether decryption happened, and the plaintext length the pack expects.
fn decode_entry(
    data: &[u8],
    pck: &Pck,
    entry: &PckEntry,
    key: Option<&[u8; KEY_LEN]>,
) -> Result<(Vec<u8>, bool, u64)> {
    let start = pck.data_offset(entry) as usize;
    if entry.encrypted() {
        let key = key.with_context(|| {
            format!("file '{}' is encrypted but no key was supplied", entry.path)
        })?;
        // For encrypted files the pack entry stores the *plaintext* size, while the data on
        // disk is the `FileAccessEncrypted` blob: header + padded ciphertext. The blob header
        // is authoritative — some packs (and repacked/delta packs) store the on-disk length in
        // the entry instead, so trusting `entry.size` here would flag good files as corrupt.
        let head = data
            .get(start..start + crypto::EncryptedBlob::HEADER_SIZE)
            .with_context(|| format!("the encrypted file '{}' is truncated", entry.path))?;
        let mut blob = crypto::EncryptedBlob::parse_header(head)
            .with_context(|| format!("cannot parse the encrypted file '{}'", entry.path))?;
        let expected = blob.plaintext_len;
        let need = blob.total_len();
        let raw = data
            .get(start..start + need)
            .with_context(|| format!("the encrypted file '{}' is truncated", entry.path))?;
        blob.ciphertext = raw[crypto::EncryptedBlob::HEADER_SIZE..need].to_vec();
        let plain = blob.decrypt(key).with_context(|| {
            format!(
                "cannot decrypt '{}': wrong key or corrupted data (MD5 mismatch)",
                entry.path
            )
        })?;
        Ok((plain, true, expected))
    } else {
        let end = start
            .checked_add(entry.size as usize)
            .context("file offset overflow")?;
        let raw = data.get(start..end).with_context(|| {
            format!(
                "file '{}' lies outside the pack (offset {start}, size {})",
                entry.path, entry.size
            )
        })?;
        Ok((raw.to_vec(), false, entry.size))
    }
}

/// Decrypts and verifies one encrypted entry, returning its path.
///
/// Used by `gore info` as a post-recovery sanity check: a key that satisfies the oracle but
/// fails on the real files (for instance because the oracle came from a stale entry) would
/// otherwise only surface later, halfway through an extraction.
pub fn verify_one_encrypted(
    data: &[u8],
    pck: &Pck,
    key: &[u8; KEY_LEN],
) -> Result<Option<String>> {
    let entry = pck
        .entries
        .iter()
        .filter(|e| e.encrypted() && !e.removed())
        .min_by_key(|e| e.size);
    let Some(entry) = entry else {
        return Ok(None);
    };
    let (content, _, expected) = decode_entry(data, pck, entry, Some(key))?;
    if content.len() as u64 != expected {
        bail!(
            "decrypted '{}' is {} bytes, the pack says {}",
            entry.path,
            content.len(),
            expected
        );
    }
    Ok(Some(entry.path.clone()))
}

/// Knobs for [`extract_with`].
#[derive(Debug, Clone, Copy, Default)]
pub struct ExtractOptions {
    /// Rewrite gzip streams (magic `1f 8b`) to their decompressed content.
    ///
    /// Some games ship their JSON tables pre-compressed inside the pack and decompress them at
    /// runtime; keeping the bytes faithful is the right default, but a human sifting through
    /// the output wants readable JSON.
    pub gunzip: bool,
}

/// Extracts every file of the pack into `out_dir`.
///
/// Decryption, checksum verification and writing run in parallel across entries (they are
/// independent), after the needed directories are created up front to avoid a race.
pub fn extract(
    data: &[u8],
    pck: &Pck,
    out_dir: &Path,
    key: Option<&[u8; KEY_LEN]>,
) -> Result<ExtractStats> {
    extract_with(data, pck, out_dir, key, ExtractOptions::default())
}

/// Same as [`extract`], with explicit options.
pub fn extract_with(
    data: &[u8],
    pck: &Pck,
    out_dir: &Path,
    key: Option<&[u8; KEY_LEN]>,
    opts: ExtractOptions,
) -> Result<ExtractStats> {
    // Resolve the destination path of every writable entry; drop removed/unsafe ones.
    let mut jobs: Vec<(&PckEntry, PathBuf)> = Vec::with_capacity(pck.entries.len());
    let mut skipped = 0usize;
    for entry in &pck.entries {
        match (entry.removed(), safe_relative_path(&entry.path)) {
            (false, Some(rel)) => jobs.push((entry, out_dir.join(rel))),
            _ => skipped += 1,
        }
    }

    // Create the parent directories once, sequentially, so parallel writes never race to make
    // the same folder.
    let mut dirs: HashSet<&Path> = HashSet::new();
    for (_, abs) in &jobs {
        if let Some(parent) = abs.parent() {
            dirs.insert(parent);
        }
    }
    for dir in dirs {
        fs::create_dir_all(dir)
            .with_context(|| format!("cannot create directory {}", dir.display()))?;
    }

    // Decode, verify and write every file in parallel.
    let results: Vec<Result<(bool, bool, Option<String>)>> = jobs
        .par_iter()
        .map(|(entry, abs)| {
            let (mut content, decrypted, expected) = decode_entry(data, pck, entry, key)?;
            // Godot 3.x packs do not store a real MD5 (it is left empty), so it is only
            // checked when the pack actually provides one. The length comes from the blob
            // header for encrypted files, so a pack that stores on-disk sizes in the table
            // does not produce spurious checksum errors.
            let has_md5 = entry.md5.iter().any(|&b| b != 0);
            let checksum_error = (has_md5
                && (content.len() as u64 != expected || crypto::md5(&content) != entry.md5))
                .then(|| entry.path.clone());
            // The checksum above runs on the bytes as stored: a gzip rewrite must not hide a
            // genuine mismatch behind a changed length.
            let decompressed = if opts.gunzip && content.starts_with(&[0x1f, 0x8b]) {
                match gunzip(&content) {
                    Some(plain) => {
                        content = plain;
                        true
                    }
                    None => false,
                }
            } else {
                false
            };
            fs::write(abs, &content).with_context(|| format!("cannot write {}", abs.display()))?;
            Ok((decrypted, decompressed, checksum_error))
        })
        .collect();

    let mut stats = ExtractStats {
        skipped,
        ..Default::default()
    };
    for r in results {
        let (decrypted, decompressed, checksum_error) = r?;
        stats.written += 1;
        if decrypted {
            stats.decrypted += 1;
        }
        if decompressed {
            stats.decompressed += 1;
        }
        if let Some(path) = checksum_error {
            stats.checksum_errors.push(path);
        }
    }
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitises_paths() {
        assert_eq!(
            safe_relative_path("res://icon.svg").unwrap(),
            PathBuf::from("icon.svg")
        );
        assert_eq!(
            safe_relative_path("res://a/b/c.png").unwrap(),
            PathBuf::from("a/b/c.png")
        );
        assert!(safe_relative_path("res://../../etc/passwd").is_none());
    }
}
