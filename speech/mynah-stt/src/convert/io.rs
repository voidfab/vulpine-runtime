//! The converter's files: a bounded safetensors reader, a writer, and output that lands by rename. Written from the
//! safetensors format's description; no code of mynah's or ingot's is in it.

use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{self, BufWriter, Read as _, Seek as _, SeekFrom, Write as _},
    path::{Component, Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use anyhow::{anyhow, bail, ensure, Context as _, Result};
use serde_json::Value;
use sha2::{Digest as _, Sha256};

const MAX_SAFETENSORS_HEADER_BYTES: u64 = 64 * 1024 * 1024;
const MAX_TENSORS: usize = 65_536;
const MAX_TENSOR_NAME_BYTES: usize = 180;
const MAX_RANK: usize = 8;

static STAGE_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F64,
    BF16,
    F16,
    I8,
    U8,
    I64,
}

impl DType {
    pub(crate) fn parse(tag: &str) -> Result<Self> {
        match tag {
            "F32" => Ok(Self::F32),
            "F64" => Ok(Self::F64),
            "BF16" => Ok(Self::BF16),
            "F16" => Ok(Self::F16),
            "I8" => Ok(Self::I8),
            "U8" => Ok(Self::U8),
            "I64" => Ok(Self::I64),
            other => bail!("unsupported safetensors dtype {other:?}"),
        }
    }

    pub(crate) fn tag(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F64 => "F64",
            Self::BF16 => "BF16",
            Self::F16 => "F16",
            Self::I8 => "I8",
            Self::U8 => "U8",
            Self::I64 => "I64",
        }
    }

    pub(crate) fn byte_size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::BF16 | Self::F16 => 2,
            Self::F32 => 4,
            Self::F64 | Self::I64 => 8,
        }
    }

    pub(crate) fn is_float32_convertible(self) -> bool {
        matches!(self, Self::F32 | Self::BF16 | Self::F16)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct TensorEntry {
    pub(crate) dtype: DType,
    pub(crate) shape: Vec<u64>,
    pub(crate) n_elems: usize,
    pub(crate) start: u64,
    pub(crate) end: u64,
}

pub struct SafetensorsWriter {
    entries: Vec<(String, DType, Vec<u64>, Vec<u8>)>,
}

impl Default for SafetensorsWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl SafetensorsWriter {
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub fn push(
        &mut self,
        name: String,
        dtype: DType,
        shape: Vec<u64>,
        data: Vec<u8>,
    ) -> Result<()> {
        validate_tensor_name(&name)?;
        let expected = checked_shape_elems(&shape)?
            .checked_mul(dtype.byte_size())
            .ok_or_else(|| anyhow!("tensor {name:?} byte length overflow"))?;
        ensure!(
            data.len() == expected,
            "tensor {name:?} byte length mismatch"
        );
        self.entries.push((name, dtype, shape, data));
        Ok(())
    }

    pub fn write_atomic(&self, dir: &Path, filename: &str) -> Result<(PathBuf, u64, String)> {
        let mut header = String::from("{");
        let mut offset: u64 = 0;
        for (idx, (name, dtype, shape, data)) in self.entries.iter().enumerate() {
            if idx > 0 {
                header.push(',');
            }
            let quoted = serde_json::to_string(name).context("encode tensor name")?;
            let end = offset
                .checked_add(data.len() as u64)
                .ok_or_else(|| anyhow!("safetensors payload size overflow"))?;
            header.push_str(&quoted);
            header.push_str(":{\"dtype\":\"");
            header.push_str(dtype.tag());
            header.push_str("\",\"shape\":[");
            for (d_idx, dim) in shape.iter().enumerate() {
                if d_idx > 0 {
                    header.push(',');
                }
                header.push_str(&dim.to_string());
            }
            header.push_str("],\"data_offsets\":[");
            header.push_str(&offset.to_string());
            header.push(',');
            header.push_str(&end.to_string());
            header.push_str("]}");
            offset = end;
        }
        header.push('}');
        while !header.len().is_multiple_of(8) {
            header.push(' ');
        }
        let hbytes = header.as_bytes();
        let hlen = (hbytes.len() as u64).to_le_bytes();

        let target = dir.join(filename);
        refuse_symlink_if_exists(&target)?;
        let (staged, file) = create_private_staged(dir, filename)?;
        let mut hasher = Sha256::new();
        let mut total: u64 = 0;
        let res = (|| -> Result<()> {
            let mut w = BufWriter::new(file);
            w.write_all(&hlen)?;
            hasher.update(hlen);
            total += 8;
            w.write_all(hbytes)?;
            hasher.update(hbytes);
            total += hbytes.len() as u64;
            for (_, _, _, data) in &self.entries {
                w.write_all(data)?;
                hasher.update(data);
                total += data.len() as u64;
            }
            let file = w.into_inner().map_err(|e| e.into_error())?;
            file.sync_all()?;
            fs::rename(&staged, &target)?;
            Ok(())
        })();
        if let Err(err) = res {
            drop(fs::remove_file(&staged));
            return Err(err).with_context(|| format!("write {}", target.display()));
        }
        Ok((target, total, hex_lower(&hasher.finalize())))
    }
}

pub(crate) fn parse_safetensors_header(
    file: &mut File,
    file_len: u64,
) -> Result<(u64, BTreeMap<String, TensorEntry>)> {
    ensure!(file_len >= 8, "safetensors file truncated (< 8 bytes)");
    let mut len_buf = [0u8; 8];
    file.seek(SeekFrom::Start(0))?;
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    ensure!(
        header_len > 0 && header_len <= MAX_SAFETENSORS_HEADER_BYTES,
        "invalid safetensors header length"
    );
    let data_start = 8u64
        .checked_add(header_len)
        .ok_or_else(|| anyhow!("header length overflow"))?;
    ensure!(
        data_start <= file_len,
        "safetensors header exceeds file size"
    );

    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut header_bytes)?;
    let header_val: Value =
        serde_json::from_slice(&header_bytes).context("parse safetensors header JSON")?;
    let obj = header_val
        .as_object()
        .ok_or_else(|| anyhow!("safetensors header must be JSON object"))?;
    ensure!(
        obj.len() <= MAX_TENSORS,
        "safetensors tensor count exceeds limit"
    );

    let data_len = file_len - data_start;
    let mut tensors = BTreeMap::new();
    for (name, spec) in obj {
        if name == "__metadata__" {
            continue;
        }
        validate_tensor_name(name)?;
        let entry = spec
            .as_object()
            .ok_or_else(|| anyhow!("tensor {name:?} entry not object"))?;
        let dtype_str = entry
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("tensor {name:?} missing dtype"))?;
        let dtype = DType::parse(dtype_str)?;
        let shape_arr = entry
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow!("missing shape"))?;
        ensure!(
            shape_arr.len() <= MAX_RANK,
            "tensor {name:?} rank exceeds {MAX_RANK}"
        );
        let mut shape = Vec::with_capacity(shape_arr.len());
        for dim in shape_arr {
            shape.push(dim.as_u64().ok_or_else(|| anyhow!("invalid dimension"))?);
        }
        let n_elems = checked_shape_elems(&shape)?;
        let expected_bytes = u64::try_from(
            n_elems
                .checked_mul(dtype.byte_size())
                .ok_or_else(|| anyhow!("byte size overflow"))?,
        )
        .context("byte size overflow")?;

        let offsets = entry
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow!("missing data_offsets"))?;
        ensure!(offsets.len() == 2, "data_offsets must have 2 elements");
        let start = offsets[0]
            .as_u64()
            .ok_or_else(|| anyhow!("invalid start offset"))?;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| anyhow!("invalid end offset"))?;
        ensure!(
            start <= end && end <= data_len,
            "tensor {name:?} data_offsets out of bounds"
        );
        ensure!(
            end - start == expected_bytes,
            "tensor {name:?} data_offsets span mismatch"
        );
        tensors.insert(
            name.clone(),
            TensorEntry {
                dtype,
                shape,
                n_elems,
                start,
                end,
            },
        );
    }
    Ok((data_start, tensors))
}

pub(crate) fn read_tensor_bytes(
    file: &mut File,
    data_start: u64,
    meta: &TensorEntry,
) -> Result<Vec<u8>> {
    let abs = data_start
        .checked_add(meta.start)
        .ok_or_else(|| anyhow!("offset overflow"))?;
    let len = usize::try_from(meta.end - meta.start).context("tensor length exceeds usize")?;
    file.seek(SeekFrom::Start(abs))?;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf)?;
    Ok(buf)
}

pub(crate) fn decode_f32(raw: &[u8], dtype: DType, name: &str) -> Result<Vec<f32>> {
    match dtype {
        DType::F32 => {
            ensure!(raw.len().is_multiple_of(4), "invalid F32 byte length");
            raw.chunks_exact(4)
                .map(|c| {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    ensure!(v.is_finite(), "tensor {name:?} contains non-finite value");
                    Ok(v)
                })
                .collect()
        }
        DType::BF16 => {
            ensure!(raw.len().is_multiple_of(2), "invalid BF16 byte length");
            raw.chunks_exact(2)
                .map(|c| {
                    let v = f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16);
                    ensure!(
                        v.is_finite(),
                        "tensor {name:?} contains non-finite BF16 value"
                    );
                    Ok(v)
                })
                .collect()
        }
        DType::F16 => {
            ensure!(raw.len().is_multiple_of(2), "invalid F16 byte length");
            raw.chunks_exact(2)
                .map(|c| {
                    let v = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                    ensure!(
                        v.is_finite(),
                        "tensor {name:?} contains non-finite F16 value"
                    );
                    Ok(v)
                })
                .collect()
        }
        other => bail!("tensor {name:?} has non-float dtype {}", other.tag()),
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x3ff);
    let out = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = -14i32;
            let mut m = frac;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e + 127).unsigned_abs() << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        sign | (0xff << 23) | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

#[must_use]
pub fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn checked_shape_elems(shape: &[u64]) -> Result<usize> {
    let mut elems = 1usize;
    for &dim in shape {
        let d = usize::try_from(dim).context("dimension overflow")?;
        elems = elems
            .checked_mul(d)
            .ok_or_else(|| anyhow!("element count overflow"))?;
    }
    Ok(elems)
}

fn validate_tensor_name(name: &str) -> Result<()> {
    ensure!(
        !name.is_empty() && name.len() <= MAX_TENSOR_NAME_BYTES,
        "invalid tensor name length"
    );
    ensure!(
        !name.bytes().any(|b| b < 0x20 || b == 0x7f),
        "tensor name has control characters"
    );
    Ok(())
}

pub(crate) fn validate_safe_path(path: &Path, what: &str) -> Result<()> {
    let raw = path
        .to_str()
        .ok_or_else(|| anyhow!("{what} must be valid UTF-8"))?;
    ensure!(!raw.is_empty() && !raw.contains('\0'), "invalid {what}");
    for comp in path.components() {
        ensure!(
            !matches!(comp, Component::ParentDir),
            "refusing {what} with parent traversal (..)"
        );
    }
    Ok(())
}

pub(crate) fn validate_input_dir(dir: &Path) -> Result<()> {
    let meta = fs::symlink_metadata(dir).with_context(|| format!("stat {}", dir.display()))?;
    ensure!(
        !meta.file_type().is_symlink(),
        "refusing symlink input directory"
    );
    ensure!(meta.is_dir(), "input path is not a directory");
    Ok(())
}

pub(crate) fn refuse_symlink_if_exists(path: &Path) -> Result<()> {
    if let Ok(meta) = fs::symlink_metadata(path) {
        ensure!(
            !meta.file_type().is_symlink(),
            "refusing symlink path {}",
            path.display()
        );
    }
    Ok(())
}

pub(crate) fn open_regular_nofollow(path: &Path, label: &str) -> Result<(File, u64)> {
    let lmeta = fs::symlink_metadata(path).with_context(|| format!("stat {label}"))?;
    ensure!(!lmeta.file_type().is_symlink(), "refusing symlink {label}");
    ensure!(lmeta.is_file(), "{label} is not a regular file");
    let file = File::open(path).with_context(|| format!("open {label}"))?;
    let fmeta = file.metadata().with_context(|| format!("fstat {label}"))?;
    ensure!(fmeta.is_file(), "{label} is not a regular file");
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        ensure!(
            lmeta.dev() == fmeta.dev() && lmeta.ino() == fmeta.ino(),
            "{label} changed during open"
        );
    }
    Ok((file, fmeta.len()))
}

pub(crate) fn read_bounded_file(path: &Path, max_bytes: u64, label: &str) -> Result<Vec<u8>> {
    let (file, len) = open_regular_nofollow(path, label)?;
    ensure!(len <= max_bytes, "{label} exceeds limit {max_bytes}");
    let mut buf = Vec::with_capacity(len as usize);
    file.take(max_bytes + 1).read_to_end(&mut buf)?;
    ensure!(
        buf.len() as u64 <= max_bytes,
        "{label} exceeds limit {max_bytes}"
    );
    Ok(buf)
}

pub(crate) fn ensure_private_dir(dir: &Path) -> Result<()> {
    if let Ok(meta) = fs::symlink_metadata(dir) {
        ensure!(
            !meta.file_type().is_symlink() && meta.is_dir(),
            "refusing symlink or non-directory output"
        );
        return Ok(());
    }
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        builder.mode(0o700);
    }
    builder
        .create(dir)
        .with_context(|| format!("create {}", dir.display()))
}

fn create_private_staged(dir: &Path, stem: &str) -> io::Result<(PathBuf, File)> {
    let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = dir.join(format!(".{stem}.{}.{seq}.part", std::process::id()));
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600);
    }
    let file = opts.open(&path)?;
    Ok((path, file))
}

pub(crate) fn atomic_write_bytes(dir: &Path, filename: &str, bytes: &[u8]) -> Result<()> {
    let target = dir.join(filename);
    refuse_symlink_if_exists(&target)?;
    let (staged, mut file) = create_private_staged(dir, filename)?;
    let res = (|| -> io::Result<()> {
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::rename(&staged, &target)
    })();
    if let Err(err) = res {
        drop(fs::remove_file(&staged));
        return Err(err).with_context(|| format!("write {}", target.display()));
    }
    Ok(())
}

fn hex_lower(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
