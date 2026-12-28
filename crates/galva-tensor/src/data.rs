//! Data-loading algorithms shared by both engines.
//!
//! Batching, deterministic shuffling, deterministic glob expansion and the
//! hand-written PGM/PPM decoder are data movement, not engine logic: the
//! interpreter and compiled programs call these same functions so parity is
//! a fact of construction rather than a test-time hope.

use std::rc::Rc;

use crate::{Axis, Tensor, TensorError};

type SharedResult<T> = std::result::Result<T, TensorError>;

fn error<T>(message: impl Into<String>) -> SharedResult<T> {
    Err(TensorError(message.into()))
}

/// Group `n` consecutive examples of the leading axis into a new leading
/// `batch` axis. The short tail is dropped so no downstream shape ever
/// changes silently; the result is a fresh leaf.
pub fn batched(tensor: &Rc<Tensor>, n: usize) -> SharedResult<Rc<Tensor>> {
    if n == 0 {
        return error("`batched` needs a positive count, like `x.batched(32)`");
    }
    let Some(lead) = tensor.axes.first() else {
        return error("nothing to batch — the tensor is scalar");
    };
    if lead.size < n {
        return error(format!(
            "batched({n}) on a `{}` axis of only {} examples — nothing but a tail",
            lead.name, lead.size
        ));
    }
    let batches = lead.size / n;
    let kept = batches * n;
    // The tail drop is a real data movement when there is one — narrow first,
    // on whatever device the data lives. After it, batching itself is
    // metadata-only: row b sits at b*n*inner in both layouts.
    let trimmed = if kept == lead.size {
        tensor.clone()
    } else {
        crate::ops::narrow(tensor, &lead.name, 0, kept)?
    };
    let mut axes = vec![Axis::new("batch", batches), Axis::new(lead.name.clone(), n)];
    axes.extend(tensor.axes[1..].iter().cloned());
    trimmed.relabel_leaf(axes)
}

/// Deterministically permute the leading axis. Same seed, same order, every
/// run; the result is a fresh leaf.
pub fn shuffled(tensor: &Rc<Tensor>, seed: u64) -> SharedResult<Rc<Tensor>> {
    let Some(lead) = tensor.axes.first() else {
        return error("nothing to shuffle — the tensor is scalar");
    };
    // Fisher–Yates over a simple splitmix stream — small, deterministic, and
    // exactly what a data loader needs.
    let mut order: Vec<usize> = (0..lead.size).collect();
    let mut state = seed.wrapping_add(0x9E3779B97F4A7C15);
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as usize
    };
    for i in (1..lead.size).rev() {
        let j = next() % (i + 1);
        order.swap(i, j);
    }
    if tensor.on_cuda() {
        // The permutation is metadata — small, host-side, honest. The data
        // movement is a gather along the leading axis, which the engine runs
        // where the tensor lives.
        let idx_data: Vec<f32> = order.iter().map(|&i| i as f32).collect();
        let idx = Tensor::from_data(vec![Axis::new(lead.name.clone(), lead.size)], idx_data)?;
        let gathered = crate::ops::gather(tensor, &idx, &lead.name)?;
        // A data source is a leaf on both devices. Gather carries a tape node
        // because the same primitive is differentiable inside models; drop it
        // here so CUDA does not silently build tape the CPU branch never builds.
        return gathered.relabel_leaf(gathered.axes.clone());
    }
    let inner: usize = tensor.axes[1..].iter().map(|a| a.size).product();
    let host = tensor.host_copy()?;
    let mut data = vec![0.0f32; host.len()];
    for (dst, src) in order.iter().enumerate() {
        data[dst * inner..(dst + 1) * inner].copy_from_slice(&host[src * inner..(src + 1) * inner]);
    }
    Tensor::from_data(tensor.axes.clone(), data)
}

/// A path or a simple `*` glob — sorted so every run reads in the same order.
/// No matches is an error in plain words, never an empty corpus.
pub fn expand_glob(pattern: &str) -> SharedResult<Vec<String>> {
    if !pattern.contains('*') {
        // A bare directory reads every file inside, sorted like a glob.
        let p = std::path::Path::new(pattern);
        if p.is_dir() {
            let mut files: Vec<String> = std::fs::read_dir(p)
                .map_err(|_| TensorError(format!("cannot read `{pattern}`")))?
                .flatten()
                .filter(|e| e.path().is_file())
                .map(|e| e.path().to_string_lossy().to_string())
                .collect();
            files.sort();
            if files.is_empty() {
                return error(format!("`{pattern}` holds no files — nothing to read"));
            }
            return Ok(files);
        }
        return Ok(vec![pattern.to_string()]);
    }
    let Some(dir) = std::path::Path::new(pattern).parent() else {
        return error(format!("cannot read `{pattern}`"));
    };
    let suffix = pattern.rsplit('*').next().unwrap_or("");
    let prefix = pattern
        .rsplit('/')
        .next()
        .unwrap_or(pattern)
        .split('*')
        .next()
        .unwrap_or("")
        .to_string();
    let mut matches: Vec<String> = Vec::new();
    let entries =
        std::fs::read_dir(dir).map_err(|_| TensorError(format!("cannot read `{pattern}`")))?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with(&prefix) && name.ends_with(suffix) {
            matches.push(entry.path().to_string_lossy().to_string());
        }
    }
    matches.sort();
    if matches.is_empty() {
        return error(format!("`{pattern}` matches nothing — check the path"));
    }
    Ok(matches)
}

/// Load a directory or glob of images as `[batch, height, width, channels]`,
/// normalized to 0..1. PGM (P5) and PPM (P6) are decoded by hand; anything
/// richer is a plain-words error until the codec slice lands.
pub fn images(path: &str) -> SharedResult<Rc<Tensor>> {
    let paths = expand_glob(path)?;
    let mut tensors = Vec::new();
    for one in &paths {
        tensors.push(decode_image(one)?);
    }
    let (h, w, c) = tensors[0].0;
    if let Some((other, _)) = tensors.iter().find(|(s, _)| *s != (h, w, c)) {
        return error(format!(
            "images in one batch must share a shape — one is {}×{}×{}, another {}×{}×{}",
            h, w, c, other.0, other.1, other.2
        ));
    }
    let batch = tensors.len();
    let Some(total) = batch
        .checked_mul(h)
        .and_then(|n| n.checked_mul(w))
        .and_then(|n| n.checked_mul(c))
    else {
        return error("the image batch describes more values than this machine can count");
    };
    let mut data = Vec::with_capacity(total);
    for (_, pixels) in &tensors {
        data.extend_from_slice(pixels);
    }
    let axes = vec![
        Axis::new("batch", batch),
        Axis::new("height", h),
        Axis::new("width", w),
        Axis::new("channels", c),
    ];
    Tensor::from_data(axes, data)
}

/// Load a WAV file — or a directory/glob of them — as the audio contract of
/// SPEC §6.5.1: one file yields `[time, channels]`, a directory or glob yields
/// `[batch, time, channels]`. PCM 8/16/24/32-bit and IEEE-float 32/64 are
/// decoded by hand; anything compressed is a plain-words error naming the
/// format the file actually carries.
pub fn audio(path: &str) -> SharedResult<Rc<Tensor>> {
    let is_dir = std::path::Path::new(path).is_dir();
    let has_glob = path.contains('*');
    let paths = expand_glob(path)?;
    let mut decoded = Vec::with_capacity(paths.len());
    for one in &paths {
        decoded.push(decode_wav(one)?);
    }
    if paths.len() == 1 && !is_dir && !has_glob {
        let (t, c, data) = decoded.pop().unwrap();
        let axes = vec![Axis::new("time", t), Axis::new("channels", c)];
        return Tensor::from_data(axes, data);
    }
    let (t, c) = (decoded[0].0, decoded[0].1);
    if let Some((other_t, other_c, _)) = decoded.iter().find(|(a, b, _)| *a != t || *b != c) {
        return error(format!(
            "audio clips in one batch must share a shape — one is {t}×{c}, another {other_t}×{other_c}"
        ));
    }
    let batch = decoded.len();
    let mut data = Vec::with_capacity(batch * t * c);
    for (_, _, samples) in decoded {
        data.extend_from_slice(&samples);
    }
    let axes = vec![
        Axis::new("batch", batch),
        Axis::new("time", t),
        Axis::new("channels", c),
    ];
    Tensor::from_data(axes, data)
}

/// One decoded WAV: (time, channels, interleaved samples normalized to f32).
fn decode_wav(path: &str) -> SharedResult<(usize, usize, Vec<f32>)> {
    let bytes = std::fs::read(path).map_err(|_| TensorError(format!("cannot read `{path}`")))?;
    let bad = || TensorError(format!("`{path}` is not a well-formed WAV file"));
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(bad());
    }
    let u16 = |b: &[u8], i: usize| u16::from_le_bytes(b[i..i + 2].try_into().unwrap());
    let u32 = |b: &[u8], i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
    let mut fmt: Option<(u16, u16, u32, u16)> = None; // format, channels, rate, bits
    let mut data: Option<&[u8]> = None;
    let mut pos = 12;
    while pos + 8 <= bytes.len() {
        let size = u32(&bytes, pos + 4) as usize;
        let Some(body) = bytes.get(pos + 8..pos + 8 + size) else {
            break;
        };
        match &bytes[pos..pos + 4] {
            b"fmt " => {
                fmt = Some((
                    u16(&bytes, pos + 8),
                    u16(&bytes, pos + 10),
                    u32(&bytes, pos + 12),
                    u16(&bytes, pos + 22),
                ))
            }
            b"data" => data = Some(body),
            _ => {}
        }
        pos += 8 + size + (size % 2);
        if fmt.is_some() && data.is_some() {
            break;
        }
    }
    let Some((format, channels, _rate, bits)) = fmt else {
        return Err(bad());
    };
    let Some(data) = data else {
        return Err(bad());
    };
    let bytes_per = bits as usize / 8;
    if channels == 0 || bytes_per == 0 {
        return Err(bad());
    }
    let n = data.len() / bytes_per;
    let time = n / channels as usize;
    let n = time * channels as usize;
    let decode = |i: usize| -> SharedResult<f32> {
        let b = &data[i * bytes_per..(i + 1) * bytes_per];
        Ok(match (format, bits) {
            (1, 8) => (b[0] as f32 - 128.0) / 128.0,
            (1, 16) => i16::from_le_bytes(b[..2].try_into().unwrap()) as f32 / 32768.0,
            (1, 24) => {
                let v = (b[0] as i32) | ((b[1] as i32) << 8) | ((b[2] as i32) << 16);
                (v << 8 >> 8) as f32 / 8_388_608.0
            }
            (1, 32) => i32::from_le_bytes(b[..4].try_into().unwrap()) as f32 / 2_147_483_648.0,
            (3, 32) => f32::from_le_bytes(b[..4].try_into().unwrap()),
            (3, 64) => f64::from_le_bytes(b[..8].try_into().unwrap()) as f32,
            _ => {
                return if format == 1 {
                    error(format!(
                        "`{path}` is {bits}-bit PCM — audio decodes 8/16/24/32-bit PCM and float WAV today"
                    ))
                } else {
                    error(format!(
                        "`{path}` carries audio format {format} — audio decodes PCM and float WAV today, not compressed files"
                    ))
                };
            }
        })
    };
    let mut samples = Vec::with_capacity(n);
    for i in 0..n {
        samples.push(decode(i)?);
    }
    Ok((time, channels as usize, samples))
}

/// One decoded image: (height, width, channels) and pixels normalized to 0..1.
type DecodedImage = ((usize, usize, usize), Vec<f32>);

fn decode_image(path: &str) -> SharedResult<DecodedImage> {
    let bytes = std::fs::read(path).map_err(|_| TensorError(format!("cannot read `{path}`")))?;
    if bytes.starts_with(b"P5") || bytes.starts_with(b"P6") {
        return decode_pnm(&bytes, path);
    }
    error(format!(
        "cannot decode `{path}` — images reads PGM/PPM today; PNG and JPEG land with the codec slice"
    ))
}

fn decode_pnm(bytes: &[u8], path: &str) -> SharedResult<DecodedImage> {
    let channels = if bytes.starts_with(b"P5") { 1 } else { 3 };
    // Header: magic, width, height, maxval — whitespace-separated, `#` comments.
    let mut tokens = Vec::new();
    let mut i = 2usize;
    while tokens.len() < 3 && i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        tokens.push(
            std::str::from_utf8(&bytes[start..i])
                .unwrap_or("0")
                .to_string(),
        );
    }
    i += 1; // the single whitespace after maxval
    let bad = || TensorError(format!("`{path}` is not a well-formed PGM/PPM"));
    if tokens.len() < 3 {
        return Err(bad());
    }
    let width: usize = tokens[0].parse().map_err(|_| bad())?;
    let height: usize = tokens[1].parse().map_err(|_| bad())?;
    let maxval: f32 = tokens[2].parse().map_err(|_| bad())?;
    let Some(expect) = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(channels))
    else {
        return Err(bad());
    };
    let body = &bytes[i.min(bytes.len())..];
    if body.len() < expect {
        return Err(bad());
    }
    let pixels: Vec<f32> = body[..expect].iter().map(|b| *b as f32 / maxval).collect();
    Ok(((height, width, channels), pixels))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_drops_the_tail_as_one_metadata_step() {
        crate::placement::select_cpu();
        let x = Tensor::from_data(vec![Axis::new("n", 5)], vec![0.0, 1.0, 2.0, 3.0, 4.0]).unwrap();
        let out = batched(&x, 2).unwrap();
        assert_eq!(out.shape_words(), "batch 2 × n 2");
        assert_eq!(out.cpu(), &[0.0, 1.0, 2.0, 3.0]);
        assert!(out.node.is_none());
    }

    #[test]
    fn shuffled_is_seed_deterministic() {
        crate::placement::select_cpu();
        let x = Tensor::from_data(vec![Axis::new("n", 4)], vec![0.0, 1.0, 2.0, 3.0]).unwrap();
        let a = shuffled(&x, 7).unwrap();
        let b = shuffled(&x, 7).unwrap();
        assert_eq!(a.cpu(), b.cpu());
    }

    #[test]
    fn shuffled_on_cuda_is_device_resident_and_a_data_leaf() {
        if !galva_cuda::is_available() {
            eprintln!("skipping — no CUDA device on this machine");
            return;
        }
        crate::placement::select_cuda(0).unwrap();
        let x = Tensor::from_data(vec![Axis::new("n", 4)], vec![0.0, 1.0, 2.0, 3.0]).unwrap();
        assert!(x.on_cuda());
        let out = shuffled(&x, 7).unwrap();
        assert!(out.on_cuda(), "the permutation stays on the input's device");
        assert!(out.node.is_none(), "a data source carries no tape");
    }

    #[test]
    fn glob_is_sorted_and_no_match_is_an_error() {
        let dir = std::env::temp_dir().join(format!("galva-data-glob-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("b.txt"), b"").unwrap();
        std::fs::write(dir.join("a.txt"), b"").unwrap();
        let got = expand_glob(&format!("{}/*.txt", dir.display())).unwrap();
        assert!(got[0].ends_with("a.txt"));
        assert!(got[1].ends_with("b.txt"));
        assert!(
            expand_glob(&format!("{}/*.none", dir.display()))
                .unwrap_err()
                .0
                .contains("matches nothing")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn images_decodes_pgm_and_ppm_normalized() {
        crate::placement::select_cpu();
        let dir = std::env::temp_dir().join(format!("galva-data-img-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("one.pgm"), b"P5\n1 2\n255\n\x00\xff").unwrap();
        let gray = images(&format!("{}/one.pgm", dir.display())).unwrap();
        assert_eq!(
            gray.shape_words(),
            "batch 1 × height 2 × width 1 × channels 1"
        );
        assert_eq!(gray.cpu(), &[0.0, 1.0]);
        std::fs::write(dir.join("two.ppm"), b"P6\n1 1\n255\n\xff\x00\x7f").unwrap();
        let color = images(&format!("{}/two.ppm", dir.display())).unwrap();
        assert_eq!(
            color.shape_words(),
            "batch 1 × height 1 × width 1 × channels 3"
        );
        assert!((color.cpu()[2] - 127.0 / 255.0).abs() < 1e-6);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
