// ============================================================================
// loader.rs — Multi-Threaded Photo Preloader, Animated GIF Decoder,
// RAW Embedded-JPEG Extractor, Pure-Rust EXIF Parser & Natural Folder Sorter
// ============================================================================

use std::cmp::Ordering;
use std::collections::{HashMap, VecDeque};
use std::fs::{self, File};
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use image::codecs::gif::GifDecoder;
use image::{AnimationDecoder, RgbaImage};

pub const SUPPORTED_EXTENSIONS: &[&str] = &[
    "png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "gif", "ico", "qoi", "pnm", "ppm", "pgm",
    "pbm", "tga", // Camera RAW formats (fast embedded preview extraction)
    "cr2", "nef", "arw", "dng", "raf", "orf", "rw2", "pef", "srw",
];

pub const RAW_EXTENSIONS: &[&str] = &[
    "cr2", "nef", "arw", "dng", "raf", "orf", "rw2", "pef", "srw",
];

#[derive(Clone, Debug, Default)]
pub struct ExifInfo {
    pub make: Option<String>,
    pub model: Option<String>,
    pub lens: Option<String>,
    pub exposure_time: Option<String>,
    pub f_number: Option<String>,
    pub iso: Option<String>,
    pub focal_length: Option<String>,
    pub date_taken: Option<String>,
    pub orientation: u16, // 1..=8
}

#[derive(Clone)]
pub struct AnimFrame {
    pub image: RgbaImage,
    pub delay: Duration,
}

#[derive(Clone)]
pub struct LoadedPhoto {
    pub path: PathBuf,
    pub image: Arc<RgbaImage>,
    pub frames: Option<Arc<Vec<AnimFrame>>>,
    pub width: u32,
    pub height: u32,
    pub file_size: u64,
    pub format_label: String,
    pub exif: ExifInfo,
    pub decode_ms: f32,
}

pub struct PreloadMessage {
    pub gen_id: u64,
    pub path: PathBuf,
    pub result: Result<LoadedPhoto, String>,
}

pub struct ThumbMessage {
    pub gen_id: u64,
    pub path: PathBuf,
    pub w: usize,
    pub h: usize,
    pub rgba: Vec<u8>,
}

pub fn is_supported_image(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| SUPPORTED_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

pub fn is_raw_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| RAW_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

/// Natural human filename comparison: IMG_2.jpg < IMG_10.jpg (case-insensitive)
pub fn natural_cmp(a: &str, b: &str) -> Ordering {
    let mut ia = a.chars().peekable();
    let mut ib = b.chars().peekable();

    loop {
        match (ia.peek(), ib.peek()) {
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(&ca), Some(&cb)) => {
                if ca.is_ascii_digit() && cb.is_ascii_digit() {
                    let mut sa = String::new();
                    while let Some(&c) = ia.peek() {
                        if c.is_ascii_digit() {
                            sa.push(c);
                            ia.next();
                        } else {
                            break;
                        }
                    }
                    let mut sb = String::new();
                    while let Some(&c) = ib.peek() {
                        if c.is_ascii_digit() {
                            sb.push(c);
                            ib.next();
                        } else {
                            break;
                        }
                    }
                    let na = sa.trim_start_matches('0');
                    let nb = sb.trim_start_matches('0');
                    let ord = na
                        .len()
                        .cmp(&nb.len())
                        .then_with(|| na.cmp(nb))
                        .then_with(|| sa.len().cmp(&sb.len()));
                    if ord != Ordering::Equal {
                        return ord;
                    }
                } else {
                    let la = ca.to_ascii_lowercase();
                    let lb = cb.to_ascii_lowercase();
                    ia.next();
                    ib.next();
                    if la != lb {
                        return la.cmp(&lb);
                    }
                }
            }
        }
    }
}

pub fn scan_folder_images(dir: &Path) -> Vec<PathBuf> {
    let mut items = Vec::new();
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() && is_supported_image(&p) {
                items.push(p);
            }
        }
    }
    items.sort_by(|a, b| {
        let fa = a.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let fb = b.file_name().and_then(|s| s.to_str()).unwrap_or("");
        natural_cmp(fa, fb)
    });
    items
}

pub fn load_photo_sync(path: &Path) -> Result<LoadedPhoto, String> {
    let start = std::time::Instant::now();
    let file_size = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    // 1. Animated GIF support
    if ext == "gif" {
        if let Ok(file) = File::open(path) {
            if let Ok(decoder) = GifDecoder::new(BufReader::new(file)) {
                if let Ok(raw_frames) = decoder.into_frames().collect_frames() {
                    if !raw_frames.is_empty() {
                        let first = raw_frames[0].buffer().clone();
                        let (w, h) = (first.width(), first.height());
                        let is_animated = raw_frames.len() > 1;
                        let frames = if is_animated {
                            let list: Vec<AnimFrame> = raw_frames
                                .into_iter()
                                .map(|f| {
                                    let (num, den) = f.delay().numer_denom_ms();
                                    let ms = if den == 0 {
                                        100
                                    } else {
                                        (num / den).max(20)
                                    };
                                    AnimFrame {
                                        image: f.into_buffer(),
                                        delay: Duration::from_millis(ms as u64),
                                    }
                                })
                                .collect();
                            Some(Arc::new(list))
                        } else {
                            None
                        };
                        return Ok(LoadedPhoto {
                            path: path.to_path_buf(),
                            image: Arc::new(first),
                            frames,
                            width: w,
                            height: h,
                            file_size,
                            format_label: if is_animated {
                                "GIF (Animated)".into()
                            } else {
                                "GIF".into()
                            },
                            exif: ExifInfo::default(),
                            decode_ms: start.elapsed().as_secs_f32() * 1000.0,
                        });
                    }
                }
            }
        }
    }

    // Read bytes once for fast EXIF extraction + decoding
    let bytes = fs::read(path).map_err(|e| format!("Failed to read file: {e}"))?;
    let exif = parse_exif_from_bytes(&bytes);

    // 2. Camera RAW files: extract the largest embedded JPEG preview for instant viewing
    if is_raw_extension(path) {
        if let Some(jpeg_slice) = extract_largest_embedded_jpeg(&bytes) {
            let dyn_img = image::load_from_memory_with_format(jpeg_slice, image::ImageFormat::Jpeg)
                .map_err(|e| format!("RAW preview decode failed: {e}"))?;
            let rgba = apply_exif_orientation(dyn_img.to_rgba8(), exif.orientation);
            let (w, h) = (rgba.width(), rgba.height());
            return Ok(LoadedPhoto {
                path: path.to_path_buf(),
                image: Arc::new(rgba),
                frames: None,
                width: w,
                height: h,
                file_size,
                format_label: format!("{} (RAW Preview)", ext.to_ascii_uppercase()),
                exif,
                decode_ms: start.elapsed().as_secs_f32() * 1000.0,
            });
        }
        // Fallback: try decoding directly (e.g. uncompressed TIFF/DNG)
    }

    let dyn_img = image::load_from_memory(&bytes)
        .or_else(|_| image::open(path))
        .map_err(|e| format!("Decode failed: {e}"))?;
    let rgba = apply_exif_orientation(dyn_img.to_rgba8(), exif.orientation);
    let (w, h) = (rgba.width(), rgba.height());

    let fmt_label = match ext.as_str() {
        "jpg" | "jpeg" => "JPEG".into(),
        "png" => "PNG".into(),
        "webp" => "WebP".into(),
        "tif" | "tiff" => "TIFF".into(),
        "bmp" => "BMP".into(),
        "qoi" => "QOI".into(),
        "ico" => "ICO".into(),
        "tga" => "TGA".into(),
        other => other.to_ascii_uppercase(),
    };

    Ok(LoadedPhoto {
        path: path.to_path_buf(),
        image: Arc::new(rgba),
        frames: None,
        width: w,
        height: h,
        file_size,
        format_label: fmt_label,
        exif,
        decode_ms: start.elapsed().as_secs_f32() * 1000.0,
    })
}

fn apply_exif_orientation(img: RgbaImage, orientation: u16) -> RgbaImage {
    match orientation {
        2 => image::imageops::flip_horizontal(&img),
        3 => image::imageops::rotate180(&img),
        4 => image::imageops::flip_vertical(&img),
        5 => image::imageops::flip_horizontal(&image::imageops::rotate90(&img)),
        6 => image::imageops::rotate90(&img),
        7 => image::imageops::flip_horizontal(&image::imageops::rotate270(&img)),
        8 => image::imageops::rotate270(&img),
        _ => img,
    }
}

/// Scans a RAW file for the largest embedded JPEG stream (SOI 0xFFD8 .. EOI 0xFFD9)
fn extract_largest_embedded_jpeg(data: &[u8]) -> Option<&[u8]> {
    let mut best: Option<&[u8]> = None;
    let mut i = 0usize;
    let len = data.len();

    while i + 3 < len {
        // Look for JPEG SOI followed by a valid marker (0xFF 0xD8 0xFF)
        if data[i] == 0xFF && data[i + 1] == 0xD8 && data[i + 2] == 0xFF {
            let start = i;
            let mut j = i + 2;
            let mut valid_end = None;

            // Walk JPEG segments cleanly to find the true EOI (0xFF 0xD9)
            while j + 3 < len {
                if data[j] != 0xFF {
                    break;
                }
                while j < len && data[j] == 0xFF {
                    j += 1;
                }
                if j >= len {
                    break;
                }
                let marker = data[j];
                j += 1;

                if marker == 0xD9 {
                    valid_end = Some(j);
                    break;
                }
                if marker == 0xDA {
                    // Start of Scan: scan entropy-coded data until unescaped 0xFF 0xD9
                    while j + 1 < len {
                        if data[j] == 0xFF {
                            let next = data[j + 1];
                            if next == 0xD9 {
                                valid_end = Some(j + 2);
                                break;
                            } else if next == 0x00 || (0xD0..=0xD7).contains(&next) {
                                j += 2;
                                continue;
                            }
                        }
                        j += 1;
                    }
                    break;
                }
                if marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
                    continue;
                }
                if j + 2 > len {
                    break;
                }
                let seg_len = u16::from_be_bytes([data[j], data[j + 1]]) as usize;
                if seg_len < 2 || j + seg_len > len {
                    break;
                }
                j += seg_len;
            }

            if let Some(end) = valid_end {
                let slice = &data[start..end];
                if slice.len() > 8192 {
                    if best.map(|b| slice.len() > b.len()).unwrap_or(true) {
                        best = Some(slice);
                    }
                }
                i = end;
                continue;
            }
        }
        i += 1;
    }

    best
}

/// Spawn background preloader threads for a prioritized list of image paths
pub fn spawn_preload_batch(
    paths: Vec<PathBuf>,
    gen_id: u64,
    gen_counter: Arc<AtomicU64>,
    tx: mpsc::Sender<PreloadMessage>,
    ctx: eframe::egui::Context,
) {
    if paths.is_empty() {
        return;
    }
    thread::spawn(move || {
        for path in paths {
            if gen_counter.load(AtomicOrdering::Relaxed) != gen_id {
                return;
            }
            let result = load_photo_sync(&path);
            if gen_counter.load(AtomicOrdering::Relaxed) != gen_id {
                return;
            }
            let _ = tx.send(PreloadMessage {
                gen_id,
                path,
                result,
            });
            ctx.request_repaint();
        }
    });
}

/// Spawn parallel thumbnail decoders for Grid Gallery and Filmstrip
pub fn spawn_thumb_loader(
    paths: Vec<PathBuf>,
    gen_id: u64,
    gen_counter: Arc<AtomicU64>,
    tx: mpsc::Sender<ThumbMessage>,
    ctx: eframe::egui::Context,
) {
    if paths.is_empty() {
        return;
    }
    let workers = thread::available_parallelism()
        .map(|n| n.get().clamp(2, 6))
        .unwrap_or(4);
    let queue = Arc::new(std::sync::Mutex::new(VecDeque::from(paths)));

    for _ in 0..workers {
        let q = Arc::clone(&queue);
        let gen_counter = Arc::clone(&gen_counter);
        let tx = tx.clone();
        let ctx = ctx.clone();

        thread::spawn(move || loop {
            if gen_counter.load(AtomicOrdering::Relaxed) != gen_id {
                return;
            }
            let next_path = {
                let mut guard = match q.lock() {
                    Ok(g) => g,
                    Err(_) => return,
                };
                guard.pop_front()
            };
            let Some(path) = next_path else {
                return;
            };

            if let Some((w, h, rgba)) = decode_thumbnail(&path, 220) {
                if gen_counter.load(AtomicOrdering::Relaxed) != gen_id {
                    return;
                }
                let _ = tx.send(ThumbMessage {
                    gen_id,
                    path,
                    w,
                    h,
                    rgba,
                });
                ctx.request_repaint();
            }
        });
    }
}

fn decode_thumbnail(path: &Path, max_dim: u32) -> Option<(usize, usize, Vec<u8>)> {
    let bytes = fs::read(path).ok()?;
    let orientation = parse_exif_from_bytes(&bytes).orientation;

    let img = if is_raw_extension(path) {
        let jpeg = extract_largest_embedded_jpeg(&bytes)?;
        image::load_from_memory_with_format(jpeg, image::ImageFormat::Jpeg).ok()?
    } else {
        image::load_from_memory(&bytes).ok()?
    };

    let thumb = img.thumbnail(max_dim, max_dim).to_rgba8();
    let oriented = apply_exif_orientation(thumb, orientation);
    let (w, h) = (oriented.width() as usize, oriented.height() as usize);
    Some((w, h, oriented.into_raw()))
}

/// Moves a file safely into the FreeDesktop Trash (`~/.local/share/Trash`)
pub fn move_to_trash(path: &Path) -> Result<(), String> {
    let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let data_home = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local").join("share"))
        })
        .ok_or_else(|| "Could not determine Trash directory".to_string())?;

    let trash_dir = data_home.join("Trash");
    let files_dir = trash_dir.join("files");
    let info_dir = trash_dir.join("info");
    fs::create_dir_all(&files_dir).map_err(|e| format!("Trash files dir error: {e}"))?;
    fs::create_dir_all(&info_dir).map_err(|e| format!("Trash info dir error: {e}"))?;

    let base_name = canonical
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("image");

    let mut dest_name = base_name.to_string();
    let mut counter = 1u32;
    while files_dir.join(&dest_name).exists() || info_dir.join(format!("{dest_name}.trashinfo")).exists() {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        dest_name = format!("{base_name}.{ts}.{counter}");
        counter += 1;
    }

    let encoded_path = percent_encode_path(&canonical.to_string_lossy());
    let info_content = format!(
        "[Trash Info]\nPath={encoded_path}\nDeletionDate=2026-01-01T00:00:00\n"
    );
    fs::write(info_dir.join(format!("{dest_name}.trashinfo")), info_content)
        .map_err(|e| format!("Failed writing trashinfo: {e}"))?;

    let dest_file = files_dir.join(&dest_name);
    if fs::rename(&canonical, &dest_file).is_err() {
        // Cross-device fallback: copy then remove
        fs::copy(&canonical, &dest_file).map_err(|e| format!("Failed moving to Trash: {e}"))?;
        fs::remove_file(&canonical).map_err(|e| format!("Failed removing original: {e}"))?;
    }
    Ok(())
}

fn percent_encode_path(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

pub fn format_file_size(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.2} MB", b / MB)
    } else if b >= KB {
        format!("{:.1} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

/// Simple RAM LRU cache for decoded photos
pub struct RamPhotoCache {
    entries: HashMap<PathBuf, (u64, LoadedPhoto)>,
    tick: u64,
    capacity: usize,
}

impl RamPhotoCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            entries: HashMap::new(),
            tick: 0,
            capacity,
        }
    }

    pub fn get(&mut self, path: &Path) -> Option<LoadedPhoto> {
        self.tick += 1;
        if let Some((t, photo)) = self.entries.get_mut(path) {
            *t = self.tick;
            Some(photo.clone())
        } else {
            None
        }
    }

    pub fn contains(&self, path: &Path) -> bool {
        self.entries.contains_key(path)
    }

    pub fn insert(&mut self, photo: LoadedPhoto) {
        self.tick += 1;
        let path = photo.path.clone();
        self.entries.insert(path.clone(), (self.tick, photo));
        while self.entries.len() > self.capacity {
            let victim = self
                .entries
                .iter()
                .filter(|(k, _)| *k != &path)
                .min_by_key(|(_, (t, _))| *t)
                .map(|(k, _)| k.clone());
            if let Some(k) = victim {
                self.entries.remove(&k);
            } else {
                break;
            }
        }
    }

    pub fn remove(&mut self, path: &Path) {
        self.entries.remove(path);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

// ============================================================================
// Pure-Rust Lightweight EXIF Parser (JPEG APP1 & TIFF/RAW Headers)
// Zero external dependencies — parses Orientation, Camera, Lens, Exposure, ISO
// ============================================================================

pub fn parse_exif_from_bytes(data: &[u8]) -> ExifInfo {
    // 1. Direct TIFF header (TIFF, CR2, NEF, ARW, DNG, ORF)
    if data.len() >= 8
        && ((data[0] == b'I' && data[1] == b'I') || (data[0] == b'M' && data[1] == b'M'))
    {
        return parse_tiff_exif(data);
    }

    // 2. JPEG APP1 "Exif\0\0" segment
    if data.len() >= 4 && data[0] == 0xFF && data[1] == 0xD8 {
        let mut i = 2usize;
        while i + 4 < data.len() {
            if data[i] != 0xFF {
                break;
            }
            while i < data.len() && data[i] == 0xFF {
                i += 1;
            }
            if i >= data.len() {
                break;
            }
            let marker = data[i];
            i += 1;
            if marker == 0xDA || marker == 0xD9 {
                break;
            }
            if i + 2 > data.len() {
                break;
            }
            let seg_len = u16::from_be_bytes([data[i], data[i + 1]]) as usize;
            if seg_len < 2 || i + seg_len > data.len() {
                break;
            }
            let seg_data = &data[i + 2..i + seg_len];
            if marker == 0xE1 && seg_data.len() > 6 && &seg_data[0..6] == b"Exif\0\0" {
                return parse_tiff_exif(&seg_data[6..]);
            }
            i += seg_len;
        }
    }

    // 3. WebP EXIF chunk (RIFF....WEBP ... EXIF)
    if data.len() >= 12 && &data[0..4] == b"RIFF" && &data[8..12] == b"WEBP" {
        let mut i = 12usize;
        while i + 8 <= data.len() {
            let chunk_id = &data[i..i + 4];
            let chunk_len =
                u32::from_le_bytes([data[i + 4], data[i + 5], data[i + 6], data[i + 7]]) as usize;
            let payload_start = i + 8;
            let payload_end = (payload_start + chunk_len).min(data.len());
            if chunk_id == b"EXIF" && payload_end > payload_start {
                let payload = &data[payload_start..payload_end];
                if payload.starts_with(b"Exif\0\0") {
                    return parse_tiff_exif(&payload[6..]);
                }
                return parse_tiff_exif(payload);
            }
            i = payload_start + chunk_len + (chunk_len & 1);
        }
    }

    ExifInfo::default()
}

fn parse_tiff_exif(tiff: &[u8]) -> ExifInfo {
    let mut info = ExifInfo::default();
    if tiff.len() < 8 {
        return info;
    }
    let le = match &tiff[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return info,
    };

    let read_u16 = |off: usize| -> Option<u16> {
        if off + 2 > tiff.len() {
            return None;
        }
        Some(if le {
            u16::from_le_bytes([tiff[off], tiff[off + 1]])
        } else {
            u16::from_be_bytes([tiff[off], tiff[off + 1]])
        })
    };
    let read_u32 = |off: usize| -> Option<u32> {
        if off + 4 > tiff.len() {
            return None;
        }
        Some(if le {
            u32::from_le_bytes([tiff[off], tiff[off + 1], tiff[off + 2], tiff[off + 3]])
        } else {
            u32::from_be_bytes([tiff[off], tiff[off + 1], tiff[off + 2], tiff[off + 3]])
        })
    };

    let Some(ifd0_off) = read_u32(4).map(|v| v as usize) else {
        return info;
    };

    let mut exif_ifd_off: Option<usize> = None;

    let read_ascii = |val_off: usize, count: usize| -> Option<String> {
        if count == 0 || val_off + count > tiff.len() {
            return None;
        }
        let s = String::from_utf8_lossy(&tiff[val_off..val_off + count])
            .trim_end_matches('\0')
            .trim()
            .to_string();
        if s.is_empty() {
            None
        } else {
            Some(s)
        }
    };

    let read_rational = |val_off: usize| -> Option<(u32, u32)> {
        let num = read_u32(val_off)?;
        let den = read_u32(val_off + 4)?;
        if den == 0 {
            None
        } else {
            Some((num, den))
        }
    };

    let parse_ifd = |ifd_off: usize, info: &mut ExifInfo, sub_exif: &mut Option<usize>| {
        let Some(num_entries) = read_u16(ifd_off).map(|v| v as usize) else {
            return;
        };
        for idx in 0..num_entries.min(256) {
            let e_off = ifd_off + 2 + idx * 12;
            if e_off + 12 > tiff.len() {
                break;
            }
            let Some(tag) = read_u16(e_off) else { continue };
            let Some(ftype) = read_u16(e_off + 2) else {
                continue;
            };
            let Some(count) = read_u32(e_off + 4).map(|v| v as usize) else {
                continue;
            };
            let type_size = match ftype {
                1 | 2 | 6 | 7 => 1usize,
                3 | 8 => 2,
                4 | 9 | 11 => 4,
                5 | 10 | 12 => 8,
                _ => continue,
            };
            let byte_len = count.saturating_mul(type_size);
            let val_off = if byte_len <= 4 {
                e_off + 8
            } else {
                match read_u32(e_off + 8) {
                    Some(v) => v as usize,
                    None => continue,
                }
            };

            match tag {
                0x010F if ftype == 2 => info.make = read_ascii(val_off, count),
                0x0110 if ftype == 2 => info.model = read_ascii(val_off, count),
                0x0112 if ftype == 3 => {
                    if let Some(v) = read_u16(val_off) {
                        info.orientation = v;
                    }
                }
                0x8769 if ftype == 4 => {
                    if let Some(v) = read_u32(val_off) {
                        *sub_exif = Some(v as usize);
                    }
                }
                0x829A if ftype == 5 => {
                    if let Some((num, den)) = read_rational(val_off) {
                        if num > 0 && num < den {
                            let inv = (den as f64 / num as f64).round() as u32;
                            info.exposure_time = Some(format!("1/{inv} s"));
                        } else {
                            let secs = num as f64 / den as f64;
                            info.exposure_time = Some(format!("{secs:.2} s"));
                        }
                    }
                }
                0x829D if ftype == 5 => {
                    if let Some((num, den)) = read_rational(val_off) {
                        let f = num as f64 / den as f64;
                        info.f_number = Some(format!("f/{f:.1}"));
                    }
                }
                0x8827 if ftype == 3 => {
                    if let Some(v) = read_u16(val_off) {
                        info.iso = Some(format!("ISO {v}"));
                    }
                }
                0x9003 if ftype == 2 => info.date_taken = read_ascii(val_off, count),
                0x920A if ftype == 5 => {
                    if let Some((num, den)) = read_rational(val_off) {
                        let mm = num as f64 / den as f64;
                        info.focal_length = Some(format!("{mm:.0} mm"));
                    }
                }
                0xA434 if ftype == 2 => info.lens = read_ascii(val_off, count),
                _ => {}
            }
        }
    };

    parse_ifd(ifd0_off, &mut info, &mut exif_ifd_off);
    if let Some(sub_off) = exif_ifd_off {
        let mut dummy = None;
        parse_ifd(sub_off, &mut info, &mut dummy);
    }
    info
}
