// ============================================================================
// main.rs — VulkanPhoto Viewer V1.0
// Ultra-Fast Vulkan GPU Photo Viewer for Linux:
//   • Sub-millisecond folder flipping via Multi-Thread Preload + VRAM LRU Cache
//   • Physics-Smooth 1600% Zoom-to-Cursor + Automatic Crisp Pixel Grid
//   • Auto-Hide Floating Glass "Ghost HUD" + Fullscreen Zen Viewing
//   • 120 FPS GPU Thumbnail Grid Gallery (G) & Filmstrip (T)
//   • Pure-Rust EXIF Inspector (I), RAW Preview, Animated GIF & Slideshow (S)
//   • One-Click Handoff to VulkanPhoto Studio (E) & Safe Trash (Del)
// ============================================================================

mod gpu;
mod loader;
mod shader;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use eframe::egui::{
    self, Align, Color32, ColorImage, CornerRadius, Id, Layout, Pos2, Rect, RichText, Sense,
    Stroke, TextureHandle, Vec2,
};
use eframe::egui_wgpu;
use eframe::wgpu;

use crate::gpu::{ViewParams, VulkanViewerGpu};
use crate::loader::{
    format_file_size, is_supported_image, load_photo_sync, move_to_trash, scan_folder_images,
    spawn_preload_batch, spawn_thumb_loader, LoadedPhoto, PreloadMessage, RamPhotoCache,
    ThumbMessage,
};

struct ViewerPaintCallback {
    params: ViewParams,
}

impl egui_wgpu::CallbackTrait for ViewerPaintCallback {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(gpu) = resources.get_mut::<VulkanViewerGpu>() {
            let mut p = self.params;
            p.out_linear = if gpu.target_is_srgb { 1.0 } else { 0.0 };
            queue.write_buffer(&gpu.uniform_buf, 0, bytemuck::bytes_of(&p));
        }
        Vec::new()
    }

    fn paint(
        &self,
        info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        if let Some(gpu) = resources.get::<VulkanViewerGpu>() {
            if let Some(bg) = gpu.active_bind_group() {
                let vp = info.viewport_in_pixels();
                render_pass.set_viewport(
                    vp.left_px as f32,
                    vp.top_px as f32,
                    vp.width_px.max(1) as f32,
                    vp.height_px.max(1) as f32,
                    0.0,
                    1.0,
                );
                render_pass.set_pipeline(&gpu.render_pipeline);
                render_pass.set_bind_group(0, bg, &[]);
                render_pass.draw(0..3, 0..1);
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BgMode {
    StudioDark,
    PureBlack,
    NeutralGray,
}

impl BgMode {
    fn next(self) -> Self {
        match self {
            Self::StudioDark => Self::PureBlack,
            Self::PureBlack => Self::NeutralGray,
            Self::NeutralGray => Self::StudioDark,
        }
    }

    fn as_f32(self) -> f32 {
        match self {
            Self::StudioDark => 0.0,
            Self::PureBlack => 1.0,
            Self::NeutralGray => 2.0,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::StudioDark => "Studio Dark",
            Self::PureBlack => "Pure Black",
            Self::NeutralGray => "Neutral Gray",
        }
    }
}

struct VulkanPhotoViewerApp {
    // Active photo & folder navigation
    folder_images: Vec<PathBuf>,
    folder_idx: usize,
    current_photo: Option<LoadedPhoto>,
    pending_target: Option<PathBuf>,
    ram_cache: RamPhotoCache,

    // Async preloader & thumbnail workers
    preload_tx: mpsc::Sender<PreloadMessage>,
    preload_rx: mpsc::Receiver<PreloadMessage>,
    preload_gen: Arc<AtomicU64>,

    thumb_tx: mpsc::Sender<ThumbMessage>,
    thumb_rx: mpsc::Receiver<ThumbMessage>,
    thumb_gen: Arc<AtomicU64>,
    thumbs: HashMap<PathBuf, TextureHandle>,
    thumbs_folder_loaded: Option<PathBuf>,

    // Smooth camera state (physics-eased zoom & pan)
    zoom: f32,
    target_zoom: f32,
    pan: Vec2,
    target_pan: Vec2,
    rot90: i32,
    flip_h: bool,
    flip_v: bool,
    bg_mode: BgMode,
    show_pixel_grid: bool,
    last_viewport: Vec2,
    photo_fade: f32,

    // Animation (GIF) & Slideshow
    anim_idx: usize,
    anim_paused: bool,
    anim_next_at: Instant,
    slideshow: bool,
    slideshow_interval: Duration,
    slideshow_next_at: Instant,

    // UI Panels & Auto-Hide Ghost HUD
    grid_mode: bool,
    grid_filter: String,
    grid_tile_size: f32,
    show_filmstrip: bool,
    show_info: bool,
    fullscreen: bool,
    hud_alpha: f32,
    last_pointer_move: Instant,
    last_pointer_pos: Option<Pos2>,
    pointer_over_hud: bool,

    // Inspector & Diagnostics
    gpu_name: String,
    vram_cached_count: usize,
    hover_pixel: Option<(u32, u32, [u8; 4])>,
    toast_msg: Option<(String, Instant)>,
    last_frame: Instant,
    fps_smooth: f32,
    initial_arg: Option<PathBuf>,
    initialized: bool,
}

impl VulkanPhotoViewerApp {
    fn new(cc: &eframe::CreationContext<'_>, initial_arg: Option<PathBuf>) -> Self {
        apply_viewer_theme(&cc.egui_ctx);

        let rs = cc
            .wgpu_render_state
            .as_ref()
            .expect("VulkanPhoto Viewer requires wgpu (Vulkan) backend");
        let gpu_name = rs.adapter.get_info().name.clone();
        let gpu = VulkanViewerGpu::new(&rs.device, &rs.queue, rs.target_format);
        rs.renderer.write().callback_resources.insert(gpu);

        let (preload_tx, preload_rx) = mpsc::channel();
        let (thumb_tx, thumb_rx) = mpsc::channel();
        let now = Instant::now();

        Self {
            folder_images: Vec::new(),
            folder_idx: 0,
            current_photo: None,
            pending_target: None,
            ram_cache: RamPhotoCache::new(11),

            preload_tx,
            preload_rx,
            preload_gen: Arc::new(AtomicU64::new(0)),

            thumb_tx,
            thumb_rx,
            thumb_gen: Arc::new(AtomicU64::new(0)),
            thumbs: HashMap::new(),
            thumbs_folder_loaded: None,

            zoom: 1.0,
            target_zoom: 1.0,
            pan: Vec2::ZERO,
            target_pan: Vec2::ZERO,
            rot90: 0,
            flip_h: false,
            flip_v: false,
            bg_mode: BgMode::StudioDark,
            show_pixel_grid: true,
            last_viewport: Vec2::new(1280.0, 760.0),
            photo_fade: 1.0,

            anim_idx: 0,
            anim_paused: false,
            anim_next_at: now,
            slideshow: false,
            slideshow_interval: Duration::from_millis(3500),
            slideshow_next_at: now,

            grid_mode: false,
            grid_filter: String::new(),
            grid_tile_size: 176.0,
            show_filmstrip: false,
            show_info: false,
            fullscreen: false,
            hud_alpha: 1.0,
            last_pointer_move: now,
            last_pointer_pos: None,
            pointer_over_hud: false,

            gpu_name,
            vram_cached_count: 0,
            hover_pixel: None,
            toast_msg: None,
            last_frame: now,
            fps_smooth: 60.0,
            initial_arg,
            initialized: false,
        }
    }

    fn set_toast(&mut self, msg: impl Into<String>) {
        self.toast_msg = Some((msg.into(), Instant::now()));
    }

    fn oriented_dims(&self) -> (f32, f32) {
        let Some(ref photo) = self.current_photo else {
            return (1.0, 1.0);
        };
        let r = self.rot90.rem_euclid(4);
        if r == 1 || r == 3 {
            (photo.height.max(1) as f32, photo.width.max(1) as f32)
        } else {
            (photo.width.max(1) as f32, photo.height.max(1) as f32)
        }
    }

    fn fit_scale(&self, vp: Vec2) -> f32 {
        let (dw, dh) = self.oriented_dims();
        (vp.x.max(1.0) / dw).min(vp.y.max(1.0) / dh)
    }

    /// True optical pixel magnification ratio (1.0 == 100% 1:1 native pixels)
    fn actual_pixel_scale(&self, zoom: f32, vp: Vec2) -> f32 {
        self.fit_scale(vp) * zoom
    }

    fn zoom_for_actual_scale(&self, actual_scale: f32, vp: Vec2) -> f32 {
        let fs = self.fit_scale(vp).max(1e-4);
        actual_scale / fs
    }

    fn clamp_zoom(&self, z: f32, vp: Vec2) -> f32 {
        let min_z = self.zoom_for_actual_scale(0.10, vp).min(0.10).max(0.05);
        let max_z = self.zoom_for_actual_scale(16.0, vp).max(16.0);
        z.clamp(min_z, max_z)
    }

    fn reset_view(&mut self, instant: bool) {
        self.target_zoom = 1.0;
        self.target_pan = Vec2::ZERO;
        if instant {
            self.zoom = 1.0;
            self.pan = Vec2::ZERO;
        }
    }

    fn zoom_around_point(&mut self, new_target_zoom: f32, screen_pos: Pos2, vp_rect: Rect) {
        let clamped = self.clamp_zoom(new_target_zoom, vp_rect.size());
        let rel = screen_pos - vp_rect.center();
        let ratio = clamped / self.target_zoom.max(1e-4);
        self.target_pan = rel - (rel - self.target_pan) * ratio;
        self.target_zoom = clamped;
        if (self.target_zoom - 1.0).abs() < 0.015 {
            self.target_pan *= 0.25;
        }
    }

    fn open_path(&mut self, path: &Path, ctx: &egui::Context, rs: &egui_wgpu::RenderState) {
        if path.is_dir() {
            let images = scan_folder_images(path);
            if images.is_empty() {
                self.set_toast("No supported images found in this folder");
                return;
            }
            self.folder_images = images;
            self.folder_idx = 0;
            self.grid_mode = true;
            self.start_thumbnails_if_needed(ctx);
            let first = self.folder_images[0].clone();
            self.select_photo_path(first, ctx, rs, true);
            return;
        }

        if !path.is_file() {
            self.set_toast(format!("File not found: {}", path.display()));
            return;
        }

        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if let Some(parent) = canonical.parent() {
            let images = scan_folder_images(parent);
            if !images.is_empty() {
                let idx = images
                    .iter()
                    .position(|p| std::fs::canonicalize(p).unwrap_or_else(|_| p.clone()) == canonical)
                    .unwrap_or(0);
                self.folder_images = images;
                self.folder_idx = idx;
                self.thumbs_folder_loaded = None;
                self.thumbs.clear();
            } else {
                self.folder_images = vec![canonical.clone()];
                self.folder_idx = 0;
            }
        } else {
            self.folder_images = vec![canonical.clone()];
            self.folder_idx = 0;
        }

        self.grid_mode = false;
        self.select_photo_path(canonical, ctx, rs, true);
        if self.show_filmstrip {
            self.start_thumbnails_if_needed(ctx);
        }
    }

    fn select_index(&mut self, idx: usize, ctx: &egui::Context, rs: &egui_wgpu::RenderState) {
        if self.folder_images.is_empty() {
            return;
        }
        let wrapped = idx % self.folder_images.len();
        self.folder_idx = wrapped;
        let target = self.folder_images[wrapped].clone();
        self.select_photo_path(target, ctx, rs, false);
    }

    fn step_photo(&mut self, delta: isize, ctx: &egui::Context, rs: &egui_wgpu::RenderState) {
        if self.folder_images.is_empty() {
            return;
        }
        let len = self.folder_images.len() as isize;
        let next = ((self.folder_idx as isize + delta).rem_euclid(len)) as usize;
        self.select_index(next, ctx, rs);
        if self.slideshow {
            self.slideshow_next_at = Instant::now() + self.slideshow_interval;
        }
    }

    fn select_photo_path(
        &mut self,
        path: PathBuf,
        ctx: &egui::Context,
        rs: &egui_wgpu::RenderState,
        sync_if_uncached: bool,
    ) {
        self.rot90 = 0;
        self.flip_h = false;
        self.flip_v = false;
        self.reset_view(true);

        // 1. Instant path: already decoded in RAM (and probably hot in VRAM too!)
        if let Some(photo) = self.ram_cache.get(&path) {
            self.activate_loaded_photo(photo, rs);
            self.schedule_neighbor_preload(ctx);
            return;
        }

        // 2. First-launch sync path so opening from Dolphin shows frame 1 instantly
        if sync_if_uncached {
            match load_photo_sync(&path) {
                Ok(photo) => {
                    self.ram_cache.insert(photo.clone());
                    self.activate_loaded_photo(photo, rs);
                    self.schedule_neighbor_preload(ctx);
                    return;
                }
                Err(e) => {
                    self.set_toast(format!("Open failed: {e}"));
                    return;
                }
            }
        }

        // 3. Async high-priority path so UI never stutters even on giant 50MP TIFFs
        self.pending_target = Some(path.clone());
        let gen_id = self.preload_gen.fetch_add(1, Ordering::Relaxed) + 1;
        let mut batch = vec![path];
        batch.extend(self.collect_uncached_neighbors());
        spawn_preload_batch(
            batch,
            gen_id,
            Arc::clone(&self.preload_gen),
            self.preload_tx.clone(),
            ctx.clone(),
        );
    }

    fn activate_loaded_photo(&mut self, photo: LoadedPhoto, rs: &egui_wgpu::RenderState) {
        self.pending_target = None;
        self.anim_idx = 0;
        self.anim_paused = false;
        if let Some(ref frames) = photo.frames {
            let delay = frames
                .first()
                .map(|f| f.delay)
                .unwrap_or(Duration::from_millis(80));
            self.anim_next_at = Instant::now() + delay;
        }

        let mut renderer = rs.renderer.write();
        if let Some(gpu) = renderer.callback_resources.get_mut::<VulkanViewerGpu>() {
            if photo.frames.is_some() {
                gpu.set_dynamic_image(&rs.device, &rs.queue, &photo.image);
            } else {
                if !gpu.has_cached(&photo.path) {
                    gpu.upload_to_cache(&rs.device, &rs.queue, photo.path.clone(), &photo.image);
                }
                gpu.activate_cached(&photo.path);
            }
            self.vram_cached_count = gpu.vram_cached_count();
        }
        drop(renderer);

        self.photo_fade = 0.85;
        self.current_photo = Some(photo);
    }

    fn collect_uncached_neighbors(&self) -> Vec<PathBuf> {
        let len = self.folder_images.len();
        if len <= 1 {
            return Vec::new();
        }
        let offsets: [isize; 4] = [1, -1, 2, -2];
        let mut out = Vec::new();
        for d in offsets {
            let idx = ((self.folder_idx as isize + d).rem_euclid(len as isize)) as usize;
            let p = &self.folder_images[idx];
            if !self.ram_cache.contains(p) && !out.contains(p) {
                out.push(p.clone());
            }
        }
        out
    }

    fn schedule_neighbor_preload(&self, ctx: &egui::Context) {
        let batch = self.collect_uncached_neighbors();
        if batch.is_empty() {
            return;
        }
        let gen_id = self.preload_gen.fetch_add(1, Ordering::Relaxed) + 1;
        spawn_preload_batch(
            batch,
            gen_id,
            Arc::clone(&self.preload_gen),
            self.preload_tx.clone(),
            ctx.clone(),
        );
    }

    fn start_thumbnails_if_needed(&mut self, ctx: &egui::Context) {
        let folder = self
            .folder_images
            .first()
            .and_then(|p| p.parent())
            .map(Path::to_path_buf);
        if folder.is_none() || folder == self.thumbs_folder_loaded {
            return;
        }
        self.thumbs_folder_loaded = folder;
        self.thumbs.clear();

        // Prioritize thumbnails near the current index first!
        let len = self.folder_images.len();
        let mut ordered = Vec::with_capacity(len);
        for offset in 0..len {
            let right = self.folder_idx + offset;
            if right < len {
                ordered.push(self.folder_images[right].clone());
            }
            if offset > 0 && self.folder_idx >= offset {
                ordered.push(self.folder_images[self.folder_idx - offset].clone());
            }
        }
        let gen_id = self.thumb_gen.fetch_add(1, Ordering::Relaxed) + 1;
        spawn_thumb_loader(
            ordered,
            gen_id,
            Arc::clone(&self.thumb_gen),
            self.thumb_tx.clone(),
            ctx.clone(),
        );
    }

    fn drain_background_workers(&mut self, ctx: &egui::Context, rs: &egui_wgpu::RenderState) {
        let active_preload_gen = self.preload_gen.load(Ordering::Relaxed);
        let mut uploaded_any = false;
        while let Ok(msg) = self.preload_rx.try_recv() {
            if msg.gen_id != active_preload_gen {
                continue;
            }
            match msg.result {
                Ok(photo) => {
                    let is_target = self.pending_target.as_ref() == Some(&photo.path);
                    self.ram_cache.insert(photo.clone());

                    // Upload static neighbor photos straight into Vulkan VRAM cache!
                    if photo.frames.is_none() && !is_target {
                        let mut renderer = rs.renderer.write();
                        if let Some(gpu) = renderer.callback_resources.get_mut::<VulkanViewerGpu>()
                        {
                            gpu.upload_to_cache(
                                &rs.device,
                                &rs.queue,
                                photo.path.clone(),
                                &photo.image,
                            );
                            self.vram_cached_count = gpu.vram_cached_count();
                            uploaded_any = true;
                        }
                    }

                    if is_target {
                        self.activate_loaded_photo(photo, rs);
                        self.schedule_neighbor_preload(ctx);
                    }
                }
                Err(e) => {
                    if self.pending_target.as_ref() == Some(&msg.path) {
                        self.pending_target = None;
                        self.set_toast(format!("Failed to decode image: {e}"));
                    }
                }
            }
        }
        if uploaded_any {
            ctx.request_repaint();
        }

        // Drain up to 12 decoded thumbnails per frame so UI stays locked at 120+ FPS
        let active_thumb_gen = self.thumb_gen.load(Ordering::Relaxed);
        let mut count = 0;
        while count < 12 {
            match self.thumb_rx.try_recv() {
                Ok(msg) => {
                    if msg.gen_id != active_thumb_gen {
                        continue;
                    }
                    let color_img = ColorImage::from_rgba_unmultiplied([msg.w, msg.h], &msg.rgba);
                    let handle = ctx.load_texture(
                        format!("thumb_{}", msg.path.display()),
                        color_img,
                        egui::TextureOptions::LINEAR,
                    );
                    self.thumbs.insert(msg.path, handle);
                    count += 1;
                }
                Err(_) => break,
            }
        }
        if count > 0 {
            ctx.request_repaint();
        }
    }

    fn update_animation_and_slideshow(&mut self, ctx: &egui::Context, rs: &egui_wgpu::RenderState) {
        let now = Instant::now();

        // Animated GIF frame advancement
        if !self.grid_mode && !self.anim_paused {
            if let Some(ref photo) = self.current_photo {
                if let Some(ref frames) = photo.frames {
                    if frames.len() > 1 {
                        if now >= self.anim_next_at {
                            self.anim_idx = (self.anim_idx + 1) % frames.len();
                            let frame = &frames[self.anim_idx];
                            self.anim_next_at = now + frame.delay;

                            let mut renderer = rs.renderer.write();
                            if let Some(gpu) =
                                renderer.callback_resources.get_mut::<VulkanViewerGpu>()
                            {
                                gpu.set_dynamic_image(&rs.device, &rs.queue, &frame.image);
                            }
                        }
                        let wait = self.anim_next_at.saturating_duration_since(now);
                        ctx.request_repaint_after(wait.min(Duration::from_millis(50)));
                    }
                }
            }
        }

        // Slideshow auto-advance
        if self.slideshow && !self.grid_mode && self.folder_images.len() > 1 {
            if now >= self.slideshow_next_at {
                self.step_photo(1, ctx, rs);
            } else {
                let wait = self.slideshow_next_at.saturating_duration_since(now);
                ctx.request_repaint_after(wait.min(Duration::from_millis(250)));
            }
        }
    }

    fn copy_current_to_clipboard(&mut self) {
        let Some(ref photo) = self.current_photo else {
            return;
        };
        let img = photo.image.as_ref();
        match arboard::Clipboard::new() {
            Ok(mut cb) => {
                let data = arboard::ImageData {
                    width: img.width() as usize,
                    height: img.height() as usize,
                    bytes: std::borrow::Cow::Borrowed(img.as_raw()),
                };
                match cb.set_image(data) {
                    Ok(_) => self.set_toast("Copied full-resolution image to clipboard"),
                    Err(e) => self.set_toast(format!("Clipboard error: {e}")),
                }
            }
            Err(e) => self.set_toast(format!("Clipboard unavailable: {e}")),
        }
    }

    fn open_in_vulkanphoto_studio(&mut self) {
        let Some(ref photo) = self.current_photo else {
            return;
        };
        let path_str = photo.path.to_string_lossy().to_string();
        let in_flatpak = std::env::var_os("FLATPAK_ID").is_some();

        let launched = if in_flatpak {
            Command::new("flatpak-spawn")
                .args([
                    "--host",
                    "flatpak",
                    "run",
                    "io.github.leumicard_code.VulkanPhotoStudio",
                    &path_str,
                ])
                .spawn()
                .is_ok()
        } else {
            Command::new("flatpak")
                .args([
                    "run",
                    "io.github.leumicard_code.VulkanPhotoStudio",
                    &path_str,
                ])
                .spawn()
                .or_else(|_| Command::new("vulkanphoto-studio").arg(&path_str).spawn())
                .is_ok()
        };

        if launched {
            self.set_toast("Opening in VulkanPhoto Studio...");
        } else {
            self.set_toast("VulkanPhoto Studio not found");
        }
    }

    fn open_containing_folder(&mut self) {
        let Some(ref photo) = self.current_photo else {
            return;
        };
        let Some(dir) = photo.path.parent() else {
            return;
        };
        let dir_str = dir.to_string_lossy().to_string();
        let in_flatpak = std::env::var_os("FLATPAK_ID").is_some();
        let ok = if in_flatpak {
            Command::new("flatpak-spawn")
                .args(["--host", "xdg-open", &dir_str])
                .spawn()
                .is_ok()
        } else {
            Command::new("xdg-open").arg(&dir_str).spawn().is_ok()
        };
        if !ok {
            self.set_toast("Could not launch file manager");
        }
    }

    fn trash_current_photo(&mut self, ctx: &egui::Context, rs: &egui_wgpu::RenderState) {
        let Some(photo) = self.current_photo.clone() else {
            return;
        };
        let name = photo
            .path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("photo")
            .to_string();

        match move_to_trash(&photo.path) {
            Ok(_) => {
                self.ram_cache.remove(&photo.path);
                self.thumbs.remove(&photo.path);
                {
                    let mut renderer = rs.renderer.write();
                    if let Some(gpu) = renderer.callback_resources.get_mut::<VulkanViewerGpu>() {
                        gpu.invalidate_path(&photo.path);
                        self.vram_cached_count = gpu.vram_cached_count();
                    }
                }
                self.folder_images.retain(|p| p != &photo.path);
                if self.folder_images.is_empty() {
                    self.current_photo = None;
                    self.folder_idx = 0;
                } else {
                    self.folder_idx = self.folder_idx.min(self.folder_images.len() - 1);
                    self.select_index(self.folder_idx, ctx, rs);
                }
                self.set_toast(format!("Moved to Trash: {name}"));
            }
            Err(e) => self.set_toast(format!("Trash failed: {e}")),
        }
    }

    fn open_file_dialog(&mut self, ctx: &egui::Context, rs: &egui_wgpu::RenderState) {
        let file = rfd::FileDialog::new()
            .set_title("Open Photo")
            .add_filter(
                "Images & RAW",
                &[
                    "png", "jpg", "jpeg", "webp", "gif", "bmp", "tif", "tiff", "qoi", "ico",
                    "tga", "cr2", "nef", "arw", "dng", "raf", "orf", "rw2",
                ],
            )
            .pick_file();
        if let Some(path) = file {
            self.open_path(&path, ctx, rs);
        }
    }

    fn open_folder_dialog(&mut self, ctx: &egui::Context, rs: &egui_wgpu::RenderState) {
        if let Some(dir) = rfd::FileDialog::new()
            .set_title("Open Photo Folder")
            .pick_folder()
        {
            self.open_path(&dir, ctx, rs);
        }
    }

    fn sample_hovered_pixel(&self, pointer: Pos2, vp_rect: Rect) -> Option<(u32, u32, [u8; 4])> {
        let photo = self.current_photo.as_ref()?;
        let vp = vp_rect.size();
        let (dw, dh) = self.oriented_dims();
        let px_scale = self.fit_scale(vp) * self.zoom.max(0.02);

        let centered = (pointer - vp_rect.center()) - self.pan;
        let disp_uv = Vec2::new(
            centered.x / (px_scale * dw) + 0.5,
            centered.y / (px_scale * dh) + 0.5,
        );
        if !(0.0..=1.0).contains(&disp_uv.x) || !(0.0..=1.0).contains(&disp_uv.y) {
            return None;
        }

        let mut u = disp_uv.x;
        let mut v = disp_uv.y;
        if self.flip_h {
            u = 1.0 - u;
        }
        if self.flip_v {
            v = 1.0 - v;
        }
        let r = self.rot90.rem_euclid(4);
        let (tu, tv) = match r {
            1 => (v, 1.0 - u),
            2 => (1.0 - u, 1.0 - v),
            3 => (1.0 - v, u),
            _ => (u, v),
        };

        let img = photo.image.as_ref();
        let x = ((tu * img.width() as f32).floor() as i64).clamp(0, img.width() as i64 - 1) as u32;
        let y =
            ((tv * img.height() as f32).floor() as i64).clamp(0, img.height() as i64 - 1) as u32;
        let px = img.get_pixel(x, y).0;
        Some((x, y, px))
    }

    fn handle_keyboard(&mut self, ctx: &egui::Context, rs: &egui_wgpu::RenderState) {
        if ctx.wants_keyboard_input() {
            return;
        }

        let mut nav_delta: isize = 0;
        let mut toggle_grid = false;
        let mut toggle_strip = false;
        let mut toggle_info = false;
        let mut toggle_full = false;
        let mut toggle_slide = false;
        let mut do_open = false;
        let mut do_copy = false;
        let mut do_studio = false;
        let mut do_trash = false;
        let mut do_fit = false;
        let mut do_one_to_one = false;
        let mut zoom_factor: Option<f32> = None;
        let mut rot_delta: i32 = 0;
        let mut do_flip_h = false;
        let mut do_flip_v = false;
        let mut cycle_bg = false;
        let mut toggle_anim_pause = false;
        let mut go_home = false;
        let mut go_end = false;
        let mut do_escape = false;

        ctx.input(|i| {
            let ctrl = i.modifiers.ctrl;
            let shift = i.modifiers.shift;

            if i.key_pressed(egui::Key::ArrowRight) || i.key_pressed(egui::Key::PageDown) {
                nav_delta = 1;
            }
            if i.key_pressed(egui::Key::ArrowLeft) || i.key_pressed(egui::Key::PageUp) {
                nav_delta = -1;
            }
            if i.key_pressed(egui::Key::Home) {
                go_home = true;
            }
            if i.key_pressed(egui::Key::End) {
                go_end = true;
            }
            if i.key_pressed(egui::Key::O) && ctrl {
                do_open = true;
            }
            if i.key_pressed(egui::Key::C) && ctrl {
                do_copy = true;
            }
            if i.key_pressed(egui::Key::F11) || (i.key_pressed(egui::Key::F) && !ctrl) {
                toggle_full = true;
            }
            if i.key_pressed(egui::Key::G) && !ctrl {
                toggle_grid = true;
            }
            if i.key_pressed(egui::Key::T) && !ctrl {
                toggle_strip = true;
            }
            if i.key_pressed(egui::Key::I) && !ctrl {
                toggle_info = true;
            }
            if i.key_pressed(egui::Key::S) && !ctrl {
                toggle_slide = true;
            }
            if i.key_pressed(egui::Key::E) && !ctrl {
                do_studio = true;
            }
            if i.key_pressed(egui::Key::R) && !ctrl {
                rot_delta = if shift { -1 } else { 1 };
            }
            if i.key_pressed(egui::Key::H) && !ctrl {
                do_flip_h = true;
            }
            if i.key_pressed(egui::Key::V) && !ctrl {
                do_flip_v = true;
            }
            if i.key_pressed(egui::Key::B) && !ctrl {
                cycle_bg = true;
            }
            if i.key_pressed(egui::Key::Num0) {
                do_fit = true;
            }
            if i.key_pressed(egui::Key::Num1) {
                do_one_to_one = true;
            }
            if i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals) {
                zoom_factor = Some(1.35);
            }
            if i.key_pressed(egui::Key::Minus) {
                zoom_factor = Some(1.0 / 1.35);
            }
            if i.key_pressed(egui::Key::Delete) {
                do_trash = true;
            }
            if i.key_pressed(egui::Key::Space) {
                toggle_anim_pause = true;
            }
            if i.key_pressed(egui::Key::Escape) {
                do_escape = true;
            }
        });

        if nav_delta != 0 && !self.grid_mode {
            self.step_photo(nav_delta, ctx, rs);
        }
        if go_home && !self.folder_images.is_empty() {
            self.select_index(0, ctx, rs);
        }
        if go_end && !self.folder_images.is_empty() {
            self.select_index(self.folder_images.len() - 1, ctx, rs);
        }
        if do_open {
            self.open_file_dialog(ctx, rs);
        }
        if do_copy {
            self.copy_current_to_clipboard();
        }
        if toggle_full {
            self.fullscreen = !self.fullscreen;
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(self.fullscreen));
        }
        if toggle_grid && !self.folder_images.is_empty() {
            self.grid_mode = !self.grid_mode;
            if self.grid_mode {
                self.start_thumbnails_if_needed(ctx);
            }
        }
        if toggle_strip && !self.folder_images.is_empty() {
            self.show_filmstrip = !self.show_filmstrip;
            if self.show_filmstrip {
                self.start_thumbnails_if_needed(ctx);
            }
        }
        if toggle_info {
            self.show_info = !self.show_info;
        }
        if toggle_slide {
            self.slideshow = !self.slideshow;
            self.slideshow_next_at = Instant::now() + self.slideshow_interval;
            self.set_toast(if self.slideshow {
                "Slideshow started (3.5s)"
            } else {
                "Slideshow paused"
            });
        }
        if do_studio {
            self.open_in_vulkanphoto_studio();
        }
        if rot_delta != 0 {
            self.rot90 = (self.rot90 + rot_delta).rem_euclid(4);
            self.reset_view(false);
        }
        if do_flip_h {
            self.flip_h = !self.flip_h;
        }
        if do_flip_v {
            self.flip_v = !self.flip_v;
        }
        if cycle_bg {
            self.bg_mode = self.bg_mode.next();
            self.set_toast(format!("Canvas: {}", self.bg_mode.label()));
        }
        if do_fit {
            self.reset_view(false);
        }
        if do_one_to_one {
            let z1 = self.clamp_zoom(
                self.zoom_for_actual_scale(1.0, self.last_viewport),
                self.last_viewport,
            );
            self.target_zoom = z1;
            self.target_pan = Vec2::ZERO;
        }
        if let Some(f) = zoom_factor {
            self.target_zoom = self.clamp_zoom(self.target_zoom * f, self.last_viewport);
        }
        if do_trash {
            self.trash_current_photo(ctx, rs);
        }
        if toggle_anim_pause {
            if self.current_photo.as_ref().and_then(|p| p.frames.as_ref()).is_some() {
                self.anim_paused = !self.anim_paused;
            } else {
                self.step_photo(1, ctx, rs);
            }
        }
        if do_escape {
            if self.grid_mode {
                self.grid_mode = false;
            } else if self.show_info {
                self.show_info = false;
            } else if self.fullscreen {
                self.fullscreen = false;
                ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(false));
            } else if (self.target_zoom - 1.0).abs() > 0.05 {
                self.reset_view(false);
            }
        }
    }

    fn draw_welcome_screen(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, rs: &egui_wgpu::RenderState) {
        let rect = ui.available_rect_before_wrap();
        ui.painter().rect_filled(rect, 0.0, Color32::from_rgb(10, 13, 19));

        // Subtle center accent ring
        let center = rect.center();
        ui.painter().circle_filled(
            center - Vec2::new(0.0, 62.0),
            44.0,
            Color32::from_rgba_unmultiplied(56, 189, 248, 20),
        );
        ui.painter().circle_stroke(
            center - Vec2::new(0.0, 62.0),
            44.0,
            Stroke::new(1.5_f32, Color32::from_rgba_unmultiplied(56, 189, 248, 90)),
        );

        let mut open_file = false;
        let mut open_folder = false;

        ui.allocate_new_ui(egui::UiBuilder::new().max_rect(rect), |ui| {
            ui.centered_and_justified(|ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space((rect.height() * 0.28).max(40.0));
                    ui.label(
                        RichText::new("VULKANPHOTO VIEWER")
                            .size(26.0)
                            .strong()
                            .color(Color32::from_rgb(226, 236, 248)),
                    );
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(format!(
                            "Pure Vulkan GPU Photo Viewer  •  1600% Zoom  •  Zero-Lag Preload  •  {}",
                            self.gpu_name
                        ))
                        .size(13.0)
                        .color(Color32::from_rgb(125, 146, 174)),
                    );
                    ui.add_space(26.0);

                    ui.horizontal(|ui| {
                        ui.add_space((rect.width() * 0.5 - 155.0).max(0.0));
                        let btn_primary = egui::Button::new(
                            RichText::new("  Open Photo (Ctrl+O)  ")
                                .size(14.0)
                                .strong()
                                .color(Color32::from_rgb(10, 15, 22)),
                        )
                        .fill(Color32::from_rgb(56, 189, 248))
                        .corner_radius(CornerRadius::same(10))
                        .min_size(Vec2::new(150.0, 38.0));

                        if ui.add(btn_primary).clicked() {
                            open_file = true;
                        }
                        ui.add_space(10.0);
                        let btn_sec = egui::Button::new(
                            RichText::new("  Open Folder  ")
                                .size(14.0)
                                .color(Color32::from_rgb(214, 226, 242)),
                        )
                        .fill(Color32::from_rgb(24, 32, 46))
                        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(52, 68, 92)))
                        .corner_radius(CornerRadius::same(10))
                        .min_size(Vec2::new(140.0, 38.0));

                        if ui.add(btn_sec).clicked() {
                            open_folder = true;
                        }
                    });

                    ui.add_space(24.0);
                    ui.label(
                        RichText::new(
                            "Drop any photo or folder anywhere on this window\nPNG • JPEG • WebP • GIF • TIFF • BMP • QOI • Camera RAW (CR2 / NEF / ARW / DNG)",
                        )
                        .size(12.0)
                        .color(Color32::from_rgb(96, 114, 140)),
                    );
                });
            });
        });

        if open_file {
            self.open_file_dialog(ctx, rs);
        }
        if open_folder {
            self.open_folder_dialog(ctx, rs);
        }
    }

    fn draw_grid_gallery(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        rs: &egui_wgpu::RenderState,
    ) {
        let rect = ui.available_rect_before_wrap();
        ui.painter().rect_filled(rect, 0.0, Color32::from_rgb(11, 15, 22));

        let mut clicked_idx: Option<usize> = None;

        ui.allocate_new_ui(egui::UiBuilder::new().max_rect(rect.shrink(14.0)), |ui| {
            // Top bar for Gallery Grid
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!("Gallery ({} photos)", self.folder_images.len()))
                        .size(16.0)
                        .strong()
                        .color(Color32::from_rgb(228, 238, 248)),
                );
                ui.add_space(16.0);
                ui.add(
                    egui::TextEdit::singleline(&mut self.grid_filter)
                        .hint_text("Filter filename...")
                        .desired_width(220.0),
                );
                if !self.grid_filter.is_empty() && ui.button("✕").clicked() {
                    self.grid_filter.clear();
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .add(
                            egui::Button::new("Back to Photo (G)")
                                .fill(Color32::from_rgb(30, 108, 152))
                                .corner_radius(CornerRadius::same(8)),
                        )
                        .clicked()
                    {
                        self.grid_mode = false;
                    }
                    ui.add_space(10.0);
                    ui.add(
                        egui::Slider::new(&mut self.grid_tile_size, 110.0..=280.0)
                            .show_value(false)
                            .text("Size"),
                    );
                });
            });

            ui.add_space(10.0);
            ui.separator();
            ui.add_space(8.0);

            let filter_low = self.grid_filter.trim().to_ascii_lowercase();
            let matching: Vec<(usize, PathBuf)> = self
                .folder_images
                .iter()
                .enumerate()
                .filter(|(_, p)| {
                    if filter_low.is_empty() {
                        return true;
                    }
                    p.file_name()
                        .and_then(|s| s.to_str())
                        .map(|n| n.to_ascii_lowercase().contains(&filter_low))
                        .unwrap_or(false)
                })
                .map(|(i, p)| (i, p.clone()))
                .collect();

            let spacing = 12.0;
            let tile_w = self.grid_tile_size;
            let tile_h = tile_w * 0.84 + 24.0;
            let avail_w = ui.available_width().max(tile_w);
            let cols = ((avail_w + spacing) / (tile_w + spacing)).floor().max(1.0) as usize;
            let rows = matching.len().div_ceil(cols);

            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show_rows(ui, tile_h + spacing, rows, |ui, row_range| {
                    for row in row_range {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::splat(spacing);
                            for col in 0..cols {
                                let flat = row * cols + col;
                                let Some((orig_idx, path)) = matching.get(flat) else {
                                    break;
                                };
                                let is_active = *orig_idx == self.folder_idx;
                                let (card_rect, resp) = ui.allocate_exact_size(
                                    Vec2::new(tile_w, tile_h),
                                    Sense::click(),
                                );

                                let bg = if is_active {
                                    Color32::from_rgb(22, 46, 68)
                                } else if resp.hovered() {
                                    Color32::from_rgb(24, 31, 44)
                                } else {
                                    Color32::from_rgb(16, 21, 30)
                                };
                                let border = if is_active {
                                    Stroke::new(2.0_f32, Color32::from_rgb(56, 189, 248))
                                } else if resp.hovered() {
                                    Stroke::new(1.0_f32, Color32::from_rgb(90, 120, 155))
                                } else {
                                    Stroke::new(1.0_f32, Color32::from_rgb(30, 38, 52))
                                };

                                ui.painter()
                                    .rect(card_rect, CornerRadius::same(10), bg, border, egui::StrokeKind::Inside);

                                let img_area = Rect::from_min_max(
                                    card_rect.min + Vec2::new(6.0, 6.0),
                                    Pos2::new(card_rect.max.x - 6.0, card_rect.max.y - 24.0),
                                );

                                if let Some(tex) = self.thumbs.get(path) {
                                    let sz = tex.size_vec2();
                                    let sc = (img_area.width() / sz.x.max(1.0))
                                        .min(img_area.height() / sz.y.max(1.0));
                                    let draw_sz = sz * sc;
                                    let draw_rect = Rect::from_center_size(img_area.center(), draw_sz);
                                    ui.painter().image(
                                        tex.id(),
                                        draw_rect,
                                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                        Color32::WHITE,
                                    );
                                } else {
                                    ui.painter().rect_filled(
                                        img_area,
                                        CornerRadius::same(6),
                                        Color32::from_rgb(20, 26, 36),
                                    );
                                }

                                let name = path
                                    .file_name()
                                    .and_then(|s| s.to_str())
                                    .unwrap_or("");
                                let short = if name.chars().count() > 22 {
                                    let cut: String = name.chars().take(19).collect();
                                    format!("{cut}...")
                                } else {
                                    name.to_string()
                                };
                                ui.painter().text(
                                    Pos2::new(card_rect.center().x, card_rect.max.y - 11.0),
                                    egui::Align2::CENTER_CENTER,
                                    short,
                                    egui::FontId::proportional(11.0),
                                    if is_active {
                                        Color32::from_rgb(125, 211, 252)
                                    } else {
                                        Color32::from_rgb(178, 194, 214)
                                    },
                                );

                                if resp.clicked() {
                                    clicked_idx = Some(*orig_idx);
                                }
                            }
                        });
                        ui.add_space(spacing);
                    }
                });
        });

        if let Some(idx) = clicked_idx {
            self.grid_mode = false;
            self.select_index(idx, ctx, rs);
        }
    }

    fn draw_floating_hud(
        &mut self,
        ctx: &egui::Context,
        rs: &egui_wgpu::RenderState,
        canvas_rect: Rect,
    ) {
        if self.hud_alpha <= 0.02 {
            self.pointer_over_hud = false;
            return;
        }
        let a = self.hud_alpha;
        let alpha_u8 = |base: u8| -> u8 { ((base as f32) * a).round() as u8 };

        let mut over_any = false;
        let mut nav_delta: isize = 0;
        let mut do_open = false;
        let mut do_fit = false;
        let mut do_one_to_one = false;
        let mut zoom_step: Option<f32> = None;
        let mut do_rot = false;
        let mut do_flip_h = false;
        let mut do_copy = false;
        let mut do_studio = false;
        let mut do_trash = false;
        let mut toggle_grid = false;
        let mut toggle_strip = false;
        let mut toggle_info = false;
        let mut toggle_slide = false;
        let mut toggle_full = false;
        let mut cycle_bg = false;

        let actual_pct = (self.actual_pixel_scale(self.zoom, self.last_viewport) * 100.0).round() as i32;
        let is_fit = (self.zoom - 1.0).abs() < 0.02 && self.pan.length() < 2.0;

        // 1. TOP FLOATING GLASS PILL
        let top_area = egui::Area::new(Id::new("viewer_top_hud"))
            .order(egui::Order::Foreground)
            .anchor(egui::Align2::CENTER_TOP, Vec2::new(0.0, 12.0))
            .show(ctx, |ui| {
                let frame = egui::Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(13, 18, 27, alpha_u8(215)))
                    .stroke(Stroke::new(
                        1.0_f32,
                        Color32::from_rgba_unmultiplied(64, 88, 120, alpha_u8(150)),
                    ))
                    .corner_radius(CornerRadius::same(14))
                    .inner_margin(egui::Margin::symmetric(14, 7));

                frame.show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 10.0;

                        if let Some(ref photo) = self.current_photo {
                            let fname = photo
                                .path
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or("Untitled");
                            ui.label(
                                RichText::new(fname)
                                    .size(13.0)
                                    .strong()
                                    .color(Color32::from_rgba_unmultiplied(235, 242, 250, alpha_u8(255))),
                            );

                            if !self.folder_images.is_empty() {
                                ui.label(
                                    RichText::new(format!(
                                        "{} / {}",
                                        self.folder_idx + 1,
                                        self.folder_images.len()
                                    ))
                                    .size(12.0)
                                    .color(Color32::from_rgba_unmultiplied(125, 211, 252, alpha_u8(255))),
                                );
                            }

                            ui.label(
                                RichText::new(format!(
                                    "{}×{}  •  {}  •  {}",
                                    photo.width,
                                    photo.height,
                                    photo.format_label,
                                    format_file_size(photo.file_size)
                                ))
                                .size(11.5)
                                .color(Color32::from_rgba_unmultiplied(150, 168, 194, alpha_u8(240))),
                            );

                            if let Some(ref frames) = photo.frames {
                                ui.label(
                                    RichText::new(format!(
                                        "{} {}/{}",
                                        if self.anim_paused { "⏸" } else { "▶" },
                                        self.anim_idx + 1,
                                        frames.len()
                                    ))
                                    .size(11.5)
                                    .color(Color32::from_rgba_unmultiplied(251, 191, 36, alpha_u8(255))),
                                );
                            }
                        }

                        // Zoom badge
                        let zoom_label = if is_fit {
                            format!("Fit ({actual_pct}%)")
                        } else if actual_pct >= 350 {
                            format!("{actual_pct}% PIXEL")
                        } else {
                            format!("{actual_pct}%")
                        };
                        ui.label(
                            RichText::new(zoom_label)
                                .size(12.0)
                                .strong()
                                .color(if actual_pct >= 350 {
                                    Color32::from_rgba_unmultiplied(52, 211, 153, alpha_u8(255))
                                } else {
                                    Color32::from_rgba_unmultiplied(56, 189, 248, alpha_u8(255))
                                }),
                        );

                        // Live pixel inspector readout when zoomed in (>200%)
                        if actual_pct >= 200 {
                            if let Some((px, py, rgba)) = self.hover_pixel {
                                let (sw_rect, _) = ui.allocate_exact_size(Vec2::splat(11.0), Sense::hover());
                                ui.painter().rect_filled(
                                    sw_rect,
                                    CornerRadius::same(3),
                                    Color32::from_rgba_unmultiplied(rgba[0], rgba[1], rgba[2], alpha_u8(255)),
                                );
                                ui.label(
                                    RichText::new(format!(
                                        "({px},{py}) #{:02X}{:02X}{:02X}",
                                        rgba[0], rgba[1], rgba[2]
                                    ))
                                    .monospace()
                                    .size(11.0)
                                    .color(Color32::from_rgba_unmultiplied(203, 213, 225, alpha_u8(240))),
                                );
                            }
                        }

                        // Live FPS indicator
                        ui.label(
                            RichText::new(format!("{:.0} FPS", self.fps_smooth))
                                .size(11.0)
                                .color(Color32::from_rgba_unmultiplied(110, 231, 183, alpha_u8(220))),
                        );
                    });
                });
            });
        if top_area.response.hovered() {
            over_any = true;
        }

        // 2. SUBTLE EDGE CHEVRONS FOR PREV / NEXT
        if self.folder_images.len() > 1 {
            let edge_w = 56.0;
            let left_edge = Rect::from_min_max(
                Pos2::new(canvas_rect.left() + 12.0, canvas_rect.center().y - 34.0),
                Pos2::new(canvas_rect.left() + 12.0 + edge_w, canvas_rect.center().y + 34.0),
            );
            let right_edge = Rect::from_min_max(
                Pos2::new(canvas_rect.right() - 12.0 - edge_w, canvas_rect.center().y - 34.0),
                Pos2::new(canvas_rect.right() - 12.0, canvas_rect.center().y + 34.0),
            );

            for (edge_rect, glyph, delta, id_str) in [
                (left_edge, "‹", -1isize, "edge_prev"),
                (right_edge, "›", 1isize, "edge_next"),
            ] {
                let area = egui::Area::new(Id::new(id_str))
                    .order(egui::Order::Foreground)
                    .fixed_pos(edge_rect.min)
                    .show(ctx, |ui| {
                        let (r, resp) = ui.allocate_exact_size(edge_rect.size(), Sense::click());
                        let bg_a = if resp.hovered() { alpha_u8(220) } else { alpha_u8(120) };
                        ui.painter().rect(
                            r,
                            CornerRadius::same(14),
                            Color32::from_rgba_unmultiplied(15, 21, 32, bg_a),
                            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(80, 108, 145, alpha_u8(130))),
                            egui::StrokeKind::Inside,
                        );
                        ui.painter().text(
                            r.center() - Vec2::new(0.0, 2.0),
                            egui::Align2::CENTER_CENTER,
                            glyph,
                            egui::FontId::proportional(34.0),
                            Color32::from_rgba_unmultiplied(232, 240, 250, alpha_u8(245)),
                        );
                        if resp.clicked() {
                            nav_delta = delta;
                        }
                        if resp.hovered() {
                            over_any = true;
                        }
                    });
                if area.response.hovered() {
                    over_any = true;
                }
            }
        }

        // 3. BOTTOM FLOATING GLASS DOCK
        let bottom_offset = if self.show_filmstrip { -98.0 } else { -16.0 };
        let dock_area = egui::Area::new(Id::new("viewer_bottom_hud"))
            .order(egui::Order::Foreground)
            .anchor(egui::Align2::CENTER_BOTTOM, Vec2::new(0.0, bottom_offset))
            .show(ctx, |ui| {
                let frame = egui::Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(13, 18, 27, alpha_u8(232)))
                    .stroke(Stroke::new(
                        1.0_f32,
                        Color32::from_rgba_unmultiplied(64, 88, 120, alpha_u8(165)),
                    ))
                    .corner_radius(CornerRadius::same(16))
                    .inner_margin(egui::Margin::symmetric(12, 8));

                frame.show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        ui.spacing_mut().button_padding = Vec2::new(11.0, 8.0);

                        let pill_btn = |ui: &mut egui::Ui, label: &str, active: bool, tip: &str| {
                            let fill = if active {
                                Color32::from_rgba_unmultiplied(32, 118, 168, alpha_u8(245))
                            } else {
                                Color32::from_rgba_unmultiplied(25, 34, 49, alpha_u8(225))
                            };
                            let text_col = if active {
                                Color32::from_rgba_unmultiplied(245, 250, 255, alpha_u8(255))
                            } else {
                                Color32::from_rgba_unmultiplied(216, 228, 244, alpha_u8(252))
                            };
                            ui.add(
                                egui::Button::new(RichText::new(label).size(13.5).color(text_col))
                                    .fill(fill)
                                    .corner_radius(CornerRadius::same(10))
                                    .min_size(Vec2::new(38.0, 38.0)),
                            )
                            .on_hover_text(tip)
                        };

                        if pill_btn(ui, "Open", false, "Open photo (Ctrl+O)").clicked() {
                            do_open = true;
                        }
                        if pill_btn(ui, "◀", false, "Previous photo (Left)").clicked() {
                            nav_delta = -1;
                        }
                        if pill_btn(ui, "▶", false, "Next photo (Right)").clicked() {
                            nav_delta = 1;
                        }

                        ui.separator();

                        if pill_btn(ui, "−", false, "Zoom out (-)").clicked() {
                            zoom_step = Some(1.0 / 1.35);
                        }
                        if pill_btn(ui, "Fit", is_fit, "Fit to window (0)").clicked() {
                            do_fit = true;
                        }
                        if pill_btn(ui, "1:1", !is_fit && (actual_pct - 100).abs() <= 2, "Actual 100% pixels (1)").clicked() {
                            do_one_to_one = true;
                        }
                        if pill_btn(ui, "+", false, "Zoom in (+) up to 1600%").clicked() {
                            zoom_step = Some(1.35);
                        }

                        ui.separator();

                        if pill_btn(ui, "↻ 90°", self.rot90 != 0, "Rotate 90° (R)").clicked() {
                            do_rot = true;
                        }
                        if pill_btn(ui, "Flip", self.flip_h, "Flip horizontal (H)").clicked() {
                            do_flip_h = true;
                        }
                        if pill_btn(ui, "BG", false, "Cycle background: Dark / Black / Gray (B)").clicked() {
                            cycle_bg = true;
                        }

                        ui.separator();

                        if pill_btn(ui, "Grid", self.grid_mode, "Gallery Grid View (G)").clicked() {
                            toggle_grid = true;
                        }
                        if pill_btn(ui, "Strip", self.show_filmstrip, "Thumbnail Filmstrip (T)").clicked() {
                            toggle_strip = true;
                        }
                        if pill_btn(ui, "Info", self.show_info, "EXIF & File Info (I)").clicked() {
                            toggle_info = true;
                        }
                        if pill_btn(ui, if self.slideshow { "Pause" } else { "▶ Slide" }, self.slideshow, "Slideshow (S)").clicked() {
                            toggle_slide = true;
                        }

                        ui.separator();

                        if pill_btn(ui, "Copy", false, "Copy image to clipboard (Ctrl+C)").clicked() {
                            do_copy = true;
                        }
                        if pill_btn(ui, "Studio", false, "Edit in VulkanPhoto Studio (E)").clicked() {
                            do_studio = true;
                        }
                        if pill_btn(ui, "Trash", false, "Move to Trash (Delete)").clicked() {
                            do_trash = true;
                        }
                        if pill_btn(ui, if self.fullscreen { "Exit Full" } else { "Full" }, self.fullscreen, "Fullscreen (F)").clicked() {
                            toggle_full = true;
                        }
                    });
                });
            });
        if dock_area.response.hovered() {
            over_any = true;
        }

        self.pointer_over_hud = over_any;

        if do_open {
            self.open_file_dialog(ctx, rs);
        }
        if nav_delta != 0 {
            self.step_photo(nav_delta, ctx, rs);
        }
        if do_fit {
            self.reset_view(false);
        }
        if do_one_to_one {
            let z1 = self.clamp_zoom(
                self.zoom_for_actual_scale(1.0, self.last_viewport),
                self.last_viewport,
            );
            self.target_zoom = z1;
            self.target_pan = Vec2::ZERO;
        }
        if let Some(f) = zoom_step {
            self.target_zoom = self.clamp_zoom(self.target_zoom * f, self.last_viewport);
        }
        if do_rot {
            self.rot90 = (self.rot90 + 1).rem_euclid(4);
            self.reset_view(false);
        }
        if do_flip_h {
            self.flip_h = !self.flip_h;
        }
        if cycle_bg {
            self.bg_mode = self.bg_mode.next();
            self.set_toast(format!("Canvas: {}", self.bg_mode.label()));
        }
        if toggle_grid && !self.folder_images.is_empty() {
            self.grid_mode = !self.grid_mode;
            if self.grid_mode {
                self.start_thumbnails_if_needed(ctx);
            }
        }
        if toggle_strip && !self.folder_images.is_empty() {
            self.show_filmstrip = !self.show_filmstrip;
            if self.show_filmstrip {
                self.start_thumbnails_if_needed(ctx);
            }
        }
        if toggle_info {
            self.show_info = !self.show_info;
        }
        if toggle_slide {
            self.slideshow = !self.slideshow;
            self.slideshow_next_at = Instant::now() + self.slideshow_interval;
        }
        if do_copy {
            self.copy_current_to_clipboard();
        }
        if do_studio {
            self.open_in_vulkanphoto_studio();
        }
        if do_trash {
            self.trash_current_photo(ctx, rs);
        }
        if toggle_full {
            self.fullscreen = !self.fullscreen;
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(self.fullscreen));
        }
    }

    fn draw_info_drawer(&mut self, ctx: &egui::Context) {
        if !self.show_info {
            return;
        }
        let mut copy_path = false;
        let mut open_folder = false;
        let mut open_studio = false;
        let mut close_me = false;

        let area = egui::Area::new(Id::new("viewer_exif_drawer"))
            .order(egui::Order::Foreground)
            .anchor(egui::Align2::RIGHT_CENTER, Vec2::new(-14.0, 0.0))
            .show(ctx, |ui| {
                let frame = egui::Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(13, 18, 28, 240))
                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(56, 78, 108)))
                    .corner_radius(CornerRadius::same(14))
                    .inner_margin(egui::Margin::same(14));

                frame.show(ui, |ui| {
                    ui.set_width(275.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Photo & EXIF Inspector")
                                .size(14.0)
                                .strong()
                                .color(Color32::from_rgb(125, 211, 252)),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui.small_button("✕").clicked() {
                                close_me = true;
                            }
                        });
                    });
                    ui.separator();
                    ui.add_space(4.0);

                    let kv = |ui: &mut egui::Ui, key: &str, val: &str| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(key)
                                    .size(11.5)
                                    .color(Color32::from_rgb(132, 150, 176)),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(
                                    RichText::new(val)
                                        .size(11.5)
                                        .color(Color32::from_rgb(226, 236, 248)),
                                );
                            });
                        });
                    };

                    if let Some(ref photo) = self.current_photo {
                        let fname = photo
                            .path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("-");
                        let mp = (photo.width as f64 * photo.height as f64) / 1_000_000.0;

                        kv(ui, "File", fname);
                        kv(ui, "Format", &photo.format_label);
                        kv(
                            ui,
                            "Resolution",
                            &format!("{} × {} ({mp:.1} MP)", photo.width, photo.height),
                        );
                        kv(ui, "File Size", &format_file_size(photo.file_size));
                        kv(ui, "Decode Time", &format!("{:.1} ms", photo.decode_ms));

                        let ex = &photo.exif;
                        let has_exif = ex.make.is_some()
                            || ex.model.is_some()
                            || ex.lens.is_some()
                            || ex.exposure_time.is_some()
                            || ex.f_number.is_some()
                            || ex.iso.is_some()
                            || ex.focal_length.is_some()
                            || ex.date_taken.is_some();

                        if has_exif {
                            ui.add_space(8.0);
                            ui.label(
                                RichText::new("CAMERA EXIF")
                                    .size(10.5)
                                    .strong()
                                    .color(Color32::from_rgb(96, 165, 250)),
                            );
                            ui.separator();
                            if let Some(ref m) = ex.model {
                                kv(ui, "Camera", m);
                            } else if let Some(ref mk) = ex.make {
                                kv(ui, "Make", mk);
                            }
                            if let Some(ref l) = ex.lens {
                                kv(ui, "Lens", l);
                            }
                            if let Some(ref fl) = ex.focal_length {
                                kv(ui, "Focal Length", fl);
                            }
                            if let Some(ref ap) = ex.f_number {
                                kv(ui, "Aperture", ap);
                            }
                            if let Some(ref sh) = ex.exposure_time {
                                kv(ui, "Shutter", sh);
                            }
                            if let Some(ref iso) = ex.iso {
                                kv(ui, "ISO", iso);
                            }
                            if let Some(ref dt) = ex.date_taken {
                                kv(ui, "Date Taken", dt);
                            }
                        }

                        ui.add_space(8.0);
                        ui.label(
                            RichText::new("VULKAN ENGINE")
                                .size(10.5)
                                .strong()
                                .color(Color32::from_rgb(52, 211, 153)),
                        );
                        ui.separator();
                        kv(ui, "GPU", &self.gpu_name);
                        kv(
                            ui,
                            "Hot Cache",
                            &format!("{} VRAM / {} RAM", self.vram_cached_count, self.ram_cache.len()),
                        );

                        ui.add_space(10.0);
                        ui.horizontal(|ui| {
                            if ui.button("Copy Path").clicked() {
                                copy_path = true;
                            }
                            if ui.button("Open Folder").clicked() {
                                open_folder = true;
                            }
                            if ui.button("Studio").clicked() {
                                open_studio = true;
                            }
                        });
                    }
                });
            });

        if area.response.hovered() {
            self.pointer_over_hud = true;
        }
        if close_me {
            self.show_info = false;
        }
        if copy_path {
            if let Some(ref photo) = self.current_photo {
                ctx.copy_text(photo.path.to_string_lossy().to_string());
                self.set_toast("Copied file path");
            }
        }
        if open_folder {
            self.open_containing_folder();
        }
        if open_studio {
            self.open_in_vulkanphoto_studio();
        }
    }

    fn draw_toast(&mut self, ctx: &egui::Context) {
        let Some((ref text, when)) = self.toast_msg else {
            return;
        };
        let elapsed = when.elapsed().as_secs_f32();
        if elapsed > 2.4 {
            self.toast_msg = None;
            return;
        }
        let fade = if elapsed > 1.9 {
            1.0 - (elapsed - 1.9) / 0.5
        } else {
            1.0
        };
        let a = (fade.clamp(0.0, 1.0) * 235.0) as u8;

        egui::Area::new(Id::new("viewer_toast"))
            .order(egui::Order::Tooltip)
            .anchor(egui::Align2::CENTER_TOP, Vec2::new(0.0, 56.0))
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(20, 32, 48, a))
                    .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(56, 189, 248, a)))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(egui::Margin::symmetric(14, 6))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(text)
                                .size(12.5)
                                .color(Color32::from_rgba_unmultiplied(232, 244, 255, a)),
                        );
                    });
            });
        ctx.request_repaint();
    }
}

impl eframe::App for VulkanPhotoViewerApp {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        let rs = frame
            .wgpu_render_state()
            .expect("VulkanPhoto Viewer requires wgpu backend");

        // Timing & FPS
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32().clamp(0.0005, 0.1);
        self.last_frame = now;
        let inst_fps = (1.0 / dt).min(500.0);
        self.fps_smooth = self.fps_smooth * 0.9 + inst_fps * 0.1;

        // Open initial CLI file/folder on first frame
        if !self.initialized {
            self.initialized = true;
            if let Some(arg) = self.initial_arg.take() {
                self.open_path(&arg, ctx, rs);
            }
        }

        // Handle Drag & Drop files or folders
        let dropped: Option<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .find_map(|f| f.path.clone())
                .filter(|p| p.is_dir() || is_supported_image(p))
        });
        if let Some(p) = dropped {
            self.open_path(&p, ctx, rs);
        }

        // Drain async preloader & thumbnails + advance GIF/slideshow
        self.drain_background_workers(ctx, rs);
        self.update_animation_and_slideshow(ctx, rs);
        self.handle_keyboard(ctx, rs);

        // Track pointer movement for Auto-Hide Ghost HUD
        let pointer_pos = ctx.input(|i| i.pointer.hover_pos());
        if pointer_pos != self.last_pointer_pos && pointer_pos.is_some() {
            self.last_pointer_pos = pointer_pos;
            self.last_pointer_move = now;
        }
        let keep_hud_visible = self.current_photo.is_none()
            || self.grid_mode
            || self.pointer_over_hud
            || self.show_info
            || self.show_filmstrip
            || now.duration_since(self.last_pointer_move) < Duration::from_millis(2200);

        let target_hud = if keep_hud_visible { 1.0 } else { 0.0 };
        let hud_speed = if target_hud > self.hud_alpha { 14.0 } else { 5.0 };
        let hud_diff = (target_hud - self.hud_alpha).abs();
        if hud_diff > 0.005 {
            self.hud_alpha += (target_hud - self.hud_alpha) * (1.0 - (-hud_speed * dt).exp());
            ctx.request_repaint();
        } else {
            self.hud_alpha = target_hud;
            if keep_hud_visible && self.current_photo.is_some() && !self.pointer_over_hud {
                ctx.request_repaint_after(Duration::from_millis(400));
            }
        }

        // Smooth physics easing for Zoom, Pan, and Photo Cross-fade
        let ease = 1.0 - (-22.0 * dt).exp();
        let zoom_moving = (self.target_zoom - self.zoom).abs() > 0.0008;
        let pan_moving = (self.target_pan - self.pan).length() > 0.25;
        if zoom_moving {
            self.zoom += (self.target_zoom - self.zoom) * ease;
        } else {
            self.zoom = self.target_zoom;
        }
        if pan_moving {
            self.pan += (self.target_pan - self.pan) * ease;
        } else {
            self.pan = self.target_pan;
        }
        if self.photo_fade < 0.999 {
            self.photo_fade = (self.photo_fade + dt * 6.5).min(1.0);
            ctx.request_repaint();
        }
        if zoom_moving || pan_moving {
            ctx.request_repaint();
        }

        // Update window title dynamically
        if let Some(ref photo) = self.current_photo {
            let name = photo
                .path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("Photo");
            let pct = (self.actual_pixel_scale(self.zoom, self.last_viewport) * 100.0).round() as i32;
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(format!(
                "{name} ({pct}%) — VulkanPhoto Viewer"
            )));
        }

        // Optional Bottom Thumbnail Filmstrip
        if self.show_filmstrip && !self.grid_mode && !self.folder_images.is_empty() {
            let mut strip_clicked: Option<usize> = None;
            egui::TopBottomPanel::bottom("viewer_filmstrip")
                .exact_height(82.0)
                .frame(
                    egui::Frame::NONE
                        .fill(Color32::from_rgb(10, 14, 21))
                        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(28, 38, 52)))
                        .inner_margin(egui::Margin::symmetric(10, 6)),
                )
                .show(ctx, |ui| {
                    egui::ScrollArea::horizontal()
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                for (idx, path) in self.folder_images.iter().enumerate() {
                                    let is_cur = idx == self.folder_idx;
                                    let (r, resp) =
                                        ui.allocate_exact_size(Vec2::new(82.0, 66.0), Sense::click());
                                    let border = if is_cur {
                                        Stroke::new(2.0_f32, Color32::from_rgb(56, 189, 248))
                                    } else if resp.hovered() {
                                        Stroke::new(1.0_f32, Color32::from_rgb(120, 150, 190))
                                    } else {
                                        Stroke::new(1.0_f32, Color32::from_rgb(30, 38, 52))
                                    };
                                    ui.painter().rect(
                                        r,
                                        CornerRadius::same(7),
                                        Color32::from_rgb(16, 22, 32),
                                        border,
                                        egui::StrokeKind::Inside,
                                    );
                                    if let Some(tex) = self.thumbs.get(path) {
                                        let inner = r.shrink(3.0);
                                        let sz = tex.size_vec2();
                                        let sc = (inner.width() / sz.x.max(1.0))
                                            .min(inner.height() / sz.y.max(1.0));
                                        let draw_rect =
                                            Rect::from_center_size(inner.center(), sz * sc);
                                        ui.painter().image(
                                            tex.id(),
                                            draw_rect,
                                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                            Color32::WHITE,
                                        );
                                    }
                                    if resp.clicked() {
                                        strip_clicked = Some(idx);
                                    }
                                }
                            });
                        });
                });
            if let Some(idx) = strip_clicked {
                self.select_index(idx, ctx, rs);
            }
        }

        // MAIN CENTRAL VIEWPORT
        let mut canvas_rect = Rect::NOTHING;
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(Color32::from_rgb(10, 13, 19)))
            .show(ctx, |ui| {
                if self.current_photo.is_none() {
                    self.draw_welcome_screen(ui, ctx, rs);
                    return;
                }
                if self.grid_mode {
                    self.draw_grid_gallery(ui, ctx, rs);
                    return;
                }

                let avail = ui.available_size();
                let (rect, resp) = ui.allocate_exact_size(avail, Sense::click_and_drag());
                canvas_rect = rect;
                self.last_viewport = rect.size();

                // Zoom-to-Cursor on mouse scroll wheel
                if resp.hovered() && !self.pointer_over_hud {
                    let scroll_y = ctx.input(|i| i.smooth_scroll_delta.y);
                    if scroll_y.abs() > 0.1 {
                        let factor = (1.0 + scroll_y * 0.0024).clamp(0.65, 1.55);
                        let cursor = ctx
                            .input(|i| i.pointer.hover_pos())
                            .unwrap_or_else(|| rect.center());
                        self.zoom_around_point(self.target_zoom * factor, cursor, rect);
                        self.last_pointer_move = now;
                    }
                }

                // Drag to Pan
                if resp.dragged_by(egui::PointerButton::Primary)
                    || resp.dragged_by(egui::PointerButton::Middle)
                {
                    let delta = resp.drag_delta();
                    self.target_pan += delta;
                    self.pan += delta;
                    self.last_pointer_move = now;
                    ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
                }

                // Double-click toggles Fit <-> 100% (1:1) anchored at cursor
                if resp.double_clicked() && !self.pointer_over_hud {
                    let cursor = resp.interact_pointer_pos().unwrap_or_else(|| rect.center());
                    let is_near_fit = (self.target_zoom - 1.0).abs() < 0.06;
                    if is_near_fit {
                        let z100 = self.zoom_for_actual_scale(1.0, rect.size());
                        let target = if z100 > 1.15 { z100 } else { 2.5 };
                        self.zoom_around_point(target, cursor, rect);
                    } else {
                        self.reset_view(false);
                    }
                }

                // Hovered pixel inspection
                self.hover_pixel = if resp.hovered() {
                    ctx.input(|i| i.pointer.hover_pos())
                        .and_then(|p| self.sample_hovered_pixel(p, rect))
                } else {
                    None
                };

                // Dispatch pure Vulkan GPU render callback!
                let (iw, ih) = self
                    .current_photo
                    .as_ref()
                    .map(|p| (p.width as f32, p.height as f32))
                    .unwrap_or((1.0, 1.0));
                let actual_scale = self.actual_pixel_scale(self.zoom, rect.size());
                let params = ViewParams {
                    zoom: self.zoom,
                    pan_x: self.pan.x,
                    pan_y: self.pan.y,
                    viewport_w: rect.width().max(1.0),
                    viewport_h: rect.height().max(1.0),
                    image_w: iw,
                    image_h: ih,
                    rot90: self.rot90 as f32,
                    flip_h: if self.flip_h { 1.0 } else { 0.0 },
                    flip_v: if self.flip_v { 1.0 } else { 0.0 },
                    nearest_mode: if actual_scale >= 3.5 { 1.0 } else { 0.0 },
                    show_pixel_grid: if self.show_pixel_grid { 1.0 } else { 0.0 },
                    out_linear: 0.0,
                    bg_mode: self.bg_mode.as_f32(),
                    checker_enabled: 1.0,
                    fade_alpha: self.photo_fade,
                };

                ui.painter()
                    .add(egui_wgpu::Callback::new_paint_callback(rect, ViewerPaintCallback { params }));
            });

        // Floating HUD, EXIF Drawer & Toast overlays
        if self.current_photo.is_some() && !self.grid_mode && canvas_rect != Rect::NOTHING {
            self.draw_floating_hud(ctx, rs, canvas_rect);
            self.draw_info_drawer(ctx);
        }
        self.draw_toast(ctx);
    }
}

fn apply_viewer_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    style.spacing.button_padding = Vec2::new(12.0, 8.0);
    style.spacing.item_spacing = Vec2::new(8.0, 8.0);
    style.spacing.interact_size = Vec2::new(40.0, 36.0);
    ctx.set_style(style);

    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = Color32::from_rgb(12, 16, 24);
    visuals.panel_fill = Color32::from_rgb(12, 16, 24);
    visuals.extreme_bg_color = Color32::from_rgb(8, 11, 16);
    visuals.selection.bg_fill = Color32::from_rgb(24, 96, 138);
    visuals.selection.stroke = Stroke::new(1.0_f32, Color32::from_rgb(56, 189, 248));
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(22, 30, 44);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(32, 46, 68);
    visuals.widgets.active.bg_fill = Color32::from_rgb(38, 132, 184);
    ctx.set_visuals(visuals);
}

fn main() -> eframe::Result<()> {
    let initial_arg = std::env::args().nth(1).map(PathBuf::from);

    let mut wgpu_setup = egui_wgpu::WgpuSetupCreateNew::default();
    wgpu_setup.instance_descriptor.backends = wgpu::Backends::VULKAN;
    let mut wgpu_options = egui_wgpu::WgpuConfiguration::default();
    wgpu_options.wgpu_setup = egui_wgpu::WgpuSetup::CreateNew(wgpu_setup);

    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        wgpu_options,
        viewport: egui::ViewportBuilder::default()
            .with_title("VulkanPhoto Viewer")
            .with_app_id("io.github.leumicard_code.VulkanPhotoViewer")
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([720.0, 480.0]),
        ..Default::default()
    };

    eframe::run_native(
        "VulkanPhoto Viewer",
        options,
        Box::new(move |cc| Ok(Box::new(VulkanPhotoViewerApp::new(cc, initial_arg)))),
    )
}
