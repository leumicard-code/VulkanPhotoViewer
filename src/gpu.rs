// ============================================================================
// gpu.rs — Vulkan Render Pipeline + Multi-Image LRU VRAM Texture Cache
// Keeps adjacent photos hot on the GPU for sub-millisecond folder flipping!
// ============================================================================

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use bytemuck::{Pod, Zeroable};
use eframe::wgpu;
use image::imageops::FilterType;
use image::RgbaImage;

use crate::shader::viewer_wgsl;

const MAX_VRAM_TEXTURES: usize = 7;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ViewParams {
    pub zoom: f32,
    pub pan_x: f32,
    pub pan_y: f32,
    pub viewport_w: f32,
    pub viewport_h: f32,
    pub image_w: f32,
    pub image_h: f32,
    pub rot90: f32,
    pub flip_h: f32,
    pub flip_v: f32,
    pub nearest_mode: f32,
    pub show_pixel_grid: f32,
    pub out_linear: f32,
    pub bg_mode: f32,
    pub checker_enabled: f32,
    pub fade_alpha: f32,
}

impl Default for ViewParams {
    fn default() -> Self {
        Self {
            zoom: 1.0,
            pan_x: 0.0,
            pan_y: 0.0,
            viewport_w: 1280.0,
            viewport_h: 720.0,
            image_w: 1.0,
            image_h: 1.0,
            rot90: 0.0,
            flip_h: 0.0,
            flip_v: 0.0,
            nearest_mode: 0.0,
            show_pixel_grid: 1.0,
            out_linear: 0.0,
            bg_mode: 0.0,
            checker_enabled: 1.0,
            fade_alpha: 1.0,
        }
    }
}

struct CachedGpuTex {
    _texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    width: u32,
    height: u32,
    last_used: u64,
}

pub struct VulkanViewerGpu {
    pub render_pipeline: wgpu::RenderPipeline,
    pub render_bgl: wgpu::BindGroupLayout,
    pub sampler_linear: wgpu::Sampler,
    pub sampler_nearest: wgpu::Sampler,
    pub uniform_buf: wgpu::Buffer,
    pub target_is_srgb: bool,
    pub max_tex_dim: u32,

    cache: HashMap<PathBuf, CachedGpuTex>,
    active_key: Option<PathBuf>,
    dynamic_tex: Option<CachedGpuTex>, // Used for animated GIF frames or fallback
    tick: u64,
}

impl VulkanViewerGpu {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vulkanphoto_viewer_wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(viewer_wgsl())),
        });

        let render_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("viewer_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("viewer_pipeline_layout"),
            bind_group_layouts: &[&render_bgl],
            push_constant_ranges: &[],
        });

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("vulkanphoto_viewer_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let sampler_linear = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("viewer_linear_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let sampler_nearest = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("viewer_nearest_sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("viewer_uniform_buf"),
            size: std::mem::size_of::<ViewParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&ViewParams::default()));

        let max_tex_dim = device.limits().max_texture_dimension_2d.min(16384);
        let mut gpu = Self {
            render_pipeline,
            render_bgl,
            sampler_linear,
            sampler_nearest,
            uniform_buf,
            target_is_srgb: target_format.is_srgb(),
            max_tex_dim,
            cache: HashMap::new(),
            active_key: None,
            dynamic_tex: None,
            tick: 0,
        };

        // Initialize with a 1x1 dummy texture so bind group is always valid
        let dummy = RgbaImage::from_pixel(1, 1, image::Rgba([14, 18, 26, 255]));
        gpu.set_dynamic_image(device, queue, &dummy);
        gpu
    }

    fn create_cached_tex(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        img: &RgbaImage,
        tick: u64,
    ) -> CachedGpuTex {
        let owned;
        let src = if img.width() > self.max_tex_dim || img.height() > self.max_tex_dim {
            let scale = (self.max_tex_dim as f32 / img.width().max(1) as f32)
                .min(self.max_tex_dim as f32 / img.height().max(1) as f32);
            let nw = ((img.width() as f32 * scale).round() as u32).max(1);
            let nh = ((img.height() as f32 * scale).round() as u32).max(1);
            owned = image::imageops::resize(img, nw, nh, FilterType::Triangle);
            &owned
        } else {
            img
        };

        let width = src.width().max(1);
        let height = src.height().max(1);
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("viewer_photo_tex"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            src.as_raw(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * width),
                rows_per_image: Some(height),
            },
            size,
        );

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("viewer_render_bg"),
            layout: &self.render_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler_linear),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler_nearest),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.uniform_buf.as_entire_binding(),
                },
            ],
        });

        CachedGpuTex {
            _texture: texture,
            bind_group,
            width,
            height,
            last_used: tick,
        }
    }

    pub fn has_cached(&self, path: &Path) -> bool {
        self.cache.contains_key(path)
    }

    pub fn upload_to_cache(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        path: PathBuf,
        img: &RgbaImage,
    ) {
        self.tick += 1;
        if let Some(entry) = self.cache.get_mut(&path) {
            entry.last_used = self.tick;
            return;
        }
        let tex = self.create_cached_tex(device, queue, img, self.tick);
        self.cache.insert(path, tex);
        self.evict_if_needed();
    }

    pub fn activate_cached(&mut self, path: &Path) -> Option<(u32, u32)> {
        self.tick += 1;
        if let Some(entry) = self.cache.get_mut(path) {
            entry.last_used = self.tick;
            let dims = (entry.width, entry.height);
            self.active_key = Some(path.to_path_buf());
            Some(dims)
        } else {
            None
        }
    }

    pub fn set_dynamic_image(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        img: &RgbaImage,
    ) {
        self.tick += 1;
        let tex = self.create_cached_tex(device, queue, img, self.tick);
        self.dynamic_tex = Some(tex);
        self.active_key = None;
    }

    pub fn invalidate_path(&mut self, path: &Path) {
        self.cache.remove(path);
        if self.active_key.as_deref() == Some(path) {
            self.active_key = None;
        }
    }

    fn evict_if_needed(&mut self) {
        while self.cache.len() > MAX_VRAM_TEXTURES {
            let victim = self
                .cache
                .iter()
                .filter(|(k, _)| self.active_key.as_deref() != Some(k.as_path()))
                .min_by_key(|(_, v)| v.last_used)
                .map(|(k, _)| k.clone());
            if let Some(k) = victim {
                self.cache.remove(&k);
            } else {
                break;
            }
        }
    }

    pub fn active_bind_group(&self) -> Option<&wgpu::BindGroup> {
        if let Some(ref k) = self.active_key {
            if let Some(entry) = self.cache.get(k) {
                return Some(&entry.bind_group);
            }
        }
        self.dynamic_tex.as_ref().map(|t| &t.bind_group)
    }

    pub fn vram_cached_count(&self) -> usize {
        self.cache.len()
    }
}
