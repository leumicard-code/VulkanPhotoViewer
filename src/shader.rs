// ============================================================================
// shader.rs — Pure Vulkan WGSL Photo Viewer Shader
// Smooth Bilinear + Crisp Nearest-Neighbor (>350%), Subtle Pixel Grid (>800%),
// Screen-Space Alpha Checkerboard, Zero-Copy GPU Rotate/Flip & Canvas Vignette
// ============================================================================

pub fn viewer_wgsl() -> String {
    r#"
struct ViewParams {
    zoom: f32,
    pan_x: f32,
    pan_y: f32,
    viewport_w: f32,
    viewport_h: f32,
    image_w: f32,
    image_h: f32,
    rot90: f32,
    flip_h: f32,
    flip_v: f32,
    nearest_mode: f32,
    show_pixel_grid: f32,
    out_linear: f32,
    bg_mode: f32,       // 0 = Studio Dark, 1 = Pure Black, 2 = Neutral Gray
    checker_enabled: f32,
    fade_alpha: f32,
};

@group(0) @binding(0) var photo_tex: texture_2d<f32>;
@group(0) @binding(1) var samp_linear: sampler;
@group(0) @binding(2) var samp_nearest: sampler;
@group(0) @binding(3) var<uniform> u: ViewParams;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 3.0,  1.0),
    );
    var uvs = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 2.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(2.0, 0.0),
    );
    var out: VsOut;
    out.pos = vec4<f32>(positions[vid], 0.0, 1.0);
    out.uv = uvs[vid];
    return out;
}

fn srgb_to_linear_ch(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn srgb_to_linear(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_to_linear_ch(rgb.r),
        srgb_to_linear_ch(rgb.g),
        srgb_to_linear_ch(rgb.b)
    );
}

fn linear_to_srgb_ch(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn linear_to_srgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_ch(rgb.r),
        linear_to_srgb_ch(rgb.g),
        linear_to_srgb_ch(rgb.b)
    );
}

fn canvas_bg(frag_uv: vec2<f32>) -> vec3<f32> {
    if (u.bg_mode > 1.5) {
        return vec3<f32>(0.18, 0.19, 0.21);
    }
    if (u.bg_mode > 0.5) {
        return vec3<f32>(0.015, 0.017, 0.022);
    }
    // Deep studio obsidian with a very subtle radial center lift
    let d = length((frag_uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(1.2, 1.0));
    let base = vec3<f32>(0.048, 0.058, 0.076);
    let edge = vec3<f32>(0.026, 0.032, 0.044);
    return mix(base, edge, clamp(d * 1.15, 0.0, 1.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let vp = vec2<f32>(max(u.viewport_w, 1.0), max(u.viewport_h, 1.0));
    let r90 = i32(round(u.rot90)) & 3;
    let is_rot = (r90 == 1) || (r90 == 3);
    let disp_w = select(max(u.image_w, 1.0), max(u.image_h, 1.0), is_rot);
    let disp_h = select(max(u.image_h, 1.0), max(u.image_w, 1.0), is_rot);

    // Compute fit-to-viewport scale so zoom=1.0 fits cleanly inside the viewport
    let fit_scale = min(vp.x / disp_w, vp.y / disp_h);
    let px_scale = fit_scale * max(u.zoom, 0.02);

    // Screen pixel coordinate relative to viewport center
    let screen_px = in.uv * vp;
    let centered = screen_px - vp * 0.5 - vec2<f32>(u.pan_x, u.pan_y);
    let img_centered = centered / px_scale;
    var disp_uv = img_centered / vec2<f32>(disp_w, disp_h) + vec2<f32>(0.5, 0.5);

    let bg = canvas_bg(in.uv);

    // Soft drop shadow outside the photo bounds (only when photo doesn't fill screen)
    if (disp_uv.x < 0.0 || disp_uv.x > 1.0 || disp_uv.y < 0.0 || disp_uv.y > 1.0) {
        let out_x = max(0.0 - disp_uv.x, disp_uv.x - 1.0) * disp_w * px_scale;
        let out_y = max(0.0 - disp_uv.y, disp_uv.y - 1.0) * disp_h * px_scale;
        let dist = length(vec2<f32>(max(out_x, 0.0), max(out_y, 0.0)));
        let shadow = exp(-dist * 0.09) * 0.48;
        let border = select(0.0, 0.06, dist <= 1.25);
        let col = bg * (1.0 - shadow) + vec3<f32>(border);
        let final_col = select(col, srgb_to_linear(col), u.out_linear > 0.5);
        return vec4<f32>(final_col, 1.0);
    }

    // Apply flips and 90-degree rotations in UV space (zero CPU cost)
    var uv = disp_uv;
    if (u.flip_h > 0.5) {
        uv.x = 1.0 - uv.x;
    }
    if (u.flip_v > 0.5) {
        uv.y = 1.0 - uv.y;
    }
    if (r90 == 1) {
        uv = vec2<f32>(uv.y, 1.0 - uv.x);
    } else if (r90 == 2) {
        uv = vec2<f32>(1.0 - uv.x, 1.0 - uv.y);
    } else if (r90 == 3) {
        uv = vec2<f32>(1.0 - uv.y, uv.x);
    }

    let lin_sample = textureSample(photo_tex, samp_linear, uv);
    let near_sample = textureSample(photo_tex, samp_nearest, uv);
    let texel = select(lin_sample, near_sample, u.nearest_mode > 0.5);

    // Note: texture is Rgba8UnormSrgb so texel.rgb is already in linear space!
    var rgb_srgb = linear_to_srgb(texel.rgb);

    // Alpha checkerboard in crisp screen space (never flickers while zooming)
    if (texel.a < 0.999) {
        var under = bg;
        if (u.checker_enabled > 0.5) {
            let cell = floor(screen_px / 10.0);
            let parity = (i32(cell.x) + i32(cell.y)) & 1;
            under = select(vec3<f32>(0.11, 0.125, 0.15), vec3<f32>(0.165, 0.185, 0.215), parity == 0);
        }
        rgb_srgb = mix(under, rgb_srgb, clamp(texel.a, 0.0, 1.0));
    }

    // Subtle crisp pixel grid when zoomed deep (> 700% screen-pixel-per-texel >= 7)
    if (u.show_pixel_grid > 0.5 && px_scale >= 7.0) {
        let tex_coord = uv * vec2<f32>(max(u.image_w, 1.0), max(u.image_h, 1.0));
        let f = fract(tex_coord);
        let line_w = 1.0 / px_scale;
        let on_line = (f.x < line_w) || (f.y < line_w);
        if (on_line) {
            let strength = clamp((px_scale - 7.0) / 10.0, 0.0, 0.22);
            let grid_col = select(vec3<f32>(0.0), vec3<f32>(1.0), dot(rgb_srgb, vec3<f32>(0.299, 0.587, 0.114)) < 0.45);
            rgb_srgb = mix(rgb_srgb, grid_col, strength);
        }
    }

    rgb_srgb = mix(bg, rgb_srgb, clamp(u.fade_alpha, 0.0, 1.0));

    let final_col = select(rgb_srgb, srgb_to_linear(rgb_srgb), u.out_linear > 0.5);
    return vec4<f32>(final_col, 1.0);
}
"#
    .to_string()
}
