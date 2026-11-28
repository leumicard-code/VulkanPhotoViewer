<img width="260" height="100" alt="Vulkan_White_100px_Dec16" src="https://github.com/user-attachments/assets/9b9fe7c2-cb3a-4428-93db-4bbea8b028a6" />  Vulkan Apps
<img width="1410" height="963" alt="image" src="https://github.com/user-attachments/assets/34280f7b-6c07-4f1f-bb57-0bf20cc5d589" />



# VulkanPhoto Viewer

![Rust](https://img.shields.io/badge/Rust-Pure_Native-orange?style=flat-square&logo=rust)
![Vulkan](https://img.shields.io/badge/GPU-Vulkan_Renderer-red?style=flat-square&logo=vulkan)
![Platform](https://img.shields.io/badge/Linux-Wayland_%7C_X11-blue?style=flat-square&logo=linux)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

**VulkanPhoto Viewer** is an ultra-fast, zero-clutter, pure **Rust + Vulkan** photo viewer for Linux — built to open instantaneously, flip through massive folders with zero lag, and zoom smoothly all the way up to **1600%**.

## Highlights

- **Zero-Lag GPU Preloading & VRAM LRU Cache** — Background threads automatically pre-decode and upload adjacent photos (`±2`) directly into Vulkan VRAM textures for sub-millisecond folder flipping.
- **Physics-Smooth 1600% Zoom-to-Cursor** — Butter-smooth scroll zoom locked to the exact pixel under your cursor, automatically switching to razor-sharp Nearest-Neighbor above 350% with a subtle pixel grid above 700% and a live `(X, Y) #RRGGBB` pixel inspector.
- **Auto-Hide Floating Glass "Ghost HUD"** — 99% pure photo canvas; translucent top pill and bottom dock fade out smoothly when your mouse rests.
- **120+ FPS Thumbnail Grid Gallery (`G`) & Filmstrip (`T`)** — Parallel multi-threaded thumbnail decoder with instant filename search.
- **Wide Format & Camera Support** — PNG (with crisp screen-space alpha checkerboard), JPEG, WebP, Animated GIF (native playback + pause), TIFF, BMP, QOI, ICO, TGA, and instant embedded-JPEG preview for Camera RAW (`CR2`, `NEF`, `ARW`, `DNG`, `RAF`, `ORF`, `RW2`).
- **Built-in Pure-Rust EXIF Inspector (`I`)** — Automatic EXIF orientation plus camera, lens, focal length, aperture, shutter speed, ISO, and capture date with zero external C dependencies.
- **Seamless Studio Handoff (`E`)** — Press `E` or click **Studio** to open the current photo directly in **VulkanPhoto Studio**.

## Keyboard Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `Left` / `Right` | Previous / Next Photo (Instant VRAM Preload) |
| `Scroll Wheel` | Smooth Zoom-to-Cursor (`10%` – `1600%`) |
| `Double Click` | Toggle Fit ↔ `100%` (`1:1`) at Cursor |
| `0` / `1` | Fit to Window / Actual `100%` Pixels |
| `G` | Toggle Gallery Grid View |
| `T` | Toggle Bottom Thumbnail Filmstrip |
| `I` | Toggle EXIF & File Info Drawer |
| `R` / `H` / `V` | Instant GPU Rotate 90° / Flip H / Flip V |
| `B` | Cycle Canvas Background (Studio Dark / Pure Black / Neutral Gray) |
| `S` | Toggle Slideshow (3.5s) |
| `F` / `F11` | Toggle Fullscreen |
| `Ctrl + C` | Copy Full-Resolution Image to Clipboard |
| `E` | Edit in VulkanPhoto Studio |
| `Delete` | Move to Trash (FreeDesktop Trash) |
| `Ctrl + O` | Open Photo (or Drag & Drop File/Folder) |
