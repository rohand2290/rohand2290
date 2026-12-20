//! Renders the README image: the 3D graph's story (see story.rs) as an animated AVIF card with
//! its labels drawn into every frame (card.rs), and a still SVG card for people who prefer
//! reduced motion.
//!
//! usage: render3d GRAPH.json OUTDIR [--scale S] [--fps N] [--crf Q] [--dump DIR]
//! Needs ffmpeg with an AV1 encoder (libsvtav1 or libaom-av1) on the PATH.

mod card;

use std::{fs, path::PathBuf};

use render3d::{
    gpu::{FrameData, Renderer},
    overlay::{self, Still},
    scene::{Graph, Scene, View, linear_to_srgb, project, srgb_to_linear},
    story::Story,
};

const SUPERSAMPLE: u32 = 2;
const TARGET_FMT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const HINT: &str = "ray-traced with Rust + wgpu on a GitHub runner with no GPU (Mesa lavapipe) · explore it live: rdesh.xyz/rohand2290";
/// The card's layout size (the SVG's units); `--scale` sets how many pixels a unit gets.
const CARD_W: f32 = 800.0;
const PICTURE_H: f32 = 450.0;

struct Args {
    graph: PathBuf,
    outdir: PathBuf,
    scale: f32,
    fps: f32,
    crf: u32,
    dump: Option<PathBuf>,
}

fn parse_args() -> Args {
    let usage = "usage: render3d GRAPH.json OUTDIR [--scale S] [--fps N] [--crf Q] [--dump DIR]";
    let mut it = std::env::args().skip(1);
    let mut a = Args { graph: PathBuf::new(), outdir: PathBuf::new(), scale: 1.5, fps: 24.0, crf: 32, dump: None };
    let mut pos = Vec::new();
    while let Some(arg) = it.next() {
        let mut val = || it.next().expect(usage);
        match arg.as_str() {
            "--scale" => a.scale = val().parse().expect(usage),
            "--fps" => a.fps = val().parse().expect(usage),
            "--crf" => a.crf = val().parse().expect(usage),
            "--dump" => a.dump = Some(val().into()),
            _ => pos.push(PathBuf::from(arg)),
        }
    }
    [a.graph, a.outdir] = <[PathBuf; 2]>::try_from(pos).unwrap_or_else(|_| panic!("{usage}"));
    a
}

/// A render target plus the buffer frames are read back through.
struct Offscreen {
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: Renderer,
    target: wgpu::Texture,
    readback: wgpu::Buffer,
    padded_row: u32,
    w: u32,
    h: u32,
}

impl Offscreen {
    fn new(w: u32, h: u32) -> Self {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .expect("no graphics adapter (on Linux, install mesa-vulkan-drivers for lavapipe)");
        let info = adapter.get_info();
        eprintln!("adapter: {} ({:?}, {:?})", info.name, info.device_type, info.backend);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("request_device failed");
        let renderer = Renderer::new(&device, TARGET_FMT, w, h, true);
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("target"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TARGET_FMT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let padded_row = (w * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (padded_row * h) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Offscreen { device, queue, renderer, target, readback, padded_row, w, h }
    }

    /// Renders a frame and returns it as tightly packed sRGB RGBA.
    fn render(&mut self, data: &FrameData) -> Vec<u8> {
        let view = self.target.create_view(&Default::default());
        self.renderer.draw(&self.device, &self.queue, &view, data);
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            self.target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(self.padded_row), rows_per_image: None },
            },
            wgpu::Extent3d { width: self.w, height: self.h, depth_or_array_layers: 1 },
        );
        self.queue.submit([enc.finish()]);
        let slice = self.readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| r.expect("map failed"));
        self.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll failed");
        let mut out = Vec::with_capacity((self.w * self.h * 4) as usize);
        {
            let data = slice.get_mapped_range().expect("readback not mapped");
            for row in data.chunks(self.padded_row as usize) {
                out.extend_from_slice(&row[..(self.w * 4) as usize]);
            }
        }
        self.readback.unmap();
        out
    }
}

/// Box-filters sRGB RGBA down by `f` in linear light; keeps RGBA.
fn downsample(src: &[u8], w: u32, h: u32, f: u32) -> Vec<u8> {
    let lut: Vec<f32> = (0..256).map(|v| srgb_to_linear(v as f32 / 255.0)).collect();
    let (ow, oh) = (w / f, h / f);
    let mut out = Vec::with_capacity((ow * oh * 4) as usize);
    for y in 0..oh {
        for x in 0..ow {
            let mut acc = [0f32; 3];
            for dy in 0..f {
                for dx in 0..f {
                    let i = (((y * f + dy) * w + x * f + dx) * 4) as usize;
                    for c in 0..3 {
                        acc[c] += lut[src[i + c] as usize];
                    }
                }
            }
            for a in acc {
                out.push((linear_to_srgb(a / (f * f) as f32) * 255.0).round().clamp(0.0, 255.0) as u8);
            }
            out.push(255);
        }
    }
    out
}

/// A single lossy WebP frame, for the still card.
fn webp_still(rgba: &[u8], w: u32, h: u32) -> Vec<u8> {
    use webp_animation::{EncoderOptions, EncodingConfig, EncodingType, LossyEncodingConfig};
    let options = EncoderOptions {
        encoding_config: Some(EncodingConfig {
            encoding_type: EncodingType::Lossy(LossyEncodingConfig { use_sharp_yuv: true, ..LossyEncodingConfig::new_from_default_preset() }),
            quality: 82.0,
            method: 6,
        }),
        ..Default::default()
    };
    let mut enc = webp_animation::Encoder::new_with_options((w, h), options).expect("webp encoder");
    enc.add_frame(rgba, 0).expect("webp frame");
    enc.finalize(1000).expect("webp finalize").to_vec()
}

fn write_png(path: &std::path::Path, rgba: &[u8], w: u32, h: u32) {
    let mut enc = png::Encoder::new(fs::File::create(path).expect("png file"), w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header().expect("png").write_image_data(rgba).expect("png");
}

fn main() {
    let args = parse_args();
    let graph: Graph = serde_json::from_str(&fs::read_to_string(&args.graph).expect("cannot read graph json")).expect("bad graph json");
    fs::create_dir_all(&args.outdir).expect("cannot create outdir");
    let fonts = card::Fonts::load();
    let (pw, _) = card::Canvas::size(CARD_W, PICTURE_H, args.scale);
    let ph = (PICTURE_H * args.scale).round() as u32; // the picture, in device pixels
    let aspect = pw as f32 / ph as f32;
    let mut off = Offscreen::new(pw * SUPERSAMPLE, ph * SUPERSAMPLE);
    let aperture_scale = SUPERSAMPLE as f32 * args.scale;
    let mut stills: Vec<(String, Scene, Vec<(usize, f32, f32)>, Vec<u8>)> = Vec::new();

    for theme in graph.themes.keys() {
        let started = std::time::Instant::now();
        let scene = Scene::new(&graph, theme);
        let story = Story::new(&scene, aspect);
        let n = (story.duration * args.fps).round() as usize;
        let dt = story.duration / n as f32;
        let render = |off: &mut Offscreen, view: &View, growth: f32, shrink: f32| {
            let px = off.render(&scene.frame(view, growth, shrink));
            downsample(&px, pw * SUPERSAMPLE, ph * SUPERSAMPLE, SUPERSAMPLE)
        };

        // featured repos are labelled throughout, languages while their group is visited
        let labelled: Vec<usize> = (0..scene.nodes.len()).filter(|&i| !matches!(graph.nodes[i].kind.as_str(), "repo")).collect();
        let mut anchors = vec![0usize; labelled.len()];
        let base = card::base(&scene, &fonts, CARD_W, PICTURE_H, args.scale, HINT);
        let (top, _) = base.picture_rows(PICTURE_H);
        let path = args.outdir.join(format!("code-graph-3d-{theme}.avif"));
        let mut enc = card::AvifEncoder::new(&path, base.w, base.h, args.fps, args.crf);
        for f in 0..n {
            let t = f as f32 * dt;
            let shot = story.at(t);
            let view = shot.view(aspect, aperture_scale);
            let picture = render(&mut off, &view, shot.growth, shot.shrink);
            let placed = place_labels(&scene, &view, &labelled, &shot, CARD_W, PICTURE_H, &mut anchors);
            let labels: Vec<(usize, f32, f32, f32)> =
                labelled.iter().zip(placed).filter(|(_, p)| p.2 > 0.0).map(|(&i, p)| (i, p.0, p.1, p.2)).collect();
            let mut frame = base.clone();
            frame.blit_rows(&picture, top);
            let overlay = card::Overlay {
                year: scene.years.iter().take_while(|y| y.1 <= t).last().map(|y| y.0),
                labels: &labels,
                title: shot.focus.map(|g| (g, shot.title)),
            };
            card::draw_overlay(&mut frame, &scene, &fonts, CARD_W, &overlay);
            enc.add(&frame.px);
            if let Some(dir) = &args.dump
                && f % 25 == 0
            {
                fs::create_dir_all(dir).ok();
                write_png(&dir.join(format!("{theme}-{f:04}.png")), &frame.px, frame.w, frame.h);
            }
        }
        let bytes = enc.finish();
        eprintln!(
            "{} ({n} frames, {}x{} at {} fps, {} KiB, {:.1} s)",
            path.display(),
            base.w,
            base.h,
            args.fps,
            bytes / 1024,
            started.elapsed().as_secs_f32()
        );

        // the still: one frame, every featured repo labelled
        let shot = story.still();
        let view = shot.view(aspect, aperture_scale);
        let picture = render(&mut off, &view, shot.growth, 1.0);
        let mut anchors = vec![0usize; labelled.len()];
        let labels: Vec<(usize, f32, f32)> = place_labels(&scene, &view, &labelled, &shot, CARD_W, PICTURE_H, &mut anchors)
            .into_iter()
            .zip(&labelled)
            .filter(|(p, _)| p.2 > 0.0)
            .map(|(p, &i)| (i, p.0, p.1))
            .collect();
        let webp = webp_still(&picture, pw, ph);
        if let Some(dir) = &args.dump {
            write_png(&dir.join(format!("{theme}-still.png")), &picture, pw, ph);
        }
        stills.push((theme.clone(), scene, labels, webp));
    }

    // the still cards: one per theme (for the interactive page) and one with both (for the README)
    let (cw, chh) = (CARD_W as u32, PICTURE_H as u32);
    for (theme, scene, labels, webp) in &stills {
        let still = Still { labels, mime: "image/webp", image: webp };
        let svg = overlay::still(scene, theme, cw, chh, &still, HINT);
        let path = args.outdir.join(format!("code-graph-3d-still-{theme}.svg"));
        fs::write(&path, &svg).expect("write svg");
        eprintln!("{} ({} KiB)", path.display(), svg.len() / 1024);
    }
    let get = |name: &str| stills.iter().find(|s| s.0 == name).or(stills.first()).expect("no themes");
    let (d, l) = (get("dark"), get("light"));
    let svg = overlay::still_adaptive(
        (&d.1, &Still { labels: &d.2, mime: "image/webp", image: &d.3 }),
        (&l.1, &Still { labels: &l.2, mime: "image/webp", image: &l.3 }),
        cw,
        chh,
        HINT,
    );
    let path = args.outdir.join("code-graph-3d-still.svg");
    fs::write(&path, &svg).expect("write svg");
    eprintln!("{} ({} KiB)", path.display(), svg.len() / 1024);
}

/// Labels for one frame: (x of the text's left end, baseline y, opacity) for each node in
/// `labelled`, in image pixels. Featured repos are labelled throughout (dimmed while another
/// group is visited), languages only while their group is, fading with its title. Labels are
/// placed greedily, most important first, at the first of four spots around the node that
/// collides with nothing placed yet, trying last frame's spot (`anchors`) first so they don't
/// jump about; a label with no free spot is hidden.
fn place_labels(scene: &Scene, view: &View, labelled: &[usize], shot: &render3d::story::Shot, w: f32, h: f32, anchors: &mut [usize]) -> Vec<(f32, f32, f32)> {
    let mut out = vec![(0.0, 0.0, 0.0); labelled.len()];
    let mut v = *view;
    v.aperture = 0.0;
    struct Cand {
        slot: usize,
        x: f32,
        y: f32,
        r: f32,
        alpha: f32,
        size: f32,
        width: f32,
        priority: f32,
    }
    let mut cands: Vec<Cand> = Vec::new();
    for (slot, &i) in labelled.iter().enumerate() {
        let node = &scene.graph.nodes[i];
        let s = scene.scale(i, shot.growth) * shot.shrink;
        let Some(p) = project(&v, scene.nodes[i].pos, scene.nodes[i].radius * s, w, h) else { continue };
        let in_focus = shot.focus.is_some_and(|g| scene.graph.groups[g].id == node.group);
        let alpha = if node.lang() {
            if in_focus { 0.9 * shot.title } else { 0.0 }
        } else if shot.focus.is_some() && !in_focus {
            0.3
        } else {
            1.0
        };
        if alpha < 0.05 || s < 0.6 || p.x < 0.0 || p.x > w || p.y < 0.0 || p.y > h {
            continue;
        }
        let ring = if node.featured() { 1.15 * (node.r + 3.5) / node.r } else { 1.0 };
        let size = if node.lang() { 10.5 } else { 13.0 };
        cands.push(Cand {
            slot,
            x: p.x,
            y: p.y,
            r: p.r_px * ring,
            alpha,
            size,
            width: node.name.chars().count() as f32 * size * 0.6,
            priority: if in_focus { 1000.0 } else { 0.0 } + if node.lang() { 0.0 } else { 100.0 } + p.r_px,
        });
    }
    cands.sort_by(|a, b| b.priority.total_cmp(&a.priority));
    // the visited group's title occupies the top left
    let mut taken: Vec<[f32; 4]> = if shot.title > 0.05 { vec![[0.0, 0.0, 330.0, 62.0]] } else { vec![] };
    let overlaps = |b: &[f32; 4], taken: &[[f32; 4]]| taken.iter().any(|o| b[0] < o[2] && o[0] < b[2] && b[1] < o[3] && o[1] < b[3]);
    for c in cands {
        let spots = [
            (c.x + c.r + 5.0, c.y + c.size * 0.35),              // right
            (c.x - c.r - 5.0 - c.width, c.y + c.size * 0.35),    // left
            (c.x - c.width / 2.0, c.y - c.r - 5.0),              // above
            (c.x - c.width / 2.0, c.y + c.r + c.size + 2.0),     // below
        ];
        let prev = anchors[c.slot];
        let order = std::iter::once(prev).chain((0..4).filter(|&k| k != prev));
        for k in order {
            let (x, y) = spots[k];
            let b = [x - 2.0, y - c.size * 0.85, x + c.width + 2.0, y + c.size * 0.25];
            if b[0] < 2.0 || b[2] > w - 2.0 || b[1] < 2.0 || b[3] > h - 2.0 || overlaps(&b, &taken) {
                continue;
            }
            taken.push(b);
            anchors[c.slot] = k;
            out[c.slot] = ((x * 10.0).round() / 10.0, (y * 10.0).round() / 10.0, (c.alpha * 10.0).round() / 10.0);
            break;
        }
    }
    out
}
