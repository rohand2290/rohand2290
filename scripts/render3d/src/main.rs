//! Renders the 3D spectral code graph that `codegraph.py --export3d` lays out into
//! a looping, rotating animated PNG per theme.
//!
//! Every node is a camera-facing quad whose fragment shader ray-traces a sphere
//! (repository) or cube (language) and writes its true depth. Frames are rendered
//! at SUPERSAMPLE times the output size and box-filtered down in linear light. On
//! GitHub's runners there is no GPU: wgpu runs on Mesa's lavapipe (software Vulkan).
//!
//! usage: render3d GRAPH.json OUTDIR [--frames N] [--size WxH]

use std::{fs::File, io::BufWriter, path::PathBuf};

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use serde::Deserialize;
use wgpu::util::DeviceExt;

const SUPERSAMPLE: u32 = 2;
const FPS: u16 = 16;
const UNIT_PER_PX: f32 = 0.008; // 2D node radius (px) -> 3D radius
const ELEVATION: f32 = 0.30; // camera angle above the graph
const YAW: f32 = 0.35; // camera angle off to the side, so the spin axis is seen in perspective
const FOV_Y: f32 = 0.62;

#[derive(Deserialize)]
struct Graph {
    themes: std::collections::BTreeMap<String, Theme>,
    nodes: Vec<Node>,
    edges: Vec<Edge>,
}
#[derive(Deserialize)]
struct Theme {
    bg: String,
}
#[derive(Deserialize)]
struct Node {
    p: [f32; 3],
    r: f32,
    kind: String,
    color: std::collections::BTreeMap<String, String>,
}
#[derive(Deserialize)]
struct Edge {
    a: usize,
    b: usize,
    w: f32,
    color: std::collections::BTreeMap<String, String>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    light_dir: [f32; 4],
    bg: [f32; 4],
    fog: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NodeInst {
    center: [f32; 3],
    radius: f32,
    color: [f32; 4],
    kind: u32,
    _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EdgeInst {
    a: [f32; 3],
    width: f32,
    b: [f32; 3],
    _pad: f32,
    color: [f32; 4],
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

fn hex(s: &str, alpha: f32) -> [f32; 4] {
    let s = s.trim_start_matches('#');
    let ch = |i| srgb_to_linear(u8::from_str_radix(&s[i..i + 2], 16).expect("bad hex color") as f32 / 255.0);
    [ch(0), ch(2), ch(4), alpha]
}

struct Args {
    graph: PathBuf,
    outdir: PathBuf,
    frames: u32,
    width: u32,
    height: u32,
}

fn parse_args() -> Args {
    let mut it = std::env::args().skip(1);
    let usage = "usage: render3d GRAPH.json OUTDIR [--frames N] [--size WxH]";
    let (mut pos, mut frames, mut size) = (Vec::new(), 96, (720, 440));
    while let Some(a) = it.next() {
        match a.as_str() {
            "--frames" => frames = it.next().and_then(|v| v.parse().ok()).expect(usage),
            "--size" => {
                let v = it.next().expect(usage);
                let (w, h) = v.split_once('x').expect(usage);
                size = (w.parse().expect(usage), h.parse().expect(usage));
            }
            _ => pos.push(PathBuf::from(a)),
        }
    }
    let [graph, outdir] = <[PathBuf; 2]>::try_from(pos).unwrap_or_else(|_| panic!("{usage}"));
    Args { graph, outdir, frames, width: size.0, height: size.1 }
}

struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    node_pipe: wgpu::RenderPipeline,
    halo_pipe: wgpu::RenderPipeline,
    edge_pipe: wgpu::RenderPipeline,
    globals: wgpu::Buffer,
    bind: wgpu::BindGroup,
    color: wgpu::Texture,
    depth: wgpu::TextureView,
    readback: wgpu::Buffer,
    padded_row: u32,
    w: u32,
    h: u32,
}

const COLOR_FMT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const DEPTH_FMT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

impl Renderer {
    fn new(w: u32, h: u32) -> Self {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .expect("no graphics adapter (on Linux, install mesa-vulkan-drivers for lavapipe)");
        let info = adapter.get_info();
        eprintln!("adapter: {} ({:?}, {:?})", info.name, info.device_type, info.backend);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
            .expect("request_device failed");

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: globals.as_entire_binding() }],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });

        let node_attrs = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32, 2 => Float32x4, 3 => Uint32];
        let edge_attrs = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32, 2 => Float32x3, 4 => Float32x4];
        let pipe = |vs: &str, fs: &str, stride: usize, attrs: &[wgpu::VertexAttribute], opaque: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fs),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: stride as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: attrs,
                    })],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: COLOR_FMT,
                        blend: if opaque { None } else { Some(wgpu::BlendState::ALPHA_BLENDING) },
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FMT,
                    depth_write_enabled: Some(opaque),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let node_pipe = pipe("vs_node", "fs_node", size_of::<NodeInst>(), &node_attrs, true);
        let halo_pipe = pipe("vs_node", "fs_halo", size_of::<NodeInst>(), &node_attrs, false);
        let edge_pipe = pipe("vs_edge", "fs_edge", size_of::<EdgeInst>(), &edge_attrs, false);

        let target = |format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let color = target(COLOR_FMT, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC);
        let depth = target(DEPTH_FMT, wgpu::TextureUsages::RENDER_ATTACHMENT).create_view(&Default::default());
        let padded_row = (w * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (padded_row * h) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Renderer { device, queue, node_pipe, halo_pipe, edge_pipe, globals, bind, color, depth, readback, padded_row, w, h }
    }

    /// Draws one frame and returns it as tightly packed sRGB RGBA bytes.
    fn frame(&self, g: &Globals, nodes: &wgpu::Buffer, n_nodes: u32, halos: &wgpu::Buffer, n_halos: u32,
             edges: &wgpu::Buffer, n_edges: u32) -> Vec<u8> {
        self.queue.write_buffer(&self.globals, 0, bytemuck::bytes_of(g));
        let view = self.color.create_view(&Default::default());
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let bg = g.bg;
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: bg[0] as f64, g: bg[1] as f64, b: bg[2] as f64, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.bind, &[]);
            // opaque shapes first so the translucent edges and halos test against their depth
            pass.set_pipeline(&self.node_pipe);
            pass.set_vertex_buffer(0, nodes.slice(..));
            pass.draw(0..6, 0..n_nodes);
            pass.set_pipeline(&self.edge_pipe);
            pass.set_vertex_buffer(0, edges.slice(..));
            pass.draw(0..6, 0..n_edges);
            if n_halos > 0 {
                pass.set_pipeline(&self.halo_pipe);
                pass.set_vertex_buffer(0, halos.slice(..));
                pass.draw(0..6, 0..n_halos);
            }
        }
        enc.copy_texture_to_buffer(
            self.color.as_image_copy(),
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

/// Box-filters an sRGB RGBA image down by `f` in linear light and returns packed RGB.
fn downsample(src: &[u8], w: u32, h: u32, f: u32) -> Vec<u8> {
    let lut: Vec<f32> = (0..256).map(|v| srgb_to_linear(v as f32 / 255.0)).collect();
    let (ow, oh) = (w / f, h / f);
    let mut out = Vec::with_capacity((ow * oh * 3) as usize);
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
        }
    }
    out
}

/// A 256-colour palette for the whole animation (median cut over every frame, so colours
/// don't flicker between frames) plus the indexed frames. Entry 0 is the background,
/// exactly, so the image's edges vanish into the page.
fn quantize(frames: &[Vec<u8>], bg: [u8; 3]) -> (Vec<u8>, Vec<Vec<u8>>) {
    const BITS: u32 = 6;
    let key = |p: &[u8]| ((p[0] as usize >> (8 - BITS)) << (2 * BITS)) | ((p[1] as usize >> (8 - BITS)) << BITS) | (p[2] as usize >> (8 - BITS));
    let mut count = vec![0u64; 1 << (3 * BITS)];
    let mut sum = vec![[0u64; 3]; 1 << (3 * BITS)];
    for f in frames {
        for p in f.chunks_exact(3).filter(|p| **p != bg) {
            let k = key(p);
            count[k] += 1;
            for c in 0..3 {
                sum[k][c] += p[c] as u64;
            }
        }
    }
    let used: Vec<usize> = (0..count.len()).filter(|&k| count[k] > 0).collect();
    let mean = |k: usize, c: usize| sum[k][c] as f64 / count[k] as f64;

    // median cut: split the box with the most pixels x widest channel range, at its weighted median
    let mut boxes = vec![used];
    while boxes.len() < 255 {
        let score = |b: &Vec<usize>| -> (f64, usize) {
            if b.len() < 2 { return (0.0, 0); }
            let (mut best, mut ch) = (0.0, 0);
            for c in 0..3 {
                let (lo, hi) = b.iter().fold((f64::MAX, f64::MIN), |(lo, hi), &k| (lo.min(mean(k, c)), hi.max(mean(k, c))));
                if hi - lo > best { (best, ch) = (hi - lo, c); }
            }
            let n: u64 = b.iter().map(|&k| count[k]).sum();
            (best * (n as f64).sqrt(), ch)
        };
        let Some((i, ch)) = boxes.iter().enumerate().map(|(i, b)| (i, score(b)))
            .filter(|(_, (s, _))| *s > 0.0)
            .max_by(|a, b| a.1.0.total_cmp(&b.1.0)).map(|(i, (_, ch))| (i, ch)) else { break };
        let mut b = boxes.swap_remove(i);
        b.sort_by(|&x, &y| mean(x, ch).total_cmp(&mean(y, ch)));
        let half: u64 = b.iter().map(|&k| count[k]).sum::<u64>() / 2;
        let (mut acc, mut cut) = (0, 1);
        for (j, &k) in b.iter().enumerate() {
            acc += count[k];
            if acc >= half { cut = (j + 1).clamp(1, b.len() - 1); break; }
        }
        let rest = b.split_off(cut);
        boxes.push(b);
        boxes.push(rest);
    }
    let mut palette = vec![bg];
    for b in &boxes {
        let n: u64 = b.iter().map(|&k| count[k]).sum();
        let c = |ch: usize| (b.iter().map(|&k| sum[k][ch]).sum::<u64>() as f64 / n as f64).round() as u8;
        palette.push([c(0), c(1), c(2)]);
    }
    // nearest palette entry for every colour bin that occurs
    let mut lut = vec![0u8; count.len()];
    for k in (0..count.len()).filter(|&k| count[k] > 0) {
        let p = [mean(k, 0), mean(k, 1), mean(k, 2)];
        let d = |q: &[u8; 3]| (0..3).map(|c| (p[c] - q[c] as f64).powi(2)).sum::<f64>();
        lut[k] = (0..palette.len()).min_by(|&a, &b| d(&palette[a]).total_cmp(&d(&palette[b]))).unwrap() as u8;
    }
    let indexed = frames.iter()
        .map(|f| f.chunks_exact(3).map(|p| if *p == bg { 0 } else { lut[key(p)] }).collect())
        .collect();
    (palette.concat(), indexed)
}

/// Camera position (in graph space) and view matrix for frame `f` of `n`. The graph turns
/// once per loop about its longest axis (x, as codegraph.py exports it), which stays
/// horizontal on screen; the camera sits a little above and to the side for perspective.
fn camera(f: u32, n: u32, distance: f32) -> (Vec3, glam::Mat4) {
    let th = std::f32::consts::TAU * f as f32 / n as f32;
    let eye = Vec3::new(YAW.sin(), ELEVATION.sin(), YAW.cos() * ELEVATION.cos()).normalize() * distance;
    let view = glam::camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y) * glam::Mat4::from_rotation_x(th);
    (glam::Mat3::from_rotation_x(-th) * eye, view)
}

fn main() {
    let args = parse_args();
    let mut graph: Graph = serde_json::from_reader(File::open(&args.graph).expect("cannot open graph json"))
        .expect("bad graph json");
    std::fs::create_dir_all(&args.outdir).expect("cannot create outdir");
    let (w, h) = (args.width * SUPERSAMPLE, args.height * SUPERSAMPLE);
    let r = Renderer::new(w, h);

    // orbit around the middle of the bounding box
    let (lo, hi) = graph.nodes.iter().fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |(lo, hi), n| {
        (lo.min(n.p.into()), hi.max(n.p.into()))
    });
    let mid = (lo + hi) / 2.0;
    for n in &mut graph.nodes {
        n.p = (Vec3::from(n.p) - mid).into();
    }

    // move the camera in until the graph, seen from every angle of the orbit, just fits
    let proj = glam::camera::rh::proj::directx::perspective(FOV_Y, args.width as f32 / args.height as f32, 0.1, 20.0);
    let extent = |d: f32| {
        (0..args.frames).flat_map(|f| {
            let vp = proj * camera(f, args.frames, d).1;
            graph.nodes.iter().map(move |n| {
                let c = vp * Vec3::from(n.p).extend(1.0);
                let m = 1.0 + n.r * UNIT_PER_PX * 2.5 / c.w; // leave room for the node and its halo
                (c.x / c.w).abs().max((c.y / c.w).abs()) * m
            })
        }).fold(0.0f32, f32::max)
    };
    let (mut near, mut far) = (1.0f32, 12.0f32);
    for _ in 0..30 {
        let d = (near + far) / 2.0;
        if extent(d) > 0.9 { near = d } else { far = d }
    }
    let distance = far;

    for (theme, t) in &graph.themes {
        let bg = hex(&t.bg, 1.0);
        let light_theme = bg[0] > 0.5;
        let pos = |i: usize| Vec3::from(graph.nodes[i].p);
        let nodes: Vec<NodeInst> = graph.nodes.iter().map(|n| NodeInst {
            center: n.p,
            radius: n.r * UNIT_PER_PX,
            color: hex(&n.color[theme], 1.0),
            kind: (n.kind == "lang") as u32,
            _pad: [0; 3],
        }).collect();
        let halos: Vec<NodeInst> = graph.nodes.iter().filter(|n| n.kind == "featured").map(|n| NodeInst {
            center: n.p,
            radius: (n.r + 3.5) * UNIT_PER_PX * 1.15,
            color: hex(&n.color[theme], 0.75),
            kind: 0,
            _pad: [0; 3],
        }).collect();
        let edges: Vec<EdgeInst> = graph.edges.iter().map(|e| EdgeInst {
            a: pos(e.a).into(),
            width: (0.6 + 1.6 * e.w) * UNIT_PER_PX,
            b: pos(e.b).into(),
            _pad: 0.0,
            color: hex(&e.color[theme], 0.45 + 0.5 * e.w),
        }).collect();
        let buf = |data: &[u8]| r.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: data,
            usage: wgpu::BufferUsages::VERTEX,
        });
        let (nb, hb, eb) = (buf(bytemuck::cast_slice(&nodes)), buf(bytemuck::cast_slice(&halos)), buf(bytemuck::cast_slice(&edges)));
        // a vertex buffer can't be empty; with no featured repos, bind a dummy and draw nothing
        let hb = if halos.is_empty() { buf(&[0u8; size_of::<NodeInst>()]) } else { hb };

        let frames: Vec<Vec<u8>> = (0..args.frames).map(|f| {
            let (eye, view) = camera(f, args.frames, distance);
            let right = view.row(0).truncate();
            let up = view.row(1).truncate();
            // key light above-left of the camera, moving with it so the lighting stays put on screen
            let light = (-0.45 * right + 0.8 * up + 0.55 * eye.normalize()).normalize();
            let g = Globals {
                view_proj: (proj * view).to_cols_array_2d(),
                cam_pos: eye.extend(1.0).into(),
                cam_right: right.extend(0.0).into(),
                cam_up: up.extend(0.0).into(),
                light_dir: light.extend(0.0).into(),
                bg,
                fog: [distance - 0.5, distance + 1.2, if light_theme { 0.35 } else { 0.55 }, 0.0],
            };
            let px = r.frame(&g, &nb, nodes.len() as u32, &hb, halos.len() as u32, &eb, edges.len() as u32);
            downsample(&px, w, h, SUPERSAMPLE)
        }).collect();

        let bg8 = hex(&t.bg, 1.0).map(|c| (linear_to_srgb(c) * 255.0).round() as u8);
        let (palette, indexed) = quantize(&frames, [bg8[0], bg8[1], bg8[2]]);
        let path = args.outdir.join(format!("code-graph-3d-{theme}.png"));
        let mut enc = png::Encoder::new(BufWriter::new(File::create(&path).expect("cannot create png")), args.width, args.height);
        enc.set_color(png::ColorType::Indexed);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_palette(palette);
        enc.set_compression(png::Compression::High);
        enc.set_filter(png::Filter::NoFilter); // row filters only hurt palette images
        enc.set_animated(args.frames, 0).expect("apng");
        enc.set_frame_delay(1, FPS).expect("apng");
        let mut writer = enc.write_header().expect("png header");
        for f in &indexed {
            writer.write_image_data(f).expect("png frame");
        }
        writer.finish().expect("png finish");
        let kb = std::fs::metadata(&path).map(|m| m.len() / 1024).unwrap_or(0);
        eprintln!("{} ({} frames, camera at {distance:.2}, {kb} KiB)", path.display(), args.frames);
    }
}
