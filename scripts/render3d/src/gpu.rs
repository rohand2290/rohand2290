//! The wgpu side: pipelines for every pass in shader.wgsl, the offscreen scene targets, and
//! one `draw` that renders a frame into whatever view it is given (an offscreen texture for
//! the README animation, the canvas for the interactive page).

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

pub const MAX_BLOBS: usize = 128; // must match the blobs array in shader.wgsl
const SCENE_FMT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const DEPTH_FMT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct Globals {
    pub view_proj: [[f32; 4]; 4],
    pub cam_pos: [f32; 4],
    pub cam_right: [f32; 4],
    pub cam_up: [f32; 4],
    pub light_dir: [f32; 4],
    pub bg: [f32; 4],
    pub fog: [f32; 4],
    pub dof: [f32; 4],
    pub screen: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct NodeInst {
    pub center: [f32; 3],
    pub radius: f32,
    pub color: [f32; 4],
    pub kind: u32,
    pub _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct EdgeInst {
    pub a: [f32; 3],
    pub width: f32,
    pub b: [f32; 3],
    pub _pad: f32,
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct CellInst {
    pub center: [f32; 3],
    pub radius: f32,
    pub color: [f32; 4],
    pub range: [u32; 2],
    pub _pad: [u32; 2],
}

#[derive(Default)]
pub struct FrameData {
    pub globals: Globals,
    pub nodes: Vec<NodeInst>,
    pub halos: Vec<NodeInst>,
    pub edges: Vec<EdgeInst>,
    pub cells: Vec<CellInst>,
    pub blobs: Vec<[f32; 4]>,
}

/// Instance buffer that grows when a frame needs more room.
struct Instances {
    buf: wgpu::Buffer,
    cap: usize,
}

impl Instances {
    fn new(device: &wgpu::Device, cap: usize) -> Self {
        Instances { buf: Self::alloc(device, cap), cap }
    }
    fn alloc(device: &wgpu::Device, cap: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instances"),
            size: (cap.max(1) * 64) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }
    fn upload<T: Pod>(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, data: &[T]) {
        if data.len() > self.cap {
            self.cap = data.len().next_power_of_two();
            self.buf = Self::alloc(device, self.cap);
        }
        if !data.is_empty() {
            queue.write_buffer(&self.buf, 0, bytemuck::cast_slice(data));
        }
    }
}

pub struct Renderer {
    pub w: u32,
    pub h: u32,
    encode_srgb: bool,
    node_pipe: wgpu::RenderPipeline,
    halo_pipe: wgpu::RenderPipeline,
    edge_pipe: wgpu::RenderPipeline,
    cell_pipe: wgpu::RenderPipeline,
    post_pipe: wgpu::RenderPipeline,
    globals: wgpu::Buffer,
    blobs: wgpu::Buffer,
    bind: wgpu::BindGroup,
    post_layout: wgpu::BindGroupLayout,
    post_bind: wgpu::BindGroup,
    with_depth_of_field: bool,
    color_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    nodes: Instances,
    halos: Instances,
    edges: Instances,
    cells: Instances,
}

impl Renderer {
    /// `target_format` is the format of the views `draw` will render into. With
    /// `depth_of_field` the final pass blurs by depth (the README animation); without it the
    /// pass is a plain copy, which also keeps WebGL2 happy (no depth-texture reads).
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat, w: u32, h: u32, depth_of_field: bool) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let blobs = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("blobs"),
            contents: bytemuck::cast_slice(&[[0f32; 4]; MAX_BLOBS]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let uniform = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let layout0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("globals"),
            entries: &[uniform(0), uniform(1)],
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals"),
            layout: &layout0,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: globals.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: blobs.as_entire_binding() },
            ],
        });
        let tex = |binding, sample_type| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        };
        let color_entry = tex(0, wgpu::TextureSampleType::Float { filterable: false });
        let depth_entry = tex(1, wgpu::TextureSampleType::Depth);
        let post_entries: &[wgpu::BindGroupLayoutEntry] =
            if depth_of_field { &[color_entry, depth_entry] } else { &[color_entry] };
        let post_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("post"), entries: post_entries });

        let scene_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene"),
            bind_group_layouts: &[Some(&layout0)],
            immediate_size: 0,
        });
        let post_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post"),
            bind_group_layouts: &[Some(&layout0), Some(&post_layout)],
            immediate_size: 0,
        });

        let node_attrs = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32, 2 => Float32x4, 3 => Uint32];
        let edge_attrs = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32, 2 => Float32x3, 4 => Float32x4];
        let cell_attrs = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32, 2 => Float32x4, 3 => Uint32x2];
        let scene_pipe = |vs: &str, fs: &str, stride: usize, attrs: &[wgpu::VertexAttribute], opaque: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fs),
                layout: Some(&scene_layout),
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
                        format: SCENE_FMT,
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
        let node_pipe = scene_pipe("vs_node", "fs_node", size_of::<NodeInst>(), &node_attrs, true);
        let halo_pipe = scene_pipe("vs_node", "fs_halo", size_of::<NodeInst>(), &node_attrs, false);
        let edge_pipe = scene_pipe("vs_edge", "fs_edge", size_of::<EdgeInst>(), &edge_attrs, false);
        let cell_pipe = scene_pipe("vs_cell", "fs_cell", size_of::<CellInst>(), &cell_attrs, false);
        let post_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("post"),
            layout: Some(&post_pl),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_full"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(if depth_of_field { "fs_dof" } else { "fs_present" }),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: target_format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let (color_view, depth_view, post_bind) = Self::targets(device, &post_layout, w, h, depth_of_field);
        Renderer {
            w,
            h,
            encode_srgb: target_format.remove_srgb_suffix() == target_format,
            node_pipe,
            halo_pipe,
            edge_pipe,
            cell_pipe,
            post_pipe,
            globals,
            blobs,
            bind,
            post_layout,
            post_bind,
            with_depth_of_field: depth_of_field,
            color_view,
            depth_view,
            nodes: Instances::new(device, 64),
            halos: Instances::new(device, 16),
            edges: Instances::new(device, 64),
            cells: Instances::new(device, 8),
        }
    }

    fn targets(device: &wgpu::Device, post_layout: &wgpu::BindGroupLayout, w: u32, h: u32, dof: bool)
        -> (wgpu::TextureView, wgpu::TextureView, wgpu::BindGroup) {
        let make = |format, label| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            }).create_view(&Default::default())
        };
        let color = make(SCENE_FMT, "scene color");
        let depth = make(DEPTH_FMT, "scene depth");
        let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&color) }];
        if dof {
            entries.push(wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&depth) });
        }
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("post"), layout: post_layout, entries: &entries });
        (color, depth, bind)
    }

    pub fn resize(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        if (w, h) != (self.w, self.h) {
            (self.color_view, self.depth_view, self.post_bind) = Self::targets(device, &self.post_layout, w, h, self.with_depth_of_field);
            (self.w, self.h) = (w, h);
        }
    }

    pub fn draw(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, target: &wgpu::TextureView, data: &FrameData) {
        let mut g = data.globals;
        g.screen[0] = self.w as f32;
        g.screen[1] = self.h as f32;
        g.screen[2] = if self.encode_srgb { 1.0 } else { 0.0 };
        queue.write_buffer(&self.globals, 0, bytemuck::bytes_of(&g));
        if !data.blobs.is_empty() {
            queue.write_buffer(&self.blobs, 0, bytemuck::cast_slice(&data.blobs[..data.blobs.len().min(MAX_BLOBS)]));
        }
        self.nodes.upload(device, queue, &data.nodes);
        self.halos.upload(device, queue, &data.halos);
        self.edges.upload(device, queue, &data.edges);
        self.cells.upload(device, queue, &data.cells);

        let mut enc = device.create_command_encoder(&Default::default());
        {
            let bg = g.bg;
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.color_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: bg[0] as f64, g: bg[1] as f64, b: bg[2] as f64, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.bind, &[]);
            // opaque nodes first, so every translucent layer tests against their depth
            let mut layer = |pipe: &wgpu::RenderPipeline, inst: &Instances, n: usize| {
                if n > 0 {
                    pass.set_pipeline(pipe);
                    pass.set_vertex_buffer(0, inst.buf.slice(..));
                    pass.draw(0..6, 0..n as u32);
                }
            };
            layer(&self.node_pipe, &self.nodes, data.nodes.len());
            layer(&self.cell_pipe, &self.cells, data.cells.len());
            layer(&self.edge_pipe, &self.edges, data.edges.len());
            layer(&self.halo_pipe, &self.halos, data.halos.len());
        }
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("post"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.post_pipe);
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_bind_group(1, &self.post_bind, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit([enc.finish()]);
    }
}
