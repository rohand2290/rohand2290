//! The interactive page: the same scene and renderer as the README image, compiled to
//! WebAssembly and drawn into a canvas with WebGPU (or WebGL2 where WebGPU is missing).
//! JavaScript (web/index.html) owns the DOM: it forwards input and places labels and the
//! tooltip from the screen positions `frame` returns.

use glam::Vec3;
use wasm_bindgen::prelude::*;
use web_sys::HtmlCanvasElement;

use crate::{
    gpu::Renderer,
    scene::{FOV_Y, Graph, Scene, View, project},
};

fn js_err(e: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&e.to_string())
}

#[wasm_bindgen]
pub struct App {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    renderer: Renderer,
    graph: Graph,
    scene: Scene,
    yaw: f32,
    pitch: f32,
    dist: f32,
    target: Vec3,
    goal_dist: f32,
    goal_target: Vec3,
    spinning: bool,
    start_ms: Option<f64>,
    last_ms: f64,
}

#[wasm_bindgen]
impl App {
    /// Sets up the GPU on `canvas` (sized in device pixels) for the graph JSON, in `theme`.
    pub async fn create(canvas: HtmlCanvasElement, json: String, theme: String) -> Result<App, JsValue> {
        console_error_panic_hook::set_once();
        let graph: Graph = serde_json::from_str(&json).map_err(js_err)?;
        let (w, h) = (canvas.width().max(1), canvas.height().max(1));
        let instance = wgpu::util::new_instance_with_webgpu_detection(wgpu::InstanceDescriptor::new_without_display_handle()).await;
        let surface = instance.create_surface(wgpu::SurfaceTarget::Canvas(canvas)).map_err(js_err)?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions { compatible_surface: Some(&surface), ..Default::default() })
            .await
            .map_err(js_err)?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_limits: wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits()),
                ..Default::default()
            })
            .await
            .map_err(js_err)?;
        let caps = surface.get_capabilities(&adapter);
        let format = caps.formats.iter().copied().find(|f| f.remove_srgb_suffix() != *f).unwrap_or(caps.formats[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: w,
            height: h,
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
            color_space: wgpu::SurfaceColorSpace::Auto,
        };
        surface.configure(&device, &config);
        let renderer = Renderer::new(&device, format, w, h, false);
        let scene = Scene::new(&graph, &theme);
        let mut app = App {
            surface,
            device,
            queue,
            config,
            renderer,
            graph,
            scene,
            yaw: 0.35,
            pitch: 0.3,
            dist: 3.0,
            target: Vec3::ZERO,
            goal_dist: 3.0,
            goal_target: Vec3::ZERO,
            spinning: true,
            start_ms: None,
            last_ms: 0.0,
        };
        app.dist = app.home_dist() * 1.4; // start a little far out and settle in
        app.goal_dist = app.home_dist();
        Ok(app)
    }

    /// Distance at which the whole graph (inside the unit ball) fits the canvas.
    fn home_dist(&self) -> f32 {
        let aspect = self.config.width as f32 / self.config.height as f32;
        let half = (FOV_Y / 2.0).min(((FOV_Y / 2.0).tan() * aspect).atan());
        1.12 / half.sin()
    }

    pub fn resize(&mut self, w: u32, h: u32) {
        let (w, h) = (w.max(1), h.max(1));
        if (w, h) != (self.config.width, self.config.height) {
            self.config.width = w;
            self.config.height = h;
            self.surface.configure(&self.device, &self.config);
            self.renderer.resize(&self.device, w, h);
        }
    }

    pub fn set_theme(&mut self, theme: String) {
        self.scene = Scene::new(&self.graph, &theme);
    }

    pub fn drag(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.006;
        self.pitch = (self.pitch + dy * 0.006).clamp(-1.4, 1.4);
    }

    pub fn zoom(&mut self, factor: f32) {
        self.goal_dist = (self.goal_dist * factor).clamp(0.4, self.home_dist() * 2.5);
    }

    pub fn set_spin(&mut self, on: bool) {
        self.spinning = on;
    }

    /// Fly to group `index` (in the JSON's order), or back out to the whole graph for -1.
    pub fn focus(&mut self, index: i32) {
        match self.scene.groups.get(index.max(0) as usize).filter(|_| index >= 0) {
            Some(g) => {
                self.goal_target = g.center;
                self.goal_dist = (g.bound / (FOV_Y / 2.0).tan() / 0.45).max(0.7);
            }
            None => {
                self.goal_target = Vec3::ZERO;
                self.goal_dist = self.home_dist();
            }
        }
    }

    /// Draws a frame at time `t_ms` (from requestAnimationFrame). Returns, for every node,
    /// [x, y, on-screen radius, grown] in device pixels, for labels and picking.
    pub fn frame(&mut self, t_ms: f64) -> Vec<f32> {
        let start = *self.start_ms.get_or_insert(t_ms);
        let dt = ((t_ms - self.last_ms).clamp(0.0, 100.0) / 1000.0) as f32;
        self.last_ms = t_ms;
        let growth = ((t_ms - start) / 1000.0) as f32;
        if self.spinning {
            self.yaw += dt * 0.12;
        }
        let k = 1.0 - (-dt * 4.0).exp();
        self.target += (self.goal_target - self.target) * k;
        self.dist += (self.goal_dist - self.dist) * k;

        let (w, h) = (self.config.width as f32, self.config.height as f32);
        let view = View::orbit(self.target, self.yaw, self.pitch, self.dist, w / h);
        let data = self.scene.frame(&view, growth, 1.0);
        match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                let target = frame.texture.create_view(&Default::default());
                self.renderer.draw(&self.device, &self.queue, &target, &data);
                self.queue.present(frame);
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {}
            _ => self.surface.configure(&self.device, &self.config),
        }

        let mut out = Vec::with_capacity(self.scene.nodes.len() * 4);
        for (i, n) in self.scene.nodes.iter().enumerate() {
            let s = self.scene.scale(i, growth);
            match project(&view, n.pos, n.radius * s, w, h) {
                Some(p) => out.extend_from_slice(&[p.x, p.y, p.r_px, s]),
                None => out.extend_from_slice(&[0.0, 0.0, 0.0, 0.0]),
            }
        }
        out
    }
}
