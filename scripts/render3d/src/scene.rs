//! The graph as `codegraph.py` exports it, turned into what the GPU draws: per-frame
//! instances for nodes, halos, edges and cluster cells, given a camera and the growth clock.

use std::collections::BTreeMap;

use glam::{Mat3, Mat4, Vec3};
use serde::Deserialize;

use crate::gpu::{CellInst, EdgeInst, FrameData, Globals, MAX_BLOBS, NodeInst};

pub const UNIT_PER_PX: f32 = 0.008; // node radius in the JSON (px of a 1000-wide 2D canvas) -> world units
pub const FOV_Y: f32 = 0.62;
pub const NEAR: f32 = 0.05;
pub const FAR: f32 = 20.0;
pub const GROW_START: f32 = 0.4; // seconds before the first repository appears
pub const GROW_SPAN: f32 = 4.6; // seconds from the first repository to the last
pub const POP: f32 = 0.55; // seconds a node takes to pop in
const CELL_SIGMA: f32 = 0.14; // width of each node's gaussian in a cluster's membrane
const CELL_THRESHOLD: f32 = 0.42; // where the summed gaussians form the membrane

// ---------------------------------------------------------------- JSON

#[derive(Deserialize, Clone)]
pub struct Graph {
    pub user: String,
    pub meta: Meta,
    pub themes: BTreeMap<String, Theme>,
    pub groups: Vec<Group>,
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
}

#[derive(Deserialize, Clone)]
pub struct Meta {
    pub repos: usize,
    pub languages: usize,
    pub featured: usize,
    pub k: usize,
    pub eigengap: f32,
    pub one_offs: usize,
}

#[derive(Deserialize, Clone)]
pub struct Theme {
    pub bg: String,
    pub fg: String,
    pub muted: String,
    pub faint: String,
    pub edge: String,
    pub palette: Vec<String>,
    pub solo: String,
}

impl Theme {
    pub fn group_color(&self, group: i32) -> &str {
        if group >= 0 { &self.palette[group as usize % self.palette.len()] } else { &self.solo }
    }
}

#[derive(Deserialize, Clone)]
pub struct Group {
    pub id: i32,
    pub name: String,
    pub repos: usize,
    pub spectral: bool,
    pub featured: Vec<String>,
}

#[derive(Deserialize, Clone)]
pub struct Node {
    pub p: [f32; 3],
    pub r: f32,
    pub group: i32,
    pub kind: String,
    pub name: String,
    #[serde(default)]
    pub url: Option<String>,
    pub created: String,
    #[serde(default)]
    pub langs: Vec<String>,
}

#[derive(Deserialize, Clone)]
pub struct Edge {
    pub a: usize,
    pub b: usize,
    pub w: f32,
}

impl Node {
    pub fn featured(&self) -> bool {
        self.kind == "featured"
    }
    pub fn lang(&self) -> bool {
        self.kind == "lang"
    }
    pub fn year(&self) -> u32 {
        self.created[..4].parse().unwrap_or(0)
    }
}

// ---------------------------------------------------------------- colour

pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

pub fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

/// "#rrggbb" -> linear rgb + alpha
pub fn hex(s: &str, alpha: f32) -> [f32; 4] {
    let s = s.trim_start_matches('#');
    let ch = |i| srgb_to_linear(u8::from_str_radix(&s[i..i + 2], 16).unwrap_or(0) as f32 / 255.0);
    [ch(0), ch(2), ch(4), alpha]
}

// ---------------------------------------------------------------- camera

/// Where the camera is and how it projects; `eye` is in graph space.
#[derive(Clone, Copy)]
pub struct View {
    pub eye: Vec3,
    pub view: Mat4,
    pub proj: Mat4,
    /// distance in focus, and blur in pixels per unit of relative defocus (0 = everything sharp)
    pub focus: f32,
    pub aperture: f32,
}

const YAW: f32 = 0.35; // camera angle off to the side of the spin axis
const ELEVATION: f32 = 0.30; // and above it

impl View {
    pub fn proj(aspect: f32) -> Mat4 {
        glam::camera::rh::proj::directx::perspective(FOV_Y, aspect, NEAR, FAR)
    }

    /// The README camera: the graph turns by `spin` about its longest axis (x), which stays
    /// horizontal; the camera looks at `target` from `dist` away, a little above and aside.
    /// `outward` (0..1) swings the camera round to look at the target from the side facing
    /// away from the graph's centre, so a group on the far side isn't hidden behind the rest.
    pub fn spin(target: Vec3, dist: f32, spin: f32, outward: f32, aspect: f32) -> View {
        let target_w = Mat3::from_rotation_x(spin) * target;
        let mut dir = Vec3::new(YAW.sin(), ELEVATION.sin(), YAW.cos() * ELEVATION.cos()).normalize();
        if target_w.length() > 1e-3 {
            dir = (dir + 1.5 * outward * target_w.normalize()).normalize();
        }
        let eye_w = target_w + dir * dist;
        let view = glam::camera::rh::view::look_at_mat4(eye_w, target_w, Vec3::Y) * Mat4::from_rotation_x(spin);
        let eye = Mat3::from_rotation_x(-spin) * eye_w;
        View { eye, view, proj: View::proj(aspect), focus: dist, aperture: 0.0 }
    }

    /// The interactive camera: orbit `target` at `dist`, by yaw about y and pitch above the xz plane.
    pub fn orbit(target: Vec3, yaw: f32, pitch: f32, dist: f32, aspect: f32) -> View {
        let eye = target + Vec3::new(pitch.cos() * yaw.sin(), pitch.sin(), pitch.cos() * yaw.cos()) * dist;
        let view = glam::camera::rh::view::look_at_mat4(eye, target, Vec3::Y);
        View { eye, view, proj: View::proj(aspect), focus: dist, aperture: 0.0 }
    }

    pub fn view_proj(&self) -> Mat4 {
        self.proj * self.view
    }
}

/// A point projected to the screen: pixel position, distance from the camera, and the
/// on-screen radius of a sphere of radius `r` there.
pub struct Projected {
    pub x: f32,
    pub y: f32,
    pub dist: f32,
    pub r_px: f32,
}

pub fn project(v: &View, p: Vec3, r: f32, w: f32, h: f32) -> Option<Projected> {
    let c = v.view_proj() * p.extend(1.0);
    if c.w <= NEAR {
        return None;
    }
    Some(Projected {
        x: (c.x / c.w * 0.5 + 0.5) * w,
        y: (0.5 - c.y / c.w * 0.5) * h,
        dist: c.w,
        r_px: r / (c.w * (FOV_Y / 2.0).tan()) * h / 2.0,
    })
}

// ---------------------------------------------------------------- scene

pub struct SNode {
    pub pos: Vec3,
    pub radius: f32, // world units
    pub color: [f32; 4],
    pub appear: f32, // seconds into the growth when it pops in
}

pub struct SGroup {
    pub center: Vec3,
    pub bound: f32, // radius that holds its nodes and membrane
    pub color: [f32; 4],
    pub members: Vec<usize>,
}

pub struct Scene {
    pub graph: Graph,
    pub theme: Theme,
    pub light: bool,
    pub nodes: Vec<SNode>,
    pub groups: Vec<SGroup>,       // in the order of graph.groups
    pub years: Vec<(u32, f32)>,    // each year with projects, and when its first one appears
    pub grown: f32,                // growth clock value by which everything has appeared
}

fn ease_out_back(t: f32) -> f32 {
    let (c1, c3) = (1.70158, 2.70158);
    1.0 + c3 * (t - 1.0).powi(3) + c1 * (t - 1.0).powi(2)
}

impl Scene {
    pub fn new(graph: &Graph, theme: &str) -> Scene {
        let t = graph.themes.get(theme).or_else(|| graph.themes.values().next()).expect("no themes").clone();
        let light = hex(&t.bg, 1.0)[0] > 0.5;

        // repositories appear in creation order; a language with its first repository
        let mut order: Vec<usize> = (0..graph.nodes.len()).filter(|&i| !graph.nodes[i].lang()).collect();
        order.sort_by(|&a, &b| graph.nodes[a].created.cmp(&graph.nodes[b].created).then(a.cmp(&b)));
        let mut appear = vec![f32::INFINITY; graph.nodes.len()];
        let span = (order.len().max(2) - 1) as f32;
        for (rank, &i) in order.iter().enumerate() {
            appear[i] = GROW_START + GROW_SPAN * rank as f32 / span;
        }
        for e in &graph.edges {
            appear[e.b] = appear[e.b].min(appear[e.a]);
        }
        let mut years: Vec<(u32, f32)> = Vec::new();
        for &i in &order {
            let y = graph.nodes[i].year();
            if years.last().map(|l| l.0) != Some(y) {
                years.push((y, appear[i]));
            }
        }

        let nodes: Vec<SNode> = graph.nodes.iter().enumerate().map(|(i, n)| SNode {
            pos: Vec3::from(n.p),
            radius: n.r * UNIT_PER_PX,
            color: hex(t.group_color(n.group), 1.0),
            appear: if appear[i].is_finite() { appear[i] } else { GROW_START },
        }).collect();

        let reach = CELL_SIGMA * (1.0 / CELL_THRESHOLD as f32).ln().sqrt();
        let groups = graph.groups.iter().map(|grp| {
            let members: Vec<usize> = (0..nodes.len()).filter(|&i| graph.nodes[i].group == grp.id).collect();
            let center = members.iter().map(|&i| nodes[i].pos).sum::<Vec3>() / members.len().max(1) as f32;
            let bound = members.iter().map(|&i| nodes[i].pos.distance(center)).fold(0.0, f32::max) + reach * 1.6;
            SGroup { center, bound, color: hex(t.group_color(grp.id), if light { 0.16 } else { 0.22 }), members }
        }).collect();

        let grown = nodes.iter().map(|n| n.appear).fold(0.0, f32::max) + POP;
        Scene { graph: graph.clone(), theme: t, light, nodes, groups, years, grown }
    }

    /// How far node i has grown (0..~1.1, overshooting as it pops) at growth clock `growth`.
    pub fn scale(&self, i: usize, growth: f32) -> f32 {
        let t = (growth - self.nodes[i].appear) / POP;
        if t <= 0.0 { 0.0 } else if t >= 1.0 { 1.0 } else { ease_out_back(t) }
    }

    /// Everything the GPU needs for one frame. `shrink` scales the whole graph (1 = normal).
    pub fn frame(&self, v: &View, growth: f32, shrink: f32) -> FrameData {
        let t = &self.theme;
        let s: Vec<f32> = (0..self.nodes.len()).map(|i| self.scale(i, growth) * shrink).collect();

        let mut d = FrameData::default();
        for (i, n) in self.nodes.iter().enumerate().filter(|(i, _)| s[*i] > 1e-3) {
            let src = &self.graph.nodes[i];
            d.nodes.push(NodeInst { center: n.pos.into(), radius: n.radius * s[i], color: n.color, kind: src.lang() as u32, _pad: [0; 3] });
            if src.featured() {
                let mut c = n.color;
                c[3] = 0.75;
                let r = (src.r + 3.5) * UNIT_PER_PX * 1.15 * s[i];
                d.halos.push(NodeInst { center: n.pos.into(), radius: r, color: c, kind: 0, _pad: [0; 3] });
            }
        }
        for e in &self.graph.edges {
            // an edge grows out from its repository toward the language
            let prog = ((growth - self.nodes[e.a].appear) / (POP * 1.2)).clamp(0.0, 1.0) * shrink;
            if prog <= 1e-3 {
                continue;
            }
            let (a, b) = (self.nodes[e.a].pos, self.nodes[e.b].pos);
            let (ga, gb) = (self.graph.nodes[e.a].group, self.graph.nodes[e.b].group);
            let col = if ga == gb { t.group_color(ga) } else { &t.edge };
            d.edges.push(EdgeInst {
                a: a.into(),
                width: (0.6 + 1.6 * e.w) * UNIT_PER_PX * shrink,
                b: (a + (b - a) * prog).into(),
                _pad: 0.0,
                color: hex(col, 0.45 + 0.5 * e.w),
            });
        }
        for grp in self.groups.iter().filter(|g| g.members.len() >= 2) {
            let start = d.blobs.len();
            for &i in &grp.members {
                if d.blobs.len() < MAX_BLOBS {
                    let p = self.nodes[i].pos;
                    d.blobs.push([p.x, p.y, p.z, s[i].min(1.0)]);
                }
            }
            let count = d.blobs.len() - start;
            if count > 0 {
                d.cells.push(CellInst {
                    center: grp.center.into(),
                    radius: grp.bound,
                    color: grp.color,
                    range: [start as u32, count as u32],
                    _pad: [0; 2],
                });
            }
        }

        let right = v.view.row(0).truncate();
        let up = v.view.row(1).truncate();
        let to_cam = v.view.row(2).truncate(); // a right-handed view's z row points back at the camera
        // key light above-left of the camera, moving with it so the lighting stays put on screen
        let light_dir = (-0.45 * right + 0.8 * up + 0.55 * to_cam).normalize();
        let far_over = FAR / (NEAR - FAR);
        d.globals = Globals {
            view_proj: v.view_proj().to_cols_array_2d(),
            cam_pos: v.eye.extend(1.0).into(),
            cam_right: right.extend(0.0).into(),
            cam_up: up.extend(0.0).into(),
            light_dir: light_dir.extend(0.0).into(),
            bg: hex(&t.bg, 1.0),
            fog: [v.focus - 0.2, v.focus + 1.8, if self.light { 0.35 } else { 0.55 }, CELL_SIGMA],
            dof: [v.focus, v.aperture, NEAR, far_over],
            screen: [0.0, 0.0, 0.0, CELL_THRESHOLD],
        };
        d
    }
}
