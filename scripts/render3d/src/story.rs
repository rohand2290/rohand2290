//! The README animation's choreography, as a function of time in the loop:
//!
//!   grow     repositories pop in by creation date while the camera takes in the whole graph
//!   hold     a beat on the finished graph
//!   tour     the camera flies to each group in turn and pulls focus onto it (depth of field)
//!            while its name fades in
//!   return   back out to the overview as the graph shrinks away, into the next loop's start
//!
//! The graph turns once about its long axis per loop, so the loop is seamless.

use glam::Vec3;

use crate::scene::{FOV_Y, Scene, View};

const HOLD_OVERVIEW: f32 = 1.2;
const MOVE: f32 = 0.85;
const HOLD: f32 = 1.5;
const RETURN: f32 = 1.4;
const TITLE_FADE: f32 = 0.3;
/// Blur, in pixels of the frame being rendered, for something at twice the focus distance.
pub const APERTURE: f32 = 5.0;

/// Everything about one moment of the loop.
#[derive(Clone, Copy)]
pub struct Shot {
    pub target: Vec3,
    pub dist: f32,
    pub spin: f32,
    pub aperture: f32,
    pub outward: f32,
    /// the group being visited (index into `scene.groups`), once the camera is mostly there
    pub focus: Option<usize>,
    /// opacity of the visited group's title
    pub title: f32,
    /// growth clock (see Scene::scale), and the shrink applied as the loop closes
    pub growth: f32,
    pub shrink: f32,
}

impl Shot {
    pub fn view(&self, aspect: f32, aperture_scale: f32) -> View {
        let mut v = View::spin(self.target, self.dist, self.spin, self.outward, aspect);
        v.aperture = self.aperture * aperture_scale;
        v
    }
}

struct Stop {
    group: Option<usize>,
    target: Vec3,
    dist: f32,
    aperture: f32,
    outward: f32,
}

pub struct Story {
    pub duration: f32,
    tour_start: f32,
    stops: Vec<Stop>, // overview, then one per group
}

fn ease(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    if t < 0.5 { 4.0 * t * t * t } else { 1.0 - (-2.0 * t + 2.0).powi(3) / 2.0 }
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Story {
    pub fn new(scene: &Scene, aspect: f32) -> Story {
        let tour_start = scene.grown + 0.4 + HOLD_OVERVIEW;
        // overview: back off until the whole graph fits from every angle of the turn
        let fits = |d: f32| {
            (0..48).all(|k| {
                let v = View::spin(Vec3::ZERO, d, std::f32::consts::TAU * k as f32 / 48.0, 0.0, aspect);
                scene.nodes.iter().all(|n| {
                    let c = v.view_proj() * n.pos.extend(1.0);
                    let m = 1.0 + n.radius * 2.5 / c.w;
                    c.w > 0.0 && (c.x / c.w).abs() * m < 0.9 && (c.y / c.w).abs() * m < 0.86
                })
            })
        };
        let (mut lo, mut hi) = (0.5f32, 12.0f32);
        for _ in 0..30 {
            let d = (lo + hi) / 2.0;
            if fits(d) { hi = d } else { lo = d }
        }
        let overview = hi;
        let mut stops = vec![Stop { group: None, target: Vec3::ZERO, dist: overview, aperture: 0.0, outward: 0.0 }];
        for (i, g) in scene.groups.iter().enumerate() {
            // close enough that the group fills about half the frame's height, but never so close
            // that its neighbours crowd the foreground
            let dist = (g.bound / (FOV_Y / 2.0).tan() / 0.45).clamp(0.9, overview * 0.8);
            stops.push(Stop { group: Some(i), target: g.center, dist, aperture: APERTURE, outward: 1.0 });
        }
        let tour = (stops.len() - 1) as f32 * (MOVE + HOLD);
        Story { duration: tour_start + tour + RETURN, tour_start, stops }
    }

    pub fn at(&self, t: f32) -> Shot {
        let spin = std::f32::consts::TAU * t / self.duration;
        let o = &self.stops[0];
        let mut shot = Shot {
            target: o.target,
            dist: o.dist,
            spin,
            aperture: 0.0,
            outward: 0.0,
            focus: None,
            title: 0.0,
            growth: t,
            shrink: 1.0,
        };
        if t < self.tour_start {
            return shot;
        }
        shot.growth = f32::INFINITY;
        let n = self.stops.len() - 1;
        let tour_end = self.tour_start + n as f32 * (MOVE + HOLD);
        let (from, to, u) = if t < tour_end {
            let k = ((t - self.tour_start) / (MOVE + HOLD)) as usize;
            let u = t - self.tour_start - k as f32 * (MOVE + HOLD);
            if u >= MOVE {
                // holding on group k + 1
                let s = &self.stops[k + 1];
                let h = u - MOVE;
                shot.target = s.target;
                shot.dist = s.dist;
                shot.aperture = s.aperture;
                shot.outward = s.outward;
                shot.focus = s.group;
                shot.title = smooth(0.0, TITLE_FADE, h) * (1.0 - smooth(HOLD - TITLE_FADE, HOLD, h));
                return shot;
            }
            (&self.stops[k], &self.stops[k + 1], u / MOVE)
        } else {
            let u = (t - tour_end) / RETURN;
            shot.shrink = 1.0 - smooth(0.3, 1.0, u);
            (&self.stops[n], &self.stops[0], u)
        };
        let e = ease(u);
        shot.target = from.target.lerp(to.target, e);
        // dolly out a little mid-flight between groups, so the camera arcs rather than slides
        let arc = if from.group.is_some() && to.group.is_some() { 1.0 + 0.35 * (std::f32::consts::PI * e).sin() } else { 1.0 };
        shot.dist = from.dist * (to.dist / from.dist).powf(e) * arc;
        shot.aperture = from.aperture + (to.aperture - from.aperture) * e;
        shot.outward = from.outward + (to.outward - from.outward) * e;
        shot.focus = if e < 0.5 { from.group } else { to.group };
        shot
    }

    /// The pose for the still image: the whole graph, grown, from a flattering angle.
    pub fn still(&self) -> Shot {
        let mut s = self.at(0.0);
        s.growth = f32::INFINITY;
        s.spin = 0.35;
        s
    }
}
