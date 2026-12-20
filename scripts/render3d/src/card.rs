//! The animated README image as plain pixels: the same card as the still SVG (header, picture,
//! legend, footer), with the year counter, the visited group's title and the node labels drawn
//! into every frame. Nothing is layered on top in the browser, so nothing can drift from the
//! picture, and any browser that plays animated AVIF shows exactly this.
//!
//! Layout is in the SVG's units (an 800-wide card) and multiplied by `scale` when drawn.
//! Blending is done on sRGB values, as browsers do for text.

use ab_glyph::{Font, FontRef, PxScale, ScaleFont, point};
use render3d::{
    overlay::{FOOTER_H, HEADER, legend_rows},
    scene::{Scene, linear_to_srgb},
};

static REGULAR: &[u8] = include_bytes!("../fonts/JetBrainsMono-Regular.ttf");
static BOLD: &[u8] = include_bytes!("../fonts/JetBrainsMono-Bold.ttf");

/// The SVG's text halo: a 3.5 px stroke in the background colour drawn under the text.
const HALO: f32 = 1.75;

pub struct Fonts {
    regular: FontRef<'static>,
    bold: FontRef<'static>,
}

impl Fonts {
    pub fn load() -> Fonts {
        Fonts { regular: FontRef::try_from_slice(REGULAR).expect("font"), bold: FontRef::try_from_slice(BOLD).expect("font") }
    }
}

/// "#rrggbb" -> sRGB in 0..1.
fn srgb(hex: &str) -> [f32; 3] {
    let c = render3d::scene::hex(hex, 1.0);
    [linear_to_srgb(c[0]), linear_to_srgb(c[1]), linear_to_srgb(c[2])]
}

pub struct Text<'a> {
    pub x: f32,
    pub y: f32, // baseline
    pub size: f32,
    pub bold: bool,
    pub color: &'a str,
    pub alpha: f32,
    pub halo: bool,
    pub end: bool, // anchor at the text's right end
}

/// An RGBA canvas in device pixels, addressed in card units.
#[derive(Clone)]
pub struct Canvas {
    pub w: u32,
    pub h: u32,
    pub scale: f32,
    pub px: Vec<u8>,
    bg: [f32; 3],
}

impl Canvas {
    pub fn new(w: u32, h: u32, scale: f32, bg: &str) -> Canvas {
        let bg = srgb(bg);
        let fill = [(bg[0] * 255.0).round() as u8, (bg[1] * 255.0).round() as u8, (bg[2] * 255.0).round() as u8, 255];
        Canvas { w, h, scale, px: fill.repeat((w * h) as usize), bg }
    }

    /// Size in device pixels of a card that is `w` units wide with a picture `img_h` units tall,
    /// rounded to even numbers for 4:2:0 video.
    pub fn size(w: f32, img_h: f32, scale: f32) -> (u32, u32) {
        let even = |v: f32| ((v * scale / 2.0).round() * 2.0) as u32;
        (even(w), even(HEADER + img_h + FOOTER_H))
    }

    /// Where the picture goes: top row and height in device pixels.
    pub fn picture_rows(&self, img_h: f32) -> (u32, u32) {
        ((HEADER * self.scale).round() as u32, (img_h * self.scale).round() as u32)
    }

    fn blend(&mut self, x: i32, y: i32, c: [f32; 3], a: f32) {
        if a <= 0.0 || x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 {
            return;
        }
        let i = ((y as u32 * self.w + x as u32) * 4) as usize;
        let a = a.min(1.0);
        for k in 0..3 {
            let d = self.px[i + k] as f32 / 255.0;
            self.px[i + k] = ((d + (c[k] - d) * a) * 255.0).round() as u8;
        }
    }

    /// Copies an RGBA image (as wide as the canvas) in at device row `top`.
    pub fn blit_rows(&mut self, rgba: &[u8], top: u32) {
        let start = (top * self.w * 4) as usize;
        self.px[start..start + rgba.len()].copy_from_slice(rgba);
    }

    pub fn circle(&mut self, cx: f32, cy: f32, r: f32, color: &str) {
        let (s, c) = (self.scale, srgb(color));
        let (cx, cy, r) = (cx * s, cy * s, r * s);
        for y in (cy - r - 1.0).floor() as i32..=(cy + r + 1.0).ceil() as i32 {
            for x in (cx - r - 1.0).floor() as i32..=(cx + r + 1.0).ceil() as i32 {
                let d = ((x as f32 + 0.5 - cx).powi(2) + (y as f32 + 0.5 - cy).powi(2)).sqrt();
                self.blend(x, y, c, (r + 0.5 - d).clamp(0.0, 1.0));
            }
        }
    }

    /// A one-unit-thick horizontal line centred on `y`.
    pub fn hline(&mut self, x1: f32, x2: f32, y: f32, color: &str) {
        let (s, c) = (self.scale, srgb(color));
        let (top, bottom) = ((y - 0.5) * s, (y + 0.5) * s);
        for py in top.floor() as i32..bottom.ceil() as i32 {
            let cover = (bottom.min(py as f32 + 1.0) - top.max(py as f32)).clamp(0.0, 1.0);
            for px in (x1 * s).round() as i32..(x2 * s).round() as i32 {
                self.blend(px, py, c, cover);
            }
        }
    }

    pub fn text(&mut self, fonts: &Fonts, t: &Text, s: &str) {
        if t.alpha < 0.01 || s.is_empty() {
            return;
        }
        let font = if t.bold { &fonts.bold } else { &fonts.regular };
        let px_size = t.size * self.scale;
        let sf = font.as_scaled(PxScale::from(px_size));
        let width: f32 = s.chars().map(|ch| sf.h_advance(sf.glyph_id(ch))).sum();
        let pad = (HALO * self.scale).ceil() as i32 + 2;
        let (mw, mh) = (width.ceil() as i32 + 2 * pad, (sf.ascent() - sf.descent()).ceil() as i32 + 2 * pad);
        // coverage mask of the whole string, origin at (left - pad, baseline - ascent - pad)
        let mut mask = vec![0f32; (mw * mh) as usize];
        let mut caret = pad as f32;
        for ch in s.chars() {
            let id = sf.glyph_id(ch);
            let glyph = id.with_scale_and_position(px_size, point(caret, pad as f32 + sf.ascent()));
            caret += sf.h_advance(id);
            if let Some(o) = font.outline_glyph(glyph) {
                let b = o.px_bounds();
                o.draw(|gx, gy, c| {
                    let (x, y) = (b.min.x as i32 + gx as i32, b.min.y as i32 + gy as i32);
                    if x >= 0 && y >= 0 && x < mw && y < mh {
                        let m = &mut mask[(y * mw + x) as usize];
                        *m = (*m + c).min(1.0);
                    }
                });
            }
        }
        let left = (t.x * self.scale - if t.end { width } else { 0.0 }).round() as i32 - pad;
        let top = (t.y * self.scale - sf.ascent()).round() as i32 - pad;
        if t.halo {
            let r = HALO * self.scale;
            let reach = r.ceil() as i32 + 1;
            let offsets: Vec<(i32, i32, f32)> = (-reach..=reach)
                .flat_map(|dy| (-reach..=reach).map(move |dx| (dx, dy)))
                .filter_map(|(dx, dy)| {
                    let w = (r + 0.5 - ((dx * dx + dy * dy) as f32).sqrt()).clamp(0.0, 1.0);
                    (w > 0.0).then_some((dx, dy, w))
                })
                .collect();
            let bg = self.bg;
            for y in 0..mh {
                for x in 0..mw {
                    let mut h = 0f32;
                    for &(dx, dy, w) in &offsets {
                        let (sx, sy) = (x + dx, y + dy);
                        if sx >= 0 && sy >= 0 && sx < mw && sy < mh {
                            h = h.max(mask[(sy * mw + sx) as usize] * w);
                        }
                    }
                    self.blend(left + x, top + y, bg, h * t.alpha);
                }
            }
        }
        let c = srgb(t.color);
        for y in 0..mh {
            for x in 0..mw {
                self.blend(left + x, top + y, c, mask[(y * mw + x) as usize] * t.alpha);
            }
        }
    }
}

/// The parts of the card that never change: background, header and footer.
pub fn base(scene: &Scene, fonts: &Fonts, w: f32, img_h: f32, scale: f32, hint: &str) -> Canvas {
    let t = &scene.theme;
    let (pw, ph) = Canvas::size(w, img_h, scale);
    let mut c = Canvas::new(pw, ph, scale, &t.bg);
    let txt = |x, y, size, bold, color| Text { x, y, size, bold, color, alpha: 1.0, halo: false, end: false };
    let first = scene.years.first().map(|y| y.0).unwrap_or(0);
    c.text(fonts, &txt(24.0, 30.0, 15.0, true, &t.fg), "~/code-graph");
    c.text(
        fonts,
        &txt(24.0, 50.0, 11.5, false, &t.muted),
        &format!("{} projects since {first}, clustered by the languages they are written in", scene.graph.meta.repos),
    );
    let mut y = HEADER + img_h + 14.0;
    c.hline(24.0, w - 24.0, y, &t.faint);
    y += 22.0;
    let (rows, last_y) = legend_rows(scene, w, y);
    for (x, y, color, label) in rows {
        c.circle(x + 5.0, y - 4.0, 5.0, color);
        c.text(fonts, &txt(x + 15.0, y, 11.0, false, &t.fg), &label);
    }
    let m = &scene.graph.meta;
    c.text(
        fonts,
        &txt(24.0, last_y + 26.0, 10.5, false, &t.muted),
        &format!(
            "{} featured of {} repos · {} languages · sphere = repo, cube = language · k = {} spectral clusters by eigengap (Δλ = {:.3})",
            m.featured, m.repos, m.languages, m.k, m.eigengap
        ),
    );
    c.text(fonts, &txt(24.0, last_y + 44.0, 10.5, false, &t.muted), hint);
    c
}

/// What changes from frame to frame, apart from the picture itself.
pub struct Overlay<'a> {
    pub year: Option<u32>,
    pub labels: &'a [(usize, f32, f32, f32)], // node, x, baseline y (picture units), opacity
    pub title: Option<(usize, f32)>,          // group index, opacity
}

pub fn draw_overlay(c: &mut Canvas, scene: &Scene, fonts: &Fonts, w: f32, o: &Overlay) {
    let t = &scene.theme;
    if let Some(year) = o.year {
        let text = Text { x: w - 24.0, y: 46.0, size: 30.0, bold: true, color: &t.faint, alpha: 1.0, halo: false, end: true };
        c.text(fonts, &text, &year.to_string());
    }
    for &(node, x, y, alpha) in o.labels {
        let n = &scene.graph.nodes[node];
        let (size, color) = if n.lang() { (10.5, &t.muted) } else { (13.0, &t.fg) };
        let text = Text { x, y: y + HEADER, size, bold: true, color, alpha, halo: true, end: false };
        c.text(fonts, &text, &n.name);
    }
    if let Some((gi, alpha)) = o.title {
        let g = &scene.graph.groups[gi];
        let detail =
            if g.featured.is_empty() { format!("{} repos", g.repos) } else { format!("{} · {} repos", g.featured.join(", "), g.repos) };
        let title = Text { x: 24.0, y: HEADER + 30.0, size: 20.0, bold: true, color: t.group_color(g.id), alpha, halo: true, end: false };
        c.text(fonts, &title, &g.name);
        let sub = Text { x: 24.0, y: HEADER + 50.0, size: 12.0, bold: false, color: &t.muted, alpha, halo: true, end: false };
        c.text(fonts, &sub, &detail);
    }
}

/// Pipes RGBA frames to ffmpeg, which encodes them as an animated AVIF (AV1).
pub struct AvifEncoder {
    child: std::process::Child,
    path: std::path::PathBuf,
}

impl AvifEncoder {
    pub fn new(path: &std::path::Path, w: u32, h: u32, fps: f32, crf: u32) -> AvifEncoder {
        use std::process::{Command, Stdio};
        let encoders = Command::new("ffmpeg").args(["-hide_banner", "-encoders"]).output().expect("ffmpeg not found (install ffmpeg)");
        let encoders = String::from_utf8_lossy(&encoders.stdout);
        // SVT-AV1 is much faster; libaom is the fallback most ffmpeg builds have
        let codec: Vec<String> = if encoders.contains("libsvtav1") {
            ["-c:v", "libsvtav1", "-preset", "4", "-svtav1-params", "tune=0"].map(String::from).to_vec()
        } else if encoders.contains("libaom-av1") {
            ["-c:v", "libaom-av1", "-cpu-used", "4", "-row-mt", "1", "-b:v", "0"].map(String::from).to_vec()
        } else {
            panic!("this ffmpeg has no AV1 encoder (libsvtav1 or libaom-av1)");
        };
        let (size, rate, crf) = (format!("{w}x{h}"), format!("{fps}"), crf.to_string());
        let gop = (fps * 10.0).round().to_string();
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", &size, "-r", &rate, "-i", "-"])
            .args(&codec)
            .args(["-crf", &crf, "-g", &gop])
            // sRGB pixels -> BT.709 4:2:0, tagged so browsers convert back the same way
            .args(["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"])
            .args(["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "iec61966-2-1", "-color_range", "tv"])
            .args(["-f", "avif"])
            .arg(path)
            .env("SVT_LOG", "1") // SVT-AV1 prints its configuration unless told errors only
            .stdin(Stdio::piped());
        AvifEncoder { child: cmd.spawn().expect("cannot start ffmpeg"), path: path.to_path_buf() }
    }

    pub fn add(&mut self, rgba: &[u8]) {
        use std::io::Write;
        self.child.stdin.as_mut().expect("ffmpeg stdin").write_all(rgba).expect("ffmpeg stopped reading frames");
    }

    /// Finishes the file and returns its size in bytes.
    pub fn finish(mut self) -> u64 {
        drop(self.child.stdin.take());
        let status = self.child.wait().expect("ffmpeg");
        assert!(status.success(), "ffmpeg failed: {status}");
        std::fs::metadata(&self.path).expect("avif written").len()
    }
}
