//! The SVG around the rendered animation: header with a running year counter, labels that
//! follow their nodes frame by frame, the visited group's title, and a legend and footer.
//!
//! The animation is embedded as a data URI (GitHub's image proxy won't let an SVG load
//! anything else). Every overlay animation is discrete, steps exactly when the frames do and
//! repeats with the same period, so text and picture stay together.

use std::fmt::Write;

use crate::scene::Scene;

pub const HEADER: f32 = 64.0;
const FONT: &str = "ui-monospace,SFMono-Regular,Menlo,Consolas,monospace";
const CHAR_W: f32 = 0.6; // monospace advance as a fraction of font size

/// Where one node's label sits in each frame (image pixels) and how opaque it is.
pub struct Track {
    pub node: usize,
    pub frames: Vec<(f32, f32, f32)>,
}

pub fn escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;").replace('\'', "&#x27;")
}

pub fn base64(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for k in 0..4 {
            if k <= c.len() {
                out.push(T[(n >> (18 - 6 * k) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// A discrete SMIL animation of one attribute, keeping only the frames where it changes.
fn discrete(attr: &str, transform: bool, values: &[String], dur_ms: u32) -> String {
    let n = values.len() as f64;
    let (mut vals, mut times) = (Vec::new(), Vec::new());
    for (i, v) in values.iter().enumerate() {
        if i == 0 || *v != values[i - 1] {
            vals.push(v.as_str());
            times.push(if i == 0 { "0".to_string() } else { format!("{:.5}", i as f64 / n) });
        }
    }
    let kind = if transform { r#"animateTransform type="translate""# } else { "animate" };
    format!(
        r#"<{kind} attributeName="{attr}" calcMode="discrete" values="{}" keyTimes="{}" dur="{dur_ms}ms" repeatCount="indefinite"/>"#,
        vals.join(";"),
        times.join(";")
    )
}

/// Font size, colour and escaped text of node `node`'s label.
fn label(scene: &Scene, node: usize) -> (f32, String, String) {
    let n = &scene.graph.nodes[node];
    let t = &scene.theme;
    let fill = if n.lang() { &t.muted } else { &t.fg };
    (if n.lang() { 10.5 } else { 13.0 }, fill.clone(), escape(&n.name))
}

struct Page {
    w: f32,
    img_h: f32,
    out: String,
}

impl Page {
    fn open(scene: &Scene, img_w: u32, img_h: u32, footer_h: f32, title: &str) -> Page {
        let t = &scene.theme;
        let (w, h) = (img_w as f32, HEADER + img_h as f32 + footer_h);
        let mut out = String::new();
        let _ = write!(
            out,
            r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="{FONT}" role="img" aria-labelledby="t d">"#
        );
        let featured: Vec<&str> = scene.graph.nodes.iter().filter(|n| n.featured()).map(|n| n.name.as_str()).collect();
        let groups: Vec<&str> = scene.graph.groups.iter().map(|g| g.name.as_str()).collect();
        let _ = write!(
            out,
            r#"<title id="t">{}</title><desc id="d">Repositories linked to the languages they are written in, grouped by spectral clustering: {}. Featured: {}.</desc>"#,
            escape(title),
            escape(&groups.join("; ")),
            escape(&featured.join(", "))
        );
        let _ = write!(
            out,
            r#"<style>.o{{paint-order:stroke;stroke:{bg};stroke-width:3.5px;stroke-linejoin:round}}</style><rect width="{w}" height="{h}" fill="{bg}"/>"#,
            bg = t.bg
        );
        let first = scene.years.first().map(|y| y.0).unwrap_or(0);
        let _ = write!(
            out,
            r#"<text x="24" y="30" font-size="15" font-weight="700" fill="{}">~/code-graph</text><text x="24" y="50" font-size="11.5" fill="{}">{} projects since {first}, clustered by the languages they are written in</text>"#,
            t.fg,
            t.muted,
            scene.graph.meta.repos
        );
        Page { w, img_h: img_h as f32, out }
    }

    fn image(&mut self, mime: &str, bytes: &[u8]) {
        let _ = write!(
            self.out,
            r#"<image x="0" y="{HEADER}" width="{}" height="{}" href="data:{mime};base64,{}"/>"#,
            self.w,
            self.img_h,
            base64(bytes)
        );
    }


    fn footer(&mut self, scene: &Scene, hint: &str) {
        let t = &scene.theme;
        let mut y = HEADER + self.img_h + 14.0;
        let _ = write!(self.out, r#"<line x1="24" x2="{}" y1="{y}" y2="{y}" stroke="{}"/>"#, self.w - 24.0, t.faint);
        y += 22.0;
        let mut items: Vec<(&str, String)> =
            scene.graph.groups.iter().map(|g| (t.group_color(g.id), format!("{} ({})", g.name, g.repos))).collect();
        if scene.graph.meta.one_offs > 0 {
            items.push((t.solo.as_str(), format!("one-offs ({})", scene.graph.meta.one_offs)));
        }
        let mut x = 24.0;
        for (color, txt) in items {
            let wdt = 15.0 + txt.chars().count() as f32 * 11.0 * CHAR_W + 22.0;
            if x + wdt > self.w - 10.0 {
                x = 24.0;
                y += 20.0;
            }
            let _ = write!(
                self.out,
                r#"<circle cx="{}" cy="{}" r="5" fill="{color}"/><text x="{}" y="{y}" font-size="11" fill="{}">{}</text>"#,
                x + 5.0,
                y - 4.0,
                x + 15.0,
                t.fg,
                escape(&txt)
            );
            x += wdt;
        }
        let m = &scene.graph.meta;
        let _ = write!(
            self.out,
            r#"<text x="24" y="{}" font-size="10.5" fill="{}">{} featured of {} repos · {} languages · sphere = repo, cube = language · k = {} spectral clusters by eigengap (Δλ = {:.3})</text>"#,
            y + 26.0,
            t.muted,
            m.featured,
            m.repos,
            m.languages,
            m.k,
            m.eigengap
        );
        let _ = write!(self.out, r#"<text x="24" y="{}" font-size="10.5" fill="{}">{}</text>"#, y + 44.0, t.muted, escape(hint));
    }

    fn close(mut self) -> String {
        self.out.push_str("</svg>\n");
        self.out
    }
}

pub const FOOTER_H: f32 = 104.0;

/// The animated README image.
#[allow(clippy::too_many_arguments)]
pub fn animated(
    scene: &Scene,
    img_w: u32,
    img_h: u32,
    frame_ms: &[u32], // start time of each frame, then the loop's end
    tracks: &[Track],
    titles: &[(usize, Vec<f32>)], // group index, its title's opacity in each frame
    mime: &str,
    image: &[u8],
    still: &Still,
    hint: &str,
) -> String {
    let t = &scene.theme;
    let n = frame_ms.len() - 1;
    let dur = frame_ms[n];
    let frame_at = |secs: f32| frame_ms.partition_point(|&ms| (ms as f32) <= secs * 1000.0).saturating_sub(1).min(n - 1);
    let mut p = Page::open(scene, img_w, img_h, FOOTER_H, &format!("3D spectral code graph of {} repositories", scene.graph.meta.repos));
    // Both versions live in this one file and the viewer's reduced-motion setting picks one.
    // (A <picture> source can't do the picking: GitHub rewrites README <source> media queries
    // to follow its own theme setting, which breaks any that also test prefers-reduced-motion.)
    p.out.push_str(
        r#"<style>.still{display:none}@media (prefers-reduced-motion:reduce){.motion{display:none}.still{display:inline}}</style><g class="motion">"#,
    );

    // year counter: each year shows from its first project until the next year's
    for (k, &(year, start)) in scene.years.iter().enumerate() {
        let (a, b) = (frame_at(start), scene.years.get(k + 1).map(|y| frame_at(y.1)).unwrap_or(n));
        let vals: Vec<String> = (0..n).map(|f| if f >= a && f < b { "1" } else { "0" }.to_string()).collect();
        let _ = write!(
            p.out,
            r#"<text x="{}" y="46" text-anchor="end" font-size="30" font-weight="700" fill="{}" opacity="0">{year}{}</text>"#,
            img_w as f32 - 24.0,
            t.faint,
            discrete("opacity", false, &vals, dur)
        );
    }

    p.image(mime, image);

    for tr in tracks {
        let (size, fill, name) = label(scene, tr.node);
        let pos: Vec<String> = tr.frames.iter().map(|f| format!("{:.1} {:.1}", f.0, f.1 + HEADER)).collect();
        let op: Vec<String> = tr.frames.iter().map(|f| format!("{:.1}", f.2)).collect();
        if op.iter().all(|o| o == "0.0") {
            continue;
        }
        let _ = write!(
            p.out,
            r#"<g opacity="0">{}{}<text class="o" font-size="{size}" font-weight="700" fill="{fill}">{name}</text></g>"#,
            discrete("opacity", false, &op, dur),
            discrete("transform", true, &pos, dur)
        );
    }

    // the visited group's title, top left of the picture
    for (gi, alpha) in titles {
        let g = &scene.graph.groups[*gi];
        let vals: Vec<String> = alpha.iter().map(|a| format!("{a:.1}")).collect();
        let detail = if g.featured.is_empty() {
            format!("{} repos", g.repos)
        } else {
            format!("{} · {} repos", g.featured.join(", "), g.repos)
        };
        let _ = write!(
            p.out,
            r#"<g opacity="0">{}<text class="o" x="24" y="{}" font-size="20" font-weight="700" fill="{}">{}</text><text class="o" x="24" y="{}" font-size="12" fill="{}">{}</text></g>"#,
            discrete("opacity", false, &vals, dur),
            HEADER + 30.0,
            t.group_color(g.id),
            escape(&g.name),
            HEADER + 50.0,
            t.muted,
            escape(&detail)
        );
    }

    p.out.push_str(r#"</g><g class="still">"#);
    still_body(&mut p, scene, img_w, still);
    p.out.push_str("</g>");
    p.footer(scene, hint);
    p.close()
}

/// One rendered frame with its featured repos labelled, for people who prefer reduced motion.
pub struct Still<'a> {
    pub labels: &'a [(usize, f32, f32)],
    pub mime: &'a str,
    pub image: &'a [u8],
}

fn still_body(p: &mut Page, scene: &Scene, img_w: u32, still: &Still) {
    let t = &scene.theme;
    if let Some((year, _)) = scene.years.last() {
        let _ = write!(
            p.out,
            r#"<text x="{}" y="46" text-anchor="end" font-size="30" font-weight="700" fill="{}">{year}</text>"#,
            img_w as f32 - 24.0,
            t.faint
        );
    }
    p.image(still.mime, still.image);
    for &(node, x, y) in still.labels {
        let (size, fill, name) = label(scene, node);
        let _ = write!(
            p.out,
            r#"<text class="o" x="{x:.1}" y="{:.1}" font-size="{size}" font-weight="700" fill="{fill}">{name}</text>"#,
            y + HEADER
        );
    }
}

/// The still version on its own (the interactive page shows it where WebGPU and WebGL2 are missing).
pub fn still(scene: &Scene, img_w: u32, img_h: u32, still: &Still, hint: &str) -> String {
    let mut p = Page::open(scene, img_w, img_h, FOOTER_H, &format!("3D spectral code graph of {} repositories", scene.graph.meta.repos));
    still_body(&mut p, scene, img_w, still);
    p.footer(scene, hint);
    p.close()
}
