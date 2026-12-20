//! The still card as SVG: header, one rendered frame with every featured repo labelled, legend
//! and footer. Shown to people who prefer reduced motion and by the interactive page when the
//! browser can't render. The animated card is drawn as pixels instead (see card.rs), with the
//! same layout: `legend_rows` and the constants here are shared.
//!
//! The picture is embedded as a data URI (GitHub's image proxy won't let an SVG load anything
//! else).

use std::fmt::Write;

use crate::scene::Scene;

pub const HEADER: f32 = 64.0;
pub const FOOTER_H: f32 = 104.0;
const FONT: &str = "'JetBrains Mono',ui-monospace,SFMono-Regular,Menlo,Consolas,monospace";
const CHAR_W: f32 = 0.6; // monospace advance as a fraction of font size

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

/// The legend, wrapped to the card's width: (x, baseline y, colour, text) for each entry, and
/// the baseline of the last row. Starts at baseline `y`.
pub fn legend_rows<'a>(scene: &'a Scene, w: f32, mut y: f32) -> (Vec<(f32, f32, &'a str, String)>, f32) {
    let t = &scene.theme;
    let mut items: Vec<(&str, String)> =
        scene.graph.groups.iter().map(|g| (t.group_color(g.id), format!("{} ({})", g.name, g.repos))).collect();
    if scene.graph.meta.one_offs > 0 {
        items.push((t.solo.as_str(), format!("one-offs ({})", scene.graph.meta.one_offs)));
    }
    let mut out = Vec::new();
    let mut x = 24.0;
    for (color, txt) in items {
        let wdt = 15.0 + txt.chars().count() as f32 * 11.0 * CHAR_W + 22.0;
        if x + wdt > w - 10.0 {
            x = 24.0;
            y += 20.0;
        }
        out.push((x, y, color, txt));
        x += wdt;
    }
    (out, y)
}

/// One rendered frame with its featured repos labelled (picture coordinates).
pub struct Still<'a> {
    pub labels: &'a [(usize, f32, f32)],
    pub mime: &'a str,
    pub image: &'a [u8],
}

fn root(w: f32, h: f32, scene: &Scene) -> String {
    let featured: Vec<&str> = scene.graph.nodes.iter().filter(|n| n.featured()).map(|n| n.name.as_str()).collect();
    let groups: Vec<&str> = scene.graph.groups.iter().map(|g| g.name.as_str()).collect();
    format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="{FONT}" role="img" aria-labelledby="t d"><title id="t">3D spectral code graph of {} repositories</title><desc id="d">Repositories linked to the languages they are written in, grouped by spectral clustering: {}. Featured: {}.</desc>"#,
        scene.graph.meta.repos,
        escape(&groups.join("; ")),
        escape(&featured.join(", "))
    )
}

/// The card's contents for one theme. `key` names the theme in class names, so two themes can
/// share a document.
fn card(scene: &Scene, key: &str, img_w: u32, img_h: u32, still: &Still, hint: &str) -> String {
    let t = &scene.theme;
    let (w, img_h) = (img_w as f32, img_h as f32);
    let h = HEADER + img_h + FOOTER_H;
    let mut out = String::new();
    let _ = write!(
        out,
        r#"<style>.o-{key}{{paint-order:stroke;stroke:{bg};stroke-width:3.5px;stroke-linejoin:round}}</style><rect width="{w}" height="{h}" fill="{bg}"/>"#,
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
    if let Some((year, _)) = scene.years.last() {
        let _ = write!(
            out,
            r#"<text x="{}" y="46" text-anchor="end" font-size="30" font-weight="700" fill="{}">{year}</text>"#,
            w - 24.0,
            t.faint
        );
    }
    let _ = write!(
        out,
        r#"<image x="0" y="{HEADER}" width="{w}" height="{img_h}" href="data:{};base64,{}"/>"#,
        still.mime,
        base64(still.image)
    );
    for &(node, x, y) in still.labels {
        let n = &scene.graph.nodes[node];
        let (size, fill) = if n.lang() { (10.5, &t.muted) } else { (13.0, &t.fg) };
        let _ = write!(
            out,
            r#"<text class="o-{key}" x="{x:.1}" y="{:.1}" font-size="{size}" font-weight="700" fill="{fill}">{}</text>"#,
            y + HEADER,
            escape(&n.name)
        );
    }

    let mut y = HEADER + img_h + 14.0;
    let _ = write!(out, r#"<line x1="24" x2="{}" y1="{y}" y2="{y}" stroke="{}"/>"#, w - 24.0, t.faint);
    y += 22.0;
    let (rows, y) = legend_rows(scene, w, y);
    for (x, ly, color, txt) in rows {
        let _ = write!(
            out,
            r#"<circle cx="{}" cy="{}" r="5" fill="{color}"/><text x="{}" y="{ly}" font-size="11" fill="{}">{}</text>"#,
            x + 5.0,
            ly - 4.0,
            x + 15.0,
            t.fg,
            escape(&txt)
        );
    }
    let m = &scene.graph.meta;
    let _ = write!(
        out,
        r#"<text x="24" y="{}" font-size="10.5" fill="{}">{} featured of {} repos · {} languages · sphere = repo, cube = language · k = {} spectral clusters by eigengap (Δλ = {:.3})</text>"#,
        y + 26.0,
        t.muted,
        m.featured,
        m.repos,
        m.languages,
        m.k,
        m.eigengap
    );
    let _ = write!(out, r#"<text x="24" y="{}" font-size="10.5" fill="{}">{}</text>"#, y + 44.0, t.muted, escape(hint));
    out
}

/// The still card for one theme.
pub fn still(scene: &Scene, key: &str, img_w: u32, img_h: u32, still: &Still, hint: &str) -> String {
    let (w, h) = (img_w as f32, HEADER + img_h as f32 + FOOTER_H);
    format!("{}{}</svg>\n", root(w, h, scene), card(scene, key, img_w, img_h, still, hint))
}

/// Both themes' still cards in one file, picked by the viewer's colour scheme. The README
/// needs this: GitHub rewrites any <picture> source whose media query mentions the colour
/// scheme, so its reduced-motion source can't also choose the theme.
pub fn still_adaptive(dark: (&Scene, &Still), light: (&Scene, &Still), img_w: u32, img_h: u32, hint: &str) -> String {
    let (w, h) = (img_w as f32, HEADER + img_h as f32 + FOOTER_H);
    format!(
        r#"{}<style>.th-dark{{display:none}}@media (prefers-color-scheme:dark){{.th-dark{{display:inline}}.th-light{{display:none}}}}</style><g class="th-light">{}</g><g class="th-dark">{}</g></svg>
"#,
        root(w, h, light.0),
        card(light.0, "light", img_w, img_h, light.1, hint),
        card(dark.0, "dark", img_w, img_h, dark.1, hint)
    )
}
