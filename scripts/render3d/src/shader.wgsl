// One shader module for every pass.
//
// Scene passes draw into an offscreen sRGB target with a depth buffer:
//   nodes  - camera-facing quads that ray-trace a sphere (repository) or cube (language)
//            and write their true depth
//   cells  - one quad per cluster that ray-marches a metaball surface around its nodes:
//            a translucent membrane, bright at grazing angles
//   edges  - soft ribbons that always face the camera
//   halos  - rings around featured repositories
// A final full-screen pass copies the scene to the output, optionally with depth of field.

struct Globals {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    light_dir: vec4<f32>, // world space, pointing at the light
    bg: vec4<f32>,        // linear rgb
    fog: vec4<f32>,       // start distance, end distance, strength, cell blob width (sigma)
    dof: vec4<f32>,       // focus distance, aperture (px of blur), near plane, far / (near - far)
    screen: vec4<f32>,    // width, height, 1 = encode sRGB in the final pass, cell threshold
};
@group(0) @binding(0) var<uniform> g: Globals;
// metaball centres (xyz) and weights (w), grouped by cluster; cells index ranges of this
@group(0) @binding(1) var<uniform> blobs: array<vec4<f32>, 128>;

const KIND_SPHERE: u32 = 0u;
const KIND_CUBE: u32 = 1u;

fn corner(i: u32) -> vec2<f32> {
    var c = array<vec2<f32>, 6>(
        vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
        vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0));
    return c[i];
}

fn fogged(col: vec3<f32>, p: vec3<f32>) -> vec3<f32> {
    let d = length(p - g.cam_pos.xyz);
    return mix(col, g.bg.rgb, smoothstep(g.fog.x, g.fog.y, d) * g.fog.z);
}

fn depth_of(p: vec3<f32>) -> f32 {
    let clip = g.view_proj * vec4(p, 1.0);
    return clip.z / clip.w;
}

// a quad facing the camera that covers a ball of radius `reach` around `center`, even under
// perspective (it is pulled toward the camera, which only makes it cover more)
fn billboard(center: vec3<f32>, reach: f32, c: vec2<f32>) -> vec3<f32> {
    let to_cam = normalize(g.cam_pos.xyz - center);
    return center + to_cam * reach + (g.cam_right.xyz * c.x + g.cam_up.xyz * c.y) * reach * 1.25;
}

// ---------------------------------------------------------------- nodes

struct NodeIn {
    @location(0) center: vec3<f32>,
    @location(1) radius: f32,
    @location(2) color: vec4<f32>,
    @location(3) kind: u32,
};

struct NodeOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) @interpolate(flat) center: vec3<f32>,
    @location(2) @interpolate(flat) radius: f32,
    @location(3) @interpolate(flat) color: vec4<f32>,
    @location(4) @interpolate(flat) kind: u32,
    @location(5) uv: vec2<f32>,
};

@vertex
fn vs_node(@builtin(vertex_index) vi: u32, n: NodeIn) -> NodeOut {
    let c = corner(vi);
    var reach = n.radius;
    if n.kind == KIND_CUBE { reach = n.radius * 1.8; } // a cube's corners reach sqrt(3) * half-size
    let w = billboard(n.center, reach, c);
    var o: NodeOut;
    o.pos = g.view_proj * vec4(w, 1.0);
    o.world = w;
    o.center = n.center;
    o.radius = n.radius;
    o.color = n.color;
    o.kind = n.kind;
    o.uv = c;
    return o;
}

struct Hit {
    @builtin(frag_depth) depth: f32,
    @location(0) color: vec4<f32>,
};

fn lit(base: vec3<f32>, nrm: vec3<f32>, p: vec3<f32>, shine: f32) -> vec3<f32> {
    let l = normalize(g.light_dir.xyz);
    let v = normalize(g.cam_pos.xyz - p);
    let diffuse = max(dot(nrm, l), 0.0) * 0.7 + 0.3;
    let spec = pow(max(dot(nrm, normalize(l + v)), 0.0), 60.0) * shine;
    let rim = pow(1.0 - max(dot(nrm, v), 0.0), 3.0) * 0.45;
    return base * diffuse + vec3(spec) + base * rim;
}

@fragment
fn fs_node(i: NodeOut) -> Hit {
    let ro = g.cam_pos.xyz;
    let rd = normalize(i.world - ro);
    var p: vec3<f32>;
    var col: vec3<f32>;
    if i.kind == KIND_SPHERE {
        let oc = ro - i.center;
        let b = dot(oc, rd);
        let h = b * b - (dot(oc, oc) - i.radius * i.radius);
        if h < 0.0 { discard; }
        p = ro + rd * (-b - sqrt(h));
        col = lit(i.color.rgb, normalize(p - i.center), p, 0.55);
    } else {
        // ray vs axis-aligned cube (half-size = radius * 0.8)
        let half = i.radius * 0.8;
        let m = 1.0 / rd;
        let n = m * (ro - i.center);
        let k = abs(m) * half;
        let t1 = -n - k;
        let t2 = -n + k;
        let tn = max(max(t1.x, t1.y), t1.z);
        let tf = min(min(t2.x, t2.y), t2.z);
        if tn > tf || tf < 0.0 { discard; }
        p = ro + rd * tn;
        let nrm = -sign(rd) * step(t1.yzx, t1.xyz) * step(t1.zxy, t1.xyz);
        // tinted glass faces with bright edges
        let a = abs(p - i.center) / half;
        let mid = a.x + a.y + a.z - max(max(a.x, a.y), a.z) - min(min(a.x, a.y), a.z);
        let edge = smoothstep(0.80, 0.90, mid);
        let face = mix(g.bg.rgb, i.color.rgb, 0.45);
        // faces mostly self-lit, so glass on a white page stays light instead of turning grey
        let face_lit = mix(face, lit(face, nrm, p, 0.25), 0.4);
        col = mix(face_lit, i.color.rgb * 1.15, edge);
    }
    var o: Hit;
    o.depth = depth_of(p);
    o.color = vec4(fogged(col, p), 1.0);
    return o;
}

// halo ring around featured repos, flat and facing the camera
@fragment
fn fs_halo(i: NodeOut) -> @location(0) vec4<f32> {
    let d = length(i.uv) * 1.25; // undo the billboard padding: d = 1 at the ring's outer edge
    let ring = smoothstep(0.80, 0.86, d) * (1.0 - smoothstep(0.94, 1.0, d));
    if ring <= 0.0 { discard; }
    return vec4(fogged(i.color.rgb, i.center), ring * i.color.a);
}

// ---------------------------------------------------------------- cluster cells

struct CellIn {
    @location(0) center: vec3<f32>,
    @location(1) radius: f32,          // bounding sphere of the membrane
    @location(2) color: vec4<f32>,
    @location(3) range: vec2<u32>,     // first blob, blob count
};

struct CellOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) @interpolate(flat) center: vec3<f32>,
    @location(2) @interpolate(flat) radius: f32,
    @location(3) @interpolate(flat) color: vec4<f32>,
    @location(4) @interpolate(flat) range: vec2<u32>,
};

@vertex
fn vs_cell(@builtin(vertex_index) vi: u32, c: CellIn) -> CellOut {
    let w = billboard(c.center, c.radius, corner(vi));
    var o: CellOut;
    o.pos = g.view_proj * vec4(w, 1.0);
    o.world = w;
    o.center = c.center;
    o.radius = c.radius;
    o.color = c.color;
    o.range = c.range;
    return o;
}

// sum of gaussians around the cluster's nodes, minus the surface threshold
fn field(p: vec3<f32>, range: vec2<u32>) -> f32 {
    let inv = 1.0 / (g.fog.w * g.fog.w);
    var f = -g.screen.w;
    for (var i = range.x; i < range.x + range.y; i++) {
        let b = blobs[i];
        let d = p - b.xyz;
        f += b.w * exp(-dot(d, d) * inv);
    }
    return f;
}

@fragment
fn fs_cell(i: CellOut) -> Hit {
    let ro = g.cam_pos.xyz;
    let rd = normalize(i.world - ro);
    // march only the stretch of the ray inside the bounding sphere
    let oc = ro - i.center;
    let b = dot(oc, rd);
    let h = b * b - (dot(oc, oc) - i.radius * i.radius);
    if h < 0.0 { discard; }
    let t0 = max(-b - sqrt(h), 0.0);
    let t1 = -b + sqrt(h);
    if t1 <= t0 { discard; }
    let steps = 40;
    let dt = (t1 - t0) / f32(steps);
    var lo = t0;
    var hit = false;
    for (var s = 1; s <= steps; s++) {
        let t = t0 + dt * f32(s);
        if field(ro + rd * t, i.range) > 0.0 {
            hit = true;
            // refine the crossing by bisection
            var a = lo;
            var z = t;
            for (var k = 0; k < 6; k++) {
                let m = 0.5 * (a + z);
                if field(ro + rd * m, i.range) > 0.0 { z = m; } else { a = m; }
            }
            lo = z;
            break;
        }
        lo = t;
    }
    if !hit { discard; }
    let p = ro + rd * lo;
    let e = 0.004;
    let grad = vec3(
        field(p + vec3(e, 0.0, 0.0), i.range) - field(p - vec3(e, 0.0, 0.0), i.range),
        field(p + vec3(0.0, e, 0.0), i.range) - field(p - vec3(0.0, e, 0.0), i.range),
        field(p + vec3(0.0, 0.0, e), i.range) - field(p - vec3(0.0, 0.0, e), i.range));
    let nrm = -normalize(grad); // the field rises inward
    let v = -rd;
    let fresnel = pow(1.0 - abs(dot(nrm, v)), 2.5);
    let l = normalize(g.light_dir.xyz);
    let spec = pow(max(dot(nrm, normalize(l + v)), 0.0), 40.0) * 0.35;
    var o: Hit;
    o.depth = depth_of(p);
    o.color = vec4(fogged(i.color.rgb + vec3(spec), p), clamp(i.color.a * (0.12 + 0.88 * fresnel) + spec, 0.0, 1.0));
    return o;
}

// ---------------------------------------------------------------- edges

struct EdgeIn {
    @location(0) a: vec3<f32>,
    @location(1) width: f32,
    @location(2) b: vec3<f32>,
    @location(4) color: vec4<f32>,
};

struct EdgeOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) across: f32,
    @location(2) @interpolate(flat) color: vec4<f32>,
};

@vertex
fn vs_edge(@builtin(vertex_index) vi: u32, e: EdgeIn) -> EdgeOut {
    let c = corner(vi);
    let p = mix(e.a, e.b, c.x * 0.5 + 0.5);
    // a ribbon that always turns its face to the camera
    let side = normalize(cross(e.b - e.a, g.cam_pos.xyz - p));
    let w = p + side * c.y * e.width;
    var o: EdgeOut;
    o.pos = g.view_proj * vec4(w, 1.0);
    o.world = w;
    o.across = c.y;
    o.color = e.color;
    return o;
}

@fragment
fn fs_edge(i: EdgeOut) -> @location(0) vec4<f32> {
    let soft = 1.0 - smoothstep(0.35, 1.0, abs(i.across));
    return vec4(fogged(i.color.rgb, i.world), i.color.a * soft);
}

// ---------------------------------------------------------------- final pass

@group(1) @binding(0) var scene_color: texture_2d<f32>;
@group(1) @binding(1) var scene_depth: texture_depth_2d;

@vertex
fn vs_full(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}

fn encode(c: vec3<f32>) -> vec4<f32> {
    if g.screen.z < 0.5 { return vec4(c, 1.0); }
    let lo = c * 12.92;
    let hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
    return vec4(select(hi, lo, c <= vec3(0.0031308)), 1.0);
}

@fragment
fn fs_present(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return encode(textureLoad(scene_color, vec2<i32>(pos.xy), 0).rgb);
}

fn distance_at(px: vec2<i32>) -> f32 {
    let z = textureLoad(scene_depth, px, 0);
    return g.dof.z * g.dof.w / (z + g.dof.w);
}

// circle of confusion, in pixels, for a surface at distance d
fn coc(d: f32) -> f32 {
    return min(g.dof.y * abs(d - g.dof.x) / d, 24.0);
}

// gather depth of field: blur each pixel by its own circle of confusion, but only take
// samples whose own blur reaches this far, so sharp things don't smear over their surroundings
@fragment
fn fs_dof(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let px = vec2<i32>(pos.xy);
    let size = vec2<i32>(textureDimensions(scene_color));
    let base = textureLoad(scene_color, px, 0).rgb;
    let r0 = coc(distance_at(px));
    if r0 < 0.75 { return encode(base); }
    var acc = base;
    var wsum = 1.0;
    let n = 40;
    for (var i = 0; i < n; i++) {
        let r = r0 * sqrt((f32(i) + 0.5) / f32(n));
        let a = f32(i) * 2.39996323; // golden angle
        let q = clamp(px + vec2<i32>(round(vec2(cos(a), sin(a)) * r)), vec2(0), size - 1);
        let w = smoothstep(r - 1.5, r + 0.5, coc(distance_at(q)));
        acc += textureLoad(scene_color, q, 0).rgb * w;
        wsum += w;
    }
    return encode(acc / wsum);
}
