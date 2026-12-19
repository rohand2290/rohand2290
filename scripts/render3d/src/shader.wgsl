// Impostor rendering: every node is a camera-facing quad, and the fragment shader
// ray-traces the real shape (sphere for a repo, cube for a language) inside it,
// writing its true depth so nodes and edges intersect correctly.

struct Globals {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    light_dir: vec4<f32>, // world space, pointing at the light
    bg: vec4<f32>,        // linear rgb
    fog: vec4<f32>,       // start distance, end distance, strength, unused
};
@group(0) @binding(0) var<uniform> g: Globals;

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
    // the quad must cover the shape's silhouette: a cube's corners reach sqrt(3) * half-size
    var reach = 1.0;
    if n.kind == KIND_CUBE { reach = 1.8; }
    let to_cam = normalize(g.cam_pos.xyz - n.center);
    // pull the quad toward the camera so it covers the silhouette under perspective too
    let w = n.center + to_cam * n.radius * reach
        + (g.cam_right.xyz * c.x + g.cam_up.xyz * c.y) * n.radius * reach * 1.25;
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
        // tinted glass faces with bright edges, like the outlined squares in the 2D graph
        let a = abs(p - i.center) / half;
        let mid = a.x + a.y + a.z - max(max(a.x, a.y), a.z) - min(min(a.x, a.y), a.z);
        let edge = smoothstep(0.80, 0.90, mid);
        let face = mix(g.bg.rgb, i.color.rgb, 0.45);
        // faces mostly self-lit, so glass on a white page stays light instead of turning grey
        let face_lit = mix(face, lit(face, nrm, p, 0.25), 0.4);
        col = mix(face_lit, i.color.rgb * 1.15, edge);
    }
    var o: Hit;
    let clip = g.view_proj * vec4(p, 1.0);
    o.depth = clip.z / clip.w;
    o.color = vec4(fogged(col, p), 1.0);
    return o;
}

// halo ring around featured repos, flat and facing the camera
@fragment
fn fs_halo(i: NodeOut) -> @location(0) vec4<f32> {
    let d = length(i.uv) * 1.25; // undo the quad padding: d = 1 at the ring's outer edge
    let ring = smoothstep(0.80, 0.86, d) * (1.0 - smoothstep(0.94, 1.0, d));
    if ring <= 0.0 { discard; }
    return vec4(fogged(i.color.rgb, i.center), ring * i.color.a);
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
