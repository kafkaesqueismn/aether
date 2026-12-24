struct Particle { pos: vec3f, seed: f32, vel: vec3f, pad: f32 }
struct Camera {
    matrix: mat4x4f,
    viewport: vec2f,
    lead: f32,      // time from the last physics step to this frame
    streak: f32,    // length of the streaks, in seconds of motion
    radius: f32,    // pixels
    gain: f32,
    speed: f32,     // speed drawn in full cyan
    distance: f32,
    solid: f32,     // 1 for objects, 0 for free particles
    size: f32,      // radius of the object
    pad: vec2f,
}
@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;

struct Out {
    @builtin(position) at: vec4f,
    @location(0) local: vec2f,
    @location(1) @interpolate(flat) half_length: f32,
    @location(2) @interpolate(flat) color: vec3f,
}

const CORNER = array(vec2f(-1, -1), vec2f(1, -1), vec2f(-1, 1), vec2f(-1, 1), vec2f(1, -1), vec2f(1, 1));

// steel, silver, cyan by speed
fn ramp(s: f32) -> vec3f {
    let low = mix(vec3f(0.13, 0.19, 0.27), vec3f(0.62, 0.70, 0.78), smoothstep(0.0, 0.55, s));
    return mix(low, vec3f(0.16, 0.86, 1.15), smoothstep(0.55, 1.3, s));
}

@vertex
fn particle(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Out {
    let p = particles[i];
    let head = p.pos + p.vel * camera.lead;
    let a = camera.matrix * vec4f(head, 1.0);
    let b = camera.matrix * vec4f(head - p.vel * camera.streak, 1.0);
    var o: Out;
    if a.w < 0.1 || b.w < 0.1 { return o; }
    let pa = a.xy / a.w * camera.viewport * 0.5;
    let pb = b.xy / b.w * camera.viewport * 0.5;
    let len = distance(pa, pb);
    let along = select(vec2f(1, 0), (pa - pb) / max(len, 1e-6), len > 1e-3);
    let side = vec2f(-along.y, along.x);
    let r = camera.radius * clamp(camera.distance / a.w, 0.5, 2.5) * (0.75 + 0.5 * p.seed);
    let c = CORNER[v];
    let at = (pa + pb) * 0.5 + along * c.x * (len * 0.5 + r) + side * c.y * r;
    o.at = vec4f(at / (camera.viewport * 0.5), 0.0, 1.0);
    o.local = vec2f(c.x * (len * 0.5 + r), c.y * r) / r;
    o.half_length = len * 0.5 / r;
    // the same light spread over a longer streak
    // An object's own colour, dimmer at the back. Torn particles flash cyan.
    let front = 0.12 + 0.88 * smoothstep(camera.distance + camera.size, camera.distance - 0.6 * camera.size, a.w);
    let own = select(vec3f(0.62, 0.72, 0.82), vec3f(0.10, 0.55, 0.75), p.pad < 0.0) * abs(p.pad) * front;
    let torn = mix(own, vec3f(0.16, 0.86, 1.15), smoothstep(0.4, 2.5, length(p.vel)));
    let color = mix(ramp(length(p.vel) / camera.speed), torn, camera.solid);
    o.color = color * camera.gain * (0.35 + 1.3 * p.seed * p.seed) / (1.0 + 0.6 * len / r);
    return o;
}

@fragment
fn particle_light(i: Out) -> @location(0) vec4f {
    let d = vec2f(max(abs(i.local.x) - i.half_length, 0.0), i.local.y);
    let f = max(1.0 - dot(d, d), 0.0);
    return vec4f(i.color * f * f, 1.0);
}

struct Line { @location(0) ends: vec4f, @location(1) color: vec4f, @location(2) width: f32 }
struct LineOut { @builtin(position) at: vec4f, @location(0) across: f32, @location(1) color: vec3f, @location(2) @interpolate(flat) half_width: f32 }

@vertex
fn line(@builtin(vertex_index) v: u32, l: Line) -> LineOut {
    let a = l.ends.xy * camera.viewport * 0.5;
    let b = l.ends.zw * camera.viewport * 0.5;
    let along = (b - a) / max(distance(a, b), 1e-4);
    let c = CORNER[v];
    let half_width = l.width * 0.5 + 1.0; // one pixel of soft edge
    let at = select(a, b, c.x > 0.0) + vec2f(-along.y, along.x) * c.y * half_width;
    return LineOut(vec4f(at / (camera.viewport * 0.5), 0.0, 1.0), c.y * half_width, l.color.rgb * l.color.a, half_width);
}

@fragment
fn line_light(i: LineOut) -> @location(0) vec4f {
    return vec4f(i.color * clamp(i.half_width - abs(i.across), 0.0, 1.0), 1.0);
}
