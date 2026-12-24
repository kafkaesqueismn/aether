struct Particle { pos: vec3f, seed: f32, vel: vec3f, pad: f32 }
struct Step {
    dt: f32, trap: f32, morph: f32, count: u32,
    spring: f32, damping: f32, time: f32, pad: f32,
    softening: array<vec4f, 2>,
    sources: array<vec4f, 8>,
}
@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(1) var<storage, read> home: array<Particle>;
@group(0) @binding(2) var<uniform> step: Step;

// a(x) = -w^2 x + sum_i mu_i d_i / (|d_i|^2 + eps_i^2)^(3/2)
fn accel(x: vec3f) -> vec3f {
    var a = -step.trap * x;
    for (var i = 0u; i < step.count; i++) {
        let d = step.sources[i].xyz - x;
        let r2 = dot(d, d) + step.softening[i / 4u][i % 4u];
        a += d * (step.sources[i].w / (r2 * sqrt(r2)));
    }
    return a;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&particles) { return; }
    var p = particles[id.x];
    let h = home[id.x];
    p.pad = h.pad;
    // Objects: home.vel.x is a turning rate about the y axis, so planets can orbit.
    let angle = h.vel.x * step.time;
    let turned = vec3f(h.pos.x * cos(angle) + h.pos.z * sin(angle), h.pos.y, h.pos.z * cos(angle) - h.pos.x * sin(angle));
    if step.morph > 0.0 {
        let object = step.spring > 0.0;
        p.pos = mix(p.pos, select(h.pos, turned, object), step.morph);
        p.vel = mix(p.vel, select(h.vel, vec3f(0), object), step.morph);
    } else if step.spring > 0.0 {
        // damped spring, with the damping taken at the end of the step so it cannot overshoot
        let pull = accel(p.pos) + step.spring * (turned - p.pos);
        p.vel = (p.vel + pull * step.dt) / (1.0 + step.damping * step.dt);
        p.pos += p.vel * step.dt;
    } else {
        // drift-kick-drift leapfrog: second order, symplectic, one force evaluation
        p.pos += p.vel * (0.5 * step.dt);
        p.vel += accel(p.pos) * step.dt;
        p.pos += p.vel * (0.5 * step.dt);
        // whatever escapes for good starts again
        if dot(p.pos, p.pos) > 144.0 { p = h; }
    }
    particles[id.x] = p;
}
