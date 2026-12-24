struct Particle { pos: vec3f, seed: f32, vel: vec3f, pad: f32 }
struct Step {
    dt: f32, trap: f32, morph: f32, count: u32,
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
    if step.morph > 0.0 {
        p.pos = mix(p.pos, h.pos, step.morph);
        p.vel = mix(p.vel, h.vel, step.morph);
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
