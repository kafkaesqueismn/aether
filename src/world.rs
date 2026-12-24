//! The physics scene. Kepler integrates the few massive bodies in f64; the GPU integrates the
//! particles as massless tracers in the field those bodies and the hands create.
use crate::gpu::{Particle, Step};
use glam::{DVec3, Vec2, Vec3, Vec4, vec3};
use kepler::{Direct, Method, Stepper, System, chaos};

/// Fixed step: a symplectic integrator only keeps its energy behaviour if the step is constant.
pub const H: f64 = 1.0 / 240.0;
/// Below 30 fps time slows down instead of the step growing.
pub const MAX_STEPS: usize = 8;
const BODY_SOFTENING: f64 = 0.04;
const HAND_SOFTENING: f32 = 0.13;
const MORPH_TIME: f64 = 1.1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    Orbit,
    FigureEight,
    Shells,
}

impl Preset {
    pub const ALL: [Preset; 3] = [Preset::Orbit, Preset::FigureEight, Preset::Shells];

    pub fn name(self) -> &'static str {
        ["ORBITAL SYSTEM", "THREE-BODY WELL", "HARMONIC SHELLS"][self as usize]
    }

    pub fn equations(self) -> &'static [&'static str] {
        match self {
            Preset::Orbit | Preset::FigureEight => {
                &["a = sum mu d / (|d|^2 + e^2)^(3/2)", "leapfrog  h = 1/240", "bodies  kepler f64 verlet"]
            }
            Preset::Shells => &["a = -w^2 x + sum mu d / (|d|^2 + e^2)^(3/2)", "leapfrog  h = 1/240"],
        }
    }

    /// Default distance and elevation of the camera.
    pub fn view(self) -> (f32, f32) {
        match self {
            Preset::Orbit => (5.0, 0.72),
            Preset::FigureEight => (6.4, 0.9),
            Preset::Shells => (4.2, 0.3),
        }
    }

    /// Disc scenes are worked on in the plane of the disc, the others in the plane facing the camera.
    pub fn flat(self) -> bool {
        self != Preset::Shells
    }

    /// Squared frequency of the harmonic trap.
    pub fn trap(self) -> f32 {
        if self == Preset::Shells { 1.0 } else { 0.0 }
    }

    fn bodies(self) -> System {
        let mut s = System::default();
        match self {
            Preset::Orbit => {
                s.push(1.0, kepler::Vec3::ZERO, kepler::Vec3::ZERO);
                for (r, mu, angle) in [(0.95, 0.018, 0.6f64), (1.55, 0.03, 3.4)] {
                    let v = circular_speed(1.0, r, BODY_SOFTENING);
                    let (sin, cos) = angle.sin_cos();
                    s.push(mu, kepler::Vec3::new(r * cos, 0.0, r * sin), kepler::Vec3::new(-v * sin, 0.0, v * cos));
                }
                s.recentre();
            }
            Preset::FigureEight => {
                s = chaos::figure_eight();
                for p in s.pos.iter_mut().chain(s.vel.iter_mut()) {
                    *p = kepler::Vec3::new(p.x, 0.0, p.y);
                }
            }
            Preset::Shells => {}
        }
        s
    }

    pub fn particles(self, n: u32) -> Vec<Particle> {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let disc = |rng: &mut Rng, r: f64, mu: f64| {
            let (sin, cos) = (rng.unit() * std::f64::consts::TAU).sin_cos();
            // Small vertical motion in phase with the orbit tilts each orbit a little.
            let tilt = 0.03 * rng.normal();
            let v = circular_speed(mu, r, BODY_SOFTENING);
            let phase = rng.unit() * std::f64::consts::TAU;
            (
                DVec3::new(r * cos, r * tilt * phase.sin(), r * sin),
                DVec3::new(-v * sin, v * tilt * phase.cos(), v * cos),
            )
        };
        (0..n)
            .map(|_| {
                let (x, v) = match self {
                    Preset::Orbit => {
                        // dense inner disc, a gap near each companion's orbit, faint outer disc
                        let r = loop {
                            let r = 0.22 + 1.9 * rng.unit().powf(1.35);
                            if (r - 0.95).abs() > 0.05 && (r - 1.55).abs() > 0.06 {
                                break r;
                            }
                        };
                        disc(&mut rng, r, 1.0)
                    }
                    Preset::FigureEight => {
                        let r = 1.35 + 1.4 * rng.unit().powf(1.6);
                        disc(&mut rng, r, 3.0)
                    }
                    Preset::Shells => {
                        // A circular orbit of radius r in a harmonic trap has speed w r, so a shell
                        // of randomly oriented circular orbits keeps its shape exactly.
                        let r =
                            [0.45, 0.8, 1.15][(rng.unit() * rng.unit().sqrt() * 3.0) as usize] + 0.012 * rng.normal();
                        let out = rng.direction();
                        let along = out.cross(rng.direction()).normalize_or(out.any_orthonormal_vector());
                        (out * r, along * r)
                    }
                };
                Particle { pos: x.as_vec3(), seed: rng.unit() as f32, vel: v.as_vec3(), pad: 0.0 }
            })
            .collect()
    }
}

/// Speed of a circular orbit in a softened (Plummer) field.
fn circular_speed(mu: f64, r: f64, eps: f64) -> f64 {
    (mu * r * r / (r * r + eps * eps).powf(1.5)).sqrt()
}

/// xorshift64*: a few lines, and the same start every time.
pub struct Rng(u64);

impl Rng {
    /// The seed must not be zero.
    pub fn new(seed: u64) -> Self {
        Rng(seed.max(1))
    }
    pub fn unit(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn normal(&mut self) -> f64 {
        (-2.0 * (1.0 - self.unit()).ln()).sqrt() * (std::f64::consts::TAU * self.unit()).cos()
    }
    pub fn direction(&mut self) -> DVec3 {
        let z = 2.0 * self.unit() - 1.0;
        let (sin, cos) = (self.unit() * std::f64::consts::TAU).sin_cos();
        let r = (1.0 - z * z).sqrt();
        DVec3::new(r * cos, r * sin, z)
    }
}

/// A hand's pull on the particles. Negative strength repels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Well {
    pub at: Vec3,
    pub strength: f32,
}

pub struct World {
    pub preset: Preset,
    pub bodies: System,
    stepper: Stepper<Direct>,
    pub paused: bool,
    pub wells: [Well; 2],
    /// Where each well should be and how strong. The wells follow smoothly.
    pub wanted: [Well; 2],
    pub grabbed: Option<usize>,
    pub hand: Vec3,
    pub hand_velocity: Vec3,
    accumulator: f64,
    morph_left: f64,
    energy: f64,
}

fn single(v: kepler::Vec3) -> Vec3 {
    vec3(v.x as f32, v.y as f32, v.z as f32)
}

fn double(v: Vec3) -> kepler::Vec3 {
    kepler::Vec3::new(v.x as f64, v.y as f64, v.z as f64)
}

impl World {
    pub fn new(preset: Preset) -> Self {
        let bodies = preset.bodies();
        World {
            energy: bodies.energy_softened(BODY_SOFTENING),
            stepper: Stepper::new(Method::Verlet, Direct { softening: BODY_SOFTENING }),
            preset,
            bodies,
            paused: false,
            wells: Default::default(),
            wanted: Default::default(),
            grabbed: None,
            hand: Vec3::ZERO,
            hand_velocity: Vec3::ZERO,
            accumulator: 0.0,
            morph_left: MORPH_TIME,
        }
    }

    /// Back to the start of the scene. The particles fly home, or to a new preset's positions if
    /// the caller has replaced them.
    pub fn restart(&mut self, preset: Preset) {
        *self = World { paused: self.paused, wells: self.wells, wanted: self.wanted, ..World::new(preset) };
    }

    pub fn morphing(&self) -> bool {
        self.morph_left > 0.0
    }

    pub fn body(&self, i: usize) -> Vec3 {
        single(self.bodies.pos[i] + self.bodies.vel[i] * self.lead())
    }

    /// Time between the last step and the moment being drawn.
    pub fn lead(&self) -> f64 {
        if self.paused || self.morphing() { 0.0 } else { self.accumulator }
    }

    /// Relative energy error of the bodies since the scene started or a body was last let go.
    pub fn energy_error(&self) -> Option<f64> {
        (!self.bodies.is_empty() && self.grabbed.is_none())
            .then(|| (self.bodies.energy_softened(BODY_SOFTENING) - self.energy) / self.energy.abs())
    }

    pub fn release(&mut self) {
        if let Some(i) = self.grabbed.take() {
            self.bodies.vel[i] = double(self.hand_velocity.clamp_length_max(2.0));
            self.stepper.reset();
            self.energy = self.bodies.energy_softened(BODY_SOFTENING);
        }
    }

    /// Moves the wells towards where the hands want them.
    pub fn follow_hands(&mut self, dt: f64) {
        let ease = 1.0 - (-dt / 0.09).exp() as f32;
        for (w, want) in self.wells.iter_mut().zip(self.wanted) {
            // a well that is off starts at the hand instead of sliding in from its old place
            w.at = if w.strength.abs() < 0.02 { want.at } else { w.at.lerp(want.at, ease.max(0.3)) };
            w.strength += (want.strength - w.strength) * ease;
        }
    }

    /// Advances the bodies by `dt` and returns the matching particle steps for the GPU.
    pub fn advance(&mut self, dt: f64) -> Vec<Step> {
        self.follow_hands(dt);
        if self.morph_left > 0.0 {
            self.morph_left -= dt;
            let last = self.morph_left <= 0.0;
            let pull = if last { 1.0 } else { 1.0 - (-dt * 6.0).exp() as f32 };
            return vec![Step { morph: pull, ..self.step(0.0) }];
        }
        if self.paused {
            return vec![];
        }
        self.accumulator += dt;
        let mut steps = Vec::new();
        while self.accumulator >= H {
            self.accumulator -= H;
            if steps.len() == MAX_STEPS {
                self.accumulator %= H;
                break;
            }
            // The particles' single force evaluation is at the middle of their step.
            self.half_step();
            steps.push(self.step(H as f32));
            self.half_step();
        }
        steps
    }

    fn half_step(&mut self) {
        if let Some(i) = self.grabbed {
            let to = double(self.hand);
            let gap = to - self.bodies.pos[i];
            self.bodies.pos[i] += gap * 0.08;
            self.bodies.vel[i] = kepler::Vec3::ZERO;
            self.stepper.reset();
        }
        self.stepper.step(&mut self.bodies, H / 2.0);
    }

    /// Point masses acting right now: xyz and mu, with the softening squared alongside.
    pub fn sources(&self) -> Vec<(Vec4, f32)> {
        let bodies = (0..self.bodies.len()).map(|i| {
            (single(self.bodies.pos[i]).extend(self.bodies.mu[i] as f32), (BODY_SOFTENING * BODY_SOFTENING) as f32)
        });
        bodies.chain(Self::hands(&self.wells)).collect()
    }

    /// The hands' share of `sources`.
    pub fn hands(wells: &[Well]) -> Vec<(Vec4, f32)> {
        let on = wells.iter().filter(|w| w.strength.abs() > 1e-3);
        on.map(|w| (w.at.extend(w.strength), HAND_SOFTENING * HAND_SOFTENING)).collect()
    }

    fn step(&self, dt: f32) -> Step {
        Step { dt, trap: self.preset.trap(), ..Default::default() }.with(&self.sources())
    }

    /// Acceleration at a point: the same formula as `accel` in sim.wgsl, for vectors and the probe.
    pub fn field(&self, x: Vec3) -> Vec3 {
        self.sources().iter().fold(x * -self.preset.trap(), |a, (s, eps)| {
            let d = s.truncate() - x;
            a + d * s.w / (d.length_squared() + eps).powf(1.5)
        })
    }
}

/// Orbiting camera, and the map from the picture to the scene.
#[derive(Clone, Copy, Debug)]
pub struct View {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub aspect: f32,
}

pub const HALF_FOV_TAN: f32 = 0.364; // 40 degrees top to bottom

impl View {
    /// Right, up and forward.
    pub fn axes(&self) -> [Vec3; 3] {
        let forward = -self.eye().normalize();
        let right = forward.cross(Vec3::Y).normalize();
        [right, right.cross(forward), forward]
    }

    pub fn eye(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        vec3(cp * sy, sp, cp * cy) * self.reach()
    }

    /// A tall frame steps back so the scene still fits its width.
    fn reach(&self) -> f32 {
        self.distance * (1.25 / self.aspect).max(1.0)
    }

    pub fn matrix(&self) -> glam::Mat4 {
        glam::camera::rh::proj::directx::perspective(2.0 * HALF_FOV_TAN.atan(), self.aspect, 0.05, 100.0)
            * glam::camera::rh::view::look_at_mat4(self.eye(), Vec3::ZERO, Vec3::Y)
    }

    /// The scene point under a screen position (-1..1, y up), on the plane being worked on.
    pub fn unproject(&self, ndc: Vec2, flat: bool) -> Vec3 {
        let eye = self.eye();
        let [right, up, forward] = self.axes();
        let ray = forward + right * ndc.x * HALF_FOV_TAN * self.aspect + up * ndc.y * HALF_FOV_TAN;
        let normal = if flat { Vec3::Y } else { forward };
        let along = -eye.dot(normal) / ray.dot(normal);
        // near the horizon the disc plane runs off to infinity
        if along > 0.0 && along < 3.0 * self.reach() { eye + ray * along } else { eye + ray * self.reach() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::vec2;

    #[test]
    fn untouched_bodies_keep_their_energy() {
        for preset in [Preset::Orbit, Preset::FigureEight] {
            let mut w = World::new(preset);
            w.morph_left = 0.0;
            let start = w.bodies.clone();
            for _ in 0..60 * 60 {
                w.advance(1.0 / 60.0);
            }
            let e = w.energy_error().unwrap().abs();
            assert!(e < 1e-4, "{preset:?}: {e}");
            let far = w.bodies.pos.iter().map(|p| p.norm()).fold(0.0, f64::max);
            let far0 = start.pos.iter().map(|p| p.norm()).fold(0.0, f64::max);
            assert!(far < 1.5 * far0, "{preset:?} flew apart: {far}");
        }
    }

    #[test]
    fn time_slows_down_rather_than_the_step_growing() {
        let mut w = World::new(Preset::Orbit);
        w.morph_left = 0.0;
        let steps = w.advance(5.0);
        assert_eq!(steps.len(), MAX_STEPS);
        assert!(steps.iter().all(|s| s.dt == H as f32));
        assert!(w.advance(0.0).is_empty(), "no backlog may remain");
    }

    #[test]
    fn a_thrown_body_leaves_with_the_hands_velocity() {
        let mut w = World::new(Preset::Orbit);
        w.morph_left = 0.0;
        w.grabbed = Some(1);
        w.hand = vec3(1.0, 0.0, 1.0);
        for _ in 0..120 {
            w.advance(1.0 / 60.0);
        }
        assert!(w.body(1).distance(w.hand) < 0.02, "{}", w.body(1));
        w.hand_velocity = vec3(0.5, 0.0, 0.0);
        w.release();
        assert_eq!(single(w.bodies.vel[1]), vec3(0.5, 0.0, 0.0));
        assert_eq!(w.energy_error(), Some(0.0));
    }

    #[test]
    fn unproject_inverts_the_camera() {
        for flat in [true, false] {
            for aspect in [0.5625, 2.39] {
                let v = View { yaw: 0.7, pitch: 0.8, distance: 4.0, aspect };
                let p = vec2(0.4, -0.3);
                let world = v.unproject(p, flat);
                assert!((v.matrix().project_point3(world).truncate() - p).length() < 1e-4);
                assert!(!flat || world.y.abs() < 1e-5);
            }
        }
    }
}
