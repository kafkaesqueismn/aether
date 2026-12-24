//! Objects made of particles that you can hold: a globe, invented planetary systems, surfaces.
//! Each particle is tied to its place by a damped spring, so hands can tear an object and it heals.
use crate::gpu::{Particle, Step};
use crate::world::{H, MAX_STEPS, Rng, View, Well, World};
use glam::{EulerRot, Mat4, Quat, Vec2, Vec3, vec3};
use std::f32::consts::{PI, TAU};

const MORPH_TIME: f64 = 1.1;
/// Spring over mass and damping: about one second to heal, with a slight overshoot.
const SPRING: f32 = 30.0;
const DAMPING: f32 = 7.0;
const LAND: (usize, usize) = (1440, 720);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Object {
    Earth,
    System,
    Klein,
    Trefoil,
    Icosahedron,
}

impl Object {
    pub const ALL: [Object; 5] = [Object::Earth, Object::System, Object::Klein, Object::Trefoil, Object::Icosahedron];

    pub fn name(self) -> &'static str {
        ["EARTH", "PLANETARY SYSTEM", "KLEIN BOTTLE", "TREFOIL KNOT", "ICOSAHEDRON"][self as usize]
    }

    /// Roughly how far it reaches from its middle.
    pub fn radius(self) -> f32 {
        match self {
            Object::System => 2.2,
            Object::Klein | Object::Trefoil => 1.3,
            _ => 1.0,
        }
    }

    pub fn notes(self) -> &'static [&'static str] {
        match self {
            Object::Earth => &["coast  natural earth 1:110m", "daylight  real, from the clock"],
            Object::System => &["w = k r^(-3/2)   kepler's third law", "invented from a seed, reset for another"],
            Object::Klein => &["one side, no inside, no edge", "it meets itself only in 3D"],
            Object::Trefoil => &["c(t) = (sin t + 2 sin 2t, cos t - 2 cos 2t, -sin 3t)", "cannot be untied"],
            Object::Icosahedron => &["V - E + F = 12 - 30 + 20 = 2"],
        }
    }
}

/// A line of an object. Some belong to it, the others appear in wireframe mode.
pub struct Stroke {
    pub a: Vec3,
    pub b: Vec3,
    pub always: bool,
}

pub struct Spatial {
    pub object: Object,
    pub rotation: Quat,
    pub position: Vec3,
    pub scale: f32,
    /// Turning speed left over from the last push, radians per second in world axes.
    pub spin: Vec3,
    pub wire: bool,
    pub grid: bool,
    pub strokes: Vec<Stroke>,
    seed: u64,
    time: f64,
    accumulator: f64,
    morph_left: f64,
}

/// Longitude and latitude in degrees to a point on the unit globe. Longitude 0 faces +z, east is +x.
fn globe(lon: f32, lat: f32) -> Vec3 {
    let ((sx, cx), (sy, cy)) = (lon.to_radians().sin_cos(), lat.to_radians().sin_cos());
    vec3(cy * sx, sy, cy * cx)
}

/// (latitude, longitude) in degrees of a direction.
pub fn lat_lon(p: Vec3) -> (f32, f32) {
    let p = p.normalize();
    (p.y.asin().to_degrees(), p.x.atan2(p.z).to_degrees())
}

/// Where the sun stands overhead, as a direction on the globe. Good to about four degrees: it
/// leaves out the equation of time and the eccentricity of the orbit.
fn sun(unix: f64) -> Vec3 {
    let days = unix / 86400.0;
    let since_solstice = (days - 20443.63) / 365.2422; // 21 December 2025, 15:03 UTC
    let lat = -23.44 * (since_solstice * std::f64::consts::TAU).cos();
    let lon = 180.0 - 360.0 * days.rem_euclid(1.0);
    globe(lon as f32, lat as f32)
}

/// One byte a pixel, 0 for sea.
fn land() -> Vec<u8> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(include_bytes!("../assets/land.png")));
    decoder.set_transformations(png::Transformations::EXPAND);
    let mut reader = decoder.read_info().expect("bundled map");
    let mut map = vec![0; reader.output_buffer_size().expect("small map")];
    reader.next_frame(&mut map).expect("bundled map");
    assert_eq!(map.len(), LAND.0 * LAND.1);
    map
}

fn is_land(map: &[u8], p: Vec3) -> bool {
    let (lat, lon) = lat_lon(p);
    let x = ((lon + 180.0) / 360.0 * LAND.0 as f32) as usize % LAND.0;
    let y = (((90.0 - lat) / 180.0 * LAND.1 as f32) as usize).min(LAND.1 - 1);
    map[y * LAND.0 + x] > 0
}

/// Parametric surfaces, u and v in 0..1.
fn surface(object: Object, u: f32, v: f32) -> Vec3 {
    let (u, v) = (u * TAU, v * TAU);
    if object == Object::Klein {
        let r = 4.0 * (1.0 - u.cos() / 2.0);
        let spine = 6.0 * u.cos() * (1.0 + u.sin());
        let (x, y) = if u < PI {
            (spine + r * u.cos() * v.cos(), 16.0 * u.sin() + r * u.sin() * v.cos())
        } else {
            (spine - r * v.cos(), 16.0 * u.sin())
        };
        return vec3(x, y - 1.0, r * v.sin()) / 15.0;
    }
    let knot = |t: f32| vec3(t.sin() + 2.0 * (2.0 * t).sin(), t.cos() - 2.0 * (2.0 * t).cos(), -(3.0 * t).sin());
    let (c, before, after) = (knot(u), knot(u - 0.02), knot(u + 0.02));
    let along = (after - before).normalize();
    let out = (after - 2.0 * c + before).reject_from_normalized(along).normalize();
    let side = along.cross(out);
    (c + 0.42 * (out * v.cos() + side * v.sin())) * 0.42
}

#[allow(clippy::type_complexity)]
fn icosahedron() -> (Vec<Vec3>, Vec<[usize; 3]>, Vec<(usize, usize)>) {
    let phi = (1.0 + 5f32.sqrt()) / 2.0;
    let mut points = Vec::new();
    for (a, b) in [(1.0, phi), (1.0, -phi), (-1.0, phi), (-1.0, -phi)] {
        points.extend([vec3(0.0, a, b), vec3(a, b, 0.0), vec3(b, 0.0, a)]);
    }
    let joined = |a: usize, b: usize| (points[a].distance(points[b]) - 2.0).abs() < 1e-3;
    let pairs = (0..12).flat_map(|a| (a + 1..12).map(move |b| (a, b)));
    let edges: Vec<_> = pairs.filter(|&(a, b)| joined(a, b)).collect();
    let faces = edges
        .iter()
        .flat_map(|&(a, b)| (b + 1..12).map(move |c| [a, b, c]))
        .filter(|&[a, b, c]| joined(a, c) && joined(b, c))
        .collect();
    let size = 1.15 / points[0].length();
    (points.into_iter().map(|p| p * size).collect(), faces, edges)
}

struct Planet {
    orbit: f32,
    angle: f32,
    radius: f32,
    ring: Option<Quat>,
}

/// Kepler's third law, in the scene's own units.
fn orbit_rate(r: f32) -> f32 {
    0.22 * r.powf(-1.5)
}

fn planets(seed: u64) -> Vec<Planet> {
    let mut rng = Rng::new(seed);
    let mut unit = || rng.unit() as f32;
    let count = 4 + (unit() * 4.0) as usize;
    let mut orbit = 0.36 + 0.1 * unit();
    (0..count)
        .map(|i| {
            let far = i as f32 / count as f32;
            // below a tenth of the orbit, neighbours can never touch
            let radius = (0.025 + (0.03 + 0.09 * far) * unit()).min(0.09 * orbit);
            let ring = (radius > 0.06 && unit() < 0.6)
                .then(|| Quat::from_euler(EulerRot::XYZ, 0.5 * unit() + 0.1, 0.0, 0.5 * unit()));
            let p = Planet { orbit, angle: TAU * unit(), radius, ring };
            orbit *= 1.24 + 0.16 * unit();
            p
        })
        .collect()
}

impl Spatial {
    pub fn new() -> Self {
        Spatial {
            object: Object::Earth,
            rotation: Quat::IDENTITY,
            position: Vec3::ZERO,
            scale: 1.0,
            spin: Vec3::ZERO,
            wire: false,
            grid: true,
            strokes: Vec::new(),
            seed: 7,
            time: 0.0,
            accumulator: 0.0,
            morph_left: 0.0,
        }
    }

    /// Shows an object facing the camera. The particles still have to be sent to the GPU.
    pub fn show(&mut self, object: Object, yaw: f32) {
        self.object = object;
        self.strokes = self.lines();
        // Africa and Europe first; the others at an angle that shows their shape
        let (turn, tilt) = match object {
            Object::Earth => (-15f32.to_radians(), 0.0),
            Object::System => (0.0, 0.35),
            _ => (0.4, 0.2),
        };
        self.rotation = Quat::from_rotation_y(yaw) * Quat::from_rotation_x(tilt) * Quat::from_rotation_y(turn);
        // a system is as large as its last orbit, so fit that
        let fit = match object {
            Object::System => 1.9 / planets(self.seed).last().map_or(1.9, |p| p.orbit.max(1.0)),
            _ => 1.0,
        };
        (self.position, self.scale, self.spin) = (Vec3::ZERO, fit, Vec3::ZERO);
        (self.time, self.accumulator, self.morph_left) = (0.0, 0.0, MORPH_TIME);
    }

    pub fn reseed(&mut self) {
        self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    }

    pub fn model(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(Vec3::splat(self.scale), self.rotation, self.position)
    }

    /// Particles at rest: `vel.x` is a turning rate about the y axis, `pad` is brightness, negative
    /// for cyan.
    pub fn particles(&self, n: u32, unix: f64) -> Vec<Particle> {
        let mut rng = Rng::new(0x9E37_79B9_7F4A_7C15);
        let put = |rng: &mut Rng, pos: Vec3, rate: f32, light: f32| Particle {
            pos,
            seed: rng.unit() as f32,
            vel: vec3(rate, 0.0, 0.0),
            pad: light,
        };
        match self.object {
            Object::Earth => {
                let (map, sun) = (land(), sun(unix));
                (0..n)
                    .map(|i| {
                        let dry = i % 5 != 0;
                        let p = loop {
                            let p = rng.direction().as_vec3();
                            if is_land(&map, p) == dry {
                                break p;
                            }
                        };
                        let day = 0.3 + 0.7 * ((p.dot(sun) + 0.1) / 0.3).clamp(0.0, 1.0);
                        put(&mut rng, p, 0.0, if dry { day } else { -0.8 * day })
                    })
                    .collect()
            }
            Object::System => {
                let all = planets(self.seed);
                let total: f32 = all.iter().map(|p| p.radius).sum();
                let belt = all[all.len() / 2].orbit * 1.13;
                (0..n)
                    .map(|_| {
                        let pick = rng.unit() as f32;
                        let on_ball = rng.direction().as_vec3();
                        if pick < 0.14 {
                            return put(&mut rng, on_ball * 0.15, 0.0, 1.3);
                        }
                        if pick < 0.24 {
                            let r = belt * (1.0 + 0.03 * rng.normal() as f32);
                            let a = TAU * rng.unit() as f32;
                            let y = 0.012 * rng.normal() as f32;
                            return put(&mut rng, vec3(r * a.sin(), y, r * a.cos()), orbit_rate(r), 0.35);
                        }
                        let mut left = (pick - 0.24) / 0.76 * total;
                        let p = all.iter().find(|p| {
                            left -= p.radius;
                            left <= 0.0
                        });
                        let p = p.unwrap_or(&all[all.len() - 1]);
                        let centre = vec3(p.angle.sin(), 0.0, p.angle.cos()) * p.orbit;
                        let (local, light) = match p.ring {
                            Some(tilt) if rng.unit() < 0.4 => {
                                let (r, a) = (p.radius * (1.5 + 0.8 * rng.unit() as f32), TAU * rng.unit() as f32);
                                (tilt * vec3(r * a.sin(), 0.0, r * a.cos()), -0.8)
                            }
                            _ => (on_ball * p.radius, 0.8),
                        };
                        put(&mut rng, centre + local, orbit_rate(p.orbit), light)
                    })
                    .collect()
            }
            Object::Klein | Object::Trefoil => {
                // Even coverage: accept a point in proportion to how much area du dv becomes there.
                let area = |u: f32, v: f32| {
                    let d = 1e-3;
                    let along = surface(self.object, u + d, v) - surface(self.object, u - d, v);
                    let around = surface(self.object, u, v + d) - surface(self.object, u, v - d);
                    along.cross(around).length()
                };
                let grid = (0..64 * 64).map(|i| ((i % 64) as f32 / 64.0, (i / 64) as f32 / 64.0));
                let most = grid.map(|(u, v)| area(u, v)).fold(0.0, f32::max) * 1.05;
                (0..n)
                    .map(|_| {
                        let (u, v) = loop {
                            let (u, v) = (rng.unit() as f32, rng.unit() as f32);
                            if rng.unit() as f32 * most < area(u, v) {
                                break (u, v);
                            }
                        };
                        // bands of cyan along the surface make its turns readable
                        let band = (u * 24.0).fract() < 0.18;
                        put(&mut rng, surface(self.object, u, v), 0.0, if band { -1.0 } else { 0.6 })
                    })
                    .collect()
            }
            Object::Icosahedron => {
                let (points, faces, edges) = icosahedron();
                (0..n)
                    .map(|i| {
                        if i % 3 == 0 {
                            let (a, b) = edges[(rng.unit() * edges.len() as f64) as usize];
                            let p = points[a].lerp(points[b], rng.unit() as f32);
                            return put(&mut rng, p + rng_offset(i), 0.0, -1.0);
                        }
                        let f = faces[(rng.unit() * faces.len() as f64) as usize].map(|i| points[i]);
                        let (mut a, mut b) = (rng.unit() as f32, rng.unit() as f32);
                        if a + b > 1.0 {
                            (a, b) = (1.0 - a, 1.0 - b);
                        }
                        put(&mut rng, f[0] + (f[1] - f[0]) * a + (f[2] - f[0]) * b, 0.0, 0.4)
                    })
                    .collect()
            }
        }
    }

    fn lines(&self) -> Vec<Stroke> {
        let mut out = Vec::new();
        let mut path = |points: &[Vec3], always| {
            out.extend(points.windows(2).map(|w| Stroke { a: w[0], b: w[1], always }));
        };
        let circle =
            |f: &dyn Fn(f32) -> Vec3, n: usize| -> Vec<Vec3> { (0..=n).map(|i| f(i as f32 / n as f32)).collect() };
        match self.object {
            Object::Earth => {
                for line in include_str!("../assets/coast.txt").lines().skip(1) {
                    let points: Vec<_> = line
                        .split(' ')
                        .map(|p| {
                            let (lon, lat) = p.split_once(',').expect("a pair");
                            globe(lon.parse().expect("a longitude"), lat.parse().expect("a latitude"))
                        })
                        .collect();
                    path(&points, true);
                }
                for i in 0..24 {
                    path(&circle(&|t| globe(i as f32 * 15.0, 180.0 * t - 90.0), 24), false);
                }
                for i in 1..12 {
                    path(&circle(&|t| globe(360.0 * t, i as f32 * 15.0 - 90.0), 72), false);
                }
            }
            Object::System => {
                for p in planets(self.seed) {
                    path(&circle(&|t| vec3((TAU * t).sin(), 0.0, (TAU * t).cos()) * p.orbit, 96), true);
                }
            }
            Object::Klein | Object::Trefoil => {
                for i in 0..48 {
                    path(&circle(&|t| surface(self.object, i as f32 / 48.0, t.min(0.9999)), 24), false);
                }
                for i in 0..12 {
                    path(&circle(&|t| surface(self.object, t.min(0.9999), i as f32 / 12.0), 144), false);
                }
            }
            Object::Icosahedron => {
                let (points, _, edges) = icosahedron();
                edges.iter().for_each(|&(a, b)| path(&[points[a], points[b]], true));
            }
        }
        out
    }

    /// Turns and heals the object. `wells` are the hands, in world space.
    pub fn advance(&mut self, dt: f64, held: bool, paused: bool, wells: &[Well; 2]) -> Vec<Step> {
        if !held && !paused {
            let t = dt as f32;
            self.rotation = Quat::from_scaled_axis(self.spin * t) * self.rotation * Quat::from_rotation_y(0.1 * t);
            self.rotation = self.rotation.normalize();
            self.spin *= (-t / 1.4).exp();
        }
        let base = Step { spring: SPRING, damping: DAMPING, time: self.time as f32, ..Default::default() };
        if self.morph_left > 0.0 {
            self.morph_left -= dt;
            let pull = if self.morph_left <= 0.0 { 1.0 } else { 1.0 - (-dt * 6.0).exp() as f32 };
            return vec![Step { morph: pull, ..base }];
        }
        if paused {
            return vec![];
        }
        let into = self.model().inverse();
        let local = wells.map(|w| Well { at: into.transform_point3(w.at), strength: w.strength * 2.5 });
        let list = World::hands(&local);
        self.accumulator = (self.accumulator + dt).min(H * MAX_STEPS as f64);
        let mut steps = Vec::new();
        while self.accumulator >= H && steps.len() < MAX_STEPS {
            self.accumulator -= H;
            self.time += H;
            steps.push(Step { dt: H as f32, time: self.time as f32, ..base }.with(&list));
        }
        steps
    }

    /// Where the line of sight through a screen point meets the object, in the object's own coordinates.
    pub fn pick(&self, view: &View, ndc: Vec2) -> Option<Vec3> {
        let into = self.model().inverse();
        let eye = into.transform_point3(view.eye());
        let ray = (into.transform_point3(view.unproject(ndc, false)) - eye).normalize();
        if !matches!(self.object, Object::Earth | Object::Icosahedron) {
            // no simple surface to hit, so take the depth of the middle
            let p = eye - ray * eye.length_squared() / eye.dot(ray);
            return (p.length() < self.object.radius() * 1.2).then_some(p);
        }
        let (b, c) = (eye.dot(ray), eye.length_squared() - 1.0);
        let root = b * b - c;
        (root >= 0.0 && -b - root.sqrt() > 0.0).then(|| eye + ray * (-b - root.sqrt()))
    }
}

/// A hair of thickness for the edges, without disturbing the random sequence of the faces.
fn rng_offset(i: u32) -> Vec3 {
    let mut rng = Rng::new(i as u64 * 2 + 1);
    rng.unit();
    rng.direction().as_vec3() * 0.006
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_map_is_the_right_way_round() {
        let map = land();
        let dry = |lat: f32, lon: f32| is_land(&map, globe(lon, lat));
        assert!(dry(52.0, 13.0) && dry(-25.0, 134.0) && dry(40.0, -100.0) && dry(-10.0, -55.0), "land");
        assert!(!dry(30.0, -45.0) && !dry(0.0, -150.0) && !dry(-30.0, 80.0), "sea");
        let share = map
            .chunks(LAND.0)
            .enumerate()
            .map(|(y, row)| {
                let width = (PI * (y as f32 + 0.5) / LAND.1 as f32).sin();
                width * row.iter().filter(|&&v| v > 0).count() as f32
            })
            .sum::<f32>()
            / (LAND.0 as f32 * LAND.1 as f32 * 2.0 / PI);
        assert!((0.28..0.32).contains(&share), "{share} of the globe is land");
        let (lat, lon) = lat_lon(globe(-73.0, 41.0));
        assert!((lat - 41.0).abs() < 0.01 && (lon + 73.0).abs() < 0.01);
    }

    #[test]
    fn the_sun_is_where_the_almanac_says() {
        // June solstice 2024 at noon UTC, and the March equinox 2024 at 18:00 UTC
        let (lat, lon) = lat_lon(sun(1_718_884_800.0));
        assert!((lat - 23.4).abs() < 1.0 && lon.abs() < 4.0, "{lat} {lon}");
        let (lat, lon) = lat_lon(sun(1_710_957_600.0));
        assert!(lat.abs() < 2.0 && (lon + 90.0).abs() < 4.0, "{lat} {lon}");
    }

    #[test]
    fn surfaces_close_up() {
        for i in 0..20 {
            let v = i as f32 / 20.0;
            let end = 1.0 - 1e-6;
            assert!(surface(Object::Trefoil, 0.0, v).distance(surface(Object::Trefoil, end, v)) < 1e-2);
            // the bottle comes back mirrored: that is what makes it one-sided
            let mirrored = (0.5 - v).rem_euclid(1.0);
            let gap = surface(Object::Klein, 0.0, v).distance(surface(Object::Klein, end, mirrored));
            assert!(gap < 1e-2, "{v}: {gap}");
        }
        let (points, faces, edges) = icosahedron();
        assert_eq!((points.len(), edges.len(), faces.len()), (12, 30, 20));
    }

    #[test]
    fn every_system_fits_and_keeps_its_planets_apart() {
        let mut s = Spatial::new();
        for _ in 0..200 {
            s.reseed();
            let all = planets(s.seed);
            assert!((4..=7).contains(&all.len()));
            assert!(all[all.len() - 1].orbit < 3.5);
            for w in all.windows(2) {
                assert!(w[1].orbit - w[1].radius > w[0].orbit + w[0].radius);
                assert!(orbit_rate(w[1].orbit) < orbit_rate(w[0].orbit));
            }
        }
    }

    #[test]
    fn pointing_reads_the_near_side_of_the_globe() {
        let mut s = Spatial::new();
        let view = View { yaw: 0.6, pitch: 0.0, distance: 4.6, aspect: 1.8 };
        s.show(Object::Earth, view.yaw);
        let (lat, lon) = lat_lon(s.pick(&view, Vec2::ZERO).unwrap());
        assert!(lat.abs() < 0.1 && (lon - 15.0).abs() < 0.1, "{lat} {lon}");
        assert!(s.pick(&view, Vec2::ONE).is_none());
        // beside the unit sphere but on the outer planets, also after moving and turning it
        s.show(Object::System, view.yaw);
        s.position = vec3(0.3, 0.2, -0.4);
        let beside = view.matrix().project_point3(s.position + view.axes()[0] * 1.5).truncate();
        let p = s.model().transform_point3(s.pick(&view, beside).expect("on the system"));
        // the plane faces the eye, not the axis of the view, hence the tolerance
        assert!(p.distance(s.position + view.axes()[0] * 1.5) < 0.2, "{p}");
    }
}
