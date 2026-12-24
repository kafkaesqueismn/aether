//! One frame of AETHER: hands to interaction, interaction to physics, physics to pixels.
//! The window, the screenshots and the benchmark all go through `Core::frame`.
use crate::gesture::{Event, Gestures, Hand, Mode, Pose};
use crate::gpu::{self, Camera, Gpu, Line, Post, Scene};
use crate::spatial::{Object, Spatial};
use crate::tracker::{COLOUR, FACES, Found, Frame, Landmarks, MIRRORED, MOTION, Motion, OBJECTS, Object as Seen};
use crate::world::{HALF_FOV_TAN, Preset, View, Well, World};
use egui_wgpu::wgpu;
use glam::{Quat, Vec2, Vec3, Vec4, vec2, vec4};
use std::f32::consts::TAU;

pub const MIN_PARTICLES: u32 = 1 << 15;
pub const MAX_PARTICLES: u32 = 1 << 21;
const SILVER: Vec4 = vec4(1.2, 1.36, 1.5, 1.0);
const CYAN: Vec4 = vec4(0.3, 1.9, 2.4, 1.0);

/// Fits the camera picture to the frame, and hands with it, so both always line up.
#[derive(Clone, Copy, Debug)]
pub struct Calibration {
    pub reach: f32,
    pub offset: Vec2,
}

pub struct Options {
    pub backdrop: bool,
    pub greyscale: bool,
    /// The camera already mirrors its picture, which swaps left and right hands.
    pub mirrored: bool,
    pub vectors: bool,
    pub hud: bool,
    pub showcase: bool,
    pub portrait: bool,
    pub panel: bool,
    pub trail: f32,
    pub bloom: f32,
    pub strength: f32,
    pub auto_quality: bool,
    pub skeleton: bool,
    pub mesh: bool,
    pub objects: bool,
    pub motion: bool,
    pub edges: bool,
    pub coordinates: bool,
    /// Confidence an object needs before it is shown.
    pub sure: f32,
}

#[derive(Default)]
pub struct Stats {
    pub frame_ms: f32,
    pub infer_ms: f32,
    /// Faces, objects, motion.
    pub extra_ms: [f32; 3],
    pub camera_fps: f32,
    pub latency_ms: f32,
    pub cpu: i32,
    pub gpu: i32,
    /// Empty while pictures arrive.
    pub camera: String,
    /// Whether the camera process runs at all, for the light.
    pub camera_on: bool,
    pub note: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Physics,
    Vision,
    Spatial,
}

/// What the optional detectors last reported, gliding between reports. Gone after `FORGET` seconds.
#[derive(Default)]
pub struct Sight {
    pub faces: Vec<Vec<Vec3>>,
    pub objects: Vec<Seen>,
    pub motion: Motion,
    targets: (Vec<Vec<Vec3>>, Vec<Seen>),
    heard: [f64; 3],
    suspects: Vec<Suspect>,
}

/// An object that has to be seen repeatedly before it counts.
struct Suspect {
    object: Seen,
    hits: u32,
    misses: u32,
    /// Sum of its scores, so a long-standing name is not swapped for a passing one.
    trust: f32,
}

/// Detections in a row before an object is shown (about 0.2 s), and misses before it goes.
const HITS: u32 = 3;
const MISSES: u32 = 3;

const FORGET: f64 = 1.0;

pub struct Core {
    pub gpu: Gpu,
    pub world: World,
    pub gestures: Gestures,
    pub view: View,
    pub calibration: Calibration,
    pub options: Options,
    pub stats: Stats,
    pub ctx: egui::Context,
    ui: egui_wgpu::Renderer,
    picture_aspect: f32,
    shown: [Option<Landmarks>; 2],
    pub stage: Stage,
    pub spatial: Spatial,
    /// How far the picture has turned from free particles into an object, 0..1.
    solid: f32,
    /// Seconds left of moving the camera to `rest` (distance, pitch) after a change of scene.
    settle: f32,
    rest: (f32, f32),
    /// Whether the grabbing hand took the object or the empty space around it.
    pub on_object: bool,
    /// Middle and difference of two pinching hands last frame.
    pair: Option<(Vec2, Vec2)>,
    /// 0 in physics, 1 in vision, in between while changing over.
    blend: f32,
    pub sight: Sight,
    mesh: Vec<(usize, usize)>,
    /// Focus point and roll of the grabbing hand last frame.
    drag: Option<(Vec2, f32)>,
    /// Which hand that is.
    holder: Option<bool>,
    zoom_from: Option<f32>,
    last_hands: f64,
    start: f64,
    slow: f32,
    /// The particle count asked for, whatever `auto_quality` made of it.
    pub chosen: u32,
}

/// Size of the interface for a picture this high.
pub fn zoom(height: u32) -> f32 {
    (height as f32 / 1080.0).clamp(0.5, 3.0)
}

/// The nine-by-sixteen or full rectangle inside a window.
pub fn composition(size: (u32, u32), portrait: bool) -> [u32; 4] {
    let (w, h) = size;
    if !portrait || w * 16 <= h * 9 {
        return [0, 0, w, h];
    }
    let narrow = (h * 9 / 16).max(1);
    [(w - narrow) / 2, 0, narrow, h]
}

impl Core {
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        output: wgpu::TextureFormat,
        particles: u32,
        now: f64,
    ) -> Self {
        let preset = Preset::Orbit;
        let (distance, pitch) = preset.view();
        let ui = egui_wgpu::Renderer::new(&device, output, Default::default());
        let ctx = egui::Context::default();
        crate::hud::style(&ctx);
        Core {
            gpu: Gpu::new(device, queue, output, &preset.particles(particles)),
            world: World::new(preset),
            gestures: Gestures::default(),
            view: View { yaw: 0.4, pitch, distance, aspect: 1.0 },
            calibration: Calibration { reach: 1.0, offset: Vec2::ZERO },
            options: Options {
                backdrop: true,
                greyscale: true,
                mirrored: false,
                vectors: false,
                hud: true,
                showcase: false,
                portrait: false,
                panel: false,
                trail: 0.16,
                bloom: 0.55,
                strength: 1.0,
                auto_quality: true,
                skeleton: true,
                mesh: true,
                objects: true,
                motion: true,
                edges: true,
                coordinates: true,
                sure: 0.7,
            },
            stats: Stats { cpu: -1, gpu: -1, ..Default::default() },
            ctx,
            ui,
            picture_aspect: 16.0 / 9.0,
            shown: [None, None],
            stage: Stage::Physics,
            spatial: Spatial::new(),
            solid: 0.0,
            settle: 0.0,
            rest: (distance, pitch),
            on_object: false,
            pair: None,
            blend: 0.0,
            sight: Sight::default(),
            mesh: face_edges(),
            drag: None,
            holder: None,
            zoom_from: None,
            last_hands: now,
            start: now,
            slow: 0.0,
            chosen: particles,
        }
    }

    /// Which optional detectors the camera process should run, and whether to send colour.
    pub fn wanted(&self) -> u8 {
        let o = &self.options;
        let on = |bit, wanted| if self.vision() && wanted { bit } else { 0 };
        let look = if o.greyscale { 0 } else { COLOUR } | if o.mirrored { MIRRORED } else { 0 };
        on(FACES, o.mesh) | on(OBJECTS, o.objects) | on(MOTION, o.motion) | look
    }

    pub fn vision(&self) -> bool {
        self.stage == Stage::Vision
    }

    /// Changes mode, keeping the scene each mode was in.
    pub fn turn(&mut self, by: i32) {
        match (self.stage as i32 + by).rem_euclid(3) {
            0 => self.set_preset(self.world.preset),
            1 => self.stage = Stage::Vision,
            _ => self.set_object(self.spatial.object),
        }
    }

    /// Changes scene within the mode.
    pub fn step_scene(&mut self, by: i32) {
        let next = |i: usize, n: usize| (i as i32 + by).rem_euclid(n as i32) as usize;
        match self.stage {
            Stage::Physics => self.set_preset(Preset::ALL[next(self.world.preset as usize, Preset::ALL.len())]),
            Stage::Spatial => self.set_object(Object::ALL[next(self.spatial.object as usize, Object::ALL.len())]),
            Stage::Vision => {}
        }
    }

    pub fn pick_scene(&mut self, i: usize) {
        match self.stage {
            Stage::Physics => Preset::ALL.get(i).into_iter().for_each(|&p| self.set_preset(p)),
            Stage::Spatial => Object::ALL.get(i).into_iter().for_each(|&o| self.set_object(o)),
            Stage::Vision => {}
        }
    }

    pub fn set_object(&mut self, object: Object) {
        self.stage = Stage::Spatial;
        self.spatial.show(object, self.view.yaw);
        self.load(self.gpu.count);
        (self.settle, self.rest) = (1.2, (4.6, 0.22));
    }

    pub fn reset(&mut self) {
        match self.stage {
            Stage::Physics => self.world.restart(self.world.preset),
            Stage::Vision => {}
            Stage::Spatial => {
                if self.spatial.object == Object::System {
                    self.spatial.reseed();
                }
                self.set_object(self.spatial.object);
            }
        }
    }

    /// Sends the current scene's particles to the GPU.
    fn load(&mut self, n: u32) {
        let home = match self.stage {
            Stage::Spatial => {
                let since = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
                self.spatial.particles(n, since.expect("clock is after 1970").as_secs_f64())
            }
            _ => self.world.preset.particles(n),
        };
        self.gpu.set_home(&home);
    }

    pub fn notice(&mut self, now: f64, ms: f32, found: Found) {
        let s = &mut self.sight;
        let i = match found {
            Found::Faces(f) => {
                s.targets.0 = f;
                0
            }
            Found::Objects(o) => {
                let hands: Vec<_> = self.gestures.hands.iter().map(|h| bounds(&h.points)).collect();
                s.confirm(o, &hands, self.options.sure);
                1
            }
            Found::Motion(m) => {
                s.motion = m;
                2
            }
        };
        s.heard[i] = now;
        self.stats.extra_ms[i] = ms;
    }

    pub fn set_preset(&mut self, preset: Preset) {
        self.stage = Stage::Physics;
        self.world.restart(preset);
        self.load(self.gpu.count);
        (self.settle, self.rest) = (1.2, preset.view());
    }

    pub fn set_particles(&mut self, n: u32) {
        let n = n.clamp(MIN_PARTICLES, MAX_PARTICLES);
        self.chosen = n;
        if n != self.gpu.count {
            self.load(n);
            match self.stage {
                Stage::Spatial => self.spatial.show(self.spatial.object, self.view.yaw),
                _ => self.world.restart(self.world.preset),
            }
        }
    }

    fn cover(&self) -> Vec2 {
        let (picture, view) = (self.picture_aspect, self.view.aspect);
        vec2((picture / view).max(1.0), (view / picture).max(1.0)) * self.calibration.reach
    }

    /// Picture coordinates (0..1, y down) to screen (-1..1, y up).
    pub fn to_screen(&self, p: Vec2) -> Vec2 {
        vec2(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0) * self.cover() + self.calibration.offset
    }

    pub fn to_picture(&self, ndc: Vec2) -> Vec2 {
        let p = (ndc - self.calibration.offset) / self.cover();
        vec2(p.x + 1.0, 1.0 - p.y) / 2.0
    }

    /// Takes a new camera frame, or synthetic hands with an empty picture.
    pub fn see(&mut self, now: f64, frame: &Frame) {
        if !frame.pixels.is_empty() {
            self.gpu.set_picture(frame.size, &frame.pixels);
            self.picture_aspect = frame.size.0 as f32 / frame.size.1 as f32;
            self.gestures.aspect = self.picture_aspect;
            self.stats.infer_ms = frame.infer_ms;
            self.stats.camera_fps = frame.camera_fps;
            self.stats.latency_ms = ((now - frame.captured) * 1000.0) as f32;
        }
        self.last_hands = now;
        match self.gestures.update(frame.captured, &frame.hands) {
            Some(Event::Reset) => self.reset(),
            // vision has one scene, so there it changes the look
            Some(Event::Flick) if self.vision() => self.options.greyscale ^= true,
            Some(Event::Flick) => self.step_scene(1),
            Some(Event::Swipe(by)) => self.turn(by),
            None => {}
        }
    }

    /// Advances and draws one frame. `input` is what egui needs from the window.
    pub fn frame(
        &mut self,
        now: f64,
        dt: f64,
        size: (u32, u32),
        output: &wgpu::TextureView,
        input: egui::RawInput,
    ) -> egui::PlatformOutput {
        let at = composition(size, self.options.portrait);
        self.view.aspect = at[2] as f32 / at[3].max(1) as f32;
        self.stats.frame_ms += (dt as f32 * 1000.0 - self.stats.frame_ms) * 0.05;
        if now - self.last_hands > 0.25 {
            self.gestures.update(now, &[]);
        }
        self.keep_pace(dt as f32);
        self.interact(dt as f32);
        self.blend += (self.vision() as u8 as f32 - self.blend) * (1.0 - (-dt as f32 / 0.18).exp());
        self.sight.glide(now, dt as f32, self.wanted());
        self.solid += ((self.stage == Stage::Spatial) as u8 as f32 - self.solid) * (1.0 - (-dt as f32 / 0.3).exp());
        if self.settle > 0.0 {
            self.settle -= dt as f32;
            let ease = 1.0 - (-dt as f32 / 0.25).exp();
            self.view.distance += (self.rest.0 - self.view.distance) * ease;
            self.view.pitch += (self.rest.1 - self.view.pitch) * ease;
        }
        let steps = match self.stage {
            Stage::Physics => self.world.advance(dt),
            Stage::Vision => vec![],
            Stage::Spatial => {
                self.world.follow_hands(dt);
                let held = self.pair.is_some() || self.drag.is_some() && self.on_object;
                self.spatial.advance(dt, held, self.world.paused, &self.world.wells)
            }
        };
        let lines = self.lines();

        self.ctx.set_zoom_factor(zoom(at[3]));
        let mut full = self.ctx.clone().run_ui(input, |ui| crate::hud::draw(self, ui.ctx(), at));

        let show = self.options.showcase;
        let tau = self.options.trail * if show { 1.8 } else { 1.0 };
        let decay = (-dt as f32 / tau.max(1e-3)).exp();
        let scale = at[3] as f32 / 1440.0;
        // Total light stays the same whatever the particle count, trail length and resolution,
        // less in a tall frame, where the scene is drawn smaller.
        let crowd = (262_144.0 / self.gpu.count as f32).powf(0.85) * (self.view.aspect / 1.25).min(1.0).powf(1.4);
        let cover = self.cover();
        let o = self.calibration.offset;
        let spatial = self.stage == Stage::Spatial;
        // planets pack the same light into little area; a wireframe keeps only a hint of surface
        let object = match self.spatial.object {
            Object::System => 0.032,
            _ if self.spatial.wire => 0.03,
            _ => 0.13,
        };
        let scene = Scene {
            steps: &steps,
            camera: Camera {
                matrix: if spatial { self.view.matrix() * self.spatial.model() } else { self.view.matrix() },
                viewport: vec2(at[2] as f32, at[3] as f32),
                lead: if spatial { 0.0 } else { self.world.lead() as f32 },
                streak: if self.world.paused || self.world.morphing() { 0.0 } else { dt.min(0.034) as f32 * 1.1 },
                radius: (1.25 * scale).max(0.8),
                gain: (0.17 + (object - 0.17) * self.solid) * (1.0 - self.blend) * crowd * (1.0 - decay) / 0.1,
                speed: if self.world.preset == Preset::FigureEight { 1.9 } else { 1.65 },
                distance: if spatial {
                    self.view.eye().distance(self.spatial.position)
                } else {
                    self.view.eye().length()
                },
                solid: self.solid,
                size: self.object_size(),
                pad: [0.0; 2],
            },
            post: Post {
                picture: vec4(
                    1.0 / cover.x,
                    1.0 / cover.y,
                    (1.0 - (1.0 + o.x) / cover.x) / 2.0,
                    (1.0 - (1.0 - o.y) / cover.y) / 2.0,
                ),
                bloom: self.options.bloom * if show { 1.5 } else { 1.0 },
                backdrop: if self.options.backdrop && self.stats.camera.is_empty() {
                    0.16 + 0.5 * self.blend
                } else {
                    0.0
                },
                time: ((now - self.start) % 60.0) as f32,
                colour: 0.0, // set by the renderer to match the picture it has
                pad: [0.0; 3],
                edges: if self.options.edges { self.blend } else { 0.0 },
            },
            particles: self.blend < 0.99,
            lines: &lines,
            decay,
        };
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        self.gpu.render(&mut encoder, output, at, &scene);

        let screen =
            egui_wgpu::ScreenDescriptor { size_in_pixels: [size.0, size.1], pixels_per_point: full.pixels_per_point };
        let (device, queue) = (&self.gpu.device, &self.gpu.queue);
        for (id, deltas) in &full.textures_delta.set {
            deltas.iter().for_each(|d| self.ui.update_texture(device, queue, *id, d));
        }
        let shapes = self.ctx.tessellate(full.shapes, full.pixels_per_point);
        let extra = self.ui.update_buffers(device, queue, &mut encoder, &shapes, &screen);
        self.ui.render(&mut gpu::begin(&mut encoder, output, wgpu::LoadOp::Load), &shapes, &screen);
        queue.submit(extra.into_iter().chain([encoder.finish()]));
        for id in &full.textures_delta.free {
            self.ui.free_texture(id);
        }
        full.textures_delta.clear(); // applied above; egui panics if it is dropped unhandled
        full.platform_output
    }

    /// Halves the particle count after three seconds below 45 fps.
    fn keep_pace(&mut self, dt: f32) {
        // long gaps are a hidden window, not a slow GPU
        self.slow = if (1.0 / 45.0..0.2).contains(&dt) { self.slow + dt } else { (self.slow - dt).max(0.0) };
        if self.options.auto_quality && self.slow > 3.0 {
            self.slow = 0.0;
            let chosen = self.chosen;
            self.set_particles(self.gpu.count / 2);
            self.chosen = chosen;
        }
    }

    fn interact(&mut self, dt: f32) {
        let spatial = self.stage == Stage::Spatial;
        let flat = !spatial && self.world.preset.flat();
        for (side, shown) in self.shown.iter_mut().enumerate() {
            let hand = self.gestures.hand(side == 1);
            *shown = match (hand, *shown) {
                (Some(h), Some(mut p)) => {
                    // the camera runs slower than the display, so glide between its frames
                    let ease = 1.0 - (-dt / 0.022).exp();
                    p.iter_mut().zip(&h.points).for_each(|(p, q)| *p = p.lerp(*q, ease));
                    Some(p)
                }
                (Some(h), None) => Some(h.points),
                (None, _) => None,
            };
        }
        if self.vision() {
            self.world.wanted.iter_mut().for_each(|w| w.strength = 0.0);
            self.world.wells = self.world.wanted;
            self.world.release();
            (self.drag, self.zoom_from, self.pair) = (None, None, None);
            return;
        }
        let mode = self.gestures.mode;
        let holder = if let Mode::Grab { right } = mode { Some(right) } else { None };
        if holder != self.holder {
            // the other hand starts its own grab instead of inheriting this one
            self.world.release();
            (self.drag, self.holder) = (None, holder);
        }
        let mut wanted = [Well::default(); 2];
        for (side, well) in wanted.iter_mut().enumerate() {
            let Some((hand, focus)) = self.shown_hand(side == 1) else { continue };
            let busy = match mode {
                Mode::Free => false,
                Mode::Grab { right } => right == hand.right,
                Mode::Scale(_) | Mode::Reset(_) => true,
            };
            let mu = match hand.pose {
                Pose::Fist => 0.9,
                Pose::Palm => -0.6,
                _ => 0.0,
            };
            // on an object, a hand works on the side it can see
            let touch = if spatial { self.spatial.pick(&self.view, focus) } else { None };
            well.at = match touch {
                Some(p) => self.spatial.model().transform_point3(p),
                None => self.view.unproject(focus, flat),
            };
            well.strength = if busy { 0.0 } else { mu * self.options.strength };
        }
        for (side, well) in wanted.iter_mut().enumerate() {
            if self.shown[side].is_none() {
                well.at = self.world.wells[side].at; // fade out where the hand was last seen
            }
        }
        self.world.wanted = wanted;
        if spatial {
            self.world.release();
            return self.hold(dt);
        }
        self.pair = None;

        let grabbing = match mode {
            Mode::Grab { right } => self.shown_hand(right).map(|(h, focus)| (focus, h.roll, h.visible)),
            _ => None,
        };
        if let Some((focus, roll, visible)) = grabbing {
            let point = self.view.unproject(focus, flat);
            match self.drag {
                None => {
                    self.world.grabbed = self.body_near(focus);
                    self.world.hand_velocity = glam::Vec3::ZERO;
                }
                Some((before, roll_before)) if self.world.grabbed.is_none() => {
                    // nothing under the fingers: turn the view, by dragging or with the wrist
                    let turn = (roll - roll_before + TAU / 2.0).rem_euclid(TAU) - TAU / 2.0;
                    self.settle = 0.0;
                    self.view.yaw -= (focus.x - before.x) * self.view.aspect * 1.2 + turn * 0.8;
                    self.view.pitch = (self.view.pitch - (focus.y - before.y) * 1.2).clamp(0.15, 1.5);
                }
                // a hand lost in mid-throw keeps the speed it had
                Some(_) if !visible => {}
                Some(_) => {
                    let v = (point - self.world.hand) / dt.max(1e-3);
                    self.world.hand_velocity = self.world.hand_velocity.lerp(v, 1.0 - (-dt / 0.06).exp());
                }
            }
            self.world.hand = point;
            self.drag = Some((focus, roll));
        } else {
            self.world.release();
            self.drag = None;
            if !self.world.paused {
                self.view.yaw += dt * 0.035;
            }
        }
        if let Mode::Scale(s) = mode {
            let from = *self.zoom_from.get_or_insert(self.view.distance);
            self.view.distance = (from / s).clamp(1.2, 14.0);
        } else {
            self.zoom_from = None;
        }
    }

    /// Radius of the object in the scene, for its shading.
    fn object_size(&self) -> f32 {
        self.spatial.object.radius() * self.spatial.scale
    }

    /// Spatial mode: one pinch spins the object or, beside it, the view. Two pinches carry, turn
    /// and scale it, as two fingers do on a touch screen.
    fn hold(&mut self, dt: f32) {
        self.zoom_from = None;
        let wide = vec2(self.view.aspect, 1.0);
        let [right, up, forward] = self.view.axes();
        let s = &self.spatial;
        let radius = self.object_size() / (self.view.eye().distance(s.position) * HALF_FOV_TAN);
        let turn_between = |a: f32, b: f32| (b - a + TAU / 2.0).rem_euclid(TAU) - TAU / 2.0;
        match self.gestures.mode {
            Mode::Scale(_) => {
                self.drag = None;
                let (Some((_, a)), Some((_, b))) = (self.shown_hand(false), self.shown_hand(true)) else { return };
                let (middle, apart) = ((a + b) / 2.0, (b - a) * wide);
                if let Some((middle_before, before)) = self.pair {
                    let bigger = apart.length().max(0.02) / before.length().max(0.02);
                    let moved = self.view.unproject(middle, false) - self.view.unproject(middle_before, false);
                    let turned = turn_between(before.to_angle(), apart.to_angle());
                    let s = &mut self.spatial;
                    s.scale = (s.scale * bigger).clamp(0.25, 4.0);
                    s.position = (s.position + moved).clamp_length_max(3.0);
                    s.rotation = Quat::from_axis_angle(-forward, turned) * s.rotation;
                    s.spin = Vec3::ZERO;
                }
                self.pair = Some((middle, apart));
            }
            Mode::Grab { right: side } => {
                self.pair = None;
                let Some((hand, focus)) = self.shown_hand(side) else { return };
                match self.drag {
                    None => {
                        let gap = ((focus - self.project(self.spatial.position)) * wide).length();
                        self.on_object = gap < (radius * 1.25).max(0.15);
                        self.spatial.spin *= if self.on_object { 0.0 } else { 1.0 };
                    }
                    // a hand lost in mid-throw keeps the spin it had
                    Some(_) if !hand.visible => return,
                    Some((before, roll_before)) => {
                        let d = (focus - before) * wide;
                        let roll = turn_between(roll_before, hand.roll);
                        if self.on_object {
                            // the point under the fingers follows them; the wrist turns it like a dial
                            let turn = (up * d.x - right * d.y) / radius.max(0.2) + forward * roll;
                            let s = &mut self.spatial;
                            s.rotation = Quat::from_scaled_axis(turn) * s.rotation;
                            let speed = (turn / dt.max(1e-3)).clamp_length_max(8.0);
                            s.spin = s.spin.lerp(speed, 1.0 - (-dt / 0.06).exp());
                        } else {
                            self.settle = 0.0;
                            self.view.yaw -= d.x * 1.2;
                            self.view.pitch = (self.view.pitch - d.y * 1.2).clamp(-1.4, 1.4);
                        }
                    }
                }
                self.drag = Some((focus, hand.roll));
            }
            _ => (self.drag, self.pair) = (None, None),
        }
    }

    /// The object's own lines, a floor grid and the object's axes.
    fn spatial_lines(&self, add: &mut dyn FnMut(Vec2, Vec2, Vec4, f32)) {
        let s = &self.spatial;
        let camera = self.view.matrix();
        let mut draw = |m: &glam::Mat4, a: Vec3, b: Vec3, width: f32, color: &dyn Fn(f32) -> Vec4| {
            let (a, b) = (*m * a.extend(1.0), *m * b.extend(1.0));
            if a.w > 0.1 && b.w > 0.1 {
                add(a.truncate().truncate() / a.w, b.truncate().truncate() / b.w, color((a.w + b.w) / 2.0), width);
            }
        };
        let shown = self.solid;
        if s.grid {
            let floor = -1.55;
            for i in -10..=10 {
                for k in -10..10 {
                    let (x, z0, z1) = (i as f32 * 0.4, k as f32 * 0.4, (k + 1) as f32 * 0.4);
                    let far = vec2(x, (z0 + z1) / 2.0).length() / 4.0;
                    let color = SILVER * 0.11 * (1.0 - far * far).max(0.0) * shown;
                    if color.w > 0.002 {
                        draw(&camera, Vec3::new(x, floor, z0), Vec3::new(x, floor, z1), 0.8, &|_| color);
                        draw(&camera, Vec3::new(z0, floor, x), Vec3::new(z1, floor, x), 0.8, &|_| color);
                    }
                }
            }
        }
        let model = camera * s.model();
        let (middle, size) = (self.view.eye().distance(s.position), self.object_size());
        let depth = |w: f32| {
            let t = ((middle + size - w) / (1.6 * size)).clamp(0.0, 1.0);
            0.10 + 0.90 * t * t * (3.0 - 2.0 * t)
        };
        if s.grid {
            for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
                draw(&model, axis * -1.4, axis * 1.4, 0.8, &|_| SILVER * 0.12 * shown);
                draw(&model, axis * 1.34, axis * 1.4, 2.6, &|_| CYAN * 0.6 * shown);
            }
        }
        for line in s.strokes.iter().filter(|l| l.always || s.wire) {
            let tint = match (line.always, s.object) {
                (true, Object::System) => SILVER * 0.16,
                (true, _) => CYAN * 0.42,
                (false, Object::Earth) => SILVER * 0.16,
                (false, _) => SILVER.lerp(CYAN, 0.5) * 0.25,
            };
            draw(&model, line.a, line.b, 1.0, &|w| tint * depth(w) * shown);
        }
    }

    /// A visible hand and its focus on the screen, smoothed.
    pub fn shown_hand(&self, right: bool) -> Option<(Hand, Vec2)> {
        let mut h = self.gestures.hand(right)?.clone();
        h.points = self.shown[right as usize]?;
        let focus = self.to_screen(h.focus());
        Some((h, focus))
    }

    pub fn project(&self, p: glam::Vec3) -> Vec2 {
        self.view.matrix().project_point3(p).truncate()
    }

    fn body_near(&self, focus: Vec2) -> Option<usize> {
        let wide = vec2(self.view.aspect, 1.0);
        (0..self.world.bodies.len())
            .map(|i| (i, ((self.project(self.world.body(i)) - focus) * wide).length()))
            .filter(|c| c.1 < 0.16)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|c| c.0)
    }

    fn lines(&self) -> Vec<Line> {
        const BONES: [(usize, usize); 21] = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (0, 5),
            (5, 6),
            (6, 7),
            (7, 8),
            (5, 9),
            (9, 10),
            (10, 11),
            (11, 12),
            (9, 13),
            (13, 14),
            (14, 15),
            (15, 16),
            (13, 17),
            (17, 18),
            (18, 19),
            (19, 20),
            (0, 17),
        ];
        let wide = vec2(1.0 / self.view.aspect, 1.0);
        let px = (self.gpu_scale()).max(0.7);
        let mut out = Vec::new();
        let mut add = |a, b, color: Vec4, width: f32| out.push(Line { a, b, color, width: width * px, pad: [0.0; 3] });
        let ring = |add: &mut dyn FnMut(Vec2, Vec2, Vec4, f32), c: Vec2, r: f32, part: f32, color, width| {
            let n = 64;
            let at = |i: usize| c + Vec2::from_angle(TAU * (0.25 - part * i as f32 / n as f32)) * r * wide;
            (0..n).for_each(|i| add(at(i), at(i + 1), color, width));
        };

        if self.vision() {
            self.vision_lines(&mut add);
        }
        if self.stage == Stage::Spatial {
            self.spatial_lines(&mut add);
        }
        if self.options.vectors && self.stage == Stage::Physics {
            let (nx, ny) = ((22.0 * self.view.aspect.sqrt()) as i32, 15);
            for (ix, iy) in (0..nx).flat_map(|x| (0..ny).map(move |y| (x, y))) {
                let p = vec2((ix as f32 + 0.5) / nx as f32, (iy as f32 + 0.5) / ny as f32) * 2.0 - 1.0;
                let x = self.view.unproject(p, self.world.preset.flat());
                let a = self.world.field(x);
                let size = a.length();
                // direction on screen from a small step; length by the logarithm of the strength
                let d = (self.project(x + a / size.max(1e-6) * 0.01) - p) / wide;
                let long = 0.012 + 0.018 * (1.0 + 4.0 * size).log2().min(3.0);
                let tip = p + d.normalize_or_zero() * long * wide;
                let glow = (0.10 + 0.10 * size).min(0.6);
                add(p, tip, SILVER.lerp(CYAN, (size * 0.4).min(1.0)).truncate().extend(glow), 1.0);
                add(tip - (tip - p) * 0.12, tip, CYAN.truncate().extend(glow * 2.0), 2.0);
            }
        }
        for i in 0..if self.stage != Stage::Physics { 0 } else { self.world.bodies.len() } {
            let c = self.project(self.world.body(i));
            let held = self.world.grabbed == Some(i);
            let r = 0.018 + 0.022 * (self.world.bodies.mu[i] as f32).cbrt() + if held { 0.012 } else { 0.0 };
            let color = if held { CYAN * 1.6 } else { SILVER * 0.9 };
            ring(&mut add, c, r, 1.0, color, 1.2);
            for k in 0..4 {
                let d = Vec2::from_angle(TAU / 4.0 * k as f32) * wide;
                add(c + d * r * 1.25, c + d * r * 1.7, color, 1.0);
            }
        }
        for right in [false, true] {
            if self.vision() && !self.options.skeleton {
                break;
            }
            let Some((hand, focus)) = self.shown_hand(right) else { continue };
            let active = hand.pose != Pose::None;
            let color = if active { SILVER.lerp(CYAN, 0.75) } else { SILVER * 0.6 };
            let p = hand.points.map(|p| self.to_screen(p.truncate()));
            for (a, b) in BONES {
                add(p[a], p[b], color * 0.75, 1.3);
            }
            for (i, &joint) in p.iter().enumerate() {
                let s = if i % 4 == 0 && i > 0 { 0.006 } else { 0.0035 };
                add(joint - vec2(s, 0.0) * wide, joint + vec2(s, 0.0) * wide, color * 1.6, s * 2.0 * 720.0);
            }
            let pull = self.world.wells[right as usize].strength;
            if pull.abs() > 0.05 {
                for k in 0..3 {
                    // rings run inwards for a pull and outwards for a push
                    let phase = (self.clock() * 0.9 * -pull.signum() + k as f32 / 3.0).rem_euclid(1.0);
                    let fade = (phase * TAU / 2.0).sin() * pull.abs().min(1.0) * 0.55;
                    ring(&mut add, focus, 0.05 + 0.15 * phase, 1.0, CYAN * fade, 1.1);
                }
            } else if hand.pose == Pose::Point || hand.pose == Pose::Pinch {
                ring(&mut add, focus, 0.022, 1.0, CYAN, 1.4);
            }
        }
        if self.vision() {
            return out;
        }
        if let (Mode::Reset(p), Some((_, a)), Some((_, b))) =
            (self.gestures.mode, self.shown_hand(false), self.shown_hand(true))
        {
            let c = (a + b) / 2.0;
            ring(&mut add, c, 0.09, 1.0, SILVER * 0.2, 1.0);
            ring(&mut add, c, 0.09, p, CYAN * 1.3, 2.5);
        }
        if let (Mode::Scale(_), Some((_, a)), Some((_, b))) =
            (self.gestures.mode, self.shown_hand(false), self.shown_hand(true))
        {
            add(a, b, CYAN * 0.8, 1.3);
        }
        out
    }

    /// The object under a pointing finger: the smallest box that contains the fingertip.
    pub fn pointed(&self) -> Option<usize> {
        let tip = [false, true].into_iter().filter_map(|r| self.shown_hand(r)).find(|h| h.0.pose == Pose::Point)?;
        let p = self.to_picture(tip.1);
        let area = |o: &Seen| (o.max - o.min).element_product();
        (0..self.sight.objects.len())
            .filter(|&i| {
                let o = &self.sight.objects[i];
                p.cmpge(o.min).all() && p.cmple(o.max).all()
            })
            .min_by(|&a, &b| area(&self.sight.objects[a]).total_cmp(&area(&self.sight.objects[b])))
    }

    /// A wireframe that fades with depth, so it sits on the face instead of outlining it, and with
    /// even light: lines are dimmer where the mesh is dense, or the nose and eyes would glare.
    /// A soft band of light travels down it.
    fn face_lines(&self, face: &[Vec3], add: &mut dyn FnMut(Vec2, Vec2, Vec4, f32)) {
        const IRISES: [usize; 2] = [468, 473];
        let skin = &face[..IRISES[0]];
        let span =
            |v: fn(&Vec3) -> f32| skin.iter().map(v).fold((f32::MAX, f32::MIN), |(a, b), x| (a.min(x), b.max(x)));
        let ((near, far), (top, bottom)) = (span(|p| p.z), span(|p| p.y));
        let band = (self.clock() / 4.0).fract() * 1.6 - 0.3;
        let light = |p: Vec3| {
            let depth = 1.0 - (p.z - near) / (far - near).max(1e-6);
            let t = ((depth - 0.05) / 0.45).clamp(0.0, 1.0);
            let shade = t * t * (3.0 - 2.0 * t);
            let height = (p.y - top) / (bottom - top).max(1e-6);
            let glow = (-((height - band) / 0.09).powi(2)).exp();
            (SILVER * 0.42).lerp(CYAN * 0.8, glow) * shade
        };
        let at = |p: Vec3| self.to_screen(p.truncate());
        for &(a, b) in &self.mesh {
            let long = face[a].distance(face[b]) / (bottom - top).max(1e-6);
            let color = light((face[a] + face[b]) / 2.0) * (long / 0.075).clamp(0.12, 1.0);
            if color.w > 0.01 {
                add(at(face[a]), at(face[b]), color, 0.6);
            }
        }
        let wide = vec2(1.0 / self.view.aspect, 1.0);
        for iris in IRISES {
            let c = at(face[iris]);
            let r = (1..5).map(|i| ((at(face[iris + i]) - c) / wide).length()).sum::<f32>() / 4.0;
            let around = |i: usize| c + Vec2::from_angle(TAU * i as f32 / 24.0) * r * wide;
            (0..24).for_each(|i| add(around(i), around(i + 1), CYAN * 0.25, 0.8));
        }
    }

    fn vision_lines(&self, add: &mut dyn FnMut(Vec2, Vec2, Vec4, f32)) {
        let wide = vec2(1.0 / self.view.aspect, 1.0);
        let m = &self.sight.motion;
        for (i, &v) in m.cells.iter().enumerate() {
            let speed = v.length();
            if speed > 0.06 {
                let rows = m.cells.len() / m.columns;
                let at = vec2((i % m.columns) as f32 + 0.5, (i / m.columns) as f32 + 0.5);
                let from = at / vec2(m.columns as f32, rows as f32);
                // an eighth of a second of motion
                let (a, b) = (self.to_screen(from), self.to_screen(from + v.clamp_length_max(1.0) / 8.0));
                let color = SILVER.lerp(CYAN, (speed * 1.5).min(1.0)) * (0.15 + speed).min(0.8);
                add(a, b, color, 1.2);
                add(b.lerp(a, 0.15), b, color * 1.6, 2.4);
            }
        }
        for face in &self.sight.faces {
            self.face_lines(face, add);
        }
        let pointed = self.pointed();
        for (i, o) in self.sight.objects.iter().enumerate() {
            let (a, b) = (self.to_screen(o.min), self.to_screen(o.max));
            let color = if pointed == Some(i) { CYAN * 1.2 } else { SILVER * 0.6 };
            let arm = ((b - a).abs() / wide).min_element().min(0.3) * 0.25;
            for (corner, other) in [(a, b), (b, a), (vec2(a.x, b.y), vec2(b.x, a.y)), (vec2(b.x, a.y), vec2(a.x, b.y))]
            {
                let d = (other - corner).signum() * arm * wide;
                add(corner, corner + vec2(d.x, 0.0), color, 1.6);
                add(corner, corner + vec2(0.0, d.y), color, 1.6);
            }
        }
    }

    fn clock(&self) -> f32 {
        ((self.last_hands - self.start) % 1000.0) as f32
    }

    fn gpu_scale(&self) -> f32 {
        self.ctx.zoom_factor() * 0.75
    }
}

type Area = (Vec2, Vec2);

fn bounds(points: &Landmarks) -> Area {
    let p = points.map(|p| p.truncate());
    p.iter().fold((p[0], p[0]), |(a, b), q| (a.min(*q), b.max(*q)))
}

fn size(a: Area) -> f32 {
    (a.1 - a.0).max(Vec2::ZERO).element_product()
}

fn shared(a: Area, b: Area) -> f32 {
    size((a.0.max(b.0), a.1.min(b.1)))
}

/// Intersection over union: 1 for the same box, 0 for separate ones.
fn overlap(a: &Seen, b: &Seen) -> f32 {
    let (a, b) = ((a.min, a.max), (b.min, b.max));
    let both = shared(a, b);
    both / (size(a) + size(b) - both).max(1e-9)
}

impl Sight {
    /// The detector guesses on every frame. Only objects it keeps finding in the same place count.
    fn confirm(&mut self, mut seen: Vec<Seen>, hands: &[Area], sure: f32) {
        // It takes a hand near the camera for a person, sometimes at 0.9. The hand tracker knows better.
        seen.retain(|o| {
            let area = (o.min, o.max);
            o.name != "person" || !hands.iter().any(|&h| shared(h, area) > 0.35 * size(area))
        });
        for s in &mut self.suspects {
            // an object already on screen may be a little less certain, so it does not flicker
            let enough = if s.hits >= HITS { sure - 0.15 } else { sure };
            let same = |o: &Seen| o.name == s.object.name && o.score >= enough && overlap(o, &s.object) > 0.3;
            if let Some(i) = seen.iter().position(same) {
                s.object = seen.swap_remove(i);
                (s.hits, s.misses) = (s.hits + 1, 0);
                s.trust += s.object.score;
            } else {
                s.misses += 1;
            }
        }
        self.suspects.retain(|s| s.misses < if s.hits >= HITS { MISSES } else { 1 });
        self.suspects.extend(seen.into_iter().filter(|o| o.score >= sure).map(|object| Suspect {
            trust: object.score,
            object,
            hits: 1,
            misses: 0,
        }));
        self.suspects.sort_by(|a, b| b.trust.total_cmp(&a.trust));
        self.targets.1.clear();
        for s in self.suspects.iter().filter(|s| s.hits >= HITS) {
            // one thing, one name: the more trusted guess wins
            if self.targets.1.iter().all(|o| overlap(o, &s.object) < 0.7) {
                self.targets.1.push(s.object.clone());
            }
        }
    }

    fn glide(&mut self, now: f64, dt: f32, wanted: u8) {
        let live = |i: usize, bit| wanted & bit != 0 && now - self.heard[i] < FORGET;
        let (faces, objects, motion) = (live(0, FACES), live(1, OBJECTS), live(2, MOTION));
        if !faces {
            self.targets.0.clear();
        }
        if !objects {
            self.targets.1.clear();
            self.suspects.clear();
        }
        if !motion {
            self.motion = Motion::default();
        }
        // Start from whatever was shown nearby, so an outline moves instead of jumping.
        let ease = |time: f32| 1.0 - (-dt / time).exp();
        let near = |a: Vec2, b: Vec2| a.distance(b) < 0.12;
        let old = std::mem::take(&mut self.faces);
        self.faces = self.targets.0.clone();
        for face in &mut self.faces {
            if let Some(from) = old.iter().find(|f| near(f[1].truncate(), face[1].truncate())) {
                face.iter_mut().zip(from).for_each(|(p, q)| *p = q.lerp(*p, ease(0.03)));
            }
        }
        let old = std::mem::take(&mut self.objects);
        self.objects = self.targets.1.clone();
        for o in &mut self.objects {
            let middle = |o: &Seen| (o.min + o.max) / 2.0;
            if let Some(from) = old.iter().find(|f| f.name == o.name && near(middle(f), middle(o))) {
                (o.min, o.max) = (from.min.lerp(o.min, ease(0.06)), from.max.lerp(o.max, ease(0.06)));
            }
        }
    }
}

fn face_edges() -> Vec<(usize, usize)> {
    let number = |s: &str| s.parse().expect("a landmark number");
    let edges = include_str!("../assets/face_edges.txt").lines().skip(1).flat_map(|l| l.split(' '));
    edges.map(|e| e.split_once('-').map(|(a, b)| (number(a), number(b))).expect("a pair")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_edges_stay_inside_the_face() {
        let mesh = face_edges();
        assert!(mesh.len() > 1000 && mesh.iter().all(|e| e.0.max(e.1) < crate::tracker::FACE_POINTS));
    }

    #[test]
    fn objects_must_be_seen_repeatedly() {
        let thing = |name: &str, score, x: f32| Seen {
            name: name.into(),
            about: String::new(),
            score,
            min: vec2(x, 0.2),
            max: vec2(x + 0.2, 0.6),
        };
        let names = |s: &Sight| s.targets.1.iter().map(|o| o.name.clone()).collect::<Vec<_>>();
        let mut s = Sight::default();
        for i in 0..20 {
            // the cup is really there; the rest is a flicker, a weak guess, a second name and a hand
            let mut seen = vec![thing("cup", 0.8, 0.1), thing("cat", 0.5, 0.5), thing("vase", 0.7, 0.1)];
            if i % 3 != 0 {
                seen.push(thing("dog", 0.9, 0.7));
            }
            seen.push(thing("person", 0.93, 0.4));
            s.confirm(seen, &[(vec2(0.42, 0.25), vec2(0.58, 0.55))], 0.6);
            assert_eq!(names(&s), if i < 2 { vec![] } else { vec!["cup"] }, "after {i}");
        }
        s.confirm(vec![thing("cup", 0.5, 0.1)], &[], 0.6);
        s.confirm(vec![], &[], 0.6);
        assert_eq!(names(&s), ["cup"], "a short dip must not flicker");
        (0..4).for_each(|_| s.confirm(vec![], &[], 0.6));
        assert!(names(&s).is_empty());
        (0..5).for_each(|_| s.confirm(vec![thing("person", 0.8, 0.4)], &[(vec2(0.5, 0.5), vec2(0.55, 0.6))], 0.6));
        assert_eq!(names(&s), ["person"], "a person holding up a hand is still a person");
    }

    #[test]
    fn outlines_glide_and_are_forgotten() {
        let cup = |x: f32| Seen {
            name: "cup".into(),
            about: String::new(),
            score: 0.9,
            min: vec2(x, 0.2),
            max: vec2(x + 0.1, 0.4),
        };
        let mut s = Sight { targets: (vec![], vec![cup(0.2)]), heard: [0.0, 1.0, 0.0], ..Default::default() };
        s.glide(1.0, 0.016, OBJECTS);
        s.targets.1 = vec![cup(0.25)];
        s.glide(1.1, 0.016, OBJECTS);
        assert!((0.201..0.249).contains(&s.objects[0].min.x), "{:?}", s.objects);
        s.glide(1.0 + FORGET + 0.1, 0.016, OBJECTS);
        assert!(s.objects.is_empty());
    }

    #[test]
    fn the_tall_frame_is_centred_and_nine_by_sixteen() {
        assert_eq!(composition((3440, 1440), true), [1315, 0, 810, 1440]);
        assert_eq!(composition((3440, 1440), false), [0, 0, 3440, 1440]);
        assert_eq!(composition((1080, 1920), true), [0, 0, 1080, 1920]);
    }

    /// The whole path: a pinch where a body is drawn grabs that body, carries it and throws it.
    #[test]
    fn a_pinch_on_a_body_carries_it_and_a_pinch_elsewhere_turns_the_view() {
        use crate::gesture::posed;
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let (_, device, queue) = gpu::open(&instance, None).expect("needs a Vulkan device");
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: 320, height: 180, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let mut core = Core::new(device, queue, format, MIN_PARTICLES, 0.0);
        let (mut t, dt) = (0.0, 1.0 / 60.0);
        // `aim` gives the screen points of the pinching fingertips, right hand first
        let mut run = |core: &mut Core, seconds: f64, aim: &dyn Fn(&Core, f32) -> Vec<Vec2>| {
            for i in 0..(seconds / dt) as u32 {
                t += dt;
                let aims = aim(core, (i as f64 * dt / seconds) as f32);
                let hands = aims.into_iter().enumerate().map(|(i, p)| {
                    let mut h = posed(Pose::Pinch, i == 0, Vec2::ZERO, 0.2, 16.0 / 9.0);
                    let tips = (h.image[4] + h.image[8]) / 2.0;
                    let shift = core.to_picture(p).extend(0.0) - tips;
                    h.image.iter_mut().for_each(|q| *q += shift);
                    h
                });
                let frame = Frame {
                    captured: t,
                    infer_ms: 0.0,
                    camera_fps: 0.0,
                    hands: hands.collect(),
                    size: (0, 0),
                    pixels: vec![],
                };
                core.see(t, &frame);
                core.frame(t, dt, (320, 180), &view, egui::RawInput::default());
            }
        };
        run(&mut core, 1.5, &|_, _| vec![]);
        run(&mut core, 0.3, &|c, _| vec![c.project(c.world.body(2))]);
        assert_eq!(core.world.grabbed, Some(2));
        run(&mut core, 0.5, &|_, u| vec![vec2(0.1 + 0.4 * u, -0.2)]);
        assert!((core.project(core.world.body(2)) - vec2(0.5, -0.2)).length() < 0.2);
        run(&mut core, 0.5, &|_, _| vec![]);
        assert_eq!(core.world.grabbed, None);
        assert!(core.world.bodies.vel[2].norm() > 0.1, "it was let go while moving");

        let yaw = core.view.yaw;
        run(&mut core, 0.5, &|_, u| vec![vec2(-0.9 + 0.3 * u, 0.9)]);
        assert_eq!(core.world.grabbed, None);
        assert!(core.view.yaw < yaw - 0.2, "{yaw} -> {}", core.view.yaw);

        // the point of the globe under the fingers follows them, and a throw leaves it spinning
        core.set_object(Object::Earth);
        run(&mut core, 2.0, &|_, _| vec![]);
        run(&mut core, 0.4, &|_, _| vec![vec2(-0.12, 0.0)]);
        let held = core.spatial.pick(&core.view, vec2(-0.12, 0.0)).unwrap();
        run(&mut core, 0.3, &|_, u| vec![vec2(-0.12 + 0.24 * u, 0.0)]);
        let spin = core.spatial.spin;
        run(&mut core, 0.3, &|_, _| vec![vec2(0.12, 0.0)]);
        let now = core.spatial.pick(&core.view, vec2(0.12, 0.0)).unwrap();
        assert!(held.angle_between(now) < 0.15, "{held} {now}");
        assert!(spin.y > 0.8, "{spin}");

        // two hands: further apart is larger, higher is higher, and a slope turns it
        run(&mut core, 0.4, &|_, _| vec![]);
        run(&mut core, 0.4, &|_, _| vec![vec2(0.2, -0.2), vec2(-0.2, -0.2)]);
        let (scale, up) = (core.spatial.scale, core.spatial.rotation * Vec3::Y);
        run(&mut core, 0.6, &|_, u| vec![vec2(0.2 + 0.2 * u, -0.2 + 0.4 * u), vec2(-0.2 - 0.2 * u, -0.2)]);
        assert!((1.7..2.4).contains(&(core.spatial.scale / scale)), "{}", core.spatial.scale);
        assert!(core.spatial.position.y > 0.1, "{}", core.spatial.position);
        // the right side went up, so the top leans to the left
        let lean = (core.spatial.rotation * Vec3::Y - up).dot(core.view.axes()[0]);
        assert!(lean < -0.1, "{lean}");
        core.reset();
        assert_eq!((core.spatial.scale, core.spatial.position), (1.0, Vec3::ZERO));
        core.set_preset(Preset::Orbit);

        // settings survive a round trip, nonsense is ignored and numbers stay in range
        (core.options.greyscale, core.options.bloom) = (false, 1.25);
        core.gestures.tuning.swipe_distance = 0.4;
        let text = crate::settings::write(&mut core);
        core.options.greyscale = true;
        crate::settings::read(&mut core, "bloom 0.1\nstrength 99\ntrail NaN\ngreyscale maybe\nwhat\n");
        assert_eq!((core.options.bloom, core.options.strength, core.options.trail), (0.1, 3.0, 0.16));
        assert!(core.options.greyscale);
        crate::settings::read(&mut core, &text);
        assert_eq!(crate::settings::write(&mut core), text);
        assert!(!core.options.greyscale && core.options.bloom == 1.25);

        core.options.greyscale = true;

        // swipes go round the modes and come back to the same scene; detectors run only in vision
        let stops = [1, 2, 3].map(|_| {
            core.turn(1);
            (core.stage, core.wanted() != 0)
        });
        assert_eq!(stops, [(Stage::Vision, true), (Stage::Spatial, false), (Stage::Physics, false)]);
        assert_eq!(core.world.preset, Preset::Orbit);
    }
}
