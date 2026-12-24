//! One frame of AETHER: hands to interaction, interaction to physics, physics to pixels.
//! The window, the screenshots and the benchmark all go through `Core::frame`.
use crate::gesture::{Event, Gestures, Hand, Mode, Pose};
use crate::gpu::{self, Camera, Gpu, Line, Post, Scene};
use crate::tracker::{Frame, Landmarks};
use crate::world::{Preset, View, Well, World};
use egui_wgpu::wgpu;
use glam::{Vec2, Vec4, vec2, vec4};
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
    pub vectors: bool,
    pub hud: bool,
    pub showcase: bool,
    pub portrait: bool,
    pub panel: bool,
    pub trail: f32,
    pub bloom: f32,
    pub strength: f32,
    pub auto_quality: bool,
}

#[derive(Default)]
pub struct Stats {
    pub frame_ms: f32,
    pub infer_ms: f32,
    pub camera_fps: f32,
    pub latency_ms: f32,
    pub cpu: i32,
    pub gpu: i32,
    /// Empty while the camera is running.
    pub camera: String,
}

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
    /// Focus point and roll of the grabbing hand last frame.
    drag: Option<(Vec2, f32)>,
    zoom_from: Option<f32>,
    last_hands: f64,
    start: f64,
    slow: f32,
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
                vectors: false,
                hud: true,
                showcase: false,
                portrait: false,
                panel: false,
                trail: 0.16,
                bloom: 0.55,
                strength: 1.0,
                auto_quality: true,
            },
            stats: Stats { cpu: -1, gpu: -1, ..Default::default() },
            ctx,
            ui,
            picture_aspect: 16.0 / 9.0,
            shown: [None, None],
            drag: None,
            zoom_from: None,
            last_hands: now,
            start: now,
            slow: 0.0,
        }
    }

    pub fn set_preset(&mut self, preset: Preset) {
        self.gpu.set_home(&preset.particles(self.gpu.count));
        self.world.restart(preset);
        (self.view.distance, self.view.pitch) = preset.view();
    }

    pub fn set_particles(&mut self, n: u32) {
        let n = n.clamp(MIN_PARTICLES, MAX_PARTICLES);
        if n != self.gpu.count {
            self.gpu.set_home(&self.world.preset.particles(n));
            self.world.restart(self.world.preset);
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
        if !frame.grey.is_empty() {
            self.gpu.set_picture(frame.size, &frame.grey);
            self.picture_aspect = frame.size.0 as f32 / frame.size.1 as f32;
            self.stats.infer_ms = frame.infer_ms;
            self.stats.camera_fps = frame.camera_fps;
            self.stats.latency_ms = ((now - frame.captured) * 1000.0) as f32;
        }
        self.last_hands = now;
        match self.gestures.update(frame.captured, &frame.hands) {
            Some(Event::Reset) => self.world.restart(self.world.preset),
            Some(Event::Swipe(by)) => self.set_preset(self.world.preset.next(by)),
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
        let steps = self.world.advance(dt);
        let lines = self.lines();

        self.ctx.set_zoom_factor((at[3] as f32 / 1080.0).clamp(0.5, 3.0));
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
        let scene = Scene {
            steps: &steps,
            camera: Camera {
                matrix: self.view.matrix(),
                viewport: vec2(at[2] as f32, at[3] as f32),
                lead: self.world.lead() as f32,
                streak: if self.world.paused || self.world.morphing() { 0.0 } else { dt.min(0.034) as f32 * 1.1 },
                radius: (1.25 * scale).max(0.8),
                gain: 0.17 * crowd * (1.0 - decay) / 0.1,
                speed: if self.world.preset == Preset::FigureEight { 1.9 } else { 1.65 },
                distance: self.view.eye().length(),
            },
            post: Post {
                picture: vec4(
                    1.0 / cover.x,
                    1.0 / cover.y,
                    (1.0 - (1.0 + o.x) / cover.x) / 2.0,
                    (1.0 - (1.0 - o.y) / cover.y) / 2.0,
                ),
                bloom: self.options.bloom * if show { 1.5 } else { 1.0 },
                backdrop: if self.options.backdrop && self.stats.camera.is_empty() { 0.16 } else { 0.0 },
                time: ((now - self.start) % 60.0) as f32,
                pad: 0.0,
            },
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
            self.set_particles(self.gpu.count / 2);
        }
    }

    fn interact(&mut self, dt: f32) {
        let flat = self.world.preset.flat();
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
        let mode = self.gestures.mode;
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
            well.at = self.view.unproject(focus, flat);
            well.strength = if busy { 0.0 } else { mu * self.options.strength };
        }
        for (side, well) in wanted.iter_mut().enumerate() {
            if self.shown[side].is_none() {
                well.at = self.world.wells[side].at; // fade out where the hand was last seen
            }
        }
        self.world.wanted = wanted;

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

        if self.options.vectors {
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
        for i in 0..self.world.bodies.len() {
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

    fn clock(&self) -> f32 {
        ((self.last_hands - self.start) % 1000.0) as f32
    }

    fn gpu_scale(&self) -> f32 {
        self.ctx.zoom_factor() * 0.75
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        // `aim` is the screen point the fingertips should be at, or None for no hand
        let mut run = |core: &mut Core, seconds: f64, aim: &dyn Fn(&Core, f32) -> Option<Vec2>| {
            for i in 0..(seconds / dt) as u32 {
                t += dt;
                let hands = aim(core, (i as f64 * dt / seconds) as f32).map(|p| {
                    let mut h = posed(Pose::Pinch, true, Vec2::ZERO, 0.2, 16.0 / 9.0);
                    let tips = (h.image[4] + h.image[8]) / 2.0;
                    let shift = core.to_picture(p).extend(0.0) - tips;
                    h.image.iter_mut().for_each(|q| *q += shift);
                    h
                });
                let frame = Frame {
                    captured: t,
                    infer_ms: 0.0,
                    camera_fps: 0.0,
                    hands: hands.into_iter().collect(),
                    size: (0, 0),
                    grey: vec![],
                };
                core.see(t, &frame);
                core.frame(t, dt, (320, 180), &view, egui::RawInput::default());
            }
        };
        run(&mut core, 1.5, &|_, _| None);
        run(&mut core, 0.3, &|c, _| Some(c.project(c.world.body(2))));
        assert_eq!(core.world.grabbed, Some(2));
        run(&mut core, 0.5, &|_, u| Some(vec2(0.1 + 0.4 * u, -0.2)));
        assert!((core.project(core.world.body(2)) - vec2(0.5, -0.2)).length() < 0.2);
        run(&mut core, 0.5, &|_, _| None);
        assert_eq!(core.world.grabbed, None);
        assert!(core.world.bodies.vel[2].norm() > 0.1, "it was let go while moving");

        let yaw = core.view.yaw;
        run(&mut core, 0.5, &|_, u| Some(vec2(-0.9 + 0.3 * u, 0.9)));
        assert_eq!(core.world.grabbed, None);
        assert!(core.view.yaw < yaw - 0.2, "{yaw} -> {}", core.view.yaw);
    }
}
