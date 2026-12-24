mod core;
mod gesture;
mod gpu;
mod hud;
mod settings;
mod spatial;
mod telemetry;
mod tracker;
mod world;

use crate::core::Core;
use egui_wgpu::wgpu;
use egui_winit::winit;
use gesture::{Pose, posed};
use glam::{Vec2, vec2};
use spatial::Object;
use std::error::Error;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tracker::{Frame, News, RawHand, Tracker};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Fullscreen, Window, WindowId};
use world::Preset;

const HELP: &str = "aether [options]
  --source PATH      camera device or video file (default /dev/video0)
  --no-camera        start with the camera off
  --demo             scripted hands instead of the camera
  --particles N      default 262144
  --preset 1|2|3     orbital system, three-body well, harmonic shells
  --vision           start in vision mode
  --spatial 1-5      start with an object: earth, system, klein bottle, trefoil, icosahedron
  --wire             objects as wireframes
  --colour           camera picture in colour instead of greyscale
  --portrait         9:16 composition
  --showcase         hide the interface, stronger effects
  --fullscreen       fill the screen instead of a 1920x1080 window
  --shot FILE.png    render scripted hands to an image, without a window
                       (with --source FILE: that video, in real time)
    --at SECONDS     moment to capture (default 3)
    --size WxH       default 1920x1080
  --bench            measure frame cost at several particle counts, without a window";

struct Args {
    source: Option<String>,
    camera: bool,
    demo: bool,
    particles: Option<u32>,
    preset: Preset,
    vision: bool,
    colour: bool,
    spatial: Option<Object>,
    wire: bool,
    portrait: bool,
    showcase: bool,
    fullscreen: bool,
    vectors: bool,
    shot: Option<String>,
    at: f64,
    size: (u32, u32),
    bench: bool,
}

impl Args {
    fn parse() -> Result<Self, String> {
        let mut a = Args {
            source: None,
            camera: true,
            demo: false,
            particles: None,
            preset: Preset::Orbit,
            vision: false,
            colour: false,
            spatial: None,
            wire: false,
            portrait: false,
            showcase: false,
            fullscreen: false,
            vectors: false,
            shot: None,
            at: 3.0,
            size: (1920, 1080),
            bench: false,
        };
        let mut it = std::env::args().skip(1);
        while let Some(flag) = it.next() {
            let mut value = || it.next().ok_or(format!("{flag} needs a value"));
            let bad = |v: &str| format!("bad value for {flag}: {v}");
            match flag.as_str() {
                "--source" => a.source = Some(value()?),
                "--no-camera" => a.camera = false,
                "--demo" => a.demo = true,
                "--particles" => {
                    let v = value()?;
                    let n: u32 = v.parse().map_err(|_| bad(&v))?;
                    a.particles = Some(n.clamp(core::MIN_PARTICLES, core::MAX_PARTICLES));
                }
                "--preset" => {
                    let v = value()?;
                    let i = v.parse::<usize>().map_err(|_| bad(&v))?;
                    a.preset = *i.checked_sub(1).and_then(|i| Preset::ALL.get(i)).ok_or(bad(&v))?;
                }
                "--vision" => a.vision = true,
                "--spatial" => {
                    let v = value()?;
                    let i = v.parse::<usize>().map_err(|_| bad(&v))?;
                    a.spatial = Some(*i.checked_sub(1).and_then(|i| Object::ALL.get(i)).ok_or(bad(&v))?);
                }
                "--wire" => a.wire = true,
                "--colour" => a.colour = true,
                "--portrait" => a.portrait = true,
                "--showcase" => a.showcase = true,
                "--fullscreen" => a.fullscreen = true,
                "--vectors" => a.vectors = true,
                "--shot" => a.shot = Some(value()?),
                "--at" => {
                    let v = value()?;
                    a.at = v.parse().map_err(|_| bad(&v))?;
                }
                "--size" => {
                    let v = value()?;
                    let (w, h) = v.split_once('x').ok_or(bad(&v))?;
                    a.size = (w.parse().map_err(|_| bad(&v))?, h.parse().map_err(|_| bad(&v))?);
                    if !(16..=8192).contains(&a.size.0) || !(16..=8192).contains(&a.size.1) {
                        return Err(bad(&v));
                    }
                }
                "--bench" => a.bench = true,
                _ => return Err(format!("{HELP}\n\nunknown option {flag}")),
            }
        }
        Ok(a)
    }

    fn source(&self) -> &str {
        self.source.as_deref().unwrap_or("/dev/video0")
    }

    fn core(&self, device: wgpu::Device, queue: wgpu::Queue, format: wgpu::TextureFormat, now: f64) -> Core {
        let mut c = Core::new(device, queue, format, self.particles.unwrap_or(1 << 18), now);
        c.options.portrait = self.portrait;
        c.options.showcase = self.showcase;
        c.options.vectors = self.vectors;
        if self.preset != Preset::Orbit {
            c.set_preset(self.preset);
        }
        if self.vision {
            c.stage = core::Stage::Vision;
        }
        if let Some(object) = self.spatial {
            c.set_object(object);
        }
        c.spatial.wire = self.wire;
        c.options.greyscale = !self.colour;
        c
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    if std::env::args().any(|a| a == "--help" || a == "-h") {
        println!("{HELP}");
        return Ok(());
    }
    let args = Args::parse()?;
    if args.bench {
        return bench(&args);
    }
    if let Some(file) = &args.shot {
        return shot(&args, file);
    }
    let events = EventLoop::new()?;
    let mut app = App { args, state: None, failed: None };
    events.run_app(&mut app)?;
    app.failed.map_or(Ok(()), Err)
}

/// A 14 second loop that shows each interaction.
fn demo(t: f64) -> Vec<RawHand> {
    let t = (t % 14.0) as f32;
    let hand = |pose, right, x: f32, y: f32| posed(pose, right, vec2(x, y), 0.26, 16.0 / 9.0);
    let (sin, cos) = (t * 1.3).sin_cos();
    match t {
        1.2..4.5 => vec![hand(Pose::Fist, true, 0.68 + 0.07 * cos, 0.45 + 0.10 * sin)],
        4.5..8.0 => vec![
            hand(Pose::Fist, true, 0.72 + 0.03 * cos, 0.46 + 0.05 * sin),
            hand(Pose::Palm, false, 0.30 + 0.05 * sin, 0.55),
        ],
        8.0..10.5 => vec![hand(Pose::Palm, true, 0.35 + 0.12 * (t - 8.0), 0.5)],
        11.0..13.0 => vec![hand(Pose::Palm, true, 0.68, 0.5), hand(Pose::Palm, false, 0.32, 0.5)],
        _ => vec![],
    }
}

fn synthetic(now: f64, hands: Vec<RawHand>) -> Frame {
    Frame { captured: now, infer_ms: 0.0, camera_fps: 0.0, hands, size: (0, 0), pixels: vec![] }
}

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

fn offscreen(args: &Args) -> Result<(Core, wgpu::Texture, String), Box<dyn Error>> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let (adapter, device, queue) = gpu::open(&instance, None)?;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("offscreen"),
        size: wgpu::Extent3d { width: args.size.0, height: args.size.1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let mut core = args.core(device, queue, FORMAT, 0.0);
    core.options.auto_quality = false;
    core.stats.camera = "scripted hands".into();
    Ok((core, texture, adapter.get_info().name))
}

fn headless_input(size: (u32, u32), t: f64) -> egui::RawInput {
    // in points: the interface is scaled to the height, see `Core::frame`
    let size = egui::vec2(size.0 as f32, size.1 as f32) / core::zoom(size.1);
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, size);
    egui::RawInput { screen_rect: Some(screen), time: Some(t), ..Default::default() }
}

fn shot(args: &Args, file: &str) -> Result<(), Box<dyn Error>> {
    // A picture of a live camera must never reach the disk.
    if args.source.as_ref().is_some_and(|s| !std::path::Path::new(s).is_file()) {
        return Err("--shot takes scripted hands or a video file, not a camera".into());
    }
    let (mut core, texture, _) = offscreen(args)?;
    let view = texture.create_view(&Default::default());
    let dt = 1.0 / 60.0;
    if args.source.is_some() {
        let mut tracker = Tracker::start(args.source())?;
        let begin = unix_time();
        let mut last = begin;
        while last - begin < args.at {
            std::thread::sleep(Duration::from_millis(12));
            let now = unix_time();
            tracker.ask(core.wanted());
            let news = tracker.poll();
            core.stats.camera = news.status;
            core.stats.camera_on = !news.over;
            core.stats.note = news.note;
            news.found.into_iter().for_each(|(ms, found)| core.notice(now, ms, found));
            if let Some(f) = news.frame {
                core.see(now, &f);
            }
            core.frame(now, now - last, args.size, &view, headless_input(args.size, now - begin));
            core.gpu.wait();
            last = now;
        }
    }
    let scripted = if args.source.is_some() { 0 } else { (args.at / dt).max(1.0) as u32 };
    for i in 0..scripted {
        let t = i as f64 * dt;
        core.see(t, &synthetic(t, demo(t)));
        core.frame(t, dt, args.size, &view, headless_input(args.size, t));
        core.gpu.wait();
    }
    let (w, h) = args.size;
    let row = (w * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let data = core.gpu.read(row as u64 * h as u64, |e, to| {
        let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None };
        e.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: to, layout },
            texture.size(),
        );
    });
    let mut png = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(file)?), w, h);
    png.set_color(png::ColorType::Rgb);
    png.set_depth(png::BitDepth::Eight);
    let rgb: Vec<u8> = data
        .chunks(row as usize)
        .flat_map(|r| r[..w as usize * 4].chunks(4).flat_map(|p| [p[0], p[1], p[2]]))
        .collect();
    png.write_header()?.write_image_data(&rgb)?;
    println!("{file}");
    Ok(())
}

/// Submits a frame and waits for the GPU, so the time covers the CPU and GPU work of one frame but
/// not presentation. At 60 fps a frame needs four or five physics steps, as here.
fn bench(args: &Args) -> Result<(), Box<dyn Error>> {
    let (mut core, texture, name) = offscreen(args)?;
    let view = texture.create_view(&Default::default());
    println!("{name}, {}x{}, 240 physics steps per second, 60 frames per second", args.size.0, args.size.1);
    println!("{:>10} {:>9} {:>9} {:>9}", "particles", "median", "p99", "worst");
    let (mut t, dt) = (0.0, 1.0 / 60.0);
    for n in [1 << 16, 1 << 18, 1 << 19, 1 << 20, 1 << 21] {
        core.set_particles(n);
        let mut ms = Vec::new();
        for i in 0..390 {
            t += dt;
            core.see(t, &synthetic(t, demo(1.5 + (t % 6.0))));
            let begin = Instant::now();
            core.frame(t, dt, args.size, &view, headless_input(args.size, t));
            core.gpu.wait();
            if i >= 90 {
                ms.push(begin.elapsed().as_secs_f64() * 1000.0); // after the opening morph
            }
        }
        ms.sort_by(f64::total_cmp);
        println!("{n:>10} {:>6.2} ms {:>6.2} ms {:>6.2} ms", ms[150], ms[297], ms[299]);
    }
    Ok(())
}

fn unix_time() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).expect("clock is after 1970").as_secs_f64()
}

struct App {
    args: Args,
    state: Option<State>,
    failed: Option<Box<dyn Error>>,
}

struct State {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    core: Core,
    input: egui_winit::State,
    load: telemetry::Load,
    tracker: Option<Tracker>,
    camera_note: String,
    started: f64,
    last: f64,
    /// The settings as last written, and when that was checked.
    saved: (String, f64),
    mouse: Vec2,
    button: Option<Pose>,
}

impl State {
    fn new(events: &ActiveEventLoop, args: &Args) -> Result<Self, Box<dyn Error>> {
        let mut look = Window::default_attributes()
            .with_title("AETHER")
            // a fixed size also makes tiling compositors such as niri float the window
            .with_inner_size(winit::dpi::PhysicalSize::new(1920, 1080))
            .with_resizable(false);
        if args.fullscreen {
            look = look.with_fullscreen(Some(Fullscreen::Borderless(None)));
        }
        let window = Arc::new(events.create_window(look)?);
        let display = Box::new(events.owned_display_handle());
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle(display));
        let surface = instance.create_surface(window.clone())?;
        let (adapter, device, queue) = gpu::open(&instance, Some(&surface))?;
        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .ok_or("this GPU cannot draw to the window")?;
        // the shaders write display values themselves, so ask for a format without conversion
        config.format = config.format.remove_srgb_suffix();
        config.present_mode = wgpu::PresentMode::AutoVsync;
        config.desired_maximum_frame_latency = 1;
        surface.configure(&device, &config);
        let now = unix_time();
        let mut core = args.core(device, queue, config.format, now);
        let stored = settings::path().and_then(|p| std::fs::read_to_string(p).ok());
        if let Some(text) = &stored {
            settings::read(&mut core, text);
            // what was asked for on the command line wins
            core.options.vectors |= args.vectors;
            core.options.greyscale &= !args.colour;
            core.spatial.wire |= args.wire;
            args.particles.into_iter().for_each(|n| core.set_particles(n));
        }
        let saved = (stored.unwrap_or_default(), now);
        let input = egui_winit::State::new(core.ctx.clone(), egui::ViewportId::ROOT, &window, None, None, None);
        let mut s = State {
            window,
            surface,
            config,
            core,
            input,
            load: telemetry::Load::start(),
            tracker: None,
            camera_note: "camera off".into(),
            started: now,
            last: now,
            saved,
            mouse: Vec2::ZERO,
            button: None,
        };
        if args.camera && !args.demo {
            s.toggle_camera(args.source());
        }
        Ok(s)
    }

    fn save(&mut self) {
        let text = settings::write(&mut self.core);
        if text != self.saved.0 {
            match settings::path().map(|p| settings::store(&p, &text)) {
                Some(Err(e)) => {
                    eprintln!("settings not saved, trying again in a minute: {e}");
                    self.saved.1 += 60.0;
                }
                _ => self.saved.0 = text,
            }
        }
    }

    fn toggle_camera(&mut self, source: &str) {
        if self.tracker.take().is_some() {
            self.camera_note = "camera off".into();
            return;
        }
        match Tracker::start(source) {
            Ok(t) => self.tracker = Some(t),
            Err(e) => self.camera_note = format!("camera off: {e}"),
        }
    }

    fn redraw(&mut self, args: &Args) {
        use wgpu::CurrentSurfaceTexture as Got;
        let target = match self.surface.get_current_texture() {
            Got::Success(t) | Got::Suboptimal(t) => t,
            Got::Timeout | Got::Occluded => return,
            _ => return self.surface.configure(&self.core.gpu.device, &self.config),
        };
        let now = unix_time();
        let dt = (now - self.last).max(1e-4);
        self.last = now;
        if now - self.saved.1 > 1.0 {
            self.saved.1 = now;
            self.save();
        }
        let news = match &mut self.tracker {
            Some(t) => {
                t.ask(self.core.wanted());
                t.poll()
            }
            None => News { status: self.camera_note.clone(), ..Default::default() },
        };
        self.core.stats.camera = news.status;
        self.core.stats.camera_on = self.tracker.is_some() && !news.over;
        self.core.stats.note = news.note;
        news.found.into_iter().for_each(|(ms, found)| self.core.notice(now, ms, found));
        self.core.stats.cpu = self.load.cpu.load(Relaxed);
        self.core.stats.gpu = self.load.gpu.load(Relaxed);

        let size = (self.config.width, self.config.height);
        if let Some(pose) = self.button {
            let at = core::composition(size, self.core.options.portrait);
            let p = (self.mouse - vec2(at[0] as f32, at[1] as f32)) / vec2(at[2] as f32, at[3] as f32);
            let centre = self.core.to_picture(vec2(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0));
            let hand = posed(pose, true, centre, 0.2, 16.0 / 9.0);
            self.core.see(now, &synthetic(now, vec![hand]));
        } else if args.demo {
            self.core.see(now, &synthetic(now, demo(now - self.started)));
        } else if let Some(f) = news.frame {
            self.core.see(now, &f);
        }
        let view = target.texture.create_view(&Default::default());
        let input = self.input.take_egui_input(&self.window);
        let out = self.core.frame(now, dt, size, &view, input);
        self.input.handle_platform_output(&self.window, out);
        self.window.pre_present_notify();
        self.core.gpu.queue.present(target);
    }

    /// Returns false to quit.
    fn key(&mut self, key: KeyCode, args: &Args) -> bool {
        let c = &mut self.core;
        let o = &mut c.options;
        match key {
            KeyCode::Escape => return false,
            KeyCode::Digit1 => c.pick_scene(0),
            KeyCode::Digit2 => c.pick_scene(1),
            KeyCode::Digit3 => c.pick_scene(2),
            KeyCode::Digit4 => c.pick_scene(3),
            KeyCode::Digit5 => c.pick_scene(4),
            KeyCode::KeyM => c.turn(1),
            KeyCode::KeyW => c.spatial.wire ^= true,
            KeyCode::KeyN => c.spatial.grid ^= true,
            KeyCode::KeyR => c.reset(),
            KeyCode::Space => c.world.paused ^= true,
            KeyCode::Tab => o.panel ^= true,
            KeyCode::KeyB => o.backdrop ^= true,
            KeyCode::KeyF if c.stage == core::Stage::Vision => o.motion ^= true,
            KeyCode::KeyF => o.vectors ^= true,
            KeyCode::KeyG => o.greyscale ^= true,
            KeyCode::KeyL => o.mirrored ^= true,
            KeyCode::KeyH => o.hud ^= true,
            KeyCode::KeyC => o.showcase ^= true,
            KeyCode::KeyV => o.portrait ^= true,
            KeyCode::Equal => c.set_particles(c.gpu.count * 2),
            KeyCode::Minus => c.set_particles(c.gpu.count / 2),
            KeyCode::KeyX if args.demo => {} // the demo promises to leave the camera alone
            KeyCode::KeyX => self.toggle_camera(args.source()),
            KeyCode::F11 => {
                let full = self.window.fullscreen().is_none().then_some(Fullscreen::Borderless(None));
                self.window.set_fullscreen(full);
            }
            _ => {}
        }
        true
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if self.state.is_none() {
            match State::new(events, &self.args) {
                Ok(s) => self.state = Some(s),
                Err(e) => {
                    self.failed = Some(e);
                    events.exit();
                }
            }
        }
    }

    fn exiting(&mut self, _: &ActiveEventLoop) {
        // Taken, so that it is dropped here: the clipboard crashes if it outlives the display connection.
        if let Some(mut s) = self.state.take() {
            s.save();
        }
    }

    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(s) = &mut self.state else { return };
        let used = s.input.on_window_event(&s.window, &event).consumed;
        match event {
            WindowEvent::CloseRequested => events.exit(),
            WindowEvent::Resized(size) => {
                (s.config.width, s.config.height) = (size.width.max(1), size.height.max(1));
                s.surface.configure(&s.core.gpu.device, &s.config);
            }
            WindowEvent::RedrawRequested => {
                s.redraw(&self.args);
                s.window.request_redraw();
            }
            WindowEvent::CursorMoved { position, .. } => s.mouse = vec2(position.x as f32, position.y as f32),
            WindowEvent::MouseInput { state, button, .. } => {
                s.button = match (state, button) {
                    (ElementState::Pressed, MouseButton::Left) if !used => Some(Pose::Fist),
                    (ElementState::Pressed, MouseButton::Right) if !used => Some(Pose::Palm),
                    (ElementState::Pressed, MouseButton::Middle) if !used => Some(Pose::Pinch),
                    _ => None,
                };
            }
            WindowEvent::KeyboardInput { event, .. } if event.state.is_pressed() && !event.repeat => {
                if let PhysicalKey::Code(key) = event.physical_key
                    && !s.key(key, &self.args)
                {
                    events.exit();
                }
            }
            _ => {}
        }
    }
}
