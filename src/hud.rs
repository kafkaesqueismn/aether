//! Text and the tuning panel. Everything glowing is drawn by the GPU instead.
use crate::core::{Core, MAX_PARTICLES, MIN_PARTICLES};
use crate::gesture::{Mode, Pose};
use egui::{Align2, Color32, FontId, Pos2, Stroke, pos2, vec2};

const WHITE: Color32 = Color32::from_rgb(226, 232, 238);
const DIM: Color32 = Color32::from_rgb(112, 124, 136);
const CYAN: Color32 = Color32::from_rgb(92, 214, 240);
const HAIR: Color32 = Color32::from_rgb(52, 60, 68);

pub fn style(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let font = egui::FontData::from_static(include_bytes!("../assets/font.ttf"));
    fonts.font_data.insert("mono".into(), font.into());
    for family in [egui::FontFamily::Monospace, egui::FontFamily::Proportional] {
        fonts.families.entry(family).or_default().insert(0, "mono".into());
    }
    ctx.set_fonts(fonts);
    ctx.set_visuals(egui::Visuals {
        window_fill: Color32::from_rgba_unmultiplied(6, 8, 10, 235),
        window_stroke: Stroke::new(1.0, HAIR),
        window_corner_radius: 0.into(),
        window_shadow: egui::Shadow::NONE,
        override_text_color: Some(WHITE),
        ..egui::Visuals::dark()
    });
}

pub fn draw(core: &mut Core, ctx: &egui::Context, at: [u32; 4]) {
    let k = ctx.pixels_per_point();
    let area =
        egui::Rect::from_min_size(pos2(at[0] as f32 / k, at[1] as f32 / k), vec2(at[2] as f32 / k, at[3] as f32 / k));
    let narrow = area.width() < 900.0;
    let r = area.shrink(if narrow { 26.0 } else { 40.0 });
    let p = ctx.layer_painter(egui::LayerId::background());
    let text = |at: Pos2, align, s: &str, size: f32, color| {
        p.text(at, align, s, FontId::monospace(size), color);
    };
    let live = core.stats.camera.is_empty();

    // The camera light is never hidden, not even in showcase mode.
    let light = if live { CYAN } else { HAIR };
    p.circle_filled(pos2(r.right() - 3.0, r.bottom() - 6.0), 3.0, light);
    if core.options.showcase || !core.options.hud {
        panel(core, ctx);
        return;
    }
    let camera = if live { "CAMERA LIVE".to_string() } else { core.stats.camera.to_uppercase() };
    text(pos2(r.right() - 14.0, r.bottom()), Align2::RIGHT_BOTTOM, &camera, 11.0, if live { CYAN } else { DIM });

    text(r.left_top(), Align2::LEFT_TOP, "A E T H E R", 17.0, WHITE);
    p.line_segment([r.left_top() + vec2(0.0, 30.0), r.left_top() + vec2(250.0, 30.0)], Stroke::new(1.0, HAIR));
    let preset = core.world.preset;
    text(r.left_top() + vec2(0.0, 38.0), Align2::LEFT_TOP, &format!("PHYSICS / 0{}", preset as u8 + 1), 11.0, DIM);
    text(r.left_top() + vec2(104.0, 38.0), Align2::LEFT_TOP, preset.name(), 11.0, WHITE);

    let s = &core.stats;
    let percent = |v: i32| if v < 0 { "n/a".into() } else { format!("{v} %") };
    let camera_rows = |v: String| if live { v } else { "--".into() };
    let mut rows = vec![
        ("RENDER", format!("{:.0} fps", 1000.0 / s.frame_ms.max(0.1))),
        ("FRAME", format!("{:.1} ms", s.frame_ms)),
        ("PARTICLES", format!("{}", core.gpu.count)),
    ];
    if !narrow {
        rows.extend([
            ("CAMERA", camera_rows(format!("{:.0} fps", s.camera_fps))),
            ("INFERENCE", camera_rows(format!("{:.1} ms", s.infer_ms))),
            ("FRAME AGE", camera_rows(format!("{:.0} ms", s.latency_ms))),
            ("CPU", percent(s.cpu)),
            ("GPU", percent(s.gpu)),
        ]);
    }
    for (i, (name, value)) in rows.iter().enumerate() {
        let y = r.top() + 3.0 + i as f32 * 17.0;
        text(pos2(r.right() - 170.0, y), Align2::LEFT_TOP, name, 11.0, DIM);
        text(pos2(r.right(), y), Align2::RIGHT_TOP, value, 11.0, WHITE);
    }

    let mut notes: Vec<String> = preset.equations().iter().map(|s| s.to_string()).collect();
    if let Some(e) = core.world.energy_error() {
        notes.push(format!("dE/E   {e:+.1e}"));
    }
    if core.world.paused {
        notes.push("PAUSED".into());
    }
    for (i, note) in notes.iter().rev().enumerate() {
        let color = if note.starts_with("dE") || note == "PAUSED" { WHITE } else { DIM };
        text(pos2(r.left(), r.bottom() - i as f32 * 17.0), Align2::LEFT_BOTTOM, note, 11.0, color);
    }

    let to_points = |n: glam::Vec2| {
        pos2(area.left() + (n.x + 1.0) / 2.0 * area.width(), area.top() + (1.0 - n.y) / 2.0 * area.height())
    };
    for right in [false, true] {
        let Some((hand, focus)) = core.shown_hand(right) else { continue };
        let on = hand.pose != Pose::None;
        let corner = to_points(focus) + vec2(74.0, -74.0);
        p.line_segment([corner - vec2(20.0, -20.0), corner], Stroke::new(1.0, HAIR));
        p.line_segment([corner, corner + vec2(120.0, 0.0)], Stroke::new(1.0, HAIR));
        let title = format!("{} {}", if right { "R" } else { "L" }, hand.pose.name());
        text(corner + vec2(4.0, -4.0), Align2::LEFT_BOTTOM, &title, 12.0, if on { CYAN } else { DIM });
        let well = core.world.wells[right as usize];
        let detail = match hand.pose {
            Pose::Fist | Pose::Palm => format!("mu {:+.2}  conf {:.2}", well.strength, hand.confidence),
            Pose::Point => {
                let x = core.view.unproject(focus, preset.flat());
                format!("|a| {:.3}  at {:+.2} {:+.2} {:+.2}", core.world.field(x).length(), x.x, x.y, x.z)
            }
            _ => format!("conf {:.2}", hand.confidence),
        };
        text(corner + vec2(4.0, 5.0), Align2::LEFT_TOP, &detail, 10.0, DIM);
    }
    let state = match core.gestures.mode {
        Mode::Reset(p) if p < 1.0 => Some("HOLD TO RESET".to_string()),
        Mode::Scale(s) => Some(format!("SCALE  x{s:.2}")),
        Mode::Grab { .. } => Some(match core.world.grabbed {
            Some(i) => format!("BODY {i}  mu {:.3}", core.world.bodies.mu[i]),
            None => "ORBIT VIEW".into(),
        }),
        _ => None,
    };
    if let Some(s) = state {
        text(pos2(area.center().x, r.bottom()), Align2::CENTER_BOTTOM, &s, 13.0, CYAN);
    } else if !narrow {
        let keys = "TAB tune   C showcase   V 9:16   F field   X camera off";
        text(pos2(area.center().x, r.bottom()), Align2::CENTER_BOTTOM, keys, 10.0, HAIR.gamma_multiply(1.6));
    }
    panel(core, ctx);
}

fn panel(core: &mut Core, ctx: &egui::Context) {
    let mut open = core.options.panel;
    let mut count = core.gpu.count;
    egui::Window::new("TUNE").open(&mut open).resizable(false).default_pos([60.0, 130.0]).show(ctx, |ui| {
        use egui::Slider;
        let o = &mut core.options;
        ui.add(Slider::new(&mut o.strength, 0.0..=3.0).text("hand strength"));
        ui.add(Slider::new(&mut o.trail, 0.02..=1.0).text("trail seconds"));
        ui.add(Slider::new(&mut o.bloom, 0.0..=2.0).text("bloom"));
        ui.add(Slider::new(&mut count, MIN_PARTICLES..=MAX_PARTICLES).logarithmic(true).text("particles"));
        ui.checkbox(&mut o.auto_quality, "fewer particles when slow");
        ui.separator();
        ui.label("camera position");
        ui.add(Slider::new(&mut core.calibration.reach, 0.8..=2.5).text("reach"));
        ui.add(Slider::new(&mut core.calibration.offset.x, -1.0..=1.0).text("shift x"));
        ui.add(Slider::new(&mut core.calibration.offset.y, -1.0..=1.0).text("shift y"));
        ui.separator();
        ui.label("gestures");
        let t = &mut core.gestures.tuning;
        ui.add(Slider::new(&mut t.enter_confidence, 0.3..=0.95).text("start confidence"));
        ui.add(Slider::new(&mut t.exit_confidence, 0.05..=0.6).text("stop confidence"));
        ui.add(Slider::new(&mut t.enter_time, 0.0..=0.3).text("start seconds"));
        ui.add(Slider::new(&mut t.swipe_distance, 0.15..=0.7).text("swipe distance"));
        ui.add(Slider::new(&mut t.min_cutoff, 0.3..=6.0).text("smoothing cutoff"));
        ui.add(Slider::new(&mut t.beta, 0.0..=20.0).text("smoothing speed"));
        ui.separator();
        for right in [false, true] {
            let line = core.gestures.hand(right).map_or("-".into(), |h| {
                format!(
                    "{:?} {:.2}  roll {:+.0}  v {:.2}",
                    h.pose,
                    h.confidence,
                    h.roll.to_degrees(),
                    h.velocity.length()
                )
            });
            ui.label(format!("{} {line}", if right { "R" } else { "L" }));
        }
    });
    core.options.panel = open;
    if count != core.gpu.count && !ctx.egui_is_using_pointer() {
        core.set_particles(count);
    }
}
