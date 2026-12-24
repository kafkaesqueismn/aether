//! Text and the tuning panel. Everything glowing is drawn by the GPU instead.
use crate::core::{Core, MAX_PARTICLES, MIN_PARTICLES, Stage};
use crate::gesture::{Mode, Pose};
use crate::spatial::{Object, lat_lon};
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

    // The camera light is never hidden, not even in showcase mode, and stays on while the camera
    // process runs, whether or not pictures arrive.
    let light = if core.stats.camera_on { CYAN } else { HAIR };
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
    let (mode, scene) = match core.stage {
        Stage::Physics => (format!("PHYSICS / 0{}", preset as u8 + 1), preset.name()),
        Stage::Vision => ("VISION".to_string(), "LIVE PERCEPTION"),
        Stage::Spatial => (format!("SPATIAL / 0{}", core.spatial.object as u8 + 1), core.spatial.object.name()),
    };
    text(r.left_top() + vec2(0.0, 38.0), Align2::LEFT_TOP, &mode, 11.0, DIM);
    text(r.left_top() + vec2(104.0, 38.0), Align2::LEFT_TOP, scene, 11.0, WHITE);

    let s = &core.stats;
    let percent = |v: i32| if v < 0 { "n/a".into() } else { format!("{v} %") };
    let camera_rows = |v: String| if live { v } else { "--".into() };
    let mut rows = vec![
        ("RENDER", format!("{:.0} fps", 1000.0 / s.frame_ms.max(0.1))),
        ("FRAME", format!("{:.1} ms", s.frame_ms)),
    ];
    if !core.vision() {
        rows.push(("PARTICLES", format!("{}", core.gpu.count)));
    }
    if core.vision() && live {
        let o = &core.options;
        for (name, on, ms) in [("FACES", o.mesh, 0), ("OBJECTS", o.objects, 1), ("MOTION", o.motion, 2)] {
            rows.push((name, if on { format!("{:.1} ms", s.extra_ms[ms]) } else { "off".into() }));
        }
    }
    if !narrow {
        rows.extend([
            ("CAMERA", camera_rows(format!("{:.0} fps", s.camera_fps))),
            ("HANDS", camera_rows(format!("{:.1} ms", s.infer_ms))),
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

    let mut notes: Vec<String> = Vec::new();
    if core.vision() {
        let cells = &core.sight.motion.cells;
        let moving = cells.iter().filter(|v| v.length() > 0.06).count() * 100 / cells.len().max(1);
        notes.push(format!("faces {}  hands {}", core.sight.faces.len(), core.gestures.hands.len()));
        notes.push(format!("objects {}  moving {moving} %", core.sight.objects.len()));
        if !core.stats.note.is_empty() {
            notes.push(core.stats.note.clone());
        }
    } else if core.stage == Stage::Spatial {
        notes.extend(core.spatial.object.notes().iter().map(|s| s.to_string()));
        notes.push(format!("scale {:.2}", core.spatial.scale));
    } else {
        notes.extend(preset.equations().iter().map(|s| s.to_string()));
        if let Some(e) = core.world.energy_error() {
            notes.push(format!("dE/E   {e:+.1e}"));
        }
        if core.world.paused {
            notes.push("PAUSED".into());
        }
    }
    for (i, note) in notes.iter().rev().enumerate() {
        let color = if note.starts_with("dE") || note == "PAUSED" { WHITE } else { DIM };
        text(pos2(r.left(), r.bottom() - i as f32 * 17.0), Align2::LEFT_BOTTOM, note, 11.0, color);
    }

    let to_points = |n: glam::Vec2| {
        pos2(area.left() + (n.x + 1.0) / 2.0 * area.width(), area.top() + (1.0 - n.y) / 2.0 * area.height())
    };
    if core.vision() {
        perception(core, &text, &p, area, &to_points);
    }
    for right in [false, true] {
        if core.vision() && !core.options.skeleton {
            break;
        }
        let Some((hand, focus)) = core.shown_hand(right) else { continue };
        let on = hand.pose != Pose::None;
        let corner = to_points(focus) + vec2(74.0, -74.0);
        p.line_segment([corner - vec2(20.0, -20.0), corner], Stroke::new(1.0, HAIR));
        p.line_segment([corner, corner + vec2(120.0, 0.0)], Stroke::new(1.0, HAIR));
        let plain = format!("{:?}", hand.pose).to_uppercase();
        let name = if core.vision() && on { &plain } else { hand.pose.name() };
        let title = format!("{} {name}", if right { "R" } else { "L" });
        text(corner + vec2(4.0, -4.0), Align2::LEFT_BOTTOM, &title, 12.0, if on { CYAN } else { DIM });
        let well = core.world.wells[right as usize];
        let detail = match hand.pose {
            _ if core.vision() => format!("conf {:.2}  roll {:+.0}", hand.confidence, hand.roll.to_degrees()),
            Pose::Fist | Pose::Palm => format!("mu {:+.2}  conf {:.2}", well.strength, hand.confidence),
            Pose::Point if core.stage == Stage::Spatial => match core.spatial.pick(&core.view, focus) {
                Some(p) if core.spatial.object == Object::Earth => {
                    let (lat, lon) = lat_lon(p);
                    let (ns, ew) = (if lat < 0.0 { "S" } else { "N" }, if lon < 0.0 { "W" } else { "E" });
                    format!("{:.1} {ns}  {:.1} {ew}", lat.abs(), lon.abs())
                }
                Some(p) => format!("{:+.2} {:+.2} {:+.2}", p.x, p.y, p.z),
                None => "nothing there".into(),
            },
            Pose::Point => {
                let x = core.view.unproject(focus, preset.flat());
                format!("|a| {:.3}  at {:+.2} {:+.2} {:+.2}", core.world.field(x).length(), x.x, x.y, x.z)
            }
            _ => format!("conf {:.2}", hand.confidence),
        };
        text(corner + vec2(4.0, 5.0), Align2::LEFT_TOP, &detail, 10.0, DIM);
    }
    let state = match core.gestures.mode {
        _ if core.vision() => None,
        Mode::Reset(p) if p < 1.0 => Some("HOLD TO RESET".to_string()),
        Mode::Scale(_) if core.stage == Stage::Spatial => Some(format!("SCALE  x{:.2}", core.spatial.scale)),
        Mode::Grab { .. } if core.stage == Stage::Spatial => {
            Some(if core.on_object { "SPIN" } else { "ORBIT VIEW" }.into())
        }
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
        let keys = "swipe or M mode   flick up or 1-5 scene   TAB tune   C showcase   V 9:16   G colour   F field   X camera off";
        text(pos2(area.center().x, r.bottom()), Align2::CENTER_BOTTOM, keys, 10.0, HAIR.gamma_multiply(1.6));
    }
    panel(core, ctx);
}

/// Labels for vision mode. All coordinates are fractions of the camera picture.
fn perception(
    core: &Core,
    text: &dyn Fn(Pos2, Align2, &str, f32, Color32),
    p: &egui::Painter,
    area: egui::Rect,
    to_points: &dyn Fn(glam::Vec2) -> Pos2,
) {
    let place = |x: f32, y: f32| to_points(core.to_screen(glam::vec2(x, y)));
    if core.options.coordinates {
        for i in 1..20 {
            let (v, long) = (i as f32 / 20.0, i % 4 == 0);
            let size = if long { 9.0 } else { 5.0 };
            let (x, y) = (place(v, 0.0).x, place(0.0, v).y);
            if area.x_range().contains(x) {
                p.line_segment([pos2(x, area.top()), pos2(x, area.top() + size)], Stroke::new(1.0, DIM));
            }
            if area.y_range().contains(y) {
                p.line_segment([pos2(area.left(), y), pos2(area.left() + size, y)], Stroke::new(1.0, DIM));
            }
            if long {
                text(pos2(x, area.top() + 12.0), Align2::CENTER_TOP, &format!("{v:.1}"), 9.0, DIM);
                text(pos2(area.left() + 12.0, y), Align2::LEFT_CENTER, &format!("{v:.1}"), 9.0, DIM);
            }
        }
        for right in [false, true] {
            let Some((hand, _)) = core.shown_hand(right).filter(|_| core.options.skeleton) else { continue };
            for tip in [4, 8, 12, 16, 20] {
                let q = hand.points[tip];
                let at = place(q.x, q.y) + vec2(8.0, -2.0);
                text(at, Align2::LEFT_BOTTOM, &format!("{:.2} {:.2}", q.x, q.y), 9.0, DIM);
            }
        }
    }
    let pointed = core.pointed();
    for (i, o) in core.sight.objects.iter().enumerate() {
        let color = if pointed == Some(i) { CYAN } else { WHITE };
        // a box running off the frame keeps its label inside, and clear of the title
        let corner = place(o.min.x, o.min.y).max(area.left_top() + vec2(32.0, 24.0));
        let title = corner.x < area.left() + 300.0;
        let at = if title { corner.max(pos2(corner.x, area.top() + 110.0)) } else { corner };
        text(at + vec2(8.0, 8.0), Align2::LEFT_TOP, &format!("{}  {:.2}", o.name.to_uppercase(), o.score), 12.0, color);
        if core.options.coordinates {
            let size = o.max - o.min;
            let line = format!("x {:.2}  y {:.2}  w {:.2}  h {:.2}", o.min.x, o.min.y, size.x, size.y);
            text(at + vec2(8.0, 24.0), Align2::LEFT_TOP, &line, 9.0, DIM);
        }
        for (n, part) in o.about.split('|').filter(|s| !s.is_empty()).enumerate() {
            let below = vec2(8.0, 40.0 + 15.0 * n as f32);
            text(at + below, Align2::LEFT_TOP, &part.to_uppercase(), 11.0, color);
        }
    }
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
        ui.checkbox(&mut o.greyscale, "greyscale camera");
        ui.checkbox(&mut o.mirrored, "swap left and right");
        ui.checkbox(&mut core.spatial.wire, "wireframe objects");
        ui.checkbox(&mut core.spatial.grid, "grid and axes");
        ui.separator();
        ui.label("vision overlays");
        ui.checkbox(&mut o.mesh, "face mesh");
        ui.checkbox(&mut o.objects, "objects");
        ui.add(Slider::new(&mut o.sure, 0.45..=0.95).text("object confidence"));
        ui.checkbox(&mut o.motion, "motion");
        ui.checkbox(&mut o.skeleton, "hand skeleton");
        ui.checkbox(&mut o.edges, "outlines");
        ui.checkbox(&mut o.coordinates, "coordinates");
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
