//! Remembers what was tuned, as `name value` lines in ~/.config/aether/settings.
//! Delete the file to get the defaults back.
use crate::core::{Core, MAX_PARTICLES, MIN_PARTICLES};
use std::path::{Path, PathBuf};

enum Field<'a> {
    Switch(&'a mut bool),
    Number(&'a mut f32, f32, f32),
}

/// Everything saved, with the ranges of the sliders. Showcase, the tall frame and the scene are
/// choices for one session.
fn fields(core: &mut Core) -> [(&'static str, Field<'_>); 24] {
    use Field::{Number, Switch};
    let (o, c, t, s) = (&mut core.options, &mut core.calibration, &mut core.gestures.tuning, &mut core.spatial);
    [
        ("backdrop", Switch(&mut o.backdrop)),
        ("greyscale", Switch(&mut o.greyscale)),
        ("mirrored", Switch(&mut o.mirrored)),
        ("vectors", Switch(&mut o.vectors)),
        ("hud", Switch(&mut o.hud)),
        ("auto_quality", Switch(&mut o.auto_quality)),
        ("skeleton", Switch(&mut o.skeleton)),
        ("mesh", Switch(&mut o.mesh)),
        ("objects", Switch(&mut o.objects)),
        ("motion", Switch(&mut o.motion)),
        ("edges", Switch(&mut o.edges)),
        ("coordinates", Switch(&mut o.coordinates)),
        ("wire", Switch(&mut s.wire)),
        ("grid", Switch(&mut s.grid)),
        ("trail", Number(&mut o.trail, 0.02, 1.0)),
        ("bloom", Number(&mut o.bloom, 0.0, 2.0)),
        ("strength", Number(&mut o.strength, 0.0, 3.0)),
        ("sure", Number(&mut o.sure, 0.45, 0.95)),
        ("reach", Number(&mut c.reach, 0.8, 2.5)),
        ("shift_x", Number(&mut c.offset.x, -1.0, 1.0)),
        ("shift_y", Number(&mut c.offset.y, -1.0, 1.0)),
        ("start_confidence", Number(&mut t.enter_confidence, 0.3, 0.95)),
        ("stop_confidence", Number(&mut t.exit_confidence, 0.05, 0.6)),
        ("swipe_distance", Number(&mut t.swipe_distance, 0.15, 0.7)),
    ]
}

pub fn write(core: &mut Core) -> String {
    let mut text = format!("particles {}\n", core.chosen);
    for (name, field) in fields(core) {
        text += &match field {
            Field::Switch(v) => format!("{name} {v}\n"),
            Field::Number(v, ..) => format!("{name} {v}\n"),
        };
    }
    text
}

/// Lines that make no sense are skipped, and numbers are kept in range.
pub fn read(core: &mut Core, text: &str) {
    let find = |name: &str| text.lines().find_map(|l| l.strip_prefix(name)?.strip_prefix(' ').map(str::trim));
    if let Some(n) = find("particles").and_then(|v| v.parse::<u32>().ok()) {
        core.set_particles(n.clamp(MIN_PARTICLES, MAX_PARTICLES));
    }
    for (name, field) in fields(core) {
        match (field, find(name)) {
            (Field::Switch(v), Some(s)) => *v = s.parse().unwrap_or(*v),
            (Field::Number(v, low, high), Some(s)) => {
                *v = s.parse().ok().filter(|n: &f32| n.is_finite()).map_or(*v, |n| n.clamp(low, high));
            }
            _ => {}
        }
    }
}

pub fn path() -> Option<PathBuf> {
    let absolute = |name| std::env::var_os(name).map(PathBuf::from).filter(|p| p.is_absolute());
    let config = absolute("XDG_CONFIG_HOME").or_else(|| Some(absolute("HOME")?.join(".config")))?;
    Some(config.join("aether/settings"))
}

/// Writes beside the file and renames, so a crash cannot leave half of one.
pub fn store(path: &Path, text: &str) -> std::io::Result<()> {
    std::fs::create_dir_all(path.parent().expect("a file in a folder"))?;
    let new = path.with_extension("new");
    std::fs::write(&new, text)?;
    std::fs::rename(new, path)
}
