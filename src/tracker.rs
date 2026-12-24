//! Runs the vision process and keeps its newest result. Killing the process is the camera switch.
use glam::{Vec2, Vec3};
use std::io::{self, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub type Landmarks = [Vec3; 21];

#[derive(Clone, Debug)]
pub struct RawHand {
    pub right: bool,
    pub score: f32,
    /// Mirrored picture coordinates: x and y in 0..1, y down.
    pub image: Landmarks,
    /// Metres, relative to the hand's own centre.
    pub world: Landmarks,
}

#[derive(Debug)]
pub struct Frame {
    pub captured: f64,
    pub infer_ms: f32,
    pub camera_fps: f32,
    pub hands: Vec<RawHand>,
    pub size: (u32, u32),
    /// One grey byte a pixel, or four (RGBA) when colour was asked for.
    pub pixels: Vec<u8>,
}

pub const FACES: u8 = 1;
pub const OBJECTS: u8 = 2;
pub const MOTION: u8 = 4;
/// Not a detector: send the picture in colour.
pub const COLOUR: u8 = 8;
/// The camera mirrors its own picture, so undo that first.
pub const MIRRORED: u8 = 16;

/// A detection, in the same mirrored picture coordinates as the hands.
#[derive(Clone, Debug, PartialEq)]
pub struct Object {
    pub name: String,
    /// What can be seen of a person, separated by `|`.
    pub about: String,
    pub score: f32,
    pub min: Vec2,
    pub max: Vec2,
}

/// Average motion in each cell, in pictures per second. Rows from the top.
#[derive(Clone, Debug, Default)]
pub struct Motion {
    pub columns: usize,
    pub cells: Vec<Vec2>,
}

/// One result of an optional detector.
#[derive(Clone, Debug)]
pub enum Found {
    Faces(Vec<Vec<Vec3>>),
    Objects(Vec<Object>),
    Motion(Motion),
}

pub const FACE_POINTS: usize = 478;

#[derive(Debug)]
enum Packet {
    Status(String),
    /// An optional detector gave up, and why.
    Note(String),
    Frame(Frame),
    Extra {
        ms: f32,
        found: Found,
    },
}

/// Everything new since the last look.
#[derive(Default)]
pub struct News {
    pub frame: Option<Frame>,
    /// Empty while the camera is running.
    pub status: String,
    /// At most one result per detector, with its inference time.
    pub found: Vec<(f32, Found)>,
    /// Why an optional detector stopped, if one did.
    pub note: String,
    /// The process is gone.
    pub over: bool,
    /// When the last picture arrived.
    pub fed: Option<Instant>,
}

/// A picture older than this is no longer called live.
const STALLED: Duration = Duration::from_millis(1500);

pub struct Tracker {
    child: Child,
    control: ChildStdin,
    asked: u8,
    latest: Arc<Mutex<News>>,
}

impl Tracker {
    pub fn start(source: &str) -> io::Result<Self> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let python = root.join(".venv/bin/python");
        if !python.exists() {
            return Err(io::Error::new(io::ErrorKind::NotFound, "run ./setup.sh first"));
        }
        let mut child = Command::new(python)
            .arg("-I")
            .arg(root.join("vision/tracker.py"))
            .args(["--source", source, "--models"])
            .arg(root.join("assets"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let control = child.stdin.take().expect("stdin is piped");
        let mut pipe = io::BufReader::with_capacity(1 << 20, child.stdout.take().expect("stdout is piped"));
        let latest = Arc::new(Mutex::new(News { status: "starting".into(), ..Default::default() }));
        let shared = latest.clone();
        std::thread::spawn(move || {
            loop {
                let packet = read_packet(&mut pipe);
                let mut l = shared.lock().unwrap();
                match packet {
                    Ok(Packet::Status(s)) => l.status = s,
                    Ok(Packet::Note(s)) => l.note = s,
                    // an unread older frame is dropped here, so delay never builds up
                    Ok(Packet::Frame(f)) => {
                        l.status.clear();
                        l.fed = Some(Instant::now());
                        l.frame = Some(f);
                    }
                    Ok(Packet::Extra { ms, found }) => {
                        let kind = std::mem::discriminant(&found);
                        l.found.retain(|(_, f)| std::mem::discriminant(f) != kind);
                        l.found.push((ms, found));
                    }
                    Err(e) => {
                        l.status = format!("vision process stopped: {e}");
                        l.over = true;
                        return;
                    }
                }
            }
        });
        Ok(Tracker { child, control, asked: 0, latest })
    }

    pub fn poll(&mut self) -> News {
        let mut l = self.latest.lock().unwrap();
        if l.over {
            // nothing reads its pictures any more, so it must not keep the camera open
            let _ = self.child.kill();
            let _ = self.child.wait();
        } else if l.status.is_empty() && l.fed.is_some_and(|t| t.elapsed() > STALLED) {
            l.status = "camera on, but not answering".into();
        }
        News {
            frame: l.frame.take(),
            status: l.status.clone(),
            note: l.note.clone(),
            found: std::mem::take(&mut l.found),
            over: l.over,
            fed: l.fed,
        }
    }

    /// Chooses the optional detectors (`FACES | OBJECTS | MOTION`), and `COLOUR`. The others stop using the CPU.
    pub fn ask(&mut self, extras: u8) {
        if extras != self.asked {
            self.asked = extras;
            // a dead process is reported by the reading thread
            let _ = self.control.write_all(&[extras]);
        }
    }
}

impl Drop for Tracker {
    fn drop(&mut self) {
        // fails only if the process has already exited
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn read_packet(r: &mut impl Read) -> io::Result<Packet> {
    let mut len = [0; 4];
    r.read_exact(&mut len)?;
    let len = u32::from_le_bytes(len) as usize;
    if !(1..=32 << 20).contains(&len) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad packet length"));
    }
    let mut buf = vec![0; len];
    r.read_exact(&mut buf)?;
    parse(&buf).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "bad packet"))
}

fn parse(buf: &[u8]) -> Option<Packet> {
    fn take<const N: usize>(b: &mut &[u8]) -> Option<[u8; N]> {
        let (head, rest) = b.split_first_chunk::<N>()?;
        *b = rest;
        Some(*head)
    }
    fn f32s(b: &mut &[u8]) -> Option<f32> {
        take(b).map(f32::from_le_bytes).filter(|v| v.is_finite())
    }
    fn points(b: &mut &[u8]) -> Option<Landmarks> {
        let mut p = [Vec3::ZERO; 21];
        for q in &mut p {
            *q = Vec3::new(f32s(b)?, f32s(b)?, f32s(b)?);
        }
        Some(p)
    }
    let (kind, mut body) = buf.split_first()?;
    let b = &mut body;
    match kind {
        0 => Some(Packet::Status(String::from_utf8_lossy(b).into_owned())),
        5 => Some(Packet::Note(String::from_utf8_lossy(b).into_owned())),
        1 => {
            let captured = f64::from_le_bytes(take(b)?);
            let (infer_ms, camera_fps) = (f32s(b)?, f32s(b)?);
            let size = (u16::from_le_bytes(take(b)?) as u32, u16::from_le_bytes(take(b)?) as u32);
            if size.0 > 8192 || size.1 > 8192 {
                return None; // more than a texture holds
            }
            let mut hands = Vec::new();
            for _ in 0..take::<1>(b)?[0] {
                let right = take::<1>(b)?[0] != 0;
                hands.push(RawHand { right, score: f32s(b)?, image: points(b)?, world: points(b)? });
            }
            let area = (size.0 * size.1) as usize;
            let pixels = (b.len() == area || b.len() == area * 4).then(|| b.to_vec())?;
            Some(Packet::Frame(Frame { captured, infer_ms, camera_fps, hands, size, pixels }))
        }
        2..=4 => {
            fn point(b: &mut &[u8]) -> Option<Vec2> {
                Some(Vec2::new(f32s(b)?, f32s(b)?))
            }
            fn string(b: &mut &[u8]) -> Option<String> {
                let length = take::<1>(b)?[0] as usize;
                let (text, rest) = b.split_at_checked(length)?;
                *b = rest;
                Some(String::from_utf8_lossy(text).into_owned())
            }
            let _captured: [u8; 8] = take(b)?;
            let ms = f32s(b)?;
            let count = take::<1>(b)?[0] as usize;
            let found = match kind {
                2 => Found::Faces(
                    (0..count)
                        .map(|_| (0..FACE_POINTS).map(|_| Some(Vec3::new(f32s(b)?, f32s(b)?, f32s(b)?))).collect())
                        .collect::<Option<_>>()?,
                ),
                3 => {
                    let mut all = Vec::new();
                    for _ in 0..count {
                        let (min, max, score) = (point(b)?, point(b)?, f32s(b)?);
                        let (name, about) = (string(b)?, string(b)?);
                        all.push(Object { name, about, score, min, max });
                    }
                    Found::Objects(all)
                }
                _ => {
                    let rows = take::<1>(b)?[0] as usize;
                    let cells = (0..count * rows).map(|_| point(b)).collect::<Option<_>>()?;
                    Found::Motion(Motion { columns: count, cells })
                }
            };
            b.is_empty().then_some(Packet::Extra { ms, found })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packets_round_trip_and_truncated_ones_are_rejected() {
        let mut b = vec![1u8];
        b.extend(7.5f64.to_le_bytes());
        b.extend(12f32.to_le_bytes());
        b.extend(30f32.to_le_bytes());
        b.extend(2u16.to_le_bytes());
        b.extend(1u16.to_le_bytes());
        b.extend([1, 1]);
        b.extend(0.9f32.to_le_bytes());
        (0..126).for_each(|i| b.extend((i as f32).to_le_bytes()));
        b.extend([10, 20]);
        let Some(Packet::Frame(f)) = parse(&b) else { panic!("valid packet rejected") };
        assert_eq!((f.captured, f.size, f.pixels), (7.5, (2, 1), vec![10, 20]));
        assert!(f.hands[0].right);
        assert_eq!(f.hands[0].image[20].z, 62.0);
        assert_eq!(f.hands[0].world[0].x, 63.0);
        for cut in 1..b.len() {
            assert!(parse(&b[..cut]).is_none(), "accepted {cut} bytes");
        }
        let mut b = vec![3u8];
        b.extend(7.5f64.to_le_bytes());
        b.extend(38f32.to_le_bytes());
        b.push(1);
        [0.1f32, 0.2, 0.3, 0.4, 0.9].iter().for_each(|v| b.extend(v.to_le_bytes()));
        b.push(3);
        b.extend(b"cup");
        b.push(3);
        b.extend(b"red");
        let Some(Packet::Extra { found: Found::Objects(o), .. }) = parse(&b) else { panic!("objects rejected") };
        let cup = Object {
            name: "cup".into(),
            about: "red".into(),
            score: 0.9,
            min: Vec2::new(0.1, 0.2),
            max: Vec2::new(0.3, 0.4),
        };
        assert_eq!(o, [cup]);
        assert!((1..b.len()).all(|cut| parse(&b[..cut]).is_none()));
        assert!(read_packet(&mut &u32::MAX.to_le_bytes()[..]).is_err());
    }
}
