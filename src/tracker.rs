//! Runs the vision process and keeps its newest result. Killing the process is the camera switch.
use glam::Vec3;
use std::io::{self, Read};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};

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
    pub grey: Vec<u8>,
}

#[derive(Debug)]
enum Packet {
    Status(String),
    Frame(Frame),
}

#[derive(Default)]
struct Latest {
    frame: Option<Frame>,
    status: String,
}

pub struct Tracker {
    child: Child,
    latest: Arc<Mutex<Latest>>,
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
            .args(["--source", source, "--model"])
            .arg(root.join("assets/hand_landmarker.task"))
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let mut pipe = io::BufReader::with_capacity(1 << 20, child.stdout.take().expect("stdout is piped"));
        let latest = Arc::new(Mutex::new(Latest { frame: None, status: "starting".into() }));
        let shared = latest.clone();
        std::thread::spawn(move || {
            loop {
                let packet = read_packet(&mut pipe);
                let mut l = shared.lock().unwrap();
                match packet {
                    Ok(Packet::Status(s)) => l.status = s,
                    // an unread older frame is dropped here, so delay never builds up
                    Ok(Packet::Frame(f)) => {
                        l.status.clear();
                        l.frame = Some(f);
                    }
                    Err(e) => {
                        l.status = format!("vision process stopped: {e}");
                        return;
                    }
                }
            }
        });
        Ok(Tracker { child, latest })
    }

    /// The newest frame if one arrived since the last call, and the status (empty when running).
    pub fn poll(&self) -> (Option<Frame>, String) {
        let mut l = self.latest.lock().unwrap();
        (l.frame.take(), l.status.clone())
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
        1 => {
            let captured = f64::from_le_bytes(take(b)?);
            let (infer_ms, camera_fps) = (f32s(b)?, f32s(b)?);
            let size = (u16::from_le_bytes(take(b)?) as u32, u16::from_le_bytes(take(b)?) as u32);
            let mut hands = Vec::new();
            for _ in 0..take::<1>(b)?[0] {
                let right = take::<1>(b)?[0] != 0;
                hands.push(RawHand { right, score: f32s(b)?, image: points(b)?, world: points(b)? });
            }
            let grey = (b.len() == (size.0 * size.1) as usize).then(|| b.to_vec())?;
            Some(Packet::Frame(Frame { captured, infer_ms, camera_fps, hands, size, grey }))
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
        assert_eq!((f.captured, f.size, f.grey), (7.5, (2, 1), vec![10, 20]));
        assert!(f.hands[0].right);
        assert_eq!(f.hands[0].image[20].z, 62.0);
        assert_eq!(f.hands[0].world[0].x, 63.0);
        for cut in 1..b.len() {
            assert!(parse(&b[..cut]).is_none(), "accepted {cut} bytes");
        }
        assert!(read_packet(&mut &u32::MAX.to_le_bytes()[..]).is_err());
    }
}
