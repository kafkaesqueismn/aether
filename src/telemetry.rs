//! System load, sampled once a second away from the render loop.
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, Ordering::Relaxed};
use std::time::Duration;

/// Percent, or -1 where it is not available.
pub struct Load {
    pub cpu: Arc<AtomicI32>,
    pub gpu: Arc<AtomicI32>,
    smi: Option<Child>,
}

impl Load {
    pub fn start() -> Self {
        let (cpu, gpu) = (Arc::new(AtomicI32::new(-1)), Arc::new(AtomicI32::new(-1)));
        let out = Arc::downgrade(&cpu);
        std::thread::spawn(move || {
            let mut before = cpu_times();
            while let Some(out) = out.upgrade() {
                std::thread::sleep(Duration::from_secs(1));
                let now = cpu_times();
                if let (Some(a), Some(b)) = (before, now)
                    && b.1 > a.1
                {
                    out.store((100 * (b.0 - a.0) / (b.1 - a.1)) as i32, Relaxed);
                }
                before = now;
            }
        });
        let mut smi = Command::new("nvidia-smi")
            .args(["--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-l", "1"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok();
        if let Some(pipe) = smi.as_mut().and_then(|c| c.stdout.take()) {
            let out = gpu.clone();
            std::thread::spawn(move || {
                for line in BufReader::new(pipe).lines().map_while(Result::ok) {
                    out.store(line.trim().parse().unwrap_or(-1), Relaxed);
                }
            });
        }
        Load { cpu, gpu, smi }
    }
}

impl Drop for Load {
    fn drop(&mut self) {
        if let Some(c) = &mut self.smi {
            let _ = c.kill(); // fails only if it already exited
            let _ = c.wait();
        }
    }
}

/// Busy and total time of the whole machine since boot.
fn cpu_times() -> Option<(u64, u64)> {
    let stat = std::fs::read_to_string("/proc/stat").ok()?;
    let v: Vec<u64> = stat.lines().next()?.split_whitespace().skip(1).take(8).flat_map(str::parse).collect();
    let total = v.iter().sum();
    Some((total - v.get(3)? - v.get(4)?, total))
}
