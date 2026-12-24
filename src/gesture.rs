//! Hand landmarks in, one unambiguous interaction out.
//!
//! landmarks -> One Euro filter -> pose scores -> per-hand hysteresis -> interaction state machine
use crate::tracker::{Landmarks, RawHand};
use glam::{Vec2, Vec3};
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pose {
    None,
    Palm,
    Fist,
    Pinch,
    Point,
}

impl Pose {
    pub fn name(self) -> &'static str {
        match self {
            Pose::None => "TRACKING",
            Pose::Palm => "REPEL",
            Pose::Fist => "ATTRACT",
            Pose::Pinch => "GRAB",
            Pose::Point => "PROBE",
        }
    }
}

/// Every threshold in one place. Times are seconds, distances are fractions of the picture width.
#[derive(Clone, Debug)]
pub struct Tuning {
    pub enter_confidence: f32,
    pub exit_confidence: f32,
    pub enter_time: f64,
    pub exit_time: f64,
    /// How long a hand that vanished keeps its last state.
    pub lost_grace: f64,
    pub swipe_distance: f32,
    /// Upwards, in hand lengths (wrist to middle knuckle), so the distance to the camera cancels.
    pub flick_distance: f32,
    pub swipe_time: f64,
    pub swipe_cooldown: f64,
    pub reset_hold: f64,
    /// One Euro filter: smoothing at rest, and how quickly it gives way to speed.
    pub min_cutoff: f32,
    pub beta: f32,
}

impl Default for Tuning {
    fn default() -> Self {
        Tuning {
            enter_confidence: 0.6,
            exit_confidence: 0.35,
            enter_time: 0.07,
            exit_time: 0.12,
            lost_grace: 0.25,
            swipe_distance: 0.25,
            flick_distance: 2.0,
            swipe_time: 0.35,
            swipe_cooldown: 1.0,
            reset_hold: 0.9,
            min_cutoff: 1.5,
            beta: 8.0,
        }
    }
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 0 for a curled finger, 1 for a straight one: knuckle-to-tip distance over the length of its
/// bones. Rotation and scale cancel. On 120 photos of pointing and of open hands, 95% of straight
/// fingers were above 0.91 and 95% of curled ones below 0.72.
fn extension(p: &Landmarks, knuckle: usize) -> f32 {
    let bones: f32 = (knuckle..knuckle + 3).map(|i| p[i].distance(p[i + 1])).sum();
    smoothstep(0.65, 0.88, p[knuckle].distance(p[knuckle + 3]) / bones.max(1e-6))
}

/// Thumb tip to index tip over the size of the hand, as the camera sees it. The metric landmarks
/// keep touching fingertips apart: judged by those, only 16 of 59 real pinches counted.
fn pinch_gap(image: &Landmarks, aspect: f32) -> f32 {
    ((image[4] - image[8]).truncate() * Vec2::new(aspect, 1.0)).length() / hand_size(image, aspect)
}

/// Wrist to middle knuckle in picture heights, or the same from the palm's width when that is foreshortened.
fn hand_size(image: &Landmarks, aspect: f32) -> f32 {
    let far = |a: usize, b: usize| ((image[a] - image[b]).truncate() * Vec2::new(aspect, 1.0)).length();
    far(0, 9).max(1.2 * far(5, 17)).max(1e-6)
}

/// Confidence of each pose, from metric landmarks and the `pinch_gap`.
pub fn scores(p: &Landmarks, gap: f32, pinching: bool) -> [(Pose, f32); 4] {
    let [index, middle, ring, little] = [5, 9, 13, 17].map(|k| extension(p, k));
    let size = p[0].distance(p[9]).max(1e-6);
    // Once pinched, the fingers must part further to let go.
    let close = if pinching { 1.0 - smoothstep(0.35, 0.65, gap) } else { 1.0 - smoothstep(0.15, 0.40, gap) };
    // Seen edge-on, fingertips can line up while they are far apart in depth.
    let close = close * (1.0 - smoothstep(0.8, 1.0, p[4].distance(p[8]) / size));
    // In a fist the thumb also rests near the index tip, but that tip is tucked into the palm.
    let pinch = close * smoothstep(0.95, 1.15, p[0].distance(p[8]) / size);
    let open = 1.0 - pinch;
    [
        (Pose::Pinch, pinch),
        (Pose::Palm, index.min(middle).min(ring).min(little).min(open)),
        (Pose::Fist, (1.0 - index.max(middle).max(ring).max(little)).min(open)),
        (Pose::Point, index.min(1.0 - middle.max(ring).max(little)).min(open)),
    ]
}

/// One Euro filter (Casiez et al. 2012): a low-pass filter whose cutoff rises with speed, so a
/// still hand is steady and a fast hand is not delayed.
#[derive(Clone, Copy, Default)]
struct OneEuro {
    x: Vec3,
    dx: Vec3,
}

impl OneEuro {
    fn update(&mut self, x: Vec3, dt: f32, min_cutoff: f32, beta: f32) {
        let alpha = |cutoff: f32| 1.0 / (1.0 + 1.0 / (std::f32::consts::TAU * cutoff * dt));
        self.dx = self.dx.lerp((x - self.x) / dt, alpha(1.0));
        self.x = self.x.lerp(x, alpha(min_cutoff + beta * self.dx.truncate().length()));
    }
}

#[derive(Clone)]
pub struct Hand {
    pub right: bool,
    /// Sum of the labels seen so far, positive for right. The first frame alone is often wrong.
    side: f32,
    pub score: f32,
    /// False while a vanished hand is only being remembered.
    pub visible: bool,
    pub pose: Pose,
    pub confidence: f32,
    /// Filtered picture coordinates.
    pub points: Landmarks,
    /// Picture widths and heights per second.
    pub velocity: Vec2,
    /// Angle of wrist to middle knuckle, radians.
    pub roll: f32,
    filters: [OneEuro; 21],
    born: f64,
    seen: f64,
    candidate: (Pose, f64),
    /// Last time the active pose was still believable.
    held: f64,
    path: VecDeque<(f64, Vec2)>,
}

/// Half a second of agreeing labels is the most a hand remembers.
const VOTES: f32 = 15.0;

fn vote(raw: &RawHand) -> f32 {
    if raw.right { raw.score } else { -raw.score }
}

impl Hand {
    fn new(t: f64, raw: &RawHand, aspect: f32) -> Self {
        let mut h = Hand {
            right: raw.right,
            side: vote(raw),
            score: raw.score,
            visible: true,
            pose: Pose::None,
            confidence: 0.0,
            points: raw.image,
            velocity: Vec2::ZERO,
            roll: 0.0,
            filters: raw.image.map(|x| OneEuro { x, dx: Vec3::ZERO }),
            born: t,
            seen: t,
            candidate: (Pose::None, t),
            held: t,
            path: VecDeque::new(),
        };
        h.classify(t, raw, aspect, &Tuning::default());
        h
    }

    /// Where the hand acts: between the fingertips for a pinch, at the tip when pointing.
    pub fn focus(&self) -> Vec2 {
        let p = &self.points;
        match self.pose {
            Pose::Pinch => (p[4] + p[8]).truncate() / 2.0,
            Pose::Point => p[8].truncate(),
            _ => p[9].truncate(),
        }
    }

    fn update(&mut self, t: f64, raw: &RawHand, aspect: f32, k: &Tuning) {
        self.side = (self.side + vote(raw)).clamp(-VOTES, VOTES);
        let dt = (t - self.seen).max(1e-3) as f32;
        for (f, &x) in self.filters.iter_mut().zip(&raw.image) {
            f.update(x, dt, k.min_cutoff, k.beta);
        }
        self.points = self.filters.map(|f| f.x);
        self.velocity = self.filters[9].dx.truncate();
        self.score = raw.score;
        self.visible = true;
        self.seen = t;
        self.path.push_back((t, self.points[9].truncate()));
        while self.path.front().is_some_and(|p| t - p.0 > k.swipe_time) {
            self.path.pop_front();
        }
        self.classify(t, raw, aspect, k);
    }

    fn classify(&mut self, t: f64, raw: &RawHand, aspect: f32, k: &Tuning) {
        let up = self.points[9] - self.points[0];
        self.roll = up.x.atan2(-up.y);
        let all = scores(&raw.world, pinch_gap(&raw.image, aspect), self.pose == Pose::Pinch);
        let (best, sure) = all.into_iter().max_by(|a, b| a.1.total_cmp(&b.1)).expect("four poses");
        let best = if sure >= k.enter_confidence { best } else { Pose::None };
        if best != self.candidate.0 {
            self.candidate = (best, t);
        }
        let current = all.iter().find(|s| s.0 == self.pose).map_or(0.0, |s| s.1);
        if current >= k.exit_confidence {
            self.held = t;
        }
        // The old pose must fade before a new one starts, so nothing flickers between two poses.
        if t - self.held >= k.exit_time || self.pose == Pose::None {
            self.pose = Pose::None;
            if best != Pose::None && t - self.candidate.1 >= k.enter_time {
                self.pose = best;
                self.held = t;
            }
        }
        self.confidence = all.iter().find(|s| s.0 == self.pose).map_or(sure, |s| s.1);
    }
}

/// What the hands are doing together. Exactly one of these holds at a time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    /// Each hand acts for itself (attract, repel, probe).
    Free,
    /// One hand is pinching. `right` says which.
    Grab { right: bool },
    /// Both are pinching. The value is the current distance over the starting one.
    Scale(f32),
    /// Two open palms, 0..1 of the way to a reset.
    Reset(f32),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event {
    Reset,
    /// +1 for a swipe to the right, -1 to the left.
    Swipe(i32),
    /// An open palm thrown upwards.
    Flick,
}

pub struct Gestures {
    /// Width over height of the camera picture.
    pub aspect: f32,
    pub tuning: Tuning,
    pub hands: Vec<Hand>,
    pub mode: Mode,
    since: f64,
    spread: f32,
    spent: bool,
    swiped: f64,
}

impl Default for Gestures {
    fn default() -> Self {
        Gestures {
            aspect: 16.0 / 9.0,
            tuning: Tuning::default(),
            hands: Vec::new(),
            mode: Mode::Free,
            since: 0.0,
            spread: 1.0,
            spent: false,
            swiped: f64::NEG_INFINITY,
        }
    }
}

impl Gestures {
    /// Call for every camera frame, with an empty slice when no hand is visible.
    pub fn update(&mut self, t: f64, raw: &[RawHand]) -> Option<Event> {
        let k = self.tuning.clone();
        // Match by position first: the left/right label can flip for a frame, a hand cannot jump.
        let mut free: Vec<&RawHand> = raw.iter().collect();
        for hand in &mut self.hands {
            hand.visible = false;
            let gap = |r: &RawHand| r.image[9].truncate().distance(hand.points[9].truncate());
            let near = (0..free.len()).min_by(|&a, &b| gap(free[a]).total_cmp(&gap(free[b])));
            if let Some(i) = near.filter(|&i| gap(free[i]) < 0.35) {
                hand.update(t, free.swap_remove(i), self.aspect, &k);
            }
        }
        self.hands.retain(|h| t - h.seen <= k.lost_grace);
        for r in free {
            if self.hands.len() < 2 {
                let mut h = Hand::new(t, r, self.aspect);
                // Two visible hands always get different sides.
                h.right = self.hands.first().map_or(r.right, |other| !other.right);
                self.hands.push(h);
            }
        }
        // Follow the votes, but never rename a hand in the middle of a grab or a two-handed gesture.
        if self.mode == Mode::Free {
            match &mut self.hands[..] {
                [a] => a.right = a.side > 0.0,
                [a, b] if a.side != b.side => {
                    a.right = a.side > b.side;
                    b.right = !a.right;
                }
                _ => {}
            }
        }
        self.advance(t, &k)
    }

    pub fn hand(&self, right: bool) -> Option<&Hand> {
        self.hands.iter().find(|h| h.right == right)
    }

    fn advance(&mut self, t: f64, k: &Tuning) -> Option<Event> {
        let count = |p| self.hands.iter().filter(|h| h.pose == p).count();
        let spread = match &self.hands[..] {
            [a, b] => a.focus().distance(b.focus()).max(0.02),
            _ => self.spread,
        };
        let still_grabbing =
            matches!(self.mode, Mode::Grab { right } if self.hand(right).is_some_and(|h| h.pose == Pose::Pinch));
        if count(Pose::Pinch) == 2 {
            if !matches!(self.mode, Mode::Scale(_)) {
                self.spread = spread;
            }
            self.mode = Mode::Scale(spread / self.spread);
        } else if still_grabbing {
            // A grab owns the interaction: the other hand cannot turn it into a reset or a swipe.
        } else if let Some(h) = self.hands.iter().find(|h| h.pose == Pose::Pinch) {
            self.mode = Mode::Grab { right: h.right };
        } else if self.hands.iter().filter(|h| h.pose == Pose::Palm && h.visible).count() == 2 {
            if !matches!(self.mode, Mode::Reset(_)) {
                self.since = t;
                self.spent = false;
            }
            let progress = ((t - self.since) / k.reset_hold).min(1.0) as f32;
            self.mode = Mode::Reset(progress);
            if progress == 1.0 && !self.spent {
                self.spent = true;
                return Some(Event::Reset);
            }
        } else {
            self.mode = Mode::Free;
        }
        if self.mode != Mode::Free {
            // the movement of a drag is not the start of a swipe
            self.hands.iter_mut().for_each(|h| h.path.clear());
        }
        if self.mode != Mode::Free || t - self.swiped < k.swipe_cooldown {
            return None;
        }
        // Upwards only, and not from a hand that has just come into view: raising and dropping a
        // hand would otherwise count.
        // A moving hand blurs, so no clear pose will do as well as an open palm.
        let flicked = self.hands.iter().any(|h| {
            let Some(now) = h.path.back() else { return false };
            let far = k.flick_distance * hand_size(&h.points, self.aspect);
            matches!(h.pose, Pose::Palm | Pose::None)
                && h.path.iter().filter(|p| p.0 - h.born > 0.4).any(|p| {
                    let d = (now.1 - p.1) * Vec2::new(self.aspect, 1.0);
                    d.y < -far && d.x.abs() < 0.7 * d.y.abs()
                })
        });
        if flicked {
            self.swiped = t;
            self.hands.iter_mut().for_each(|h| h.path.clear());
            return Some(Event::Flick);
        }
        let swipe = self.hands.iter().filter(|h| matches!(h.pose, Pose::Palm | Pose::None)).find_map(|h| {
            let d = h.path.back()?.1 - h.path.front()?.1;
            (d.x.abs() > k.swipe_distance && d.y.abs() < 0.5 * d.x.abs()).then_some(d.x.signum() as i32)
        })?;
        self.swiped = t;
        self.hands.iter_mut().for_each(|h| h.path.clear());
        Some(Event::Swipe(swipe))
    }
}

/// A posed hand for the mouse, the demo and the tests. Shapes come from real photos, except the
/// pinch, which is an open hand with the thumb and index tips brought together.
pub fn posed(pose: Pose, right: bool, centre: Vec2, height: f32, aspect: f32) -> RawHand {
    let name = match pose {
        Pose::Fist => "fist",
        Pose::Point => "point",
        Pose::None => "victory",
        Pose::Palm | Pose::Pinch => "palm",
    };
    let mut world = sample(name);
    if pose == Pose::Pinch {
        let (base, size) = (world[5], world[0].distance(world[9]));
        let up = (world[9] - world[0]).normalize();
        let side = (world[2] - world[5]).reject_from_normalized(up).normalize();
        world[6] = base + (up * 0.35 + side * 0.10) * size;
        world[7] = base + (up * 0.42 + side * 0.35) * size;
        world[8] = base + (up * 0.30 + side * 0.52) * size;
        world[4] = world[8] + side * 0.05 * size;
        world[3] = world[4].lerp(world[2], 0.5);
    }
    let mirror = if right { 1.0 } else { -1.0 };
    let scale = height / 0.18;
    let image = world.map(|p| {
        let d = (p - world[9]) * scale;
        Vec3::new(centre.x + mirror * d.x / aspect, centre.y + d.y, d.z)
    });
    RawHand { right, score: 1.0, image, world }
}

fn sample(name: &str) -> Landmarks {
    let line = include_str!("../tests/data/hands.txt")
        .lines()
        .find_map(|l| l.strip_prefix(name)?.strip_prefix(' '))
        .expect("known sample");
    let n: Vec<f32> = line.split(' ').map(|v| v.parse().expect("a number")).collect();
    std::array::from_fn(|i| Vec3::new(n[3 * i], n[3 * i + 1], n[3 * i + 2]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Mat3, vec2};

    const DT: f64 = 1.0 / 30.0;

    struct Rig {
        g: Gestures,
        t: f64,
        events: Vec<Event>,
    }

    impl Rig {
        fn new() -> Self {
            Rig { g: Gestures::default(), t: 0.0, events: vec![] }
        }
        fn run(&mut self, seconds: f64, hands: impl Fn(f64) -> Vec<RawHand>) {
            let start = self.t;
            while self.t - start < seconds {
                self.t += DT;
                self.events.extend(self.g.update(self.t, &hands((self.t - start) / seconds)));
            }
        }
    }

    fn at(pose: Pose, right: bool, x: f32) -> RawHand {
        posed(pose, right, vec2(x, 0.5), 0.3, 16.0 / 9.0)
    }

    fn best(p: &Landmarks) -> (Pose, f32) {
        // as a camera with square pixels would see it
        scores(p, pinch_gap(p, 1.0), false).into_iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap()
    }

    #[test]
    fn real_hands_are_classified_at_any_rotation_and_size() {
        let cases = [
            ("palm", Pose::Palm),
            ("palm_left", Pose::Palm),
            ("relaxed", Pose::Palm),
            ("fist", Pose::Fist),
            ("point", Pose::Point),
        ];
        for (name, want) in cases {
            for turn in 0..8 {
                let m = Mat3::from_rotation_z(turn as f32 * 0.8) * Mat3::from_rotation_y(turn as f32);
                let p = sample(name).map(|p| m * p * 1.7);
                let (got, sure) = best(&p);
                // Known limit: from some sides a relaxed hand's fingertips line up like a pinch. A
                // stricter rule would lose a sixth of real pinches.
                if name == "relaxed" && turn > 0 {
                    continue;
                }
                assert!(got == want && sure > 0.8, "{name}: {got:?} {sure}");
            }
        }
        assert!(best(&sample("victory")).1 < 0.6, "a pose with no meaning must not trigger");
        assert_eq!(best(&posed(Pose::Pinch, true, Vec2::ZERO, 1.0, 1.0).image).0, Pose::Pinch);
    }

    #[test]
    fn one_bad_frame_changes_nothing() {
        let mut r = Rig::new();
        r.run(0.5, |_| vec![at(Pose::Fist, true, 0.5)]);
        assert_eq!(r.g.hands[0].pose, Pose::Fist);
        r.run(DT * 0.5, |_| vec![at(Pose::Palm, true, 0.5)]);
        assert_eq!(r.g.hands[0].pose, Pose::Fist);
        r.run(0.5, |_| vec![at(Pose::Palm, true, 0.5)]);
        assert_eq!(r.g.hands[0].pose, Pose::Palm);
    }

    #[test]
    fn a_grab_survives_a_dropout_and_ends_when_the_hand_is_gone() {
        let mut r = Rig::new();
        r.run(0.5, |_| vec![at(Pose::Pinch, true, 0.5)]);
        assert_eq!(r.g.mode, Mode::Grab { right: true });
        r.run(0.15, |_| vec![]);
        assert_eq!(r.g.mode, Mode::Grab { right: true });
        r.run(0.3, |_| vec![]);
        assert_eq!(r.g.mode, Mode::Free);
    }

    #[test]
    fn a_grab_is_not_stolen_by_the_other_hand() {
        let mut r = Rig::new();
        r.run(0.4, |_| vec![at(Pose::Pinch, true, 0.7)]);
        r.run(2.0, |_| vec![at(Pose::Pinch, true, 0.7), at(Pose::Palm, false, 0.3)]);
        assert_eq!(r.g.mode, Mode::Grab { right: true });
        assert!(r.events.is_empty());
    }

    #[test]
    fn two_pinches_scale_by_the_change_in_distance() {
        let mut r = Rig::new();
        r.run(0.5, |_| vec![at(Pose::Pinch, true, 0.6), at(Pose::Pinch, false, 0.4)]);
        r.run(1.0, |u| {
            let d = 0.1 + 0.1 * (2.0 * u as f32).min(1.0);
            vec![at(Pose::Pinch, true, 0.5 + d), at(Pose::Pinch, false, 0.5 - d)]
        });
        let Mode::Scale(s) = r.g.mode else { panic!("{:?}", r.g.mode) };
        // the fingertips are offset from the palms, so the ratio is close to 2 but not equal
        assert!((1.6..3.2).contains(&s), "{s}");
    }

    #[test]
    fn two_palms_reset_once_per_hold() {
        let both = |_| vec![at(Pose::Palm, true, 0.7), at(Pose::Palm, false, 0.3)];
        let mut r = Rig::new();
        r.run(0.6, both);
        assert!(r.events.is_empty(), "too early");
        r.run(3.0, both);
        assert_eq!(r.events, [Event::Reset]);
    }

    #[test]
    fn hands_that_left_cannot_finish_a_reset() {
        let mut r = Rig::new();
        r.run(0.9, |_| vec![at(Pose::Palm, true, 0.7), at(Pose::Palm, false, 0.3)]);
        assert!(matches!(r.g.mode, Mode::Reset(p) if p > 0.7), "{:?}", r.g.mode);
        r.run(0.5, |_| vec![]);
        assert!(r.events.is_empty());
    }

    #[test]
    fn letting_go_after_a_fast_drag_is_not_a_swipe() {
        let mut r = Rig::new();
        r.run(0.4, |_| vec![at(Pose::Pinch, true, 0.2)]);
        r.run(0.3, |u| vec![at(Pose::Pinch, true, 0.2 + 0.6 * u as f32)]);
        r.run(0.5, |_| vec![at(Pose::Palm, true, 0.8)]);
        assert!(r.events.is_empty(), "{:?}", r.events);
    }

    #[test]
    fn swipes_need_speed_and_cool_down() {
        let mut r = Rig::new();
        r.run(1.5, |u| vec![at(Pose::Palm, true, 0.1 + 0.8 * u as f32)]);
        assert!(r.events.is_empty(), "a slow sweep is not a swipe");
        let mut r = Rig::new();
        r.run(0.4, |_| vec![at(Pose::Palm, true, 0.1)]);
        r.run(0.3, |u| vec![at(Pose::Palm, true, 0.1 + 0.8 * u as f32)]);
        r.run(0.3, |u| vec![at(Pose::Palm, true, 0.9 - 0.8 * u as f32)]);
        assert_eq!(r.events, [Event::Swipe(1)]);
    }

    #[test]
    fn a_flick_goes_up_and_raising_a_hand_is_not_one() {
        let palm = |y: f32| vec![posed(Pose::Palm, true, vec2(0.5, y), 0.3, 16.0 / 9.0)];
        let mut r = Rig::new();
        r.run(0.3, |u| palm(1.0 - 0.6 * u as f32));
        r.run(1.0, |_| palm(0.4));
        r.run(0.3, |u| palm(0.4 + 0.4 * u as f32));
        assert!(r.events.is_empty(), "{:?}", r.events);
        r.run(1.0, |_| palm(0.8));
        r.run(0.3, |u| palm(0.8 - 0.6 * u as f32));
        assert_eq!(r.events, [Event::Flick]);
        // half as far from the camera's point of view, from twice the distance; then too slow
        let small = |y: f32| vec![posed(Pose::Palm, true, vec2(0.5, y), 0.15, 16.0 / 9.0)];
        for (seconds, wanted) in [(0.3, 1), (1.2, 0)] {
            let mut r = Rig::new();
            r.run(1.0, |_| small(0.7));
            r.run(seconds, |u| small(0.7 - 0.3 * u as f32));
            assert_eq!(r.events.len(), wanted, "in {seconds} s");
        }
    }

    #[test]
    fn a_wrong_first_label_is_corrected() {
        let mut r = Rig::new();
        r.run(DT * 0.5, |_| vec![at(Pose::Palm, false, 0.7)]);
        r.run(0.3, |_| vec![at(Pose::Palm, true, 0.7)]);
        assert!(r.g.hands[0].right);
        // the same with both hands up, where one mistake used to swap the pair
        let mut r = Rig::new();
        r.run(DT * 0.5, |_| vec![at(Pose::Fist, false, 0.7), at(Pose::Point, true, 0.3)]);
        r.run(0.3, |_| vec![at(Pose::Fist, true, 0.7), at(Pose::Point, false, 0.3)]);
        assert_eq!(r.g.hand(true).unwrap().pose, Pose::Fist);
        assert_eq!(r.g.hand(false).unwrap().pose, Pose::Point);
    }

    #[test]
    fn a_flipped_label_does_not_swap_hands() {
        let mut r = Rig::new();
        r.run(0.4, |_| vec![at(Pose::Fist, true, 0.7), at(Pose::Palm, false, 0.3)]);
        r.run(0.2, |_| vec![at(Pose::Palm, true, 0.3), at(Pose::Fist, false, 0.7)]);
        assert_eq!(r.g.hand(true).unwrap().pose, Pose::Fist);
        assert_eq!(r.g.hands.len(), 2);
    }

    #[test]
    fn the_filter_removes_jitter_and_keeps_up_with_motion() {
        let (mut f, dt) = (OneEuro::default(), DT as f32);
        let mut worst: f32 = 0.0;
        for i in 0..90 {
            let noise = if i % 2 == 0 { 0.003 } else { -0.003 };
            f.update(Vec3::X * noise, dt, 1.5, 8.0);
            if i > 30 {
                worst = worst.max(f.x.x.abs());
            }
        }
        assert!(worst < 0.0015, "jitter {worst}");
        for i in 0..30 {
            f.update(Vec3::X * i as f32 * dt, dt, 1.5, 8.0);
        }
        let behind = 29.0 * dt - f.x.x;
        assert!(behind < 0.03, "lags by {behind} of the picture");
    }
}
