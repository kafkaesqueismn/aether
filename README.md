# AETHER

Bend a quarter of a million particles with your hands. A webcam tracks them, the GPU moves the particles, and the gravity is real.

![A fist pulling a tidal stream out of the disc](docs/orbital.jpg)

**Status:** the Physics and Vision modes work. The Spatial mode is not built yet.

## Run

    git clone https://github.com/kafkaesqueismn/kepler
    git clone https://github.com/kafkaesqueismn/aether
    cd aether
    ./setup.sh               # once: Python environment for the camera, models
    cargo run --release      # 1920x1080 window, camera on

Needs Rust, `uv`, a Vulkan GPU, and [Kepler](https://github.com/kafkaesqueismn/kepler) cloned next to this folder, as above. `--fullscreen` fills the screen, `--demo` plays scripted hands without a camera, `--help` lists the rest.

| hand | effect |
|---|---|
| fist | attract |
| open palm | repel |
| pinch on a ringed body | grab it, let go to throw it |
| pinch on empty space | turn the view, by dragging or twisting the wrist |
| two pinches | zoom |
| point | read the field strength at the fingertip |
| fast sideways swipe | next scene; vision comes after the third |
| two open palms, held | reset |

| key | | key | |
|---|---|---|---|
| `X` | camera off and on | `C` | showcase: no interface, stronger effects |
| `1` `2` `3` `4` | scene, vision | `V` | 9:16 frame |
| `R` `Space` | reset, pause | `F` | field vectors, or motion in vision |
| `+` `-` | particle count | `B` `G` `H` | camera picture, greyscale or colour, interface |
| `Tab` | tuning panel | `F11` `Esc` | fullscreen, quit |

Without a camera: left mouse button is a fist, right is a palm, middle is a pinch.

## Vision mode

Your camera picture with what the computer finds in it: face mesh, hand skeletons, objects with confidence scores, optical flow, outlines and coordinates. Point at an object to highlight it. `Tab` switches each layer on or off and sets how sure it must be about objects. Faces are outlined only: nothing identifies or remembers a person.

Detectors guess, so guesses are filtered. An object must be found four times in a row in the same place, a hand near the camera is not a person, and motion counts only where the picture changed by more than its noise. In a dark, grainy picture that hides some real motion.

Each detector has its own thread and skips frames it cannot keep up with. Measured on a Ryzen 5 5500 with a 720p, 30 fps test video, without the renderer:

| | results per second | time each |
|---|---|---|
| hands | 29.2 | 29.3 ms |
| faces | 29.8 | 21.6 ms |
| objects | 19.0 | 52.5 ms |
| motion | 29.7 | 6.7 ms |

Together they use about 5 CPU cores, against 2 in physics mode, where only hands run.

## How it works

    camera -> vision/tracker.py -> pipe -> tracker.rs -> gesture.rs -> core.rs -> world.rs -> gpu.rs
              MediaPipe, own process       newest only   one mode     mapping    Kepler      compute, draw

- **Vision is a separate Python process.** MediaPipe has no Rust API. A slow or crashed camera cannot stall drawing. Both ends keep only the newest frame, so delay does not build up.
- **Gestures** use finger straightness (knuckle-to-tip distance over bone length) from 3D landmarks, so hand rotation and distance do not matter. A One Euro filter removes jitter. A pose needs time and confidence to start and lower confidence to stop, and one state machine decides between the hands.
- **Kepler** integrates the few massive bodies in `f64`. The GPU treats particles as massless tracers in their field.

## The maths

Each particle feels every body and hand, with softening `e` to keep close passes finite, plus a harmonic trap in the third scene:

    a(x) = -w^2 x + sum_i mu_i d_i / (|d_i|^2 + e_i^2)^(3/2),   d_i = x_i - x

A palm is a negative `mu`. Steps are drift-kick-drift leapfrog, second order and symplectic, at a fixed 1/240 s. Kepler advances the bodies half a step before each force evaluation and half a step after, so both sides agree on the time. Below 30 fps time slows down instead of the step growing.

The scenes: a disc on circular orbits with two companions, the figure-eight three-body orbit inside a disc, and shells of randomly tilted circular orbits in a harmonic trap, which keep their shape until you touch them.

`cargo test` runs the real shader and checks its order of convergence, energy and angular momentum on an eccentric orbit, and agreement with the CPU field. `.venv/bin/python tests/motion_test.py` checks for motion that is not there. Gesture tests use landmarks from real photos.

![Field vectors between a repelling and an attracting hand](docs/field.jpg)

## Speed

`cargo run --release -- --bench --size 3440x1440`: RTX 3050, 3440x1440, CPU and GPU time for one frame, without presentation or hand tracking.

| particles | median | p99 |
|---|---|---|
| 65,536 | 1.95 ms | 2.55 ms |
| 262,144 (default) | 3.45 ms | 4.40 ms |
| 524,288 | 5.46 ms | 6.41 ms |
| 1,048,576 | 9.20 ms | 14.16 ms |
| 2,097,152 | 15.81 ms | 16.77 ms |

Drawing dominates at high counts, and the cost depends on how much of the screen the streaks cover. Hand tracking took about 28 ms a frame on the CPU, on test video.

## Privacy

Everything runs locally. Pictures and landmarks travel over a pipe between two processes, never a socket, and are never saved. `X` kills the camera process. The dot at the bottom right shows the camera state in every mode.

## Limits

- Particles do not attract each other, and hands do not pull the ringed bodies: pinch those instead.
- Bodies do not collide.
- The pinch threshold has not been measured on photos of real pinches. Adjust it in `gesture.rs`.
- "Frame age" starts when the picture reaches the program. Camera exposure and the display add more.
- Tuning is not saved between runs.
- Object detection uses a small, fast model (EfficientDet-Lite0) that knows 80 everyday things and still makes mistakes.
- MediaPipe is pinned to 0.10.35: version 1.5.0 was killed while loading the model on the development machine, cause unknown.

## Credits

Written by Claude (Anthropic). Models and face mesh layout: MediaPipe (Apache 2.0). Test landmarks come from MediaPipe's sample photos. Font: JetBrains Mono (OFL), Nerd Fonts build.
