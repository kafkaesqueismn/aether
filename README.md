# AETHER

Bend a quarter of a million particles with your hands. A webcam tracks them, the GPU moves the particles, and the gravity is real.

![A fist pulling a tidal stream out of the disc](docs/orbital.jpg)

**Status:** the Physics, Vision and Spatial modes work.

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
| fast sideways swipe | next mode: physics, vision, spatial |
| open palm thrown upwards | next scene in this mode; in vision, greyscale or colour |
| two open palms, held | reset |

| key | | key | |
|---|---|---|---|
| `X` | camera off and on | `C` | showcase: no interface, stronger effects |
| `M` `1`-`5` | next mode, scene in this mode | `V` | 9:16 frame |
| `R` `Space` | reset, pause | `F` | field vectors, or motion in vision |
| `+` `-` | particle count | `B` `G` `H` | camera picture, greyscale or colour, interface |
| `Tab` | tuning panel | `F11` `Esc` | fullscreen, quit |
| `W` | wireframe objects | `N` | grid and axes |
| `L` | swap left and right, for a camera that mirrors its own picture | | |

Without a camera: left mouse button is a fist, right is a palm, middle is a pinch.

## Vision mode

Your camera picture with what the computer finds in it: face mesh, hand skeletons, objects with confidence scores, optical flow, outlines and coordinates. Point at an object to highlight it. `Tab` switches each layer on or off and sets how sure it must be about objects. Nothing identifies or remembers a person.

The largest person in view is described by what shows: length and colour of hair, colour of the top, glasses or a hat, and a smile, open mouth, closed eyes or raised eyebrows. A segmentation model marks which pixels are hair and which are clothes, and the colours are measured there, hair against the face so that lighting matters less. It does not guess at age, sex, origin or health. Coloured light still fools it.

Detectors guess, so guesses are filtered. An object must be found three times in a row in the same place, a hand near the camera is not a person, and motion counts only where the picture changed by more than its noise. In a dark, grainy picture that hides some real motion.

Objects come from D-FINE, which knows 365 kinds of thing but not hairbrushes or combs and calls them remotes or spoons. So CLIP takes a second look at up to two small things a frame and names those. On 14 photos with a phone in them the phone was found with enough confidence in 12, against 5 for the model used before. Of about eight clear hairbrush photos, 3 were named. In 300 photos of people without one, it never claimed to see one.

Each detector has its own thread and skips frames it cannot keep up with. Measured on a Ryzen 5 5500 with a 720p, 30 fps test video, without the renderer:

| | results per second | time each |
|---|---|---|
| hands | 29.7 | 27.7 ms |
| faces | 29.7 | 20.6 ms |
| objects | 4.2 | 230.9 ms |
| motion | 29.8 | 6.6 ms |

Together they use about 5.6 CPU cores, against 2 in physics mode, where only hands run.

## Spatial mode

![The Earth made of particles](docs/earth.jpg)

The same particles form objects you can hold: the Earth, an invented planetary system, a Klein bottle, a trefoil knot and an icosahedron. Changing scene makes the particles flow from one into the next.

| hand | effect |
|---|---|
| pinch on the object | spin it, or twist the wrist to turn it like a dial; let go to throw it |
| pinch beside it | turn the view |
| two pinches | move, turn and scale it, like two fingers on a touch screen |
| fist, open palm | tear it or push it in; it heals |
| point | latitude and longitude on the Earth, coordinates on the others |
| two open palms, held | put it back; the planetary system becomes a new one |

Coastlines are real, and the bright side of the Earth is where the sun is now, to about four degrees. The planets are invented, but their speeds follow Kepler's third law.

## How it works

    camera -> vision/tracker.py -> pipe -> tracker.rs -> gesture.rs -> core.rs -> world.rs -> gpu.rs
              MediaPipe, own process       newest only   one mode     mapping    Kepler      compute, draw

- **Vision is a separate Python process.** MediaPipe has no Rust API. A slow or crashed camera cannot stall drawing. Both ends keep only the newest frame, so delay does not build up.
- **Gesture thresholds** come from 780 HaGRID photos: 360 to choose them and 420 others to check. On those 420: open palm 66 of 66, pointing 64 of 68, fist 58 of 64, pinch 59 of 68.
- **Gestures** use finger straightness (knuckle-to-tip distance over bone length) from 3D landmarks, so hand rotation and distance do not matter. A One Euro filter removes jitter. A pose needs time and confidence to start and lower confidence to stop, and one state machine decides between the hands.
- **Kepler** integrates the few massive bodies in `f64`. The GPU treats particles as massless tracers in their field.

## The maths

Each particle feels every body and hand, with softening `e` to keep close passes finite, plus a harmonic trap in the third scene:

    a(x) = -w^2 x + sum_i mu_i d_i / (|d_i|^2 + e_i^2)^(3/2),   d_i = x_i - x

A palm is a negative `mu`. Steps are drift-kick-drift leapfrog, second order and symplectic, at a fixed 1/240 s. Kepler advances the bodies half a step before each force evaluation and half a step after, so both sides agree on the time. Below 30 fps time slows down instead of the step growing.

The scenes: a disc on circular orbits with two companions, the figure-eight three-body orbit inside a disc, and shells of randomly tilted circular orbits in a harmonic trap, which keep their shape until you touch them.

In spatial mode each particle hangs on a damped spring to its place on the object, `a = 30 (home - x) - 7 v`, plus the pull of the hands. It is slightly underdamped, so a torn object overshoots a little and closes in about a second. Points are spread evenly over the curved surfaces by accepting each in proportion to the area it stands for.

`cargo test` runs the real shader and checks its order of convergence, energy and angular momentum on an eccentric orbit, and agreement with the CPU field. `.venv/bin/python tests/motion_test.py` checks for motion that is not there, `tests/person_test.py` the names given to hair and clothes in different light. Gesture tests use landmarks from real photos.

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

The Earth at 1920x1080 (`--bench --spatial 1`): 2.42 ms median and 3.97 ms p99 with 262,144 particles, 10.58 and 16.47 ms with 2,097,152. Changing scene builds the new object on the CPU first, a short hitch that grows with the particle count.

## Settings

What you change in the panel or with the keys is kept in `~/.config/aether/settings`. Delete the file for the defaults. Showcase, the 9:16 frame and the scene start fresh each time.

## Privacy

Everything runs locally. Pictures and landmarks travel over a pipe between two processes, never a socket, and are never saved. `X` kills the camera process. The dot at the bottom right shows the camera state in every mode.

## Limits

- Particles do not attract each other, and hands do not pull the ringed bodies: pinch those instead.
- Bodies do not collide.
- From some angles a relaxed hand looks like a pinch: 8 of 116 photos of hands doing nothing in particular.
- "Frame age" starts when the picture reaches the program. Camera exposure and the display add more.
- Object detection still makes mistakes, and hairbrushes and combs are hit and miss.
- MediaPipe is pinned to 0.10.35: version 1.5.0 was killed while loading the model on the development machine, cause unknown.

## Credits

Map data: [Natural Earth](https://www.naturalearthdata.com), public domain. Hand and face models and face mesh layout: MediaPipe (Apache 2.0). Objects: D-FINE (Apache 2.0) and OpenAI CLIP (MIT). Test landmarks come from MediaPipe's sample photos. Font: JetBrains Mono (OFL), Nerd Fonts build.

## Licence

The code is under the [MIT licence](LICENSE). The font, the map data and the models that `setup.sh` downloads keep their own licences, see above.
