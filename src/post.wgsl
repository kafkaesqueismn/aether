struct Post {
    picture: vec4f,   // scale and offset from the frame to the camera picture
    bloom: f32,
    backdrop: f32,
    time: f32,
    pad: f32,
}
@group(0) @binding(0) var linear_clamp: sampler;
@group(0) @binding(1) var source: texture_2d<f32>;
@group(1) @binding(0) var bloom: texture_2d<f32>;
@group(1) @binding(1) var picture: texture_2d<f32>;
@group(1) @binding(2) var<uniform> post: Post;

struct Out { @builtin(position) at: vec4f, @location(0) uv: vec2f }

@vertex
fn full(@builtin(vertex_index) v: u32) -> Out {
    let uv = vec2f(f32((v << 1u) & 2u), f32(v & 2u));
    return Out(vec4f(uv * vec2f(2, -2) + vec2f(-1, 1), 0, 1), uv);
}

@fragment
fn nothing() -> @location(0) vec4f { return vec4f(0); }

@fragment
fn copy(i: Out) -> @location(0) vec4f { return textureSampleLevel(source, linear_clamp, i.uv, 0.0); }

fn tap(uv: vec2f, x: f32, y: f32) -> vec3f {
    let texel = 1.0 / vec2f(textureDimensions(source));
    return textureSampleLevel(source, linear_clamp, uv + vec2f(x, y) * texel, 0.0).rgb;
}

// Five overlapping bilinear boxes: wide enough that small bright dots do not flicker.
@fragment
fn down(i: Out) -> @location(0) vec4f {
    var c = tap(i.uv, 0, 0) * 0.5;
    c += (tap(i.uv, -1, -1) + tap(i.uv, 1, -1) + tap(i.uv, -1, 1) + tap(i.uv, 1, 1)) * 0.125;
    return vec4f(c, 1);
}

// 3x3 tent
@fragment
fn up(i: Out) -> @location(0) vec4f {
    var c = tap(i.uv, 0, 0) * 4.0;
    c += (tap(i.uv, -1, 0) + tap(i.uv, 1, 0) + tap(i.uv, 0, -1) + tap(i.uv, 0, 1)) * 2.0;
    c += tap(i.uv, -1, -1) + tap(i.uv, 1, -1) + tap(i.uv, -1, 1) + tap(i.uv, 1, 1);
    return vec4f(c / 16.0, 1);
}

@fragment
fn compose(i: Out) -> @location(0) vec4f {
    var c = textureSampleLevel(source, linear_clamp, i.uv, 0.0).rgb;
    c += textureSampleLevel(bloom, linear_clamp, i.uv, 0.0).rgb * (post.bloom / 6.0); // six levels were added
    let from_centre = i.uv - 0.5;
    if post.backdrop > 0.0 {
        let uv = i.uv * post.picture.xy + post.picture.zw;
        let inside = all(uv >= vec2f(0)) && all(uv <= vec2f(1));
        let grey = textureSampleLevel(picture, linear_clamp, uv, 0.0).r;
        c += vec3f(0.80, 0.92, 1.0) * pow(grey, 2.4) * post.backdrop * select(0.0, 1.0, inside);
    }
    c *= 1.0 - 0.55 * smoothstep(0.35, 0.95, length(from_centre) * 1.25);
    // Logarithmic response, as in astronomical images: faint streams and dense cores both keep
    // detail. Scaling by the brightest channel keeps the hue until the very top.
    let l = max(max(c.r, c.g), max(c.b, 1e-6));
    let shown = min(log(1.0 + 14.0 * l) / log(1.0 + 14.0 * 6.0), 1.0);
    c = mix(c / l, vec3f(1.0), smoothstep(0.65, 1.0, shown) * 0.85) * pow(shown, 1.15) + vec3f(0.012, 0.014, 0.017);
    // noise below one 8-bit step, so dark glows do not show bands
    let n = fract(52.9829189 * fract(dot(i.at.xy + post.time * 60.0, vec2f(0.06711056, 0.00583715))));
    return vec4f(c + (n - 0.5) / 255.0, 1);
}
