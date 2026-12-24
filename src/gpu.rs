//! Everything that touches the graphics card: particle steps, trails, lines, bloom, final image.
use bytemuck::{Pod, Zeroable};
use egui_wgpu::wgpu::{self, util::DeviceExt};
use glam::{Mat4, Vec2, Vec3, Vec4};
use std::error::Error;

pub const MAX_SOURCES: usize = 8;
const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const STEP_STRIDE: u64 = 256;
const BLOOM_LEVELS: u32 = 6;
const MAX_LINES: usize = 16384;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Particle {
    pub pos: Vec3,
    pub seed: f32,
    pub vel: Vec3,
    pub pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct Step {
    pub dt: f32,
    pub trap: f32,
    pub morph: f32,
    pub count: u32,
    /// Above zero, particles are tied to their home by a spring of this strength.
    pub spring: f32,
    pub damping: f32,
    pub time: f32,
    pub pad: f32,
    pub softening: [[f32; 4]; 2],
    pub sources: [Vec4; MAX_SOURCES],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct Camera {
    pub matrix: Mat4,
    pub viewport: Vec2,
    pub lead: f32,
    pub streak: f32,
    pub radius: f32,
    pub gain: f32,
    pub speed: f32,
    pub distance: f32,
    /// 1 for objects: colour from the particle, light from its depth within `size`.
    pub solid: f32,
    pub size: f32,
    pub pad: [f32; 2],
}

impl Step {
    /// Adds point masses: position and mu, with the softening squared.
    pub fn with(mut self, sources: &[(Vec4, f32)]) -> Self {
        assert!(sources.len() <= MAX_SOURCES);
        self.count = sources.len() as u32;
        for (i, &(source, softening)) in sources.iter().enumerate() {
            self.sources[i] = source;
            self.softening[i / 4][i % 4] = softening;
        }
        self
    }
}

/// A glowing line between two screen points (-1..1, y up).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Line {
    pub a: Vec2,
    pub b: Vec2,
    pub color: Vec4,
    pub width: f32,
    pub pad: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct Post {
    pub picture: Vec4,
    pub bloom: f32,
    pub backdrop: f32,
    pub time: f32,
    /// Strength of the glowing outlines on the camera picture.
    pub edges: f32,
    /// 1 for a colour picture, 0 for grey.
    pub colour: f32,
    pub pad: [f32; 3],
}

pub struct Scene<'a> {
    pub steps: &'a [Step],
    pub camera: Camera,
    pub post: Post,
    /// False skips drawing the particles. Old trails still fade.
    pub particles: bool,
    pub lines: &'a [Line],
    /// Share of the trails that survives this frame.
    pub decay: f32,
}

/// Device creation shared by the window, the benchmark and the tests.
pub fn open(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface>,
) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue), Box<dyn Error>> {
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: surface,
        ..Default::default()
    }))?;
    let (device, queue) = pollster::block_on(
        adapter.request_device(&wgpu::DeviceDescriptor { required_limits: adapter.limits(), ..Default::default() }),
    )?;
    Ok((adapter, device, queue))
}

struct Targets {
    size: (u32, u32),
    trail: wgpu::TextureView,
    trail_in: wgpu::BindGroup,
    scene: wgpu::TextureView,
    scene_in: wgpu::BindGroup,
    bloom: Vec<(wgpu::TextureView, wgpu::BindGroup)>,
    fresh: bool,
}

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub count: u32,
    particles: wgpu::Buffer,
    home: wgpu::Buffer,
    steps: wgpu::Buffer,
    camera: wgpu::Buffer,
    post: wgpu::Buffer,
    lines: wgpu::Buffer,
    sim_in: wgpu::BindGroup,
    draw_in: wgpu::BindGroup,
    line_in: wgpu::BindGroup,
    compose_in: wgpu::BindGroup,
    picture: wgpu::Texture,
    sampler: wgpu::Sampler,
    source_layout: wgpu::BindGroupLayout,
    sim: wgpu::ComputePipeline,
    draw: wgpu::RenderPipeline,
    line: wgpu::RenderPipeline,
    fade: wgpu::RenderPipeline,
    copy: wgpu::RenderPipeline,
    down: wgpu::RenderPipeline,
    up: wgpu::RenderPipeline,
    compose: wgpu::RenderPipeline,
    targets: Targets,
}

fn buffer(device: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn bind(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, items: &[wgpu::BindingResource]) -> wgpu::BindGroup {
    let entries: Vec<_> = items
        .iter()
        .enumerate()
        .map(|(i, r)| wgpu::BindGroupEntry { binding: i as u32, resource: r.clone() })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &entries })
}

const ADD: wgpu::BlendState = {
    let c = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    };
    wgpu::BlendState { color: c, alpha: c }
};
/// Multiplies what is there by the blend constant.
const FADE: wgpu::BlendState = {
    let c = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::Zero,
        dst_factor: wgpu::BlendFactor::Constant,
        operation: wgpu::BlendOperation::Add,
    };
    wgpu::BlendState { color: c, alpha: c }
};

impl Gpu {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, output: wgpu::TextureFormat, start: &[Particle]) -> Self {
        use wgpu::BufferUsages as U;
        let module = |label, text: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(text.into()),
            })
        };
        let sim_module = module("sim", include_str!("sim.wgsl"));
        let draw_module = module("draw", include_str!("draw.wgsl"));
        let post_module = module("post", include_str!("post.wgsl"));

        let layout = |visibility, types: &[wgpu::BindingType]| {
            let entries: Vec<_> = types
                .iter()
                .enumerate()
                .map(|(i, &ty)| wgpu::BindGroupLayoutEntry { binding: i as u32, visibility, ty, count: None })
                .collect();
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries })
        };
        let data = |ty, dynamic| wgpu::BindingType::Buffer { ty, has_dynamic_offset: dynamic, min_binding_size: None };
        let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let image = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let uniform = wgpu::BufferBindingType::Uniform;
        let sim_layout = layout(
            wgpu::ShaderStages::COMPUTE,
            &[data(storage(false), false), data(storage(true), false), data(uniform, true)],
        );
        let draw_layout = layout(wgpu::ShaderStages::VERTEX, &[data(uniform, false), data(storage(true), false)]);
        let line_layout = layout(wgpu::ShaderStages::VERTEX, &[data(uniform, false)]);
        let source_layout = layout(
            wgpu::ShaderStages::FRAGMENT,
            &[wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), image],
        );
        let compose_layout = layout(wgpu::ShaderStages::FRAGMENT, &[image, image, data(uniform, false)]);

        let sim = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sim"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                bind_group_layouts: &[Some(&sim_layout)],
                ..Default::default()
            })),
            module: &sim_module,
            entry_point: None,
            compilation_options: Default::default(),
            cache: None,
        });
        let line_attributes = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32];
        let line_buffers = [Some(wgpu::VertexBufferLayout {
            array_stride: size_of::<Line>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &line_attributes,
        })];
        let pipeline = |module: &wgpu::ShaderModule,
                        stages: (&str, &str),
                        groups: &[Option<&wgpu::BindGroupLayout>],
                        buffers: &[Option<wgpu::VertexBufferLayout>],
                        blend,
                        format| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(stages.1),
                layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    bind_group_layouts: groups,
                    ..Default::default()
                })),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some(stages.0),
                    compilation_options: Default::default(),
                    buffers,
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(stages.1),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let draw = pipeline(&draw_module, ("particle", "particle_light"), &[Some(&draw_layout)], &[], Some(ADD), HDR);
        let line = pipeline(&draw_module, ("line", "line_light"), &[Some(&line_layout)], &line_buffers, Some(ADD), HDR);
        let one = [Some(&source_layout)];
        let fade = pipeline(&post_module, ("full", "nothing"), &[], &[], Some(FADE), HDR);
        let copy = pipeline(&post_module, ("full", "copy"), &one, &[], None, HDR);
        let down = pipeline(&post_module, ("full", "down"), &one, &[], None, HDR);
        let up = pipeline(&post_module, ("full", "up"), &one, &[], Some(ADD), HDR);
        let both = [Some(&source_layout), Some(&compose_layout)];
        let compose = pipeline(&post_module, ("full", "compose"), &both, &[], None, output);

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let steps = buffer(&device, "steps", STEP_STRIDE * crate::world::MAX_STEPS as u64, U::UNIFORM);
        let camera = buffer(&device, "camera", size_of::<Camera>() as u64, U::UNIFORM);
        let post = buffer(&device, "post", size_of::<Post>() as u64, U::UNIFORM);
        let lines = buffer(&device, "lines", (MAX_LINES * size_of::<Line>()) as u64, U::VERTEX);
        let (particles, home) = Self::particle_buffers(&device, start);
        let sim_in = Self::bind_sim(&device, &sim, &particles, &home, &steps);
        let draw_in = bind(&device, &draw_layout, &[camera.as_entire_binding(), particles.as_entire_binding()]);
        let line_in = bind(&device, &line_layout, &[camera.as_entire_binding()]);
        let picture = Self::picture_texture(&device, (1, 1), false);
        let targets = Self::targets(&device, &source_layout, &sampler, (64, 64));
        let compose_in = Self::bind_compose(&device, &compose, &targets, &picture, &post);
        Gpu {
            count: start.len() as u32,
            device,
            queue,
            particles,
            home,
            steps,
            camera,
            post,
            lines,
            sim_in,
            draw_in,
            line_in,
            compose_in,
            picture,
            sampler,
            source_layout,
            sim,
            draw,
            line,
            fade,
            copy,
            down,
            up,
            compose,
            targets,
        }
    }

    fn particle_buffers(device: &wgpu::Device, start: &[Particle]) -> (wgpu::Buffer, wgpu::Buffer) {
        let make = |label, usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(start),
                usage: usage | wgpu::BufferUsages::STORAGE,
            })
        };
        (make("particles", wgpu::BufferUsages::COPY_SRC), make("home", wgpu::BufferUsages::COPY_DST))
    }

    fn bind_sim(
        device: &wgpu::Device,
        sim: &wgpu::ComputePipeline,
        particles: &wgpu::Buffer,
        home: &wgpu::Buffer,
        steps: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let one_step = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: steps,
            offset: 0,
            size: wgpu::BufferSize::new(size_of::<Step>() as u64),
        });
        bind(
            device,
            &sim.get_bind_group_layout(0),
            &[particles.as_entire_binding(), home.as_entire_binding(), one_step],
        )
    }

    fn bind_compose(
        device: &wgpu::Device,
        compose: &wgpu::RenderPipeline,
        targets: &Targets,
        picture: &wgpu::Texture,
        post: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let picture = picture.create_view(&Default::default());
        bind(
            device,
            &compose.get_bind_group_layout(1),
            &[
                wgpu::BindingResource::TextureView(&targets.bloom[0].0),
                wgpu::BindingResource::TextureView(&picture),
                post.as_entire_binding(),
            ],
        )
    }

    fn picture_texture(device: &wgpu::Device, (width, height): (u32, u32), colour: bool) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("camera picture"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: if colour { wgpu::TextureFormat::Rgba8Unorm } else { wgpu::TextureFormat::R8Unorm },
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }

    fn targets(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        size: (u32, u32),
    ) -> Targets {
        let make = |label, (width, height): (u32, u32)| {
            let view = device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: HDR,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default());
            let group = bind(
                device,
                layout,
                &[wgpu::BindingResource::Sampler(sampler), wgpu::BindingResource::TextureView(&view)],
            );
            (view, group)
        };
        let (trail, trail_in) = make("trail", size);
        let (scene, scene_in) = make("scene", size);
        let bloom = (1..=BLOOM_LEVELS).map(|l| make("bloom", ((size.0 >> l).max(1), (size.1 >> l).max(1)))).collect();
        Targets { size, trail, trail_in, scene, scene_in, bloom, fresh: true }
    }

    fn rebind(&mut self) {
        self.sim_in = Self::bind_sim(&self.device, &self.sim, &self.particles, &self.home, &self.steps);
        self.draw_in = bind(
            &self.device,
            &self.draw.get_bind_group_layout(0),
            &[self.camera.as_entire_binding(), self.particles.as_entire_binding()],
        );
    }

    /// Sets where the particles belong. A different count also replaces the particles themselves.
    pub fn set_home(&mut self, start: &[Particle]) {
        if start.len() as u32 == self.count {
            self.queue.write_buffer(&self.home, 0, bytemuck::cast_slice(start));
        } else {
            self.count = start.len() as u32;
            (self.particles, self.home) = Self::particle_buffers(&self.device, start);
            self.rebind();
        }
    }

    fn colour(&self) -> bool {
        self.picture.format() == wgpu::TextureFormat::Rgba8Unorm
    }

    pub fn set_picture(&mut self, size: (u32, u32), pixels: &[u8]) {
        let colour = pixels.len() as u32 == size.0 * size.1 * 4;
        if (self.picture.width(), self.picture.height()) != size || self.colour() != colour {
            self.picture = Self::picture_texture(&self.device, size, colour);
            self.compose_in = Self::bind_compose(&self.device, &self.compose, &self.targets, &self.picture, &self.post);
        }
        self.queue.write_texture(
            self.picture.as_image_copy(),
            pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size.0 * if colour { 4 } else { 1 }),
                rows_per_image: None,
            },
            self.picture.size(),
        );
    }

    fn simulate(&self, encoder: &mut wgpu::CommandEncoder, steps: &[Step]) {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.sim);
        for (i, step) in steps.iter().enumerate() {
            let offset = i as u64 * STEP_STRIDE;
            self.queue.write_buffer(&self.steps, offset, bytemuck::bytes_of(step));
            pass.set_bind_group(0, &self.sim_in, &[offset as u32]);
            pass.dispatch_workgroups(self.count.div_ceil(256), 1, 1);
        }
    }

    /// Draws one frame into the rectangle `at` (x, y, width, height in pixels) of `output`.
    pub fn render(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        output: &wgpu::TextureView,
        at: [u32; 4],
        scene: &Scene,
    ) {
        let size = (at[2].max(1), at[3].max(1));
        if self.targets.size != size {
            self.targets = Self::targets(&self.device, &self.source_layout, &self.sampler, size);
            self.compose_in = Self::bind_compose(&self.device, &self.compose, &self.targets, &self.picture, &self.post);
        }
        let lines = &scene.lines[..scene.lines.len().min(MAX_LINES)];
        self.queue.write_buffer(&self.camera, 0, bytemuck::bytes_of(&scene.camera));
        self.queue.write_buffer(
            &self.post,
            0,
            bytemuck::bytes_of(&Post { colour: self.colour() as u8 as f32, ..scene.post }),
        );
        self.queue.write_buffer(&self.lines, 0, bytemuck::cast_slice(lines));
        self.simulate(encoder, scene.steps);

        let fresh = std::mem::take(&mut self.targets.fresh);
        let t = &self.targets;
        let clear = wgpu::LoadOp::Clear(wgpu::Color::BLACK);
        {
            let mut pass = begin(encoder, &t.trail, if fresh { clear } else { wgpu::LoadOp::Load });
            let d = scene.decay as f64;
            pass.set_blend_constant(wgpu::Color { r: d, g: d, b: d, a: d });
            pass.set_pipeline(&self.fade);
            pass.draw(0..3, 0..1);
            pass.set_pipeline(&self.draw);
            pass.set_bind_group(0, &self.draw_in, &[]);
            pass.draw(0..6, 0..if scene.particles { self.count } else { 0 });
        }
        {
            let mut pass = begin(encoder, &t.scene, clear);
            pass.set_pipeline(&self.copy);
            pass.set_bind_group(0, &t.trail_in, &[]);
            pass.draw(0..3, 0..1);
            pass.set_pipeline(&self.line);
            pass.set_bind_group(0, &self.line_in, &[]);
            pass.set_vertex_buffer(0, self.lines.slice(..));
            pass.draw(0..6, 0..lines.len() as u32);
        }
        let mut filter = |pipeline, from: &wgpu::BindGroup, to: &wgpu::TextureView, load| {
            let mut pass = begin(encoder, to, load);
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, from, &[]);
            pass.draw(0..3, 0..1);
        };
        filter(&self.down, &t.scene_in, &t.bloom[0].0, clear);
        for pair in t.bloom.windows(2) {
            filter(&self.down, &pair[0].1, &pair[1].0, clear);
        }
        for pair in t.bloom.windows(2).rev() {
            filter(&self.up, &pair[1].1, &pair[0].0, wgpu::LoadOp::Load);
        }
        let mut pass = begin(encoder, output, clear);
        pass.set_viewport(at[0] as f32, at[1] as f32, size.0 as f32, size.1 as f32, 0.0, 1.0);
        pass.set_pipeline(&self.compose);
        pass.set_bind_group(0, &t.scene_in, &[]);
        pass.set_bind_group(1, &self.compose_in, &[]);
        pass.draw(0..3, 0..1);
    }

    pub fn wait(&self) {
        self.device.poll(wgpu::PollType::wait_indefinitely()).expect("GPU lost");
    }

    /// Copies a buffer back to the CPU. For tests and screenshots only: it stalls.
    pub fn read(&self, size: u64, copy: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Buffer)) -> Vec<u8> {
        let staging = buffer(&self.device, "readback", size, wgpu::BufferUsages::MAP_READ);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        copy(&mut encoder, &staging);
        self.queue.submit([encoder.finish()]);
        staging.map_async(wgpu::MapMode::Read, .., |r| r.expect("readback failed"));
        self.wait();
        staging.get_mapped_range(..).expect("mapped").to_vec()
    }
}

pub fn begin(
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    load: wgpu::LoadOp<wgpu::Color>,
) -> wgpu::RenderPass<'static> {
    encoder
        .begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
            })],
            ..Default::default()
        })
        .forget_lifetime()
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{vec3, vec4};

    /// Runs the real shader: `n` steps of size `dt` on `start`.
    fn run(start: &[Particle], step: Step, n: usize) -> Vec<Particle> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let (_, device, queue) = open(&instance, None).expect("these tests need a Vulkan device");
        let gpu = Gpu::new(device, queue, wgpu::TextureFormat::Rgba8Unorm, start);
        for _ in 0..n {
            let mut e = gpu.device.create_command_encoder(&Default::default());
            gpu.simulate(&mut e, &[step]);
            gpu.queue.submit([e.finish()]);
        }
        let size = size_of_val(start) as u64;
        let bytes = gpu.read(size, |e, to| e.copy_buffer_to_buffer(&gpu.particles, 0, to, 0, size));
        bytemuck::pod_collect_to_vec(&bytes)
    }

    fn kepler_step(dt: f32) -> Step {
        let mut s = Step { dt, count: 1, ..Default::default() };
        s.sources[0] = vec4(0.0, 0.0, 0.0, 1.0);
        s
    }

    fn at(pos: Vec3, vel: Vec3) -> Particle {
        Particle { pos, seed: 0.0, vel, pad: 0.0 }
    }

    #[test]
    fn shader_is_second_order_and_closes_a_circular_orbit() {
        let start = [at(Vec3::X, Vec3::Z)];
        let miss = |n: usize| run(&start, kepler_step(std::f32::consts::TAU / n as f32), n)[0].pos.distance(Vec3::X);
        let (coarse, fine) = (miss(60), miss(120));
        let order = (coarse / fine).log2();
        assert!((1.8..2.2).contains(&order), "order {order}, errors {coarse} and {fine}");
    }

    #[test]
    fn shader_conserves_energy_and_angular_momentum_on_an_eccentric_orbit() {
        let start = [at(Vec3::X, vec3(0.0, 0.0, 0.8))];
        let end = run(&start, kepler_step(1.0 / 240.0), 240 * 20)[0];
        let energy = |p: &Particle| 0.5 * p.vel.length_squared() - 1.0 / p.pos.length();
        let (e0, e1) = (energy(&start[0]), energy(&end));
        assert!(((e1 - e0) / e0).abs() < 1e-3, "energy {e0} -> {e1}");
        let l = end.pos.cross(end.vel).length();
        assert!((l - 0.8).abs() < 1e-3, "angular momentum {l}");
    }

    #[test]
    fn shader_and_cpu_agree_on_the_field() {
        use crate::world::{Preset, Well, World};
        let mut w = World::new(Preset::Orbit);
        w.wells[0] = Well { at: vec3(0.4, 0.1, -0.3), strength: -0.9 };
        let mut step = Step { dt: 1e-3, count: w.sources().len() as u32, ..Default::default() };
        for (i, (s, eps)) in w.sources().into_iter().enumerate() {
            step.sources[i] = s;
            step.softening[i / 4][i % 4] = eps;
        }
        let points = [vec3(0.5, 0.0, 0.2), vec3(-1.2, 0.3, 0.7), vec3(0.42, 0.1, -0.2)];
        let out = run(&points.map(|p| at(p, Vec3::ZERO)), step, 1);
        for (p, o) in points.iter().zip(out) {
            let (cpu, gpu) = (w.field(*p), o.vel / step.dt);
            assert!((cpu - gpu).length() < 1e-3 * cpu.length(), "{cpu} vs {gpu}");
        }
    }

    #[test]
    fn torn_objects_heal_and_orbiting_parts_keep_their_place() {
        let spring = Step { spring: 30.0, damping: 7.0, dt: 1.0 / 240.0, ..Default::default() };
        let still = [at(vec3(0.0, 1.0, 0.0), Vec3::ZERO)];
        let palm = spring.with(&[(vec4(0.0, 1.1, 0.0, -1.5), 0.0169)]);
        let pushed = run(&still, palm, 240)[0].pos;
        assert!(pushed.distance(still[0].pos) > 0.15, "{pushed}");
        // the same shader, now without the hand, starting a metre from home
        let away = Particle { vel: vec3(0.0, 3.0, 0.0), ..still[0] };
        assert!(run(&[away], spring, 480)[0].pos.distance(still[0].pos) < 0.02);
        // home.vel.x is a turning rate: a quarter turn from +z ends at +x
        let planet = [at(Vec3::Z, vec3(1.0, 0.0, 0.0))];
        let turned = Step { morph: 1.0, spring: 30.0, time: std::f32::consts::FRAC_PI_2, ..Default::default() };
        let p = run(&planet, turned, 1)[0];
        assert!(p.pos.distance(Vec3::X) < 1e-5 && p.vel == Vec3::ZERO, "{p:?}");
    }

    #[test]
    fn a_full_morph_brings_everything_home() {
        let start = [at(Vec3::X, Vec3::Z); 300];
        let out = run(&start, Step { morph: 1.0, ..kepler_step(0.0) }, 1);
        assert!(out.iter().all(|p| p.pos == Vec3::X && p.vel == Vec3::Z));
    }
}
