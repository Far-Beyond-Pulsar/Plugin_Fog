//! What fog scatters of a sun and of an even sky, every order of it, against a
//! path tracer of the same boxes on the CPU.
use glam::{vec3, Vec3};
use helio_core::CommandRecorder;
use wgpu::util::DeviceExt;

const HALF: [Vec3; 3] = [
    vec3(4.0, 4.0, 4.0),
    vec3(15.0, 3.0, 15.0),
    vec3(4.0, 12.0, 4.0),
];
const EXTINCTIONS: [f32; 3] = [0.05, 0.2, 0.5];
const ALBEDOS: [f32; 3] = [0.3, 0.9, 1.0];
const PHASES: [f32; 3] = [0.0, 0.3, 0.6];
/// Points a view ray takes, one for each equal part of what it meets.
const POINTS: u32 = 32;
const PATHS: u32 = 6000;

/// Uniform numbers in [0, 1), the same every run (xorshift64*).
struct Draws(u64);

impl Draws {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn phase(cosine: f32, g: f32) -> f32 {
    (1.0 - g * g) / (4.0 * std::f32::consts::PI * (1.0 + g * g - 2.0 * g * cosine).powf(1.5))
}

/// A direction drawn from the phase function about `dir`.
fn turned(dir: Vec3, g: f32, draws: &mut Draws) -> Vec3 {
    let u = draws.next();
    let cosine = if g == 0.0 {
        1.0 - 2.0 * u
    } else {
        let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u);
        (1.0 + g * g - s * s) / (2.0 * g)
    };
    let sine = (1.0 - cosine * cosine).max(0.0).sqrt();
    let (x, y) = dir.any_orthonormal_pair();
    let (s, c) = (draws.next() * std::f32::consts::TAU).sin_cos();
    (x * (sine * c) + y * (sine * s) + dir * cosine).normalize()
}

/// How far a box around the origin reaches from `p`, inside it, along `dir`.
fn way_out(p: Vec3, dir: Vec3, half: Vec3) -> f32 {
    let to_side = (half * dir.signum() - p) / dir;
    to_side.min_element().max(0.0)
}

struct Case {
    half: Vec3,
    extinction: f32,
    albedo: f32,
    g: f32,
}

impl Case {
    /// Where the view ray enters, and the share of it the box takes.
    fn view(&self) -> (Vec3, Vec3, f32) {
        let dir = vec3(0.05, -0.3, -1.0).normalize();
        let from = vec3(0.0, self.half.y * 0.4, self.half.z);
        let through = way_out(from, dir, self.half);
        (from, dir, 1.0 - (-self.extinction * through).exp())
    }

    /// The point where the ray has met the share `part` of what it meets.
    fn met(&self, part: f32) -> Vec3 {
        let (from, dir, taken) = self.view();
        from + dir * (-(1.0 - part * taken).ln() / self.extinction)
    }

    /// The light of a sun and of an even sky, both of 1, that the box scatters
    /// along the view ray, as shares of what the ray meets.
    fn traced(&self, sun: Vec3, draws: &mut Draws) -> [f32; 2] {
        let mut sum = [0.0; 2];
        for _ in 0..PATHS {
            let mut p = self.met(draws.next());
            let mut dir = self.view().1;
            let mut weight = 1.0;
            while weight > 1e-3 {
                weight *= self.albedo;
                let lit = (-self.extinction * way_out(p, sun, self.half)).exp();
                sum[0] += weight * phase(dir.dot(sun), self.g) * lit;
                dir = turned(dir, self.g, draws);
                let free = -(1.0 - draws.next()).ln() / self.extinction;
                if free >= way_out(p, dir, self.half) {
                    sum[1] += weight;
                    break;
                }
                p += dir * free;
            }
        }
        sum.map(|s| s / PATHS as f32)
    }
}

/// A lamp in the middle of a ball of medium: what reaches a point `at` from it,
/// both in mean free paths, after scattering, for each unit of what would
/// with no medium.
struct Ball {
    radius: f32,
    at: f32,
    albedo: f32,
    g: f32,
}

impl Ball {
    /// The length of paths from the lamp in the shell about `at`.
    fn traced(&self, draws: &mut Draws) -> f32 {
        let shell = [0.9, 1.1].map(|share| share * self.at);
        let mut sum = 0.0;
        for _ in 0..PATHS {
            let mut dir = turned(Vec3::Z, 0.0, draws);
            // Straight from the lamp to the first meeting: not counted.
            let mut p = dir * -(1.0 - draws.next()).ln();
            let mut weight = self.albedo;
            while weight > 1e-3 && p.length_squared() < self.radius * self.radius {
                dir = turned(dir, self.g, draws);
                let free = -(1.0 - draws.next()).ln();
                let nearest = -p.dot(dir);
                let off = p.length_squared() - nearest * nearest;
                let inside = |radius: f32, end: f32| {
                    let half = (radius * radius - off).max(0.0).sqrt();
                    ((nearest + half).min(end) - (nearest - half).max(0.0)).max(0.0)
                };
                let end = free.min(nearest + (self.radius * self.radius - off).max(0.0).sqrt());
                sum += weight * (inside(shell[1], end) - inside(shell[0], end));
                p += dir * free;
                weight *= self.albedo;
            }
        }
        sum / (PATHS as f32 * (shell[1] - shell[0]))
    }
}

const PROBE: &str = r#"
struct Case { half: vec3<f32>, extinction: f32, sun: vec3<f32>, albedo: f32, dir: vec3<f32>, g: f32 }
@group(0) @binding(40) var<storage, read> cases: array<Case>;
@group(0) @binding(41) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(42) var<storage, read_write> drawn: array<vec2<f32>>;
@group(0) @binding(43) var<storage, read> balls: array<vec4<f32>>;
@compute @workgroup_size(1) fn probe_lamp(@builtin(global_invocation_id) id: vec3<u32>) {
    let ball = balls[id.x];
    var depths: array<f32, AROUND_WAYS>;
    for (var k = 0u; k < AROUND_WAYS; k++) {
        let p = vec3<f32>(0.0, ball.y, 0.0);
        let across = dot(p, around_way(k));
        depths[k] = sqrt(across * across - ball.y * ball.y + ball.x * ball.x) - across;
    }
    set_around(depths, depths, vec3<f32>(ball.z), ball.w, vec3<f32>(0.0, 0.0, 1.0));
    // What of it is not even over all directions, by its mean over them.
    let straight = exp(-ball.y);
    let forward = max(exp(-ball.y * around.turned.extinction.x) - straight, 0.0);
    let uneven = straight * helio_hg_phase(0.0, ball.w) + forward * helio_hg_phase(0.0, ball.w * ball.w);
    drawn[id.x] = vec2<f32>((scattered(ball.y, 0.0, ball.w, true).x - uneven) * 4.0 * HELIO_PI + forward, 0.0);
}
@compute @workgroup_size(1) fn probe_scattered(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = cases[id.x];
    let count = arrayLength(&points) / arrayLength(&cases);
    var sum = vec2<f32>(0.0);
    for (var i = 0u; i < count; i++) {
        let p = points[id.x * count + i].xyz;
        var depths: array<f32, AROUND_WAYS>;
        for (var k = 0u; k < AROUND_WAYS; k++) { depths[k] = c.extinction * ray_box(p, around_way(k), -c.half, c.half, 1000.0).y; }
        set_around(depths, depths, vec3<f32>(c.albedo), c.g, c.dir);
        let depth = c.extinction * ray_box(p, c.sun, -c.half, c.half, 1000.0).y;
        sum += c.albedo * vec2<f32>(scattered(depth, dot(c.dir, c.sun), c.g, false).x, around.outside.x);
    }
    drawn[id.x] = sum / f32(count);
}
"#;

/// What `entry` of [`PROBE`] writes for each of `count` rows of its inputs.
fn probe(entry: &str, inputs: &[(u32, &[u8])], count: usize) -> Vec<[f32; 2]> {
    let (device, queue) = pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance
            .request_adapter(&Default::default())
            .await
            .expect("GPU adapter required for fog regressions");
        adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_limits: adapter.limits(),
                ..Default::default()
            })
            .await
            .unwrap()
    });
    let source = format!("{}\n{PROBE}", helio_pass_volumetric_fog::shader_source());
    let module = helio_core::shader::module(&device, "fog scattered light", &source);
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("fog scattered light"),
        layout: None,
        module: &module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    });
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: count as u64 * 8,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: output.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut buffers: Vec<_> = inputs
        .iter()
        .map(|(binding, contents)| {
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage: wgpu::BufferUsages::STORAGE,
            });
            (*binding, buffer)
        })
        .collect();
    buffers.push((42, output.clone()));
    let entries: Vec<_> = buffers
        .iter()
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut commands = CommandRecorder::from_encoder(&mut encoder);
        let mut pass = commands.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(count as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, output.size());
    queue.submit([encoder.finish()]);
    let mapped = readback.slice(..);
    mapped.map_async(wgpu::MapMode::Read, |result| result.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    bytemuck::cast_slice(&mapped.get_mapped_range().unwrap()).to_vec()
}

/// The typical factor `ratios` are off by; none may be off by more than half
/// as much again (deep in a dense, dark, forward medium: nearly black).
fn typically_off(ratios: &[f32]) -> f32 {
    assert!(ratios.iter().all(|r| (0.65..1.5).contains(r)), "{ratios:?}");
    let squares: f32 = ratios.iter().map(|r| r.ln().powi(2)).sum();
    (squares / ratios.len() as f32).sqrt().exp()
}

#[test]
fn fog_scatters_light_as_a_path_tracer_finds() {
    let sun = vec3(0.38, 0.64, 0.66).normalize();
    let mut cases = Vec::new();
    for half in HALF {
        for extinction in EXTINCTIONS {
            for albedo in ALBEDOS {
                cases.extend(PHASES.map(|g| Case {
                    half,
                    extinction,
                    albedo,
                    g,
                }));
            }
        }
    }
    let rows: Vec<[f32; 12]> = cases
        .iter()
        .map(|c| {
            let ([x, y, z], [sx, sy, sz]) = (c.half.to_array(), sun.to_array());
            let [dx, dy, dz] = c.view().1.to_array();
            let (extinction, albedo) = (c.extinction, c.albedo);
            [x, y, z, extinction, sx, sy, sz, albedo, dx, dy, dz, c.g]
        })
        .collect();
    let points: Vec<[f32; 4]> = cases
        .iter()
        .flat_map(|c| (0..POINTS).map(|i| c.met((i as f32 + 0.5) / POINTS as f32)))
        .map(|p| p.extend(0.0).to_array())
        .collect();
    let inputs = [
        (40, bytemuck::cast_slice(&rows)),
        (41, bytemuck::cast_slice(&points)),
    ];
    let drawn = probe("probe_scattered", &inputs, cases.len());

    let mut draws = Draws(0x9E37_79B9_7F4A_7C15);
    let mut ratios = [Vec::new(), Vec::new()];
    for (case, drawn) in cases.iter().zip(&drawn) {
        let traced = case.traced(sun, &mut draws);
        let [by_sun, by_sky] = [drawn[0] / traced[0], drawn[1] / traced[1]];
        println!(
            "{} at {} per metre, albedo {}, g {}: sun {by_sun:.2}, sky {by_sky:.2} of the traced",
            case.half, case.extinction, case.albedo, case.g
        );
        ratios[0].push(by_sun);
        ratios[1].push(by_sky);
    }
    // An approximation: its typical error, as a factor.
    let typical = ratios.map(|r| typically_off(&r));
    println!("typically off by {typical:?}");
    assert!(typical[0] < 1.2 && typical[1] < 1.1);
}

#[test]
fn fog_scatters_a_lamps_light_as_a_path_tracer_finds() {
    let mut balls = Vec::new();
    for (radius, at) in [(0.6, 0.3), (2.0, 0.3), (2.0, 1.0), (6.0, 1.0), (6.0, 4.0)] {
        for albedo in ALBEDOS {
            balls.extend([0.0, 0.6].map(|g| Ball {
                radius,
                at,
                albedo,
                g,
            }));
        }
    }
    let rows: Vec<[f32; 4]> = balls
        .iter()
        .map(|b| [b.radius, b.at, b.albedo, b.g])
        .collect();
    let drawn = probe(
        "probe_lamp",
        &[(43, bytemuck::cast_slice(&rows))],
        balls.len(),
    );
    let mut draws = Draws(0x9E37_79B9_7F4A_7C15);
    let mut ratios = Vec::new();
    for (ball, [scattered, _]) in balls.iter().zip(drawn) {
        // With the light that comes straight, which both take the same.
        let straight = (-ball.at).exp();
        let ratio = (scattered + straight) / (ball.traced(&mut draws) + straight);
        println!(
            "{} of {} from the lamp, albedo {}, g {}: {ratio:.2} of the traced",
            ball.at, ball.radius, ball.albedo, ball.g
        );
        ratios.push(ratio);
    }
    let typical = typically_off(&ratios);
    println!("typically off by {typical}");
    assert!(typical < 1.25);
}
