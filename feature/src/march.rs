//! The picture of the media given at points ([`crate::LIVE_MEDIA`]):
//! `shaders/live_march.wgsl` steps through them along each pixel's ray, at half
//! the picture's size, and the frame composites it as a layer
//! (`helio_frame_api::media::LAYER`). The froxels say what light there is in
//! them.
//!
//! While there are none it holds two textures of a point and draws nothing.

use helio_core::shader::DeferredCompute;
use helio_core::CommandRecorder;
use helio_frame_api::media::MediaLayer;

use crate::grids::GridViews;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// What the march reads. `light`: which of [`LiveMarch::light`] this frame's
/// froxels write.
pub(crate) struct Read<'a> {
    pub camera: &'a wgpu::Buffer,
    pub fog: &'a wgpu::Buffer,
    pub globals: &'a wgpu::Buffer,
    pub media: &'a wgpu::Buffer,
    pub local_media: &'a wgpu::Buffer,
    pub grids: &'a GridViews,
    pub sampler: &'a wgpu::Sampler,
    pub depth: &'a wgpu::TextureView,
    pub light: usize,
}

/// The size of the froxels, and of the picture.
type Sizes = ([u32; 3], [u32; 2]);

struct Picture {
    sizes: Sizes,
    colour: wgpu::TextureView,
    info: wgpu::TextureView,
}

pub(crate) struct LiveMarch {
    pipeline: DeferredCompute,
    layout: wgpu::BindGroupLayout,
    /// Of the wisps, whose pattern begins anew at its end.
    wisp_sampler: wgpu::Sampler,
    /// The light at the media, for each unit they scatter: one frame's and the
    /// one's before it.
    light: [wgpu::TextureView; 2],
    picture: Option<Picture>,
    /// For each of `light`, what it was made of and the group.
    groups: [Option<(Key, wgpu::BindGroup)>; 2],
}

/// The buffers, the grids and the depth a group reads.
type Key = ([wgpu::Buffer; 5], GridViews, wgpu::TextureView);

fn texture(device: &wgpu::Device, label: &str, size: [u32; 2]) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    texture.create_view(&Default::default())
}

fn light(device: &wgpu::Device, froxels: [u32; 3]) -> [wgpu::TextureView; 2] {
    ["Fog Live Light 0", "Fog Live Light 1"].map(|label| crate::make_grid(device, label, froxels).1)
}

impl LiveMarch {
    pub fn new(device: &wgpu::Device, shader: &wgpu::ShaderModule) -> Self {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let buffer = |ty| wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let uniform = buffer(wgpu::BufferBindingType::Uniform);
        let rows = buffer(wgpu::BufferBindingType::Storage { read_only: true });
        let sampled = |sample_type, view_dimension| wgpu::BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled: false,
        };
        let filtered = wgpu::TextureSampleType::Float { filterable: true };
        let (d2, d3) = (
            wgpu::TextureViewDimension::D2,
            wgpu::TextureViewDimension::D3,
        );
        let sampler = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
        let out = wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: FORMAT,
            view_dimension: d2,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Fog Live March BGL"),
            entries: &[
                entry(0, rows),
                entry(1, uniform),
                entry(2, uniform),
                entry(8, sampler),
                // What the classification found, which it alone writes.
                entry(
                    12,
                    buffer(wgpu::BufferBindingType::Storage { read_only: false }),
                ),
                entry(15, rows),
                entry(30, uniform),
                entry(31, sampled(wgpu::TextureSampleType::Uint, d3)),
                entry(32, sampled(filtered, d3)),
                entry(33, sampled(filtered, d3)),
                entry(34, sampler),
                entry(37, sampled(filtered, d3)),
                entry(38, sampled(wgpu::TextureSampleType::Depth, d2)),
                entry(39, out),
                entry(40, out),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Fog Live March PL"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_compute_pipeline_deferred(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Fog Live March"),
                layout: Some(&pipeline_layout),
                module: shader,
                entry_point: Some("cs_march"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let wisp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Fog Wisp Sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            ..Default::default()
        });
        Self {
            pipeline,
            layout,
            wisp_sampler,
            light: light(device, [1; 3]),
            picture: None,
            groups: [None, None],
        }
    }

    /// Makes room for froxels and a picture of these sizes, or none while there
    /// is no medium. Whether [`Self::light`] is another now.
    pub fn fit(&mut self, device: &wgpu::Device, sizes: Option<Sizes>) -> bool {
        let had = self.picture.as_ref().map(|picture| picture.sizes);
        if had == sizes {
            return false;
        }
        self.groups = [None, None];
        let other = had.map(|had| had.0) != sizes.map(|sizes| sizes.0);
        if other {
            self.light = light(device, sizes.map_or([1; 3], |sizes| sizes.0));
        }
        self.picture = sizes.map(|sizes| {
            let half = sizes.1.map(|along| along.div_ceil(2).max(1));
            Picture {
                sizes,
                colour: texture(device, "Fog Live Colour", half),
                info: texture(device, "Fog Live Info", half),
            }
        });
        other
    }

    /// The light at the media, the froxels' own size, or one point.
    pub fn light(&self, index: usize) -> &wgpu::TextureView {
        &self.light[index]
    }

    /// The layer, in a frame that has one.
    pub fn layer(&self) -> Option<MediaLayer> {
        self.picture.as_ref().map(|picture| MediaLayer {
            colour: picture.colour.clone(),
            info: picture.info.clone(),
            metres: 1.0,
            in_scene_colour: false,
        })
    }

    /// Draws the picture, after the froxels' injection; nothing while there is
    /// no medium.
    pub fn draw(&mut self, device: &wgpu::Device, cmds: &mut CommandRecorder<'_>, read: Read<'_>) {
        let Some(picture) = &self.picture else {
            return;
        };
        let key = (
            [
                read.camera,
                read.fog,
                read.globals,
                read.media,
                read.local_media,
            ]
            .map(Clone::clone),
            read.grids.clone(),
            read.depth.clone(),
        );
        let size = picture.colour.texture().size();
        let group = match &self.groups[read.light] {
            Some((held, group)) if *held == key => group.clone(),
            _ => {
                let group = self.group(device, picture, &read);
                self.groups[read.light] = Some((key, group.clone()));
                group
            }
        };
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Fog Live March"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(size.width.div_ceil(8), size.height.div_ceil(8), 1);
    }

    fn group(&self, device: &wgpu::Device, picture: &Picture, read: &Read<'_>) -> wgpu::BindGroup {
        let view = wgpu::BindingResource::TextureView;
        let entries = [
            (0, read.camera.as_entire_binding()),
            (1, read.fog.as_entire_binding()),
            (2, read.globals.as_entire_binding()),
            (8, wgpu::BindingResource::Sampler(read.sampler)),
            (12, read.media.as_entire_binding()),
            (15, read.local_media.as_entire_binding()),
            (30, read.grids.grids.as_entire_binding()),
            (31, view(&read.grids.tiles)),
            (32, view(&read.grids.points)),
            (33, view(&read.grids.wisps)),
            (34, wgpu::BindingResource::Sampler(&self.wisp_sampler)),
            (37, view(self.light(read.light))),
            (38, view(read.depth)),
            (39, view(&picture.colour)),
            (40, view(&picture.info)),
        ]
        .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource });
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Fog Live March BG"),
            layout: &self.layout,
            entries: &entries,
        })
    }
}
