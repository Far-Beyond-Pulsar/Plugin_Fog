//! What the ray tier's march binds for the cut-outs beside its own group 0:
//! the meshes' ray rows and pools (group 1) and the materials' alpha
//! (group 2), as `ray_fog_rays.wgsl` reads them. Stand-ins where a kind is
//! absent: with them no row is a cut-out.

use helio_core::graph::ResourceBuilder;
use helio_core::PassContext;

/// The buffers of group 1, in binding order: the ray rows, the mesh pools, the
/// proxy pool and the skin cache.
pub(crate) type MeshBuffers = [Option<wgpu::Buffer>; 6];

pub(crate) struct CutOuts {
    pub(crate) meshes_layout: wgpu::BindGroupLayout,
    pub(crate) materials_layout: wgpu::BindGroupLayout,
    pub(crate) binding: helio_mats::MaterialBindingConfig,
    /// The materials' stand-in, made when a frame first has no material table.
    stand_in: Option<helio_mats::MaterialStandIn>,
    /// Zeros bound where the frame publishes no mesh buffer: no flag is set.
    no_rows: wgpu::Buffer,
    meshes_group: helio_core::gpu_cache::BindGroupSlot,
    materials_group: helio_core::gpu_cache::BindGroupSlot,
}

impl CutOuts {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let meshes: Vec<_> = (0..6)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let binding = helio_mats::MaterialBindingConfig::for_device(device);
        Self {
            meshes_layout: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Ray Fog Meshes BGL"),
                entries: &meshes,
            }),
            materials_layout: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Ray Fog Materials BGL"),
                entries: &helio_mats::vg_alpha::layout_entries(
                    binding,
                    0,
                    wgpu::ShaderStages::COMPUTE,
                ),
            }),
            binding,
            stand_in: None,
            no_rows: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Ray Fog No Mesh Rows"),
                size: 256,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            meshes_group: Default::default(),
            materials_group: Default::default(),
        }
    }

    /// The graph resources [`Self::bind_frame`] reads.
    pub(crate) fn declare_resources(builder: &mut ResourceBuilder) {
        for name in [
            helio_mesh_api::RAY_INSTANCES,
            helio_mesh_api::RAY_PROXY_VERTICES,
            helio_mesh_api::RAY_PROXY_INDICES,
            helio_mesh_api::RAY_SKINNED_VERTICES,
            helio_mats::MATERIAL_TEXTURES,
        ] {
            builder.read_optional(name);
        }
    }

    /// Groups 1 and 2 from what this frame publishes.
    pub(crate) fn bind_frame(
        &mut self,
        ctx: &PassContext<'_>,
    ) -> (wgpu::BindGroup, wgpu::BindGroup) {
        let named = |name: &'static str| {
            ctx.registry
                .get::<&wgpu::Buffer>(helio_core::ResourceKey::new(name))
                .map(|buffer| (*buffer).clone())
        };
        let pool = |key: helio_core::BufferKey| {
            ctx.scene_buffers
                .get(key)
                .map(|handle| handle.buffer.clone())
        };
        let meshes = [
            named(helio_mesh_api::RAY_INSTANCES),
            pool(helio_mesh_api::MESH_VERTICES.key()),
            pool(helio_mesh_api::MESH_INDICES.key()),
            named(helio_mesh_api::RAY_PROXY_VERTICES),
            named(helio_mesh_api::RAY_PROXY_INDICES),
            named(helio_mesh_api::RAY_SKINNED_VERTICES),
        ];
        let rows = pool(helio_mats::MATERIALS.key());
        let textures = ctx
            .registry
            .get::<helio_mats::MaterialTextureBindings<'_>>(helio_mats::material_textures());
        let materials = rows.as_ref().zip(textures);
        self.bind(ctx.device, ctx.queue, meshes, materials)
    }

    /// Groups 1 and 2 over `meshes` and `materials`, stand-ins where absent.
    pub(crate) fn bind(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        meshes: MeshBuffers,
        materials: Option<(&wgpu::Buffer, helio_mats::MaterialTextureBindings<'_>)>,
    ) -> (wgpu::BindGroup, wgpu::BindGroup) {
        let meshes = meshes.map(|buffer| buffer.unwrap_or_else(|| self.no_rows.clone()));
        let entries: Vec<_> = meshes
            .iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let meshes_group = self.meshes_group.get(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some("Ray Fog Meshes"),
                layout: &self.meshes_layout,
                entries: &entries,
            },
        );
        let (rows, textures) = match materials {
            Some(materials) => materials,
            None => {
                let stand_in = self
                    .stand_in
                    .get_or_insert_with(|| helio_mats::MaterialStandIn::new(device, queue));
                (stand_in.rows(), stand_in.textures())
            }
        };
        let entries = helio_mats::vg_alpha::bind_entries(self.binding, 0, rows, textures);
        let materials_group = self.materials_group.get(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some("Ray Fog Materials"),
                layout: &self.materials_layout,
                entries: &entries,
            },
        );
        (meshes_group, materials_group)
    }
}

#[cfg(test)]
mod tests;
