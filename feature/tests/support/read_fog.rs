//! A consumer of the frame's medium (`media::GRID`): runs a test's shader over
//! the grid (binding 0) into its buffer (binding 1). A frame without a medium
//! clears the buffer, which therefore needs `COPY_DST`. With
//! [`ReadFog::layer`] it is the media's layer (`media::LAYER`) instead.

// Not every test that includes this file draws a layer.
#![allow(dead_code)]

use helio_core::graph::ports::{Io, Opt, Port, PortDecl, Ports, Value};
use helio_core::PortReads;
use helio_frame_api::media;

#[derive(Clone, Copy)]
struct ReadFogPorts {
    grid: Opt<Value<media::MediaGrid>>,
    layers: Port<Value<media::MediaLayer>>,
}

impl Ports for ReadFogPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            grid: io.maybe("media_grid", media::GRID),
            layers: io.list("layers", media::LAYER),
        }
    }
}

pub struct ReadFog {
    decls: Vec<PortDecl>,
    io: ReadFogPorts,
    pipeline: wgpu::ComputePipeline,
    output: wgpu::Buffer,
    layer: bool,
}

impl ReadFog {
    pub fn layer(mut self) -> Self {
        self.layer = true;
        self
    }

    pub fn new(pipeline: wgpu::ComputePipeline, output: wgpu::Buffer) -> Self {
        let (decls, io) = ReadFogPorts::declared(Vec::new());
        Self {
            decls,
            io,
            pipeline,
            output,
            layer: false,
        }
    }
}

impl helio_core::RenderPass for ReadFog {
    fn name(&self) -> &'static str {
        "FogTestReadback"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut helio_core::PassContext) -> helio_core::Result<()> {
        let medium = if self.layer {
            let layer = ctx.ports.read().values(self.io.layers).next();
            layer.map(|layer| layer.colour.clone())
        } else {
            ctx.try_value(self.io.grid)
                .map(|medium| medium.grid.clone())
        };
        let Some(medium) = medium else {
            ctx.graphics_cmds().clear_buffer(&self.output, 0, None);
            return Ok(());
        };
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&medium),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.output.as_entire_binding(),
                },
            ],
        });
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
        Ok(())
    }
}
