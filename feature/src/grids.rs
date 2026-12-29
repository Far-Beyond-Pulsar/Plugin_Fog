//! Media that other plugins simulate ([`helio_fog_api::LiveMedium`]), on the
//! GPU: a local medium's row names its grid, and whoever asks what a medium is
//! at a point (`shaders/fog_medium.wgsl`) then reads the grid.
//!
//! Every block is a tile of one 3D texture, and a table says which tile a
//! place in a grid is. A block is sent when its points are others than before,
//! so a frame costs what moves. One [`Grids`] serves the graph
//! (`BuildEnv::shared`): the froxels and the rays read the same tiles.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use bytemuck::Zeroable;
use glam::{DAffine3, DMat3, DQuat, DVec3, Mat3, Mat4, UVec3};
use helio_fog_api::{LiveMedium, MediumBlock, MediumPoint};

use crate::wisps::{self, Wisps};

/// What of the scene's media is simulated, published by the host.
pub const LIVE_MEDIA: helio_core::PayloadContract<Vec<PlacedMedium>> =
    helio_core::PayloadContract::new("helio.fog.live_media");

/// A live medium and where it is.
#[derive(Clone, Debug)]
pub struct PlacedMedium {
    /// The [`LocalFogVolumeRow::grid`](crate::LocalFogVolumeRow) of its row,
    /// from 1 to [`MOST_GRIDS`].
    pub grid: u32,
    /// Its middle in the world, and how it is turned.
    pub position: DVec3,
    pub rotation: DQuat,
    pub medium: LiveMedium,
}

/// Grids at once (`MOST_GRIDS`, fog_medium.wgsl).
pub const MOST_GRIDS: usize = 128;
/// Tiles of the texture along x and y (`TILES_ACROSS`).
const TILES_ACROSS: u32 = 8;
/// Tiles at most: 48 MB of them.
const MOST_TILES: u32 = 1024;
const TILE: u32 = MediumBlock::ACROSS as u32;
const SIDE: u32 = LiveMedium::SIDE;
/// No tile, in the table.
const NONE: u16 = u16::MAX;
const POINT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// `MediumGrid` (fog_medium.wgsl): from the frame's space to blocks of the
/// grid, and the box of the blocks that are there. `high.w` is the most it
/// stops a metre anywhere, `wisps` where the grid begins in the pattern of its
/// wisps, in blocks, and how many metres long a block is.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuGrid {
    rows: [[f32; 4]; 3],
    low: [f32; 4],
    high: [f32; 4],
    wisps: [f32; 4],
}

/// What the shaders bind (`medium_grids`, `medium_tiles`, `medium_points`,
/// and the march `medium_wisps`).
#[derive(Clone, PartialEq)]
pub(crate) struct GridViews {
    pub grids: wgpu::Buffer,
    pub tiles: wgpu::TextureView,
    pub points: wgpu::TextureView,
    pub wisps: wgpu::TextureView,
}

struct Held {
    slot: u16,
    /// The frame it was last there.
    seen: u64,
    /// The most it stops a metre.
    peak: f32,
    /// Kept, so that no other slice comes to be at its address.
    _points: Arc<[MediumPoint]>,
}

struct State {
    grids: wgpu::Buffer,
    table: wgpu::Texture,
    points: wgpu::Texture,
    views: GridViews,
    wisps: Wisps,
    /// The tiles there are, by the address of the points in them.
    held: HashMap<usize, Held>,
    free: Vec<u16>,
    room: u32,
    /// The frame it was last made ready for.
    frame: Option<u64>,
    count: u64,
    any: bool,
    /// Blocks there was no room for.
    left_out: usize,
}

/// The graph's grids. A clone is the same ones.
#[derive(Clone, Default)]
pub struct Grids(Arc<Mutex<Option<State>>>);

pub(crate) fn texture(
    device: &wgpu::Device,
    label: &str,
    size: [u32; 3],
    format: wgpu::TextureFormat,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: size[2],
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = texture.create_view(&Default::default());
    (texture, view)
}

/// A texture of `room` tiles, or of a point while there is no medium.
fn points(device: &wgpu::Device, room: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let across = TILES_ACROSS * TILE;
    let size = match room {
        0 => [1; 3],
        room => [
            across,
            across,
            room.div_ceil(TILES_ACROSS * TILES_ACROSS) * TILE,
        ],
    };
    texture(device, "Fog Live Points", size, POINT_FORMAT)
}

impl State {
    fn new(device: &wgpu::Device) -> Self {
        let grids = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Fog Live Grids"),
            size: (MOST_GRIDS * size_of::<GpuGrid>()) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let size = [SIDE, SIDE, SIDE * MOST_GRIDS as u32];
        let (table, tiles) = texture(
            device,
            "Fog Live Tiles",
            size,
            wgpu::TextureFormat::Rgba16Uint,
        );
        let (points, view) = points(device, 0);
        let (_, wisps) = texture(device, "Fog No Wisps", [1; 3], POINT_FORMAT);
        Self {
            views: GridViews {
                grids: grids.clone(),
                tiles,
                points: view,
                wisps,
            },
            wisps: Wisps::default(),
            grids,
            table,
            points,
            held: HashMap::new(),
            free: Vec::new(),
            room: 0,
            frame: None,
            count: 0,
            any: false,
            left_out: 0,
        }
    }

    /// Lets go of what is no longer there, and makes room for what is.
    fn make_room(&mut self, device: &wgpu::Device, media: &[&PlacedMedium]) {
        let slices = || media.iter().flat_map(|placed| slices_of(&placed.medium));
        self.count += 1;
        let count = self.count;
        let mut wanted = 0;
        for slice in slices() {
            match self.held.get_mut(&key(slice)) {
                Some(held) => held.seen = count,
                None => wanted += 1,
            }
        }
        let free = &mut self.free;
        self.held.retain(|_, held| {
            let stays = held.seen == count;
            if !stays {
                free.push(held.slot);
            }
            stays
        });
        let needed = (self.held.len() + wanted) as u32;
        if wanted > self.free.len() && self.room < MOST_TILES {
            let layer = TILES_ACROSS * TILES_ACROSS;
            let room = needed.next_multiple_of(layer).next_power_of_two();
            self.room = room.min(MOST_TILES);
            (self.points, self.views.points) = points(device, self.room);
            self.held.clear();
            self.free = (0..self.room as u16).rev().collect();
        }
    }

    /// The tile that holds these points, and how much they stop at most.
    fn tile(&mut self, queue: &wgpu::Queue, points: &Arc<[MediumPoint]>) -> Option<(u16, f32)> {
        if let Some(held) = self.held.get(&key(points)) {
            return Some((held.slot, held.peak));
        }
        if points.len() != MediumBlock::POINTS {
            return None;
        }
        let Some(slot) = self.free.pop() else {
            self.left_out += 1;
            return None;
        };
        let index = u32::from(slot);
        let at = [
            index % TILES_ACROSS,
            index / TILES_ACROSS % TILES_ACROSS,
            index / (TILES_ACROSS * TILES_ACROSS),
        ];
        write(
            queue,
            &self.points,
            at.map(|along| along * TILE),
            [TILE; 3],
            bytemuck::cast_slice(points),
        );
        let peak = points
            .iter()
            .map(|point| point.0[3].to_f32())
            .fold(0.0, f32::max);
        let held = Held {
            slot,
            seen: self.count,
            peak,
            _points: points.clone(),
        };
        self.held.insert(key(points), held);
        Some((slot, peak))
    }

    fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        origin: DVec3,
        media: &[PlacedMedium],
    ) {
        let fits = |placed: &&PlacedMedium| {
            (1..=MOST_GRIDS as u32).contains(&placed.grid)
                && (1..=SIDE).contains(&placed.medium.side)
                && Mat3::from_cols_array_2d(&placed.medium.edges)
                    .determinant()
                    .abs()
                    > 1.0e-6
        };
        let media: Vec<&PlacedMedium> = media.iter().filter(fits).collect();
        self.left_out = 0;
        self.any = !media.is_empty();
        if !self.any && self.held.is_empty() {
            return;
        }
        self.make_room(device, &media);
        if media.iter().any(|placed| {
            placed
                .medium
                .blocks
                .iter()
                .any(|block| block.flow.is_some())
        }) {
            if let Some(view) = self.wisps.ready(device, queue) {
                self.views.wisps = view;
            }
        }
        let mut grids = vec![GpuGrid::zeroed(); MOST_GRIDS];
        for placed in media {
            let mut table = vec![[NONE; 4]; (SIDE * SIDE * SIDE) as usize];
            let (mut low, mut high, mut peak) = (UVec3::splat(SIDE), UVec3::ZERO, 0.0f32);
            for block in placed.medium.blocks.iter() {
                let at = UVec3::from(block.at);
                if at.cmpge(UVec3::splat(placed.medium.side)).any() {
                    continue;
                }
                let Some((points, most)) = self.tile(queue, &block.points) else {
                    continue;
                };
                let mut other = |points: &Option<_>| {
                    let tile = points.as_ref().and_then(|points| self.tile(queue, points));
                    tile.map_or(NONE, |(slot, _)| slot)
                };
                let (glow, flow) = (other(&block.glow), other(&block.flow));
                let index = at.x + SIDE * (at.y + SIDE * at.z);
                table[index as usize] = [points, glow, flow, NONE];
                (low, high, peak) = (low.min(at), high.max(at + 1), peak.max(most));
            }
            let index = placed.grid - 1;
            write(
                queue,
                &self.table,
                [0, 0, SIDE * index],
                [SIDE; 3],
                bytemuck::cast_slice(&table),
            );
            let rows = to_blocks(placed, origin).transpose();
            grids[index as usize] = GpuGrid {
                rows: [rows.x_axis, rows.y_axis, rows.z_axis].map(|row| row.to_array()),
                low: low.as_vec3().extend(0.0).to_array(),
                high: high.as_vec3().extend(peak).to_array(),
                wisps: wisps::place(&placed.medium),
            };
        }
        queue.write_buffer(&self.grids, 0, bytemuck::cast_slice(&grids));
    }
}

pub(crate) fn write(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    at: [u32; 3],
    size: [u32; 3],
    bytes: &[u8],
) {
    let texel = texture
        .format()
        .block_copy_size(None)
        .expect("a colour format");
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: at[0],
                y: at[1],
                z: at[2],
            },
            aspect: wgpu::TextureAspect::All,
        },
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size[0] * texel),
            rows_per_image: Some(size[1]),
        },
        wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: size[2],
        },
    );
}

fn slices_of(medium: &LiveMedium) -> impl Iterator<Item = &Arc<[MediumPoint]>> {
    medium.blocks.iter().flat_map(|block| {
        std::iter::once(&block.points)
            .chain(&block.glow)
            .chain(&block.flow)
    })
}

fn key(points: &Arc<[MediumPoint]>) -> usize {
    points.as_ptr() as usize
}

/// From the frame's space to blocks of the grid, 0 where its cube begins.
fn to_blocks(placed: &PlacedMedium, origin: DVec3) -> Mat4 {
    let edges = Mat3::from_cols_array_2d(&placed.medium.edges);
    let turned = DMat3::from_quat(placed.rotation) * edges.as_dmat3();
    let middle = DVec3::splat(f64::from(placed.medium.side) * 0.5);
    let from = DAffine3::from_mat3_translation(turned, placed.position - origin - turned * middle);
    Mat4::from(from.inverse().as_affine3a())
}

impl Grids {
    fn state(&self) -> MutexGuard<'_, Option<State>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Sends what of `media` is not there yet, once a frame whoever asks, and
    /// says whether there is any.
    pub(crate) fn prepare(
        &self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        (frame, origin): (u64, DVec3),
        media: &[PlacedMedium],
    ) -> bool {
        let mut state = self.state();
        let state = state.get_or_insert_with(|| State::new(device));
        if state.frame.replace(frame) != Some(frame) {
            state.prepare(device, queue, origin, media);
        }
        state.any
    }

    pub(crate) fn views(&self, device: &wgpu::Device) -> GridViews {
        let mut state = self.state();
        state
            .get_or_insert_with(|| State::new(device))
            .views
            .clone()
    }

    /// Blocks of this frame there was no room for.
    pub(crate) fn left_out(&self) -> usize {
        self.state().as_ref().map_or(0, |state| state.left_out)
    }
}
