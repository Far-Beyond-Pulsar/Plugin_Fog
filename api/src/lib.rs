//! The fog plugin's public contract: media that move. Whatever simulates
//! smoke or steam publishes what it is at points of space as a
//! [`LiveMedium`] and names no renderer; the fog plugin shows it as it shows
//! its own media, in the same light.

use std::sync::Arc;

use half::f16;

/// A medium given at points, a component of the object that places it. Never
/// saved.
///
/// Its points are in blocks, and those in a cube of up to [`Self::SIDE`] blocks
/// each way whose middle is the object's place. Where no block is there is
/// nothing of it. Whoever makes it replaces the slices of the blocks that
/// changed and never writes into one: a slice that is the same is not sent
/// again.
#[derive(Clone, Debug)]
pub struct LiveMedium {
    /// What goes from a block to the next one along each of the cube's axes,
    /// in metres of the object. They need not be square to each other.
    pub edges: [[f32; 3]; 3],
    /// Blocks the cube is long.
    pub side: u32,
    /// How many blocks the cube is from others of the same medium beside it,
    /// along its axes: its wisps go on in theirs.
    pub offset: [i32; 3],
    pub blocks: Arc<[MediumBlock]>,
}

impl LiveMedium {
    /// The most blocks a cube is long.
    pub const SIDE: u32 = 8;

    /// Metres of the box around the cube, along the object's axes.
    pub fn size(&self) -> [f32; 3] {
        let along = |axis: usize| self.edges.iter().map(|edge| edge[axis].abs()).sum::<f32>();
        [0, 1, 2].map(|axis| along(axis) * self.side as f32)
    }
}

/// What a medium is in one block: [`Self::ACROSS`] points each way, `x`
/// fastest, then `y`. The outermost ones all around are the neighbours', so
/// that it is smooth from one block to the next; the block ends halfway
/// between those and its own.
#[derive(Clone, Debug)]
pub struct MediumBlock {
    /// Its place in the cube.
    pub at: [u32; 3],
    /// What of the light it scatters, and how much it stops: both a metre.
    pub points: Arc<[MediumPoint]>,
    /// The light it gives by itself a metre, where it does.
    pub glow: Option<Arc<[MediumPoint]>>,
    /// How it moves, in metres a second along the cube's axes, and how torn
    /// into wisps it is, 0 to 1. The wisps are finer than the points, go with
    /// it, and take nothing from what there is of it nor add to it. Without
    /// this it lies still and is as even as its points.
    pub flow: Option<Arc<[MediumPoint]>>,
}

impl MediumBlock {
    /// Points of its own along a side.
    pub const OWN: usize = 16;
    pub const ACROSS: usize = Self::OWN + 2;
    pub const POINTS: usize = Self::ACROSS * Self::ACROSS * Self::ACROSS;
}

/// A colour, linear, and a fourth value: of [`MediumBlock::points`] the light
/// scattered a metre and the extinction a metre, scattering included. Of
/// [`MediumBlock::flow`] a way instead of a colour.
#[repr(transparent)]
#[derive(bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, Default, PartialEq)]
pub struct MediumPoint(pub [f16; 4]);

impl MediumPoint {
    pub fn new(colour: [f32; 3], fourth: f32) -> Self {
        let [r, g, b] = colour;
        Self([r, g, b, fourth].map(f16::from_f32))
    }
}
