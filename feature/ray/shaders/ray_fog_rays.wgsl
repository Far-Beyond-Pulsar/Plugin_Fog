//!use frame_ray_stream
//!use mesh_ray_rows
//!use mesh_vertex_decode
//!use mesh_ray_surface
//!use mesh_ray_cut_out

// ── Ray fog's rays against the traced scene ──────────────────────────────────
//
// One first-hit ray from a sample towards a light, appended to the ray tier's
// march (`march_rt_source`; `acc_struct` is the march's). Opaque triangles
// commit in hardware and are never candidates. A cut-out (leaves, a fence: a
// non-opaque row flagged `RAY_INSTANCE_MASKED`) is a candidate, and stops the
// ray only where its material's alpha says the surface is, from either side,
// by the meshes' own test (`cut_out_shadow`), as the sun's surface rays cut
// it. Other non-opaque triangles (glass sheets, canopy volumes) let the light
// through. With no cut-out in the scene no material or texture is read.

// The meshes' ray rows and pools (`mesh_ray_surface`, helio-mesh-api); one-row
// stand-ins without the meshes. Group 2 is the cut-outs' alpha
// (`helio_mats::vg_alpha`), declared in front of this module.
@group(1) @binding(0) var<storage, read> instances: array<RayInstance>;
@group(1) @binding(1) var<storage, read> vertices: array<u32>;
@group(1) @binding(2) var<storage, read> indices: array<u32>;
@group(1) @binding(3) var<storage, read> proxy_vertices: array<f32>;
@group(1) @binding(4) var<storage, read> proxy_indices: array<u32>;
@group(1) @binding(5) var<storage, read> skinned_vertices: array<u32>;

// Candidates one ray looks at, at most (cut-outs, sheets and volumes); a ray
// that meets more is blocked. At most `MAX_CUT_OUTS` of them are alpha-tested.
const RAY_FOG_CANDIDATES: u32 = 32u;

// Whether something stands between `origin` and `t_max` metres along unit `dir`.
fn ray_fog_blocked(origin: vec3<f32>, dir: vec3<f32>, t_max: f32) -> bool {
    var rq: ray_query;
    rayQueryInitialize(&rq, acc_struct, RayDesc(0x04u, 0xffu, 0.01, t_max, origin, dir));
    var candidates = 0u;
    var cut_outs = 0u;
    while rayQueryProceed(&rq) {
        if candidates >= RAY_FOG_CANDIDATES {
            rayQueryTerminate(&rq);
            rays_cut++;
            return true;
        }
        candidates++;
        let hit = rayQueryGetCandidateIntersection(&rq);
        if !is_cut_out(ray_row(hit)) { continue; }
        cut_outs++;
        if cut_outs > MAX_CUT_OUTS {
            rayQueryTerminate(&rq);
            rays_cut++;
            return true;
        }
        // A point ray (footprint 0, so no stochastic mip): the finest alpha
        // against the cutoff, as the sun's surface rays test it; the frames'
        // jitter integrates the pixel.
        if cut_out_shadow(hit, dir, 0.0, 0u) {
            rayQueryTerminate(&rq);
            return true;
        }
    }
    return rayQueryGetCommittedIntersection(&rq).kind != RAY_QUERY_INTERSECTION_NONE;
}
