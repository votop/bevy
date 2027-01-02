//! Draws first what is near.
//!
//! What is drawn in front hides what is behind, and the card then skips the surface of it. A [`BinnedRenderPhase`] is made of
//! batch sets, each drawn by one command: their order follows from how far from the camera lies what each of them shows.

use bevy_camera::primitives::Aabb;
use bevy_core_pipeline::deferred::{AlphaMask3dDeferred, Opaque3dDeferred};
use bevy_ecs::prelude::*;
use bevy_math::{Affine3, Affine3A, Affine3Ext as _, Vec3A};
use bevy_platform::collections::HashMap;
use bevy_render::{
    batching::{gpu_preprocessing::BatchedInstanceBuffers, sort_binned_render_phase},
    render_phase::{BinnedPhaseItem, RenderMultidrawableBatchSet, ViewBinnedRenderPhases},
    view::{ExtractedView, RetainedViewEntity},
    Render, RenderApp, RenderSystems,
};

use crate::{MeshCullingDataBuffer, MeshInputUniform, MeshUniform};

/// Frames after which every batch set was looked at again: a camera changes little of their order in that time.
const TURNS: usize = 16;

/// Batch sets that are as far as each other, to the nearest power of two, stay in the order of their pipelines: a change of
/// pipeline costs more than a little that is drawn for nothing.
type Ring = i32;

/// Draws the batch sets of the deferred phases nearest first.
pub(crate) fn build(app: &mut bevy_app::App) {
    let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
        return;
    };
    render_app.add_systems(
        Render,
        (
            draw_nearest_first::<Opaque3dDeferred>
                .after(sort_binned_render_phase::<Opaque3dDeferred>),
            draw_nearest_first::<AlphaMask3dDeferred>
                .after(sort_binned_render_phase::<AlphaMask3dDeferred>),
        )
            .in_set(RenderSystems::PhaseSort)
            .run_if(resource_exists::<BatchedInstanceBuffers<MeshUniform, MeshInputUniform>>),
    );
}

fn draw_nearest_first<BPI: BinnedPhaseItem>(
    views: Query<&ExtractedView>,
    mut phases: ResMut<ViewBinnedRenderPhases<BPI>>,
    instances: Res<BatchedInstanceBuffers<MeshUniform, MeshInputUniform>>,
    bounds: Res<MeshCullingDataBuffer>,
    mut known: Local<HashMap<RetainedViewEntity, HashMap<BPI::BatchSetKey, Ring>>>,
    mut frame: Local<usize>,
) {
    *frame = frame.wrapping_add(1);
    known.retain(|view, _| phases.contains_key(view));
    for view in &views {
        let Some(phase) = phases.get_mut(&view.retained_view_entity) else {
            continue;
        };
        let rings = known.entry(view.retained_view_entity).or_default();
        if rings.len() > 2 * phase.multidrawable_meshes.len() {
            rings.retain(|key, _| phase.multidrawable_meshes.contains_key(key));
        }
        let eye = view.world_from_view.translation_vec3a();
        for (rank, (key, batch_set)) in phase.multidrawable_meshes.iter().enumerate() {
            if (rank + *frame).is_multiple_of(TURNS) || !rings.contains_key(key) {
                let depth = depth_of(batch_set, eye, &instances, &bounds);
                rings.insert(key.clone(), ring_of(depth));
            }
        }
        phase
            .multidrawable_meshes
            .sort_by_cached_key(|key, _| rings[key]);
    }
}

fn ring_of(depth: f32) -> Ring {
    depth.max(1.0).log2() as Ring
}

/// How far what a batch set shows is on the average, each thing counted for what it covers of the view around the eye.
fn depth_of<BPI: BinnedPhaseItem>(
    batch_set: &RenderMultidrawableBatchSet<BPI>,
    eye: Vec3A,
    instances: &BatchedInstanceBuffers<MeshUniform, MeshInputUniform>,
    bounds: &MeshCullingDataBuffer,
) -> f32 {
    let uniforms = instances.current_input_buffer.buffer();
    let known = uniforms.len().min(bounds.len());
    let drawn = batch_set
        .input_uniforms()
        .flatten()
        .filter(|index| *index < known)
        .map(|index| {
            let world_from_local = Affine3::from_transpose(uniforms.get(index).world_from_local);
            let bound = bounds.get(index);
            let bound = Aabb {
                center: Vec3A::from_vec4(bound.aabb_center),
                half_extents: Vec3A::from_vec4(bound.aabb_half_extents),
            };
            seen_from(eye, &world_from_local.into(), &bound)
        });
    average(drawn)
}

/// How far a thing is, and how much it covers of the view around an eye: one when it is as large as it is far.
fn seen_from(eye: Vec3A, world_from_local: &Affine3A, bound: &Aabb) -> (f32, f32) {
    let radius = world_from_local
        .transform_vector3a(bound.half_extents)
        .length();
    let away = world_from_local
        .transform_point3a(bound.center)
        .distance(eye)
        // An eye inside of it sees its far side.
        .max(radius)
        .max(f32::EPSILON);
    (away, (radius / away).powi(2))
}

fn average(drawn: impl Iterator<Item = (f32, f32)>) -> f32 {
    let (sum, covered) = drawn.fold((0.0, 0.0), |(sum, covered), (away, covers)| {
        (sum + away * covers, covered + covers)
    });
    if covered > 0.0 {
        sum / covered
    } else {
        f32::MAX
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Vec3;

    fn thing(away: f32, half: f32) -> (f32, f32) {
        let place = Affine3A::from_translation(Vec3::new(away, 0.0, 0.0));
        let bound = Aabb {
            center: Vec3A::ZERO,
            half_extents: Vec3A::new(half, 0.0, 0.0),
        };
        seen_from(Vec3A::ZERO, &place, &bound)
    }

    #[test]
    fn a_wall_beside_the_eye_comes_before_the_ground_around_it() {
        let wall = average([thing(8.0, 4.0), thing(900.0, 4.0)].into_iter());
        let ground = average([thing(0.0, 300.0)].into_iter());
        assert!(ring_of(wall) < ring_of(ground));
    }

    #[test]
    fn what_shows_nothing_is_drawn_last() {
        assert_eq!(ring_of(average(core::iter::empty())), ring_of(f32::MAX));
        assert!(ring_of(f32::MAX) > ring_of(50_000.0));
    }
}
