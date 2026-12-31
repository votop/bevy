//! Tracks what the atmosphere of each view depends on, so that its lookup tables and the environment
//! maps drawn from them are only computed again when one of these inputs changed.

use bevy_color::ColorToComponents;
use bevy_ecs::{
    component::Component,
    entity::Entity,
    query::With,
    system::{Commands, Query, Res},
};
use bevy_math::{Mat4, Vec3, Vec3A};
use bevy_platform::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use bevy_render::{
    render_asset::RenderAssets,
    render_resource::{TextureId, TextureViewId},
    view::ExtractedView,
};

use super::{
    resources::{atmosphere_axes, AtmosphereTextures, GpuAtmosphere},
    ExtractedAtmosphere, GpuAtmosphereSettings,
};
use crate::{ExtractedDirectionalLight, GpuScatteringMedium};

/// How far the local axes of the atmosphere may turn before the sky is computed again, as a
/// difference between unit vectors.
///
/// This is a few meters of movement on a planet the size of the Earth. It is much less than one texel
/// of the sky-view lookup table, but more than the rounding errors of a camera that moves.
const AXES_TOLERANCE: f32 = 1.0e-6;

/// What the transmittance and multiscattering lookup tables are computed from.
#[derive(PartialEq, Debug)]
struct MediumInputs {
    ground_albedo: Vec3,
    inner_radius: f32,
    outer_radius: f32,
    medium: [TextureViewId; 2],
    samples: [u32; 3],
    outputs: [TextureId; 2],
}

/// What the sky-view lookup table is computed from, besides [`MediumInputs`].
#[derive(PartialEq, Debug)]
struct SkyInputs {
    /// Distance from the center of the planet to the camera.
    radius: f32,
    axes: [Vec3A; 3],
    /// Direction to each directional light, and its illuminance in each color channel.
    lights: Vec<(Vec3, Vec3)>,
    samples: u32,
    output: TextureId,
}

impl SkyInputs {
    fn matches(&self, other: &Self) -> bool {
        self.radius == other.radius
            && self
                .axes
                .iter()
                .zip(&other.axes)
                .all(|(axis, other)| axis.abs_diff_eq(*other, AXES_TOLERANCE))
            && self.lights == other.lights
            && self.samples == other.samples
            && self.output == other.output
    }
}

/// What the aerial-view lookup table is computed from, besides [`MediumInputs`] and [`SkyInputs`].
///
/// The projection is that of the camera without the jitter of temporal anti-aliasing, which is far
/// smaller than a texel of the table.
#[derive(PartialEq, Debug)]
struct AerialInputs {
    /// Has the scale of the atmosphere, which moves the camera relative to the planet.
    atmosphere_from_world: Mat4,
    world_from_view: Mat4,
    clip_from_view: Mat4,
    max_distance: f32,
    samples: u32,
    output: TextureId,
}

/// Which lookup tables of a view have to be computed again.
///
/// The flags are cleared when the work is recorded, and not when it is found to be due: the pipelines
/// may still be compiling.
#[derive(Component, Default)]
pub struct AtmosphereLutState {
    medium: Option<MediumInputs>,
    sky: Option<SkyInputs>,
    aerial: Option<AerialInputs>,
    medium_is_due: AtomicBool,
    sky_is_due: AtomicBool,
    aerial_is_due: AtomicBool,
    sky_revision: AtomicU32,
}

impl AtmosphereLutState {
    fn update(&mut self, medium: MediumInputs, sky: SkyInputs, aerial: AerialInputs) {
        let medium_changed = self.medium.as_ref() != Some(&medium);
        if medium_changed {
            self.medium = Some(medium);
            *self.medium_is_due.get_mut() = true;
        }
        // Compared with the inputs that were used last, so that small steps add up.
        let sky_changed =
            medium_changed || !self.sky.as_ref().is_some_and(|last| last.matches(&sky));
        if sky_changed {
            self.sky = Some(sky);
            *self.sky_is_due.get_mut() = true;
        }
        if sky_changed || self.aerial.as_ref() != Some(&aerial) {
            self.aerial = Some(aerial);
            *self.aerial_is_due.get_mut() = true;
        }
    }

    /// Whether the transmittance and multiscattering lookup tables have to be computed now.
    pub(super) fn take_medium(&self) -> bool {
        self.medium_is_due.swap(false, Ordering::Relaxed)
    }

    /// Whether the sky-view lookup table has to be computed now.
    pub(super) fn take_sky(&self) -> bool {
        let is_due = self.sky_is_due.swap(false, Ordering::Relaxed);
        if is_due {
            self.sky_revision.fetch_add(1, Ordering::Relaxed);
        }
        is_due
    }

    /// Whether the aerial-view lookup table has to be computed now.
    pub(super) fn take_aerial(&self) -> bool {
        self.aerial_is_due.swap(false, Ordering::Relaxed)
    }

    /// Changes each time the sky-view lookup table is computed.
    pub(super) fn sky_revision(&self) -> u32 {
        self.sky_revision.load(Ordering::Relaxed)
    }
}

/// Compares the inputs of the atmosphere of each view with those its lookup tables were computed from.
pub(super) fn update_atmosphere_lut_state(
    mut views: Query<
        (
            Entity,
            &ExtractedView,
            &ExtractedAtmosphere,
            &GpuAtmosphere,
            &GpuAtmosphereSettings,
            &AtmosphereTextures,
            Option<&mut AtmosphereLutState>,
        ),
        With<ExtractedAtmosphere>,
    >,
    lights: Query<&ExtractedDirectionalLight>,
    media: Res<RenderAssets<GpuScatteringMedium>>,
    mut commands: Commands,
) {
    for (entity, view, atmosphere, gpu_atmosphere, settings, textures, state) in &mut views {
        let Some(medium) = media.get(atmosphere.medium) else {
            continue;
        };
        let medium = MediumInputs {
            ground_albedo: atmosphere.ground_albedo,
            inner_radius: atmosphere.inner_radius,
            outer_radius: atmosphere.outer_radius,
            medium: [
                medium.density_lut_view.id(),
                medium.scattering_lut_view.id(),
            ],
            samples: [
                settings.transmittance_lut_samples,
                settings.multiscattering_lut_dirs,
                settings.multiscattering_lut_samples,
            ],
            outputs: [
                textures.transmittance_lut.texture.id(),
                textures.multiscattering_lut.texture.id(),
            ],
        };
        let (position, axes) = atmosphere_axes(view, gpu_atmosphere);
        let sky = SkyInputs {
            radius: position.length(),
            axes,
            lights: lights
                .iter()
                .map(|light| {
                    let color = light.color.to_vec3() * light.illuminance;
                    (light.transform.back().as_vec3(), color)
                })
                .collect(),
            samples: settings.sky_view_lut_samples,
            output: textures.sky_view_lut.texture.id(),
        };
        let aerial = AerialInputs {
            atmosphere_from_world: atmosphere.world_to_atmosphere,
            world_from_view: view.world_from_view.to_matrix(),
            clip_from_view: view.clip_from_view,
            max_distance: settings.aerial_view_lut_max_distance,
            samples: settings.aerial_view_lut_samples,
            output: textures.aerial_view_lut.texture.id(),
        };
        if let Some(mut state) = state {
            state.update(medium, sky, aerial);
        } else {
            let mut state = AtmosphereLutState::default();
            state.update(medium, sky, aerial);
            commands.entity(entity).insert(state);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sky(radius: f32, axes: [Vec3A; 3], illuminance: f32) -> SkyInputs {
        SkyInputs {
            radius,
            axes,
            lights: vec![(Vec3::Y, Vec3::splat(illuminance))],
            samples: 16,
            output: test_texture(),
        }
    }

    fn test_texture() -> TextureId {
        static ID: std::sync::OnceLock<TextureId> = std::sync::OnceLock::new();
        *ID.get_or_init(TextureId::new)
    }

    #[test]
    fn sky_is_reused_until_the_camera_or_a_light_changes() {
        let axes = [Vec3A::X, Vec3A::Y, Vec3A::Z];
        let last = sky(6_360_000.0, axes, 100_000.0);
        assert!(last.matches(&sky(6_360_000.0, axes, 100_000.0)));
        assert!(!last.matches(&sky(6_360_001.0, axes, 100_000.0)));
        assert!(!last.matches(&sky(6_360_000.0, axes, 90_000.0)));

        let turned = |angle: f32| axes.map(|axis| bevy_math::Quat::from_rotation_x(angle) * axis);
        // One meter along the ground, then a hundred.
        assert!(last.matches(&sky(6_360_000.0, turned(1.6e-7), 100_000.0)));
        assert!(!last.matches(&sky(6_360_000.0, turned(1.6e-5), 100_000.0)));
    }

    #[test]
    fn work_that_was_not_recorded_stays_due() {
        let state = AtmosphereLutState {
            sky_is_due: AtomicBool::new(true),
            ..Default::default()
        };
        assert_eq!(state.sky_revision(), 0);
        assert!(state.take_sky());
        assert!(!state.take_sky());
        assert_eq!(state.sky_revision(), 1);
    }
}
