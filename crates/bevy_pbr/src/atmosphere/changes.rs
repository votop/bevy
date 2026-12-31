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

/// How far the inputs of the sky may be from those it was last computed from.
///
/// A camera that walks changes its height at each frame, and the hour of a day turns the sun at each
/// frame, by far less than one can see.
struct SkyTolerance {
    /// Change of the distance to the center of the planet, in meters.
    radius: f32,
    /// Difference between the unit vectors of the local axes, which turn as the camera moves over the
    /// planet. On the Earth, `1.0e-6` is about six meters.
    axes: f32,
    /// Angle that a light may turn, in radians.
    direction: f32,
    /// Share of the illuminance of a light.
    illuminance: f32,
}

/// For the sky-view lookup table, which is seen as it is: less than a step of an 8-bit picture.
///
/// Haze is about a thousandth thinner one meter higher. At dusk, when the sky darkens fastest, it
/// loses less than half a percent while the sun goes down by this angle.
const SKY_VIEW_TOLERANCE: SkyTolerance = SkyTolerance {
    radius: 1.0,
    axes: 1.0e-6,
    direction: 1.0e-4,
    illuminance: 0.002,
};

/// For the environment map, which is only seen as light on surfaces, and costs more than the table.
const ENVIRONMENT_TOLERANCE: SkyTolerance = SkyTolerance {
    radius: 20.0,
    axes: 3.0e-6,
    direction: 5.0e-4,
    illuminance: 0.01,
};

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
#[derive(Clone, PartialEq, Debug)]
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
    fn matches(&self, other: &Self, tolerance: &SkyTolerance) -> bool {
        (self.radius - other.radius).abs() <= tolerance.radius
            && self
                .axes
                .iter()
                .zip(&other.axes)
                .all(|(axis, other)| axis.abs_diff_eq(*other, tolerance.axes))
            && self.lights.len() == other.lights.len()
            && self.lights.iter().zip(&other.lights).all(|(light, other)| {
                let (direction, illuminance) = light;
                let (other_direction, other_illuminance) = other;
                direction.distance(*other_direction) <= tolerance.direction
                    && (illuminance - other_illuminance).abs().max_element()
                        <= tolerance.illuminance * illuminance.abs().max_element()
            })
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
    /// Those of the sky that the environment map was drawn from.
    environment: Option<SkyInputs>,
    aerial: Option<AerialInputs>,
    medium_is_due: AtomicBool,
    sky_is_due: AtomicBool,
    aerial_is_due: AtomicBool,
    environment_is_due: AtomicBool,
    environment_revision: AtomicU32,
}

impl AtmosphereLutState {
    fn update(&mut self, medium: MediumInputs, sky: SkyInputs, aerial: AerialInputs) {
        let medium_changed = self.medium.as_ref() != Some(&medium);
        if medium_changed {
            self.medium = Some(medium);
            *self.medium_is_due.get_mut() = true;
        }
        // Compared with the inputs that were used last, so that small steps add up.
        let is_near = |last: &Option<SkyInputs>, tolerance: &SkyTolerance| {
            last.as_ref()
                .is_some_and(|last| last.matches(&sky, tolerance))
        };
        let environment_changed =
            medium_changed || !is_near(&self.environment, &ENVIRONMENT_TOLERANCE);
        // The environment map is drawn from the table, which has to be that of now.
        let sky_changed = environment_changed || !is_near(&self.sky, &SKY_VIEW_TOLERANCE);
        if environment_changed {
            self.environment = Some(sky.clone());
            *self.environment_is_due.get_mut() = true;
        }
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
        if is_due && self.environment_is_due.swap(false, Ordering::Relaxed) {
            self.environment_revision.fetch_add(1, Ordering::Relaxed);
        }
        is_due
    }

    /// Whether the aerial-view lookup table has to be computed now.
    pub(super) fn take_aerial(&self) -> bool {
        self.aerial_is_due.swap(false, Ordering::Relaxed)
    }

    /// Changes when the sky-view lookup table is computed for a sky whose light is another.
    pub(super) fn environment_revision(&self) -> u32 {
        self.environment_revision.load(Ordering::Relaxed)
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
    use bevy_math::ops;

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

    fn still_medium() -> MediumInputs {
        static VIEW: std::sync::OnceLock<TextureViewId> = std::sync::OnceLock::new();
        let view = *VIEW.get_or_init(TextureViewId::new);
        MediumInputs {
            ground_albedo: Vec3::splat(0.3),
            inner_radius: GROUND,
            outer_radius: 6_460_000.0,
            medium: [view; 2],
            samples: [1; 3],
            outputs: [test_texture(); 2],
        }
    }

    fn still_aerial() -> AerialInputs {
        AerialInputs {
            atmosphere_from_world: Mat4::IDENTITY,
            world_from_view: Mat4::IDENTITY,
            clip_from_view: Mat4::IDENTITY,
            max_distance: 1.0,
            samples: 1,
            output: test_texture(),
        }
    }

    const GROUND: f32 = 6_360_000.0;
    const AXES: [Vec3A; 3] = [Vec3A::X, Vec3A::Y, Vec3A::Z];

    /// How often the table and the environment map are made over frames that each have a sky.
    fn made(frames: impl Iterator<Item = SkyInputs>) -> (u32, u32) {
        let mut state = AtmosphereLutState::default();
        let mut tables = 0;
        for sky in frames {
            state.update(still_medium(), sky, still_aerial());
            tables += u32::from(state.take_sky());
        }
        (tables, state.environment_revision())
    }

    /// A sun that goes up by `degrees` over this many frames.
    fn sunrise(degrees: f32, frames: u16) -> impl Iterator<Item = SkyInputs> {
        (0..=frames).map(move |frame| {
            let angle = degrees.to_radians() * f32::from(frame) / f32::from(frames);
            let mut sky = sky(GROUND, AXES, 100_000.0);
            sky.lights[0].0 = Vec3::new(ops::cos(angle), ops::sin(angle), 0.0);
            sky
        })
    }

    #[test]
    fn sky_is_reused_until_the_camera_or_a_light_changes() {
        let last = sky(GROUND, AXES, 100_000.0);
        let matches = |other: &SkyInputs| last.matches(other, &SKY_VIEW_TOLERANCE);
        assert!(matches(&sky(GROUND, AXES, 100_000.0)));
        assert!(!matches(&sky(GROUND + 2.0, AXES, 100_000.0)));
        assert!(!matches(&sky(GROUND, AXES, 90_000.0)));
        // A light that goes out, and one that is added.
        assert!(!matches(&sky(GROUND, AXES, 0.0)));
        let mut two = sky(GROUND, AXES, 100_000.0);
        two.lights.push((Vec3::X, Vec3::ONE));
        assert!(!matches(&two));

        let turned = |angle: f32| AXES.map(|axis| bevy_math::Quat::from_rotation_x(angle) * axis);
        // One meter along the ground, then a hundred.
        assert!(matches(&sky(GROUND, turned(1.6e-7), 100_000.0)));
        assert!(!matches(&sky(GROUND, turned(1.6e-5), 100_000.0)));
    }

    #[test]
    fn a_walk_on_uneven_ground_reuses_the_sky_and_a_climb_does_not() {
        // Half a meter up and down, over ten seconds.
        let walk = (0..600_u16).map(|frame| {
            let height = 1.7 + 0.5 * ops::sin(f32::from(frame) * 0.05);
            sky(GROUND + height, AXES, 100_000.0)
        });
        assert_eq!(made(walk), (1, 1));
        // A hundred meters up, by steps that are each too small to be seen.
        let climb =
            (0..=1000_u16).map(|frame| sky(GROUND + 0.1 * f32::from(frame), AXES, 100_000.0));
        let (tables, maps) = made(climb);
        // The distance to the center of the planet has steps of half a meter in 32 bits.
        assert!((50..=100).contains(&tables), "{tables}");
        assert!((4..=6).contains(&maps), "{maps}");
    }

    #[test]
    fn a_sun_that_moves_by_the_hour_is_followed() {
        // Ten seconds of a day of twenty-four minutes: the table every other frame, the map about
        // eight times a second.
        let (tables, maps) = made(sunrise(2.5, 600));
        assert!((200..=450).contains(&tables), "{tables}");
        assert!((70..=88).contains(&maps), "{maps}");
        // A minute of a real day.
        let (tables, maps) = made(sunrise(0.25, 3600));
        assert!((30..=45).contains(&tables), "{tables}");
        assert!((7..=9).contains(&maps), "{maps}");
    }

    #[test]
    fn work_that_was_not_recorded_stays_due() {
        let mut state = AtmosphereLutState::default();
        // The pipelines still compile for two frames.
        for _ in 0..2 {
            state.update(still_medium(), sky(GROUND, AXES, 1.0), still_aerial());
        }
        assert_eq!(state.environment_revision(), 0);
        assert!(state.take_sky());
        assert!(!state.take_sky());
        assert_eq!(state.environment_revision(), 1);
    }
}
