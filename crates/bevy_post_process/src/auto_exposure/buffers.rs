use bevy_ecs::{entity::EntityHashMap, prelude::*};
use bevy_platform::collections::hash_map::Entry;
use bevy_render::{
    render_resource::{StorageBuffer, UniformBuffer},
    renderer::{RenderDevice, RenderQueue},
    sync_world::RenderEntity,
    Extract,
};

use super::{pipeline::AutoExposureUniform, AutoExposure};

#[derive(Resource, Default)]
pub(super) struct AutoExposureBuffers {
    pub(super) buffers: EntityHashMap<AutoExposureBuffer>,
}

pub(super) struct AutoExposureBuffer {
    pub(super) state: StorageBuffer<f32>,
    pub(super) settings: UniformBuffer<AutoExposureUniform>,
}

#[derive(Resource)]
pub(super) struct ExtractedStateBuffers {
    changed: Vec<(Entity, AutoExposure)>,
}

pub(super) fn extract_buffers(
    mut commands: Commands,
    changed: Extract<Query<(RenderEntity, &AutoExposure), Changed<AutoExposure>>>,
) {
    commands.insert_resource(ExtractedStateBuffers {
        changed: changed
            .iter()
            .map(|(entity, settings)| (entity, settings.clone()))
            .collect(),
    });
}

pub(super) fn prepare_buffers(
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    mut extracted: ResMut<ExtractedStateBuffers>,
    mut buffers: ResMut<AutoExposureBuffers>,
) {
    for (entity, settings) in extracted.changed.drain(..) {
        let (min_log_lum, max_log_lum) = settings.range.into_inner();
        let (low_percent, high_percent) = settings.filter.into_inner();
        let initial_state = 0.0f32.clamp(min_log_lum, max_log_lum);

        let settings = AutoExposureUniform {
            min_log_lum,
            inv_log_lum_range: 1.0 / (max_log_lum - min_log_lum),
            log_lum_range: max_log_lum - min_log_lum,
            low_percent,
            high_percent,
            speed_up: settings.speed_brighten,
            speed_down: settings.speed_darken,
            exponential_transition_distance: settings.exponential_transition_distance,
        };

        match buffers.buffers.entry(entity) {
            Entry::Occupied(mut entry) => {
                // Update the settings buffer, but skip updating the state buffer.
                // The state buffer is skipped so that the animation stays continuous.
                let value = entry.get_mut();
                value.settings.set(settings);
                value.settings.write_buffer(&device, &queue);
            }
            Entry::Vacant(entry) => {
                let value = entry.insert(AutoExposureBuffer {
                    state: StorageBuffer::from(initial_state),
                    settings: UniformBuffer::from(settings),
                });

                value.state.write_buffer(&device, &queue);
                value.settings.write_buffer(&device, &queue);
            }
        }
    }
}

/// Drops the buffers of the views that no longer have an [`AutoExposure`], without which the exposure
/// of a view is left alone.
pub(super) fn remove_unused_buffers(
    views: Query<(), With<AutoExposure>>,
    mut buffers: ResMut<AutoExposureBuffers>,
) {
    buffers.buffers.retain(|entity, _| views.contains(*entity));
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::system::RunSystemOnce;

    #[test]
    fn a_view_without_auto_exposure_has_no_buffers() {
        let mut world = World::new();
        world.init_resource::<AutoExposureBuffers>();
        let views = [(); 2].map(|()| world.spawn(AutoExposure::default()).id());
        for view in views {
            let buffer = AutoExposureBuffer {
                state: StorageBuffer::from(0.0),
                settings: UniformBuffer::from(AutoExposureUniform::default()),
            };
            let mut buffers = world.resource_mut::<AutoExposureBuffers>();
            buffers.buffers.insert(view, buffer);
        }
        world.entity_mut(views[0]).remove::<AutoExposure>();
        world.run_system_once(remove_unused_buffers).unwrap();
        let buffers = world.resource::<AutoExposureBuffers>();
        assert!(!buffers.buffers.contains_key(&views[0]));
        assert!(buffers.buffers.contains_key(&views[1]));
    }
}
