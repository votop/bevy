//! Runs the uniform allocation and the bin unpacking of all the batch sets of a view and a phase in one dispatch each.
//!
//! See `merged_unpacking.wesl`. A batch set of more bins than a workgroup sums keeps its own dispatches for the first.

use core::num::NonZero;

use bevy_asset::load_embedded_asset;
use bevy_ecs::prelude::*;
use bevy_platform::collections::HashMap;
use bevy_render::{
    batching::gpu_preprocessing::{
        BatchedInstanceBuffers, GpuBinMetadata, IndirectParametersBuffers,
        PreprocessWorkItemBuffers, SceneUnpackingBuffers, SceneUnpackingBuffersKey,
        SceneUnpackingJob,
    },
    render_phase::GpuRenderBinnedMeshInstance,
    render_resource::{
        binding_types::{storage_buffer_read_only_sized, storage_buffer_sized},
        BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
        BindingResource, Buffer, BufferBinding, BufferUsages, CachedComputePipelineId, ComputePass,
        ComputePipelineDescriptor, PipelineCache, RawBufferVec, ShaderStages,
    },
    renderer::{RenderDevice, RenderQueue},
};
use bevy_utils::default;
use bytemuck::{Pod, Zeroable};
use static_assertions::const_assert_eq;

use super::{MeshInputUniform, MeshUniform};

/// Bins of a batch set that one workgroup sums.
const MOST_BINS: u32 = 256;
/// Instances that one workgroup unpacks.
const INSTANCES_AT_ONCE: u32 = 64;
/// Groups between two places a bind group may start at: 256 bytes.
const GROUPS_ALIGNED: usize = 32;

// The shader reads a bin word by word.
const_assert_eq!(size_of::<GpuBinMetadata>(), 12);

/// Where a batch set is in the buffers that all of them share. Same layout in `merged_unpacking.wesl`.
#[derive(Clone, Copy, Default, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
struct BatchSet {
    allocation: u32,
    unpacking: u32,
    first_bin_word: u32,
    first_instance: u32,
    first_place: u32,
}

impl BatchSet {
    fn of(job: &SceneUnpackingJob) -> Self {
        let words = |bytes: u64| (bytes / size_of::<u32>() as u64) as u32;
        let instance = size_of::<GpuRenderBinnedMeshInstance>() as u64;
        debug_assert!(job.instances_range.start.is_multiple_of(instance));
        Self {
            allocation: job.uniform_allocation_metadata_index.0.get(),
            unpacking: job.bin_unpacking_metadata_index.0.get(),
            first_bin_word: words(job.bin_metadata_range.start),
            first_instance: (job.instances_range.start / instance) as u32,
            first_place: words(job.bin_indices_range.start),
        }
    }
}

/// What a workgroup works for. Same layout in `merged_unpacking.wesl`.
#[derive(Clone, Copy, Default, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
struct Group {
    batch_set: u32,
    first: u32,
}

/// The pipelines, and what they are to run in this frame.
#[derive(Resource)]
pub struct MergedUnpacking {
    allocation_layout: BindGroupLayoutDescriptor,
    unpacking_layout: BindGroupLayoutDescriptor,
    allocation_pipeline: CachedComputePipelineId,
    unpacking_pipeline: CachedComputePipelineId,
    batch_sets: RawBufferVec<BatchSet>,
    groups: RawBufferVec<Group>,
    allocation: Dispatches,
    unpacking: Dispatches,
    /// Workgroups the card takes in one dispatch.
    most_workgroups: u32,
    is_ready: bool,
}

type Dispatches = HashMap<SceneUnpackingBuffersKey, Vec<Dispatch>>;

struct Dispatch {
    bind_group: BindGroup,
    workgroups: u32,
}

/// A dispatch whose groups are in the table and whose bind group is not made yet.
struct Planned<'a> {
    key: SceneUnpackingBuffersKey,
    output: &'a Buffer,
    first_group: usize,
    workgroups: u32,
}

impl FromWorld for MergedUnpacking {
    fn from_world(world: &mut World) -> Self {
        let most_workgroups = world
            .resource::<RenderDevice>()
            .limits()
            .max_compute_workgroups_per_dimension;
        let shader = load_embedded_asset!(world, "merged_unpacking.wesl");
        let read = || storage_buffer_read_only_sized(false, None);
        let written = || storage_buffer_sized(false, None);
        let allocation_layout = BindGroupLayoutDescriptor::new(
            "merged uniform allocation bind group layout",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::COMPUTE,
                (read(), read(), read(), read(), written()),
            ),
        );
        let unpacking_layout = BindGroupLayoutDescriptor::new(
            "merged bin unpacking bind group layout",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::COMPUTE,
                (read(), read(), read(), read(), written(), read(), read()),
            ),
        );
        let cache = world.resource::<PipelineCache>();
        let allocation_pipeline = cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some("merged uniform allocation".into()),
            layout: vec![allocation_layout.clone()],
            shader: shader.clone(),
            shader_defs: vec!["ALLOCATE".into()],
            entry_point: Some("allocate".into()),
            ..default()
        });
        let unpacking_pipeline = cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some("merged bin unpacking".into()),
            layout: vec![unpacking_layout.clone()],
            shader,
            entry_point: Some("unpack".into()),
            ..default()
        });
        let mut batch_sets = RawBufferVec::new(BufferUsages::STORAGE);
        batch_sets.set_label(Some("merged unpacking batch sets buffer"));
        let mut groups = RawBufferVec::new(BufferUsages::STORAGE);
        groups.set_label(Some("merged unpacking groups buffer"));
        Self {
            allocation_layout,
            unpacking_layout,
            allocation_pipeline,
            unpacking_pipeline,
            batch_sets,
            groups,
            allocation: HashMap::default(),
            unpacking: HashMap::default(),
            most_workgroups,
            is_ready: false,
        }
    }
}

impl MergedUnpacking {
    /// Whether the uniforms of a batch set are allocated here.
    pub fn allocates(&self, job: &SceneUnpackingJob) -> bool {
        self.is_ready && job.bin_count <= MOST_BINS
    }

    /// Whether the bins of all batch sets are unpacked here.
    pub fn unpacks(&self) -> bool {
        self.is_ready
    }

    pub fn run_allocation(
        &self,
        pass: &mut ComputePass,
        cache: &PipelineCache,
        key: &SceneUnpackingBuffersKey,
    ) {
        run(
            pass,
            cache,
            self.allocation_pipeline,
            self.allocation.get(key),
        );
    }

    pub fn run_unpacking(
        &self,
        pass: &mut ComputePass,
        cache: &PipelineCache,
        key: &SceneUnpackingBuffersKey,
    ) {
        run(
            pass,
            cache,
            self.unpacking_pipeline,
            self.unpacking.get(key),
        );
    }
}

fn run(
    pass: &mut ComputePass,
    cache: &PipelineCache,
    pipeline: CachedComputePipelineId,
    dispatches: Option<&Vec<Dispatch>>,
) {
    let (Some(pipeline), Some(dispatches)) = (cache.get_compute_pipeline(pipeline), dispatches)
    else {
        return;
    };
    pass.set_pipeline(pipeline);
    for dispatch in dispatches {
        pass.set_bind_group(0, &dispatch.bind_group, &[]);
        pass.dispatch_workgroups(dispatch.workgroups, 1, 1);
    }
}

/// The groups of batch sets that are each of so many things, of which a workgroup handles `at_once`.
fn groups_of(sizes: impl Iterator<Item = (u32, u32)>, at_once: u32) -> impl Iterator<Item = Group> {
    sizes.flat_map(move |(batch_set, size)| {
        (0..size.div_ceil(at_once)).map(move |group| Group {
            batch_set,
            first: group * at_once,
        })
    })
}

/// Puts groups in the table, and gives where the dispatches that run them begin and how many workgroups each has: no
/// more than the card takes, from a place a bind group may start at.
fn dispatched(
    table: &mut RawBufferVec<Group>,
    groups: &[Group],
    most_workgroups: u32,
) -> Vec<(usize, u32)> {
    let dispatches = groups.chunks(most_workgroups as usize).map(|part| {
        while !table.len().is_multiple_of(GROUPS_ALIGNED) {
            table.push(Group::default());
        }
        let first = table.len();
        table.values_mut().extend_from_slice(part);
        (first, part.len() as u32)
    });
    dispatches.collect()
}

/// Makes the tables and the bind groups of this frame, before those of the batch sets left alone.
pub fn prepare_merged_unpacking(
    mut merged: ResMut<MergedUnpacking>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    cache: Res<PipelineCache>,
    instance_buffers: Option<Res<BatchedInstanceBuffers<MeshUniform, MeshInputUniform>>>,
    indirect_parameters_buffers: Res<IndirectParametersBuffers>,
    scene: Res<SceneUnpackingBuffers>,
) {
    let merged = &mut *merged;
    merged.allocation.clear();
    merged.unpacking.clear();
    merged.batch_sets.clear();
    merged.groups.clear();
    merged.is_ready = cache
        .get_compute_pipeline(merged.allocation_pipeline)
        .is_some()
        && cache
            .get_compute_pipeline(merged.unpacking_pipeline)
            .is_some();
    let Some(instance_buffers) = instance_buffers.filter(|_| merged.is_ready) else {
        return;
    };

    let mut allocation = Vec::new();
    let mut unpacking = Vec::new();
    for (key, buffers) in &scene.view_phase_buffers {
        let (Some(indirect), Some(work_items)) = (
            indirect_parameters_buffers.get(&key.phase),
            instance_buffers
                .phase_instance_buffers
                .get(&key.phase)
                .and_then(|phase| phase.work_item_buffers.get(&key.view)),
        ) else {
            continue;
        };
        let (indexed_items, non_indexed_items) = match work_items {
            PreprocessWorkItemBuffers::Direct(items) => (items.buffer(), items.buffer()),
            PreprocessWorkItemBuffers::Indirect {
                indexed,
                non_indexed,
                ..
            } => (indexed.buffer(), non_indexed.buffer()),
        };
        for (jobs, metadata, items) in [
            (
                &buffers.indexed_unpacking_jobs,
                indirect.indexed.metadata_buffer(),
                indexed_items,
            ),
            (
                &buffers.non_indexed_unpacking_jobs,
                indirect.non_indexed.metadata_buffer(),
                non_indexed_items,
            ),
        ] {
            let first = merged.batch_sets.len() as u32;
            let batch_sets = merged.batch_sets.values_mut();
            batch_sets.extend(jobs.iter().map(BatchSet::of));
            let numbered = || (first..).zip(jobs);
            let mut plan = |planned: &mut Vec<_>, groups: Vec<Group>, output| {
                for (first_group, workgroups) in
                    dispatched(&mut merged.groups, &groups, merged.most_workgroups)
                {
                    planned.push(Planned {
                        key: *key,
                        output,
                        first_group,
                        workgroups,
                    });
                }
            };
            if let Some(metadata) = metadata {
                let small = numbered().filter(|(_, job)| job.bin_count <= MOST_BINS);
                let sizes = small.map(|(at, job)| (at, job.bin_count));
                let groups = groups_of(sizes, MOST_BINS).collect();
                plan(&mut allocation, groups, metadata);
            }
            if let Some(items) = items {
                let sizes = numbered().map(|(at, job)| (at, job.mesh_instance_count));
                let groups = groups_of(sizes, INSTANCES_AT_ONCE).collect();
                plan(&mut unpacking, groups, items);
            }
        }
    }
    merged.batch_sets.write_buffer(&device, &queue);
    merged.groups.write_buffer(&device, &queue);

    let (Some(groups), Some(batch_sets)) = (merged.groups.buffer(), merged.batch_sets.buffer())
    else {
        return;
    };
    if let Some(metadata) = scene.uniform_allocation_metadata.buffer() {
        let layout = cache.get_bind_group_layout(&merged.allocation_layout);
        for planned in &allocation {
            let shared = &scene.view_phase_buffers[&planned.key];
            let Some(bins) = shared.bin_metadata.buffer() else {
                continue;
            };
            let bind_group = device.create_bind_group(
                "merged uniform allocation bind group",
                &layout,
                &BindGroupEntries::sequential((
                    table(groups, planned),
                    batch_sets.as_entire_binding(),
                    metadata.as_entire_binding(),
                    bins.as_entire_binding(),
                    planned.output.as_entire_binding(),
                )),
            );
            keep(&mut merged.allocation, planned, bind_group);
        }
    }
    if let Some(metadata) = scene.bin_unpacking_metadata.buffer() {
        let layout = cache.get_bind_group_layout(&merged.unpacking_layout);
        for planned in &unpacking {
            let shared = &scene.view_phase_buffers[&planned.key];
            let (Some(bins), Some(instances), Some(places)) = (
                shared.bin_metadata.buffer(),
                shared.instances.buffer(),
                shared.bin_indices.buffer(),
            ) else {
                continue;
            };
            let bind_group = device.create_bind_group(
                "merged bin unpacking bind group",
                &layout,
                &BindGroupEntries::sequential((
                    table(groups, planned),
                    batch_sets.as_entire_binding(),
                    metadata.as_entire_binding(),
                    bins.as_entire_binding(),
                    planned.output.as_entire_binding(),
                    instances.as_entire_binding(),
                    places.as_entire_binding(),
                )),
            );
            keep(&mut merged.unpacking, planned, bind_group);
        }
    }
}

/// The part of the table that a dispatch reads.
fn table<'a>(groups: &'a Buffer, planned: &Planned) -> BindingResource<'a> {
    let group = size_of::<Group>() as u64;
    BindingResource::Buffer(BufferBinding {
        buffer: groups,
        offset: planned.first_group as u64 * group,
        size: NonZero::new(u64::from(planned.workgroups) * group),
    })
}

fn keep(dispatches: &mut Dispatches, planned: &Planned, bind_group: BindGroup) {
    dispatches.entry(planned.key).or_default().push(Dispatch {
        bind_group,
        workgroups: planned.workgroups,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn group(batch_set: u32, first: u32) -> Group {
        Group { batch_set, first }
    }

    #[test]
    fn each_workgroup_knows_its_batch_set_and_where_it_begins() {
        let groups: Vec<_> = groups_of([(4, 130), (5, 0), (6, 1)].into_iter(), 64).collect();
        assert_eq!(
            groups,
            [group(4, 0), group(4, 64), group(4, 128), group(6, 0)]
        );
    }

    #[test]
    fn a_dispatch_is_no_larger_than_the_card_takes_and_begins_where_it_may() {
        let mut table = RawBufferVec::new(BufferUsages::STORAGE);
        let groups: Vec<_> = (0..250).map(|first| group(0, first)).collect();
        let dispatches = dispatched(&mut table, &groups, 100);
        assert_eq!(dispatches, [(0, 100), (128, 100), (256, 50)]);
        let run: Vec<_> = dispatches
            .iter()
            .flat_map(|(first, count)| &table.values()[*first..first + *count as usize])
            .copied()
            .collect();
        assert_eq!(run, groups);
    }

    #[test]
    fn nothing_to_do_is_no_dispatch() {
        let mut table = RawBufferVec::new(BufferUsages::STORAGE);
        assert!(dispatched(&mut table, &[], 100).is_empty());
        assert!(table.is_empty());
    }
}
