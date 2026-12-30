//! Runs the uniform allocation and the bin unpacking of many batch sets in one dispatch each.
//!
//! See `merged_unpacking.wesl`. A card that cannot bind arrays of buffers keeps one dispatch for each batch set, as does
//! a batch set of more bins than a workgroup sums.

use core::{num::NonZero, ops::Range};

use bevy_asset::load_embedded_asset;
use bevy_ecs::prelude::*;
use bevy_math::UVec4;
use bevy_platform::collections::HashMap;
use bevy_render::{
    batching::gpu_preprocessing::{
        BatchedInstanceBuffers, IndirectParametersBuffers, PreprocessWorkItemBuffers,
        SceneUnpackingBuffers, SceneUnpackingBuffersKey, SceneUnpackingJob,
    },
    render_resource::{
        binding_types::{storage_buffer_read_only_sized, storage_buffer_sized},
        BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
        BindingResource, Buffer, BufferBinding, BufferId, BufferUsages, CachedComputePipelineId,
        ComputePass, ComputePipelineDescriptor, PipelineCache, RawBufferVec, ShaderStages,
    },
    renderer::{RenderDevice, RenderQueue},
    settings::WgpuFeatures,
};
use bevy_shader::ShaderDefVal;
use bevy_utils::default;

use super::{MeshInputUniform, MeshUniform};

/// Batch sets whose buffers are bound at once, which the shader is told.
const MOST_SETS: usize = 512;
/// Bins of a batch set that one workgroup sums.
const MOST_BINS: u32 = 256;
/// Instances that one workgroup unpacks.
const INSTANCES_AT_ONCE: u32 = 64;
/// Entries of the table of the workgroups between two places a bind group may start at: 256 bytes.
const ENTRIES_ALIGNED: usize = 16;

/// The pipelines, and what they are to run in this frame.
#[derive(Resource)]
pub struct MergedUnpacking {
    /// None on a card that cannot bind arrays of buffers.
    pipelines: Option<Pipelines>,
    /// What each workgroup works for.
    groups: RawBufferVec<UVec4>,
    allocation: Dispatches,
    unpacking: Dispatches,
    /// Those of the frame before: `collect_buffers_for_phase` takes two sets of buffers in turn, so the bind groups that
    /// can be kept are those of two frames ago.
    earlier_allocation: Dispatches,
    earlier_unpacking: Dispatches,
    /// Workgroups the card takes in one dispatch.
    most_workgroups: u32,
    is_ready: bool,
}

type Dispatches = HashMap<SceneUnpackingBuffersKey, Vec<Dispatch>>;

struct Pipelines {
    allocation_layout: BindGroupLayoutDescriptor,
    unpacking_layout: BindGroupLayoutDescriptor,
    allocation: CachedComputePipelineId,
    unpacking: CachedComputePipelineId,
}

struct Dispatch {
    bind_group: BindGroup,
    workgroups: u32,
    /// The buffers in the bind group and where its part of the table starts, to know when it can be kept.
    buffers: Vec<BufferId>,
    first_group: usize,
}

/// A dispatch whose table is made and whose bind group is not.
struct Planned<'a> {
    jobs: Vec<&'a SceneUnpackingJob>,
    output: &'a Buffer,
    first_group: usize,
    workgroups: u32,
}

impl FromWorld for MergedUnpacking {
    fn from_world(world: &mut World) -> Self {
        let device = world.resource::<RenderDevice>();
        let is_supported = device.features().contains(
            WgpuFeatures::BUFFER_BINDING_ARRAY
                | WgpuFeatures::STORAGE_RESOURCE_BINDING_ARRAY
                | WgpuFeatures::PARTIALLY_BOUND_BINDING_ARRAY
                | WgpuFeatures::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
        ) && device.limits().max_binding_array_elements_per_shader_stage
            as usize
            >= 3 * MOST_SETS;
        let most_workgroups = device.limits().max_compute_workgroups_per_dimension;
        let mut groups = RawBufferVec::new(BufferUsages::STORAGE);
        groups.set_label(Some("merged unpacking groups buffer"));
        Self {
            pipelines: is_supported.then(|| Pipelines::new(world)),
            groups,
            allocation: HashMap::default(),
            unpacking: HashMap::default(),
            earlier_allocation: HashMap::default(),
            earlier_unpacking: HashMap::default(),
            most_workgroups,
            is_ready: false,
        }
    }
}

impl Pipelines {
    fn new(world: &World) -> Self {
        let shader = load_embedded_asset!(world, "merged_unpacking.wesl");
        let read = || storage_buffer_read_only_sized(false, None);
        let written = || storage_buffer_sized(false, None);
        let many = || read().count(NonZero::<u32>::new(MOST_SETS as u32).unwrap());
        let allocation_layout = BindGroupLayoutDescriptor::new(
            "merged uniform allocation bind group layout",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::COMPUTE,
                (read(), read(), many(), written()),
            ),
        );
        let unpacking_layout = BindGroupLayoutDescriptor::new(
            "merged bin unpacking bind group layout",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::COMPUTE,
                (read(), read(), many(), written(), many(), many()),
            ),
        );
        let cache = world.resource::<PipelineCache>();
        let allocation = cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some("merged uniform allocation".into()),
            layout: vec![allocation_layout.clone()],
            shader: shader.clone(),
            shader_defs: vec!["ALLOCATE".into(), most_sets()],
            entry_point: Some("allocate".into()),
            ..default()
        });
        let unpacking = cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some("merged bin unpacking".into()),
            layout: vec![unpacking_layout.clone()],
            shader,
            shader_defs: vec![most_sets()],
            entry_point: Some("unpack".into()),
            ..default()
        });
        Self {
            allocation_layout,
            unpacking_layout,
            allocation,
            unpacking,
        }
    }
}

fn most_sets() -> ShaderDefVal {
    ShaderDefVal::UInt("MOST_SETS".into(), MOST_SETS as u32)
}

impl MergedUnpacking {
    /// Whether a batch set is allocated here.
    pub fn allocates(&self, job: &SceneUnpackingJob) -> bool {
        self.is_ready && job.bin_count <= MOST_BINS
    }

    /// Whether all batch sets are unpacked here.
    pub fn unpacks(&self) -> bool {
        self.is_ready
    }

    pub fn run_allocation(
        &self,
        pass: &mut ComputePass,
        cache: &PipelineCache,
        key: &SceneUnpackingBuffersKey,
    ) {
        if let Some(pipelines) = &self.pipelines {
            run(pass, cache, pipelines.allocation, self.allocation.get(key));
        }
    }

    pub fn run_unpacking(
        &self,
        pass: &mut ComputePass,
        cache: &PipelineCache,
        key: &SceneUnpackingBuffersKey,
    ) {
        if let Some(pipelines) = &self.pipelines {
            run(pass, cache, pipelines.unpacking, self.unpacking.get(key));
        }
    }

    /// Writes the table of the workgroups of some batch sets. `size` tells what there is of each, and `at_once` how much
    /// of it one workgroup takes.
    fn plan<'a>(
        &mut self,
        jobs: &[&'a SceneUnpackingJob],
        output: &'a Buffer,
        at_once: u32,
        of: impl Fn(&SceneUnpackingJob) -> (u32, u32),
    ) -> Vec<Planned<'a>> {
        let mut planned = Vec::new();
        let sizes = jobs.iter().map(|job| of(job).1.div_ceil(at_once));
        for shares in cut(sizes, self.most_workgroups) {
            while !self.groups.len().is_multiple_of(ENTRIES_ALIGNED) {
                self.groups.push(UVec4::ZERO);
            }
            let first_group = self.groups.len();
            for (buffers, share) in shares.iter().enumerate() {
                let (metadata, _) = of(jobs[share.set]);
                for group in share.workgroups.clone() {
                    self.groups
                        .push(UVec4::new(metadata, buffers as u32, group * at_once, 0));
                }
            }
            planned.push(Planned {
                jobs: shares.iter().map(|share| jobs[share.set]).collect(),
                output,
                first_group,
                workgroups: (self.groups.len() - first_group) as u32,
            });
        }
        planned
    }
}

/// The workgroups of one batch set that are in one dispatch.
#[derive(Debug, PartialEq)]
struct Share {
    set: usize,
    workgroups: Range<u32>,
}

/// Shares out batch sets that take so many workgroups each, in dispatches of [`MOST_SETS`] sets and `most_workgroups`
/// workgroups at most. A set larger than a dispatch is in several.
fn cut(sizes: impl Iterator<Item = u32>, most_workgroups: u32) -> Vec<Vec<Share>> {
    let mut dispatches = Vec::new();
    let mut shares = Vec::new();
    let mut room = most_workgroups;
    for (set, size) in sizes.enumerate() {
        let mut first = 0;
        while first < size {
            if room == 0 || shares.len() == MOST_SETS {
                dispatches.push(core::mem::take(&mut shares));
                room = most_workgroups;
            }
            let taken = room.min(size - first);
            shares.push(Share {
                set,
                workgroups: first..first + taken,
            });
            first += taken;
            room -= taken;
        }
    }
    if !shares.is_empty() {
        dispatches.push(shares);
    }
    dispatches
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
    let (Some(pipelines), Some(instance_buffers)) = (&merged.pipelines, instance_buffers) else {
        return;
    };
    merged.is_ready = cache.get_compute_pipeline(pipelines.allocation).is_some()
        && cache.get_compute_pipeline(pipelines.unpacking).is_some();
    if !merged.is_ready {
        return;
    }
    merged.groups.clear();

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
        let (mut allocated, mut unpacked) = (Vec::new(), Vec::new());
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
            if let Some(metadata) = metadata {
                let small: Vec<_> = jobs
                    .iter()
                    .filter(|job| job.bin_count <= MOST_BINS)
                    .collect();
                allocated.extend(merged.plan(&small, metadata, MOST_BINS, |job| {
                    (job.uniform_allocation_metadata_index.0.get(), job.bin_count)
                }));
            }
            if let Some(items) = items {
                let all: Vec<_> = jobs.iter().collect();
                unpacked.extend(merged.plan(&all, items, INSTANCES_AT_ONCE, |job| {
                    (
                        job.bin_unpacking_metadata_index.0.get(),
                        job.mesh_instance_count,
                    )
                }));
            }
        }
        allocation.push((*key, allocated));
        unpacking.push((*key, unpacked));
    }
    merged.groups.write_buffer(&device, &queue);

    let (Some(pipelines), Some(groups), Some(allocation_sets), Some(unpacking_sets)) = (
        &merged.pipelines,
        merged.groups.buffer(),
        scene.uniform_allocation_metadata.buffer(),
        scene.bin_unpacking_metadata.buffer(),
    ) else {
        merged.allocation.clear();
        merged.unpacking.clear();
        merged.earlier_allocation.clear();
        merged.earlier_unpacking.clear();
        return;
    };
    let mut kept = keep(&mut merged.allocation, &mut merged.earlier_allocation);
    for (key, planned) in allocation {
        let mut kept = kept.remove(&key).unwrap_or_default().into_iter();
        let dispatches = planned.into_iter().map(|planned| {
            bound(
                kept.next(),
                &planned,
                groups,
                allocation_sets,
                1,
                |arrays| {
                    device.create_bind_group(
                        "merged uniform allocation bind group",
                        &cache.get_bind_group_layout(&pipelines.allocation_layout),
                        &BindGroupEntries::sequential((
                            table(groups, &planned),
                            allocation_sets.as_entire_binding(),
                            BindingResource::BufferArray(&arrays[0]),
                            planned.output.as_entire_binding(),
                        )),
                    )
                },
            )
        });
        merged.allocation.insert(key, dispatches.collect());
    }
    let mut kept = keep(&mut merged.unpacking, &mut merged.earlier_unpacking);
    for (key, planned) in unpacking {
        let mut kept = kept.remove(&key).unwrap_or_default().into_iter();
        let dispatches = planned.into_iter().map(|planned| {
            bound(kept.next(), &planned, groups, unpacking_sets, 3, |arrays| {
                device.create_bind_group(
                    "merged bin unpacking bind group",
                    &cache.get_bind_group_layout(&pipelines.unpacking_layout),
                    &BindGroupEntries::sequential((
                        table(groups, &planned),
                        unpacking_sets.as_entire_binding(),
                        BindingResource::BufferArray(&arrays[0]),
                        planned.output.as_entire_binding(),
                        BindingResource::BufferArray(&arrays[1]),
                        BindingResource::BufferArray(&arrays[2]),
                    )),
                )
            })
        });
        merged.unpacking.insert(key, dispatches.collect());
    }
}

/// The part of the table that a dispatch reads.
fn table<'a>(groups: &'a Buffer, planned: &Planned) -> BindingResource<'a> {
    let entry = size_of::<UVec4>() as u64;
    BindingResource::Buffer(BufferBinding {
        buffer: groups,
        offset: planned.first_group as u64 * entry,
        size: NonZero::new(planned.workgroups as u64 * entry),
    })
}

/// Makes room for the dispatches of a new frame, and gives those of two frames ago.
fn keep(last: &mut Dispatches, earlier: &mut Dispatches) -> Dispatches {
    core::mem::replace(earlier, core::mem::take(last))
}

/// The dispatch kept from an earlier frame when it reads the same buffers, else a new one. `arrays` is how many buffers of each
/// batch set it reads: its bins, then its instances and the places of its bins.
fn bound(
    kept: Option<Dispatch>,
    planned: &Planned,
    groups: &Buffer,
    batch_sets: &Buffer,
    arrays: usize,
    create: impl FnOnce(&[Vec<BufferBinding>]) -> BindGroup,
) -> Dispatch {
    let mut buffers = vec![groups.id(), batch_sets.id(), planned.output.id()];
    for array in 0..arrays {
        buffers.extend(planned.jobs.iter().map(|job| own(job, array).id()));
    }
    if let Some(kept) = kept
        && kept.buffers == buffers
        && kept.first_group == planned.first_group
        && kept.workgroups == planned.workgroups
    {
        return kept;
    }
    let bindings: Vec<Vec<BufferBinding>> = (0..arrays)
        .map(|array| {
            let jobs = planned.jobs.iter();
            jobs.map(|job| own(job, array).as_entire_buffer_binding())
                .collect()
        })
        .collect();
    Dispatch {
        bind_group: create(&bindings),
        workgroups: planned.workgroups,
        buffers,
        first_group: planned.first_group,
    }
}

/// A buffer of a batch set, by the array it goes in.
fn own(job: &SceneUnpackingJob, array: usize) -> &Buffer {
    match array {
        0 => &job.bin_metadata_buffer,
        1 => &job.render_binned_mesh_instance_buffer,
        _ => &job.bin_index_to_bin_metadata_index_buffer,
    }
}

#[cfg(test)]
mod tests {
    use core::any::TypeId;

    use bevy_render::{sync_world::MainEntity, view::RetainedViewEntity};

    use super::*;

    /// The buffers of a frame are those of two frames ago, never those of the last.
    #[test]
    fn what_is_kept_comes_from_two_frames_ago() {
        let mut last = Dispatches::default();
        let mut earlier = Dispatches::default();
        let key = |view: u32| SceneUnpackingBuffersKey {
            phase: TypeId::of::<()>(),
            view: RetainedViewEntity::new(MainEntity::from(Entity::PLACEHOLDER), None, view),
        };
        let mut kept = Vec::new();
        for frame in 0..4 {
            let old = keep(&mut last, &mut earlier);
            kept.push(
                old.keys()
                    .map(|key| key.view.subview_index)
                    .collect::<Vec<_>>(),
            );
            last.insert(key(frame), Vec::new());
        }
        assert_eq!(kept, [vec![], vec![], vec![0], vec![1]]);
    }

    /// How many batch sets and workgroups each dispatch has.
    fn told(dispatches: &[Vec<Share>]) -> Vec<(usize, u32)> {
        let workgroups = |shares: &Vec<Share>| {
            shares
                .iter()
                .map(|share| share.workgroups.len() as u32)
                .sum()
        };
        dispatches
            .iter()
            .map(|shares| (shares.len(), workgroups(shares)))
            .collect()
    }

    #[test]
    fn small_sets_go_by_as_many_as_can_be_bound() {
        let sizes = core::iter::repeat_n(1, 2 * MOST_SETS + 3);
        let dispatches = cut(sizes, 65_535);
        assert_eq!(
            told(&dispatches),
            [(MOST_SETS, 512), (MOST_SETS, 512), (3, 3)]
        );
    }

    #[test]
    fn no_dispatch_is_larger_than_the_card_takes() {
        let dispatches = cut([40, 40, 40].into_iter(), 100);
        assert_eq!(told(&dispatches), [(3, 100), (1, 20)]);
        assert_eq!(dispatches[0][2].workgroups, 0..20);
        assert_eq!(dispatches[1][0].workgroups, 20..40);
    }

    #[test]
    fn a_set_larger_than_a_dispatch_is_whole_in_several() {
        let dispatches = cut([250].into_iter(), 100);
        let parts: Vec<_> = dispatches
            .iter()
            .flatten()
            .map(|share| share.workgroups.clone())
            .collect();
        assert_eq!(parts, [0..100, 100..200, 200..250]);
    }

    #[test]
    fn an_empty_set_takes_no_place() {
        assert!(cut([0, 0].into_iter(), 100).is_empty());
        let dispatches = cut([0, 5].into_iter(), 100);
        assert_eq!(
            dispatches,
            [vec![Share {
                set: 1,
                workgroups: 0..5
            }]]
        );
    }
}
