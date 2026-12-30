//! The work of `allocate_uniforms.wesl` and of `unpack_bins.wesl` for many batch sets in one dispatch.
//!
//! Each batch set has buffers of its own, so it had a dispatch of its own, and each waited for the one before: they
//! write to the same buffer. A scene of many materials has a thousand of them. Here a workgroup looks up which batch
//! set it works for, and the buffers of all are bound as arrays.

import bevy_render::occlusion_culling::mesh_preprocess_types::{BinMetadata, IndirectParametersMetadata, PreprocessWorkItem};

enable wgpu_binding_array;

/// Batch sets whose buffers are bound at once.
const MOST_SETS: u32 = constants::MOST_SETS;

/// What a workgroup works for.
struct Group {
    /// The place of the metadata of its batch set.
    metadata: u32,
    /// The place of its buffers in the arrays.
    buffers: u32,
    /// The first bin or the first instance that it handles.
    first: u32,
    pad: u32,
};

struct Bins { bins: array<BinMetadata> };

@group(0) @binding(0) var<storage> groups: array<Group>;
@group(0) @binding(2) var<storage> bin_metadata: binding_array<Bins, MOST_SETS>;

@if(ALLOCATE) struct UniformAllocationMetadata {
    batch_set_index: u32,
    bin_count: u32,
    first_indirect_parameters_index: u32,
    first_output_mesh_uniform_index: u32,
    pad: array<vec4<f32>, 15u>,
};

@if(ALLOCATE) @group(0) @binding(1) var<storage> batch_sets: array<UniformAllocationMetadata>;
@if(ALLOCATE) @group(0) @binding(3) var<storage, read_write> indirect_parameters_metadata:
    array<IndirectParametersMetadata>;

@if(ALLOCATE) const BINS_AT_ONCE: u32 = 256u;
@if(ALLOCATE) var<workgroup> offsets: array<u32, 256>;

/// The place of the first `MeshUniform` of each bin of a batch set that has 256 bins at most: a sum of the counts of
/// those before it.
@if(ALLOCATE)
@compute @workgroup_size(256, 1, 1)
fn allocate(
    @builtin(local_invocation_index) bin: u32,
    @builtin(workgroup_id) workgroup: vec3<u32>,
) {
    let group = groups[workgroup.x];
    let told = &batch_sets[group.metadata];
    let is_here = bin < (*told).bin_count;

    if (bin == 0u) {
        offsets[0] = (*told).first_output_mesh_uniform_index;
    } else if (bin - 1u < (*told).bin_count) {
        offsets[bin] = bin_metadata[group.buffers].bins[bin - 1u].instance_count;
    } else {
        offsets[bin] = 0u;
    }
    workgroupBarrier();

    for (var reach = 1u; reach < BINS_AT_ONCE; reach *= 2u) {
        var term = 0u;
        if (bin >= reach) {
            term = offsets[bin - reach];
        }
        workgroupBarrier();
        offsets[bin] += term;
        workgroupBarrier();
    }

    if (is_here) {
        let at = (*told).first_indirect_parameters_index +
            bin_metadata[group.buffers].bins[bin].indirect_parameters_offset;
        indirect_parameters_metadata[at].base_output_index = offsets[bin];
        indirect_parameters_metadata[at].batch_set_index = (*told).batch_set_index;
        // Filled in by the passes that follow, which count from zero.
        indirect_parameters_metadata[at].mesh_index = 0u;
        indirect_parameters_metadata[at].early_instance_count = 0u;
        indirect_parameters_metadata[at].late_instance_count = 0u;
    }
}

@if(!ALLOCATE) struct BinUnpackingMetadata {
    base_output_work_item_index: u32,
    base_indirect_parameters_index: u32,
    binned_mesh_instance_count: u32,
    pad_a: u32,
    pad_b: array<vec4<u32>, 15>,
};
@if(!ALLOCATE) struct BinnedMeshInstance {
    input_uniform_index: u32,
    bin_index: u32,
};
@if(!ALLOCATE) struct Instances { instances: array<BinnedMeshInstance> };
@if(!ALLOCATE) struct Places { places: array<u32> };

@if(!ALLOCATE) @group(0) @binding(1) var<storage> batch_sets: array<BinUnpackingMetadata>;
@if(!ALLOCATE) @group(0) @binding(3) var<storage, read_write> preprocess_work_items: array<PreprocessWorkItem>;
@if(!ALLOCATE) @group(0) @binding(4) var<storage> binned_mesh_instances: binding_array<Instances, MOST_SETS>;
@if(!ALLOCATE) @group(0) @binding(5) var<storage> bin_index_to_bin_metadata_index: binding_array<Places, MOST_SETS>;

/// Writes the work item of each instance of a batch set.
@if(!ALLOCATE)
@compute @workgroup_size(64)
fn unpack(
    @builtin(local_invocation_index) local: u32,
    @builtin(workgroup_id) workgroup: vec3<u32>,
) {
    let group = groups[workgroup.x];
    let instance = group.first + local;
    let told = &batch_sets[group.metadata];
    if (instance >= (*told).binned_mesh_instance_count) {
        return;
    }
    let binned = binned_mesh_instances[group.buffers].instances[instance];
    let place = bin_index_to_bin_metadata_index[group.buffers].places[binned.bin_index];
    let offset = bin_metadata[group.buffers].bins[place].indirect_parameters_offset;
    let output = (*told).base_output_work_item_index + instance;
    preprocess_work_items[output].input_index = binned.input_uniform_index;
    preprocess_work_items[output].output_or_indirect_parameters_index =
        (*told).base_indirect_parameters_index + offset;
}
