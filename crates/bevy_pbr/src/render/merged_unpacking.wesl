//! The work of `allocate_uniforms.wesl` and of `unpack_bins.wesl` for all the batch sets of a view and a phase in one
//! dispatch.
//!
//! A scene of many materials has hundreds of batch sets a view. With a dispatch for each, every one needed a bind group
//! of its own, and waited for the one before: they write to the same buffer. Their data is already in shared buffers, so
//! here a workgroup looks up which batch set it works for, and where the data of this one begins.

import bevy_render::occlusion_culling::mesh_preprocess_types::{IndirectParametersMetadata, PreprocessWorkItem};

/// Where a batch set is in the buffers that all of them share.
struct BatchSet {
    /// Its place in the metadata of the uniform allocation.
    allocation: u32,
    /// Its place in the metadata of the bin unpacking.
    unpacking: u32,
    /// The word where its bins begin.
    first_bin_word: u32,
    /// Its first instance.
    first_instance: u32,
    /// The word where the places of its bins begin.
    first_place: u32,
};

/// What a workgroup works for.
struct Group {
    batch_set: u32,
    /// The first bin or the first copy that it handles.
    first: u32,
};

@group(0) @binding(0) var<storage> groups: array<Group>;
@group(0) @binding(1) var<storage> batch_sets: array<BatchSet>;
/// `BinMetadata`s. A batch set begins where a buffer may be bound, which is not always a whole number of them.
@group(0) @binding(3) var<storage> bin_words: array<u32>;

const WORDS_A_BIN: u32 = 3u;

fn bin_indirect_parameters_offset(batch_set: u32, bin: u32) -> u32 {
    return bin_words[batch_sets[batch_set].first_bin_word + bin * WORDS_A_BIN];
}

fn bin_instance_count(batch_set: u32, bin: u32) -> u32 {
    return bin_words[batch_sets[batch_set].first_bin_word + bin * WORDS_A_BIN + 2u];
}

@if(ALLOCATE) struct UniformAllocationMetadata {
    batch_set_index: u32,
    bin_count: u32,
    first_indirect_parameters_index: u32,
    first_output_mesh_uniform_index: u32,
    pad: array<vec4<f32>, 15u>,
};

@if(ALLOCATE) @group(0) @binding(2) var<storage> metadata: array<UniformAllocationMetadata>;
@if(ALLOCATE) @group(0) @binding(4) var<storage, read_write> indirect_parameters_metadata:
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
    let batch_set = groups[workgroup.x].batch_set;
    let told = &metadata[batch_sets[batch_set].allocation];

    if (bin == 0u) {
        offsets[0] = (*told).first_output_mesh_uniform_index;
    } else if (bin - 1u < (*told).bin_count) {
        offsets[bin] = bin_instance_count(batch_set, bin - 1u);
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

    if (bin < (*told).bin_count) {
        let at = (*told).first_indirect_parameters_index + bin_indirect_parameters_offset(batch_set, bin);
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
    copy_count: u32,
    binned_mesh_instance_count: u32,
    pad_b: array<vec4<u32>, 15>,
};
@if(!ALLOCATE) struct BinnedMeshInstance {
    input_uniform_index: u32,
    bin_index: u32,
    copy_count: u32,
    first_copy: u32,
};

@if(!ALLOCATE) @group(0) @binding(2) var<storage> metadata: array<BinUnpackingMetadata>;
@if(!ALLOCATE) @group(0) @binding(4) var<storage, read_write> preprocess_work_items: array<PreprocessWorkItem>;
@if(!ALLOCATE) @group(0) @binding(5) var<storage> binned_mesh_instances: array<BinnedMeshInstance>;
@if(!ALLOCATE) @group(0) @binding(6) var<storage> bin_index_to_bin_metadata_index: array<u32>;

/// The instance of a batch set that a copy belongs to, as in `unpack_bins.wesl`.
@if(!ALLOCATE)
fn instance_of(copy: u32, first_instance: u32, count: u32, copies: u32) -> u32 {
    if (count == copies) {
        return first_instance + copy;
    }
    var first = 0u;
    var end = count;
    while (end - first > 1u) {
        let middle = (first + end) / 2u;
        if (binned_mesh_instances[first_instance + middle].first_copy <= copy) {
            first = middle;
        } else {
            end = middle;
        }
    }
    return first_instance + first;
}

/// Writes the work item of each copy that the instances of a batch set stand for.
@if(!ALLOCATE)
@compute @workgroup_size(64)
fn unpack(
    @builtin(local_invocation_index) local: u32,
    @builtin(workgroup_id) workgroup: vec3<u32>,
) {
    let group = groups[workgroup.x];
    let batch_set = batch_sets[group.batch_set];
    let copy = group.first + local;
    let told = &metadata[batch_set.unpacking];
    if (copy >= (*told).copy_count) {
        return;
    }
    let binned = binned_mesh_instances[instance_of(
        copy, batch_set.first_instance, (*told).binned_mesh_instance_count, (*told).copy_count
    )];
    let bin = bin_index_to_bin_metadata_index[batch_set.first_place + binned.bin_index];
    let output = (*told).base_output_work_item_index + copy;
    preprocess_work_items[output].input_index = binned.input_uniform_index + copy - binned.first_copy;
    preprocess_work_items[output].output_or_indirect_parameters_index =
        (*told).base_indirect_parameters_index + bin_indirect_parameters_offset(group.batch_set, bin);
}
