//! A compute shader that unpacks bins.
//!
//! This shader runs before mesh preprocessing in order to generate
//! `PreprocessWorkItem`s from cached bins. A single dispatch of this shader
//! corresponds to a single batch set, and one invocation of this shader
//! corresponds to one copy of a binned entity. Each shader invocation builds the work item
//! for its entity by copying over the mesh input uniform index and calculating
//! the position of the command in the indirect parameters buffer that will draw
//! that entity.

import bevy_render::occlusion_culling::mesh_preprocess_types::{BinMetadata, PreprocessWorkItem};

/// Information needed to unpack bins belonging to a single batch set.
struct BinUnpackingMetadata {
    /// The index of the first `PreprocessWorkItem` that this compute shader
    /// dispatch is to write to.
    base_output_work_item_index: u32,
    /// The index of the first GPU indirect parameters command for this batch
    /// set.
    base_indirect_parameters_index: u32,
    /// The number of copies that the `binned_mesh_instances` stand for.
    copy_count: u32,
    /// The number of binned mesh instances in the `binned_mesh_instances`
    /// array.
    binned_mesh_instance_count: u32,
    /// Padding.
    pad_b: array<vec4<u32>, 15>,
};

/// One mesh instance in a bin.
///
/// This corresponds to the CPU-side `GpuRenderBinnedMeshInstance` structure.
///
/// Note that this structure isn't sorted within the
/// `binned_mesh_instances` buffer. Instances from the same bin aren't
/// guaranteed to be adjacent to one another.
struct BinnedMeshInstance {
    /// The index of the `MeshInputUniform` corresponding to this mesh instance
    /// in the `MeshInputUniform` buffer.
    input_uniform_index: u32,
    /// The index of the bin that this mesh instance belongs to.
    bin_index: u32,
    /// How many copies it stands for. Their uniforms follow one another.
    copy_count: u32,
    /// How many copies the instances before it stand for.
    first_copy: u32,
};

/// Metadata for the entire batch set.
@group(0) @binding(0) var<uniform> bin_unpacking_metadata: BinUnpackingMetadata;

/// The input array of `BinnedMeshInstance`s.
///
/// Note that this array isn't sorted.
@group(0) @binding(1) var<storage> binned_mesh_instances: array<BinnedMeshInstance>;

/// The output list of `PreprocessWorkItem`s.
@group(0) @binding(2) var<storage, read_write> preprocess_work_items: array<PreprocessWorkItem>;

/// The bin metadata, which contains the index of the GPU indirect parameters for
/// this bin, relative to the start of the indirect parameters for this batch
/// set.
///
/// This is indexed by the bin metadata index below.
@group(0) @binding(3) var<storage> bin_metadata: array<BinMetadata>;

/// A mapping from the bin index to the metadata index within the `bin_metadata`
/// buffer.
@group(0) @binding(4) var<storage> bin_index_to_bin_metadata_index: array<u32>;

/// The instance that a copy belongs to: the last one that does not begin after it.
fn instance_of(copy: u32) -> u32 {
    let count = bin_unpacking_metadata.binned_mesh_instance_count;
    if (count == bin_unpacking_metadata.copy_count) {
        return copy;
    }
    var first = 0u;
    var end = count;
    while (end - first > 1u) {
        let middle = (first + end) / 2u;
        if (binned_mesh_instances[middle].first_copy <= copy) {
            first = middle;
        } else {
            end = middle;
        }
    }
    return first;
}

@compute
@workgroup_size(64)
fn main(@builtin(global_invocation_id) global_invocation_id: vec3<u32>) {
    // Figure out which copy of which instance we're looking at.
    let global_id = global_invocation_id.x;
    if (global_id >= bin_unpacking_metadata.copy_count) {
        return;
    }
    let instance = instance_of(global_id);

    // Unpack the `BinnedMeshInstance`.
    let input_uniform_index = binned_mesh_instances[instance].input_uniform_index
        + global_id - binned_mesh_instances[instance].first_copy;
    let bin_index = binned_mesh_instances[instance].bin_index;

    // Look up the indirect parameters index for this bin, relative to the first
    // indirect parameters offset for this batch set.
    let bin_metadata_index = bin_index_to_bin_metadata_index[bin_index];
    let indirect_parameters_offset = bin_metadata[bin_metadata_index].indirect_parameters_offset;

    // Determine the location we should write the work item to.
    let output_index = bin_unpacking_metadata.base_output_work_item_index + global_id;

    // Write out the resulting work item.
    preprocess_work_items[output_index].input_index = input_uniform_index;
    preprocess_work_items[output_index].output_or_indirect_parameters_index =
        bin_unpacking_metadata.base_indirect_parameters_index + indirect_parameters_offset;
}
