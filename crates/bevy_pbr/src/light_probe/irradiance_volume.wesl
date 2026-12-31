import package::light_probe::{LightProbeQueryResult, light_probe_iterator_new, light_probe_iterator_next};
import package::light_probe::probe_sight::{
    SIGHTED_DEPTH, SIGHT_OFFSET, Told, hear_probe, sight_place, sight_texel, told_light,
};
import package::render::mesh_view_bindings::{
    irradiance_volumes,
    irradiance_volume,
    irradiance_volume_sampler,
    light_probes,
};
import package::render::clustered_forward::ClusterableObjectIndexRanges;
import package::render::mesh_view_types::LIGHT_PROBE_FLAG_HAS_SIGHT;

@if(LIGHTMAP) import package::render::mesh_view_types::LIGHT_PROBE_FLAG_AFFECTS_LIGHTMAPPED_MESH_DIFFUSE;

// See:
// https://advances.realtimerendering.com/s2006/Mitchell-ShadingInValvesSourceEngine.pdf
// Slide 28, "Ambient Cube Basis"
//
// Volumes may be nested, a fine one inside a coarse one: a fragment is lit by the finest that holds
// it, which gives way to the next over its falloff. The last component is the share of the
// light that the volumes give, under 1 where the fragment is near the edge of the last.
//
// `N` is the side the surface faces, which tells the probes that see it; `way` is where the light
// is asked from: the same for what is lit, another for what is mirrored.
@if(IRRADIANCE_VOLUMES_ARE_USABLE)
fn irradiance_volume_light(
    world_position: vec3<f32>,
    N: vec3<f32>,
    way: vec3<f32>,
    clusterable_object_index_ranges: ptr<function, ClusterableObjectIndexRanges>,
) -> vec4<f32> {
    var irradiance = vec3(0.0);
    var remaining = 1.0;
    // Share of the light that no volume holds the place of. `remaining` is more where a volume holds
    // it and none of its probes sees it: the next one is asked.
    var outside = 1.0;
    // How fine the last volume was: the next is the finest of the coarser ones.
    var last_fineness = 3.4e38;

    for (var step = 0u; step < MAX_NESTED_VOLUMES && remaining > LEAST_REMAINING; step++) {
        var iterator = light_probe_iterator_new(
            world_position,
            /*is_irradiance_volume=*/ true,
            clusterable_object_index_ranges,
        );
        var finest: LightProbeQueryResult;
        var fineness = 0.0;
        while (true) {
            let query_result = light_probe_iterator_next(&iterator);
            // If there was no irradiance volume found, we're done.
            if (query_result.texture_index < 0) {
                break;
            }
            // If we're lightmapped, and the irradiance volume contributes no diffuse
            // light, then bail out.
            @if(LIGHTMAP)
            if ((query_result.flags & LIGHT_PROBE_FLAG_AFFECTS_LIGHTMAPPED_MESH_DIFFUSE) == 0u) {
                continue;
            }
            let its_fineness = length(query_result.light_from_world[0].xyz);
            if (its_fineness < last_fineness && its_fineness > fineness) {
                fineness = its_fineness;
                finest = query_result;
            }
        }
        if (fineness == 0.0) {
            break;
        }
        last_fineness = fineness;
        let share = saturate(finest.weight) * remaining;
        outside *= 1.0 - saturate(finest.weight);
        if ((finest.flags & LIGHT_PROBE_FLAG_HAS_SIGHT) != 0u) {
            let seen = sample_sighted_volume(finest, world_position, N, way);
            irradiance += seen.rgb * share * seen.a;
            remaining -= share * seen.a;
        } else {
            irradiance += sample_irradiance_volume(finest, world_position, N, way) * share;
            remaining -= share;
        }
    }

    let told = 1.0 - remaining;
    let held = 1.0 - outside;
    return vec4(irradiance * held / max(told, 0.001), held);
}

// Share of the light under which the next volume is not asked: those before are taken for all of it.
const LEAST_REMAINING: f32 = 0.1;
// Volumes one inside the other that a fragment looks through, at most.
const MAX_NESTED_VOLUMES: u32 = 4u;
// How far off the surface a volume is read, in voxels: half of one keeps the light of the other side
// of a wall out.
const NORMAL_OFFSET: f32 = 0.5;

// Share of a place under which a probe is too far aside to be looked at.
const LEAST_NEARNESS: f32 = 0.01;

// The light of the eight probes around a place, those a wall hides from it left out, and how much they
// are to be believed: 0 where every one of them is inside a wall.
@if(IRRADIANCE_VOLUMES_ARE_USABLE)
fn sample_sighted_volume(volume: LightProbeQueryResult, world_position: vec3<f32>, N: vec3<f32>, way: vec3<f32>) -> vec4<f32> {
    @if(MULTIPLE_LIGHT_PROBES_IN_ARRAY)
    let irradiance_volume_texture = irradiance_volumes[volume.texture_index];
    @else
    let irradiance_volume_texture = irradiance_volume;

    let probes = textureDimensions(irradiance_volume_texture) / vec3(1u, 2u, SIGHTED_DEPTH);
    let unit_pos = (volume.light_from_world * vec4(world_position, 1.0f)).xyz;
    let place = (unit_pos + 0.5) * vec3<f32>(probes) - 0.5 + N * SIGHT_OFFSET;
    let first = clamp(floor(place), vec3(0.0), vec3<f32>(probes) - 2.0);
    let near = saturate(place - first);
    // Which half of each pair of sides is asked: the bottom one is the negative part.
    let sides = select(vec3(0u), vec3(probes.y), way < vec3(0.0));
    let shares_of_sides = way * way;

    let chance = fract(sin(vec2(dot(world_position, vec3(127.1, 311.7, 74.7)), dot(world_position, vec3(269.5, 183.3, 246.1)))) * 43758.5453);
    var told = Told(vec4(0.0), vec4(0.0));
    for (var corner = 0u; corner < 8u; corner++) {
        let step = vec3(corner & 1u, (corner >> 1u) & 1u, corner >> 2u);
        let shares = mix(1.0 - near, near, vec3<f32>(step));
        let nearness = shares.x * shares.y * shares.z;
        if (nearness < LEAST_NEARNESS) {
            continue;
        }
        let probe = vec3<u32>(first) + step;
        let x = textureLoad(irradiance_volume_texture, probe + vec3(0u, sides.x, 0u), 0);
        if (x.a < 0.0) {
            continue;
        }
        let y = textureLoad(irradiance_volume_texture, probe + vec3(0u, sides.y, probes.z), 0);
        let z = textureLoad(irradiance_volume_texture, probe + vec3(0u, sides.z, 2u * probes.z), 0);
        let to_probe = vec3<f32>(probe) - place;

        // One of the four directions around, by chance: from pixel to pixel it blends them.
        let square = vec2<u32>(sight_place(normalize(-to_probe + vec3(0.0, 0.00001, 0.0))) + chance);
        let seen = textureLoad(irradiance_volume_texture, sight_texel(probes, probe, square), 0).rg;

        let light = x.rgb * shares_of_sides.x + y.rgb * shares_of_sides.y + z.rgb * shares_of_sides.z;
        hear_probe(&told, light, nearness, to_probe, N, seen);
    }
    let light = told_light(told);
    return vec4(light.rgb * volume.intensity, light.a);
}

@if(IRRADIANCE_VOLUMES_ARE_USABLE)
fn sample_irradiance_volume(volume: LightProbeQueryResult, world_position: vec3<f32>, N: vec3<f32>, way: vec3<f32>) -> vec3<f32> {
    @if(MULTIPLE_LIGHT_PROBES_IN_ARRAY)
    let irradiance_volume_texture = irradiance_volumes[volume.texture_index];
    @else
    let irradiance_volume_texture = irradiance_volume;

    let atlas_resolution = vec3<f32>(textureDimensions(irradiance_volume_texture));
    let resolution = vec3<f32>(textureDimensions(irradiance_volume_texture) / vec3(1u, 2u, 3u));

    // Make sure to clamp to the edges to avoid texture bleed.
    let unit_pos = (volume.light_from_world * vec4(world_position, 1.0f)).xyz;
    let unit_normal = normalize((volume.light_from_world * vec4(N, 0.0f)).xyz * resolution);
    let stp = clamp((unit_pos + 0.5) * resolution + unit_normal * NORMAL_OFFSET, vec3(0.5f), resolution - vec3(0.5f));
    let uvw = stp / atlas_resolution;

    // The bottom half of each cube slice is the negative part, so choose it if applicable on each
    // slice.
    let neg_offset = select(vec3(0.0f), vec3(0.5f), way < vec3(0.0f));

    let uvw_x = uvw + vec3(0.0f, neg_offset.x, 0.0f);
    let uvw_y = uvw + vec3(0.0f, neg_offset.y, 1.0f / 3.0f);
    let uvw_z = uvw + vec3(0.0f, neg_offset.z, 2.0f / 3.0f);

    let rgb_x = textureSampleLevel(irradiance_volume_texture, irradiance_volume_sampler, uvw_x, 0.0).rgb;
    let rgb_y = textureSampleLevel(irradiance_volume_texture, irradiance_volume_sampler, uvw_y, 0.0).rgb;
    let rgb_z = textureSampleLevel(irradiance_volume_texture, irradiance_volume_sampler, uvw_z, 0.0).rgb;

    // Use Valve's formula to sample.
    let shares_of_sides = way * way;
    return (rgb_x * shares_of_sides.x + rgb_y * shares_of_sides.y + rgb_z * shares_of_sides.z) * volume.intensity;
}
