import bevy_render::utils::{octahedral_decode, octahedral_encode};

// What a probe of an irradiance volume sees around it: how far the first surface is, by direction.
//
// Between probes, light is a blend of the eight around a place. Those a wall hides from it must not
// count, or the light of a street comes through into the room behind. A volume that has a
// `IrradianceVolumeSight` keeps, after its six sides, the mean distance and the mean of its square
// in 64 directions for each probe; this says where, and what they are worth.
//
// See Majercik et al. 2019, "Dynamic Diffuse Global Illumination with Ray-Traced Irradiance Fields".

// Directions along each side of the square an octahedron unfolds to.
const SIGHT_SIDE: u32 = 8u;
// Depth of the picture of a volume, in times its probes along z: three pairs of sides, then the
// directions, two layers of probes in each slice.
const SIGHTED_DEPTH: u32 = 35u;
// How far off its surface a place is judged from, in shares of the space between probes.
const SIGHT_OFFSET: f32 = 0.22;
// Least spread of the distances, in the same shares, for a probe not to be hidden by its own noise.
const LEAST_SPREAD: f32 = 0.04;
// What is left of a probe that sees nothing of a place. In a corner that none sees, the nearest ones are still
// worth more than the next grid, whose probes may stand in the street: its light came out in white streaks along
// the edges of a room, or none at all did, and the corner was black.
const LEAST_CHANCE: f32 = 0.05;
// Weight under which the probes in sight are too few to tell: what they give fades out.
const LEAST_WEIGHT: f32 = 0.02;

fn sight_texel(probes: vec3<u32>, probe: vec3<u32>, direction: vec2<u32>) -> vec3<u32> {
    let slice = (direction.y * SIGHT_SIDE + direction.x) * (probes.z / 2u) + probe.z / 2u;
    return vec3(probe.x, probe.y + (probe.z & 1u) * probes.y, 3u * probes.z + slice);
}

// The way of the middle of a direction.
fn sight_way(direction: vec2<u32>) -> vec3<f32> {
    return octahedral_decode((vec2<f32>(direction) + 0.5) / f32(SIGHT_SIDE));
}

// Where a way falls on the square, in directions.
fn sight_place(way: vec3<f32>) -> vec2<f32> {
    return clamp(octahedral_encode(way) * f32(SIGHT_SIDE) - 0.5, vec2(0.0), vec2(f32(SIGHT_SIDE) - 1.0));
}

// How much a probe counts for a surface, but for how near it is. `to_probe` goes from the surface to the
// probe, in spaces between probes, and `seen` is what the probe keeps in the opposite way, in the same.
fn sight_weight(to_probe: vec3<f32>, normal: vec3<f32>, seen: vec2<f32>) -> f32 {
    let away = max(length(to_probe), 0.0001);
    let facing = dot(to_probe / away, normal) * 0.5 + 0.5;
    var weight = facing * facing + 0.05;
    if away > seen.x {
        let spread = max(abs(seen.y - seen.x * seen.x), LEAST_SPREAD * LEAST_SPREAD);
        let past = away - seen.x;
        let chance = spread / (spread + past * past);
        weight *= max(chance * chance * chance, LEAST_CHANCE);
    }
    return weight;
}
