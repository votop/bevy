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
// Weight under which the probes in sight are too few to tell, and the hidden ones are asked too.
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

// What the probes around a place tell of its light: the sum of what each gives and of what it is worth, for those that
// see the place, then for all as if they did.
struct Told {
    seen: vec4<f32>,
    // In square roots: a bright one weighs less.
    hidden: vec4<f32>,
}

// Adds what one probe tells. `to_probe` goes from the surface to the probe, in spaces between probes, and `seen` is
// what the probe keeps in the opposite way, in the same. `nearness` is its share among the eight around.
fn hear_probe(told: ptr<function, Told>, light: vec3<f32>, nearness: f32, to_probe: vec3<f32>, normal: vec3<f32>, seen: vec2<f32>) {
    let away = max(length(to_probe), 0.0001);
    let facing = dot(to_probe / away, normal) * 0.5 + 0.5;
    let weight = nearness * (facing * facing + 0.05);
    var chance = 1.0;
    if away > seen.x {
        let spread = max(abs(seen.y - seen.x * seen.x), LEAST_SPREAD * LEAST_SPREAD);
        let past = away - seen.x;
        chance = spread / (spread + past * past);
    }
    (*told).seen += vec4(light, 1.0) * weight * chance * chance * chance;
    (*told).hidden += vec4(sqrt(max(light, vec3(0.0))), 1.0) * weight;
}

// The light of a place, and 1; 0 where every probe around is inside a wall.
//
// A probe behind a wall counts for nothing as long as another sees the place: outside, in the sun, light is hundreds of
// times that of a room, and a twentieth of it whitened the edges of the walls, then the whole room from bounce to
// bounce. In a corner that none sees, the nearest ones are still worth more than the next grid, whose probes may stand
// in the street.
fn told_light(told: Told) -> vec4<f32> {
    if told.hidden.a <= 0.0 {
        return vec4(0.0);
    }
    let root = told.hidden.rgb / told.hidden.a;
    let light = told.seen.rgb / max(told.seen.a, 0.0001);
    return vec4(mix(root * root, light, saturate(told.seen.a / LEAST_WEIGHT)), 1.0);
}
