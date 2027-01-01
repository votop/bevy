//! Draws one mesh at many places with a single entity, with [`MeshPlaces`].
//!
//! Press `Space` to draw the same thing with an entity for each place: the picture stays the same. Press `L` to lift one
//! stone: it alone is sent again.
//!
//! `--capture <folder>` writes a picture of each way, and the time of a frame, without a window.

use std::{path::PathBuf, sync::Arc};

use bevy::{
    app::ScheduleRunnerPlugin,
    camera::{visibility::NoCpuCulling, RenderTarget},
    core_pipeline::prepass::{DeferredPrepass, DepthPrepass, MotionVectorPrepass},
    math::Affine3A,
    mesh::MeshPlaces,
    pbr::DefaultOpaqueRendererMethod,
    prelude::*,
    render::{
        occlusion_culling::OcclusionCulling,
        render_resource::TextureFormat,
        view::screenshot::{save_to_disk, Screenshot},
    },
    window::ExitCondition,
    winit::WinitPlugin,
};

/// Stones along each side of the field.
const SIDE: i32 = 160;
/// Frames that the pipelines are given, then those that are timed.
const LIFTED_AFTER: u32 = 100;
const SETTLED_AFTER: u32 = 120;
const TIMED: u32 = 200;

#[derive(Component)]
struct Stones;

/// The number of a stone that is an entity of its own, among those of its kind.
#[derive(Component)]
struct Number(usize);

/// The stone of each kind that is lifted, and how high.
const LIFTED: usize = 4_214;
const HEIGHT: f32 = 4.0;

/// How the stones are drawn.
#[derive(Resource, Clone, Copy, PartialEq, Debug)]
enum Way {
    Places,
    Entities,
}

#[derive(Resource)]
struct Capture {
    folder: PathBuf,
    target: Handle<Image>,
    frames: u32,
    began: f64,
}

fn main() -> AppExit {
    let mut arguments = std::env::args().skip(1);
    let folder = arguments
        .next()
        .filter(|argument| argument == "--capture")
        .and_then(|_| arguments.next());
    let is_occluding = arguments
        .next()
        .is_some_and(|argument| argument == "--occlusion");

    let mut app = App::new();
    match &folder {
        Some(_) => app
            .add_plugins(
                DefaultPlugins
                    .set(WindowPlugin {
                        primary_window: None,
                        exit_condition: ExitCondition::DontExit,
                        ..default()
                    })
                    .disable::<WinitPlugin>(),
            )
            .add_plugins(ScheduleRunnerPlugin::run_loop(default())),
        None => app.add_plugins(DefaultPlugins),
    };
    app.insert_resource(Way::Places)
        .insert_resource(IsOccluding(is_occluding))
        .insert_resource(DefaultOpaqueRendererMethod::deferred())
        .add_systems(Startup, (setup, place_stones).chain())
        .add_systems(
            Update,
            (switch, place_stones.run_if(resource_changed::<Way>)).chain(),
        )
        .add_systems(Update, lift_with_a_key);
    if let Some(folder) = folder {
        let target =
            app.world_mut()
                .resource_mut::<Assets<Image>>()
                .add(Image::new_target_texture(
                    1280,
                    720,
                    TextureFormat::Rgba8UnormSrgb,
                    None,
                ));
        app.insert_resource(Capture {
            folder: folder.into(),
            target,
            frames: 0,
            began: 0.0,
        })
        .add_systems(Update, capture.after(place_stones));
    }
    app.run()
}

#[derive(Resource)]
struct IsOccluding(bool);

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    capture: Option<Res<Capture>>,
    is_occluding: Res<IsOccluding>,
) {
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(400.0, 400.0))),
        MeshMaterial3d(materials.add(Color::srgb(0.3, 0.4, 0.2))),
    ));
    // A wall, for the stones behind it to be hidden.
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(60.0, 12.0, 1.0))),
        MeshMaterial3d(materials.add(Color::srgb(0.6, 0.55, 0.5))),
        Transform::from_xyz(-20.0, 6.0, 20.0),
    ));
    commands.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_rotation(Quat::from_euler(EulerRot::YXZ, 0.7, -0.6, 0.0)),
    ));
    let mut camera = commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(0.0, 9.0, 70.0).looking_at(Vec3::new(0.0, 2.0, 0.0), Vec3::Y),
        Msaa::Off,
        DepthPrepass,
        MotionVectorPrepass,
        DeferredPrepass,
    ));
    if is_occluding.0 {
        camera.insert(OcclusionCulling);
    }
    if let Some(capture) = capture {
        camera.insert(RenderTarget::Image(capture.target.clone().into()));
    }
}

/// Where the stones stand: turned, of several sizes, and some of them mirrored.
fn places(kind: i32) -> impl Iterator<Item = Transform> {
    (0..SIDE * SIDE).filter(move |at| at % 3 == kind).map(|at| {
        let (x, z) = ((at % SIDE - SIDE / 2) as f32, (at / SIDE - SIDE / 2) as f32);
        let scale = 0.35 + 0.25 * (at as f32 * 1.7).sin();
        let mirrored = if at % 5 == 0 { -1.0 } else { 1.0 };
        Transform::from_xyz(x, scale * 0.5, z)
            .with_rotation(Quat::from_rotation_y(at as f32))
            .with_scale(Vec3::new(scale * mirrored, scale * 2.0, scale))
    })
}

fn place_stones(
    mut commands: Commands,
    way: Res<Way>,
    stones: Query<Entity, With<Stones>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    stones
        .iter()
        .for_each(|stone| commands.entity(stone).despawn());
    let kinds = [
        meshes.add(Cuboid::default()),
        meshes.add(Sphere::new(0.5)),
        meshes.add(Cylinder::new(0.5, 1.0)),
    ];
    for (kind, mesh) in (0..).zip(kinds) {
        let material = materials.add(Color::hsl(kind as f32 * 120.0, 0.5, 0.6));
        let look = (Stones, Mesh3d(mesh), MeshMaterial3d(material));
        match *way {
            Way::Places => {
                let places: Arc<[Affine3A]> =
                    places(kind).map(|place| place.compute_affine()).collect();
                commands.spawn((look, MeshPlaces(places)));
            }
            Way::Entities => commands.spawn_batch(
                places(kind)
                    .enumerate()
                    .map(|(at, place)| (look.clone(), place, NoCpuCulling, Number(at)))
                    .collect::<Vec<_>>(),
            ),
        }
    }
}

fn lift_with_a_key(mut commands: Commands, keys: Option<Res<ButtonInput<KeyCode>>>) {
    if keys.is_some_and(|keys| keys.just_pressed(KeyCode::KeyL)) {
        commands.run_system_cached(lift_one);
    }
}

fn lift_one(
    mut lists: Query<&mut MeshPlaces>,
    mut stones: Query<(&Number, &mut Transform), With<Stones>>,
) {
    for mut places in &mut lists {
        let mut lifted = places.to_vec();
        lifted[LIFTED].translation.y += HEIGHT;
        places.0 = lifted.into();
    }
    for (number, mut place) in &mut stones {
        if number.0 == LIFTED {
            place.translation.y += HEIGHT;
        }
    }
}

fn switch(keys: Option<Res<ButtonInput<KeyCode>>>, mut way: ResMut<Way>) {
    if keys.is_some_and(|keys| keys.just_pressed(KeyCode::Space)) {
        *way = other(*way);
    }
}

fn other(way: Way) -> Way {
    match way {
        Way::Places => Way::Entities,
        Way::Entities => Way::Places,
    }
}

fn capture(
    mut commands: Commands,
    mut capture: ResMut<Capture>,
    mut way: ResMut<Way>,
    time: Res<Time<Real>>,
    mut exit: MessageWriter<AppExit>,
) {
    capture.frames += 1;
    let now = time.elapsed_secs_f64();
    match capture.frames {
        LIFTED_AFTER => {
            commands.run_system_cached(lift_one);
        }
        SETTLED_AFTER => capture.began = now,
        frames if frames == SETTLED_AFTER + TIMED => {
            let took = 1_000.0 * (now - capture.began) / f64::from(TIMED);
            info!("{way:?}: {took:.2} ms a frame");
            let file = capture.folder.join(format!("{way:?}.png"));
            commands
                .spawn(Screenshot::image(capture.target.clone()))
                .observe(save_to_disk(file));
        }
        frames if frames == SETTLED_AFTER + TIMED + 30 => {
            if *way == Way::Entities {
                exit.write(AppExit::Success);
            }
            *way = Way::Entities;
            capture.frames = 0;
        }
        _ => {}
    }
}
