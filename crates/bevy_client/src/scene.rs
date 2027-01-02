//! 1st-person / 3rd-person / 3D Replay `Camera3d`, dojo floor plane, distance rings
//! (`0.5m` grapple, `1.0m` close combat, `1.5m` melee, `4.0m` escape), 3D gizmos,
//! and real-time / replay `SimulationWorld` -> ECS transform & pose synchronization.

use std::collections::HashSet;
use std::f32::consts::{FRAC_PI_2, TAU};

use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::math::Isometry3d;
use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use game_core::combat::{
    find_exit_blocking_enemy, CLOSE_COMBAT_RANGE_M, ESCAPE_DISTANCE_M, GRAPPLE_RANGE_M,
    MELEE_RANGE_M,
};
use game_core::fov::FOV_HALF_ANGLE_DEG;
use game_core::state::{Enemy, EnemyProfile, EnemyWeapon, EntityId, ImpactPhysics, Vec2 as SimVec2};
use game_core::terrain::{ExitKind, ExitZone, ObstacleKind, ObstacleRect, TerrainMap, TerrainPreset};

use crate::coords::{
    facing_quat_from_sim, first_person_camera_transform, forward_dir_from_look_deg,
    look_quat_from_angle_deg, replay_free_camera_transform, replay_orbit_camera_transform,
    replay_topdown_camera_transform, sim_to_world_3d, third_person_camera_transform,
    vertical_fov_from_horizontal_deg, DEFAULT_ASPECT_RATIO, PLAYER_HORIZONTAL_FOV_DEG,
};
use crate::model::{
    apply_action_reaction_physics, apply_idle_combat_rhythm, apply_locomotion_gait,
    build_lofted_prism, collapse_pose_for_progress, enemy_hand_shape_for_profile_state_label,
    enemy_pose_for_profile_action_phase, getup_pose_for_progress,
    player_hand_shape_for_state_label, player_pose_for_state_label,
    player_state_color_from_label, pose_and_style_for_enemy_profile_state,
    pose_and_style_for_profile_state_label, pose_and_style_for_state_label,
    pose_for_action_phase, spawn_enemy_humanoid, spawn_player_humanoid, EnemyAnkleJoint,
    EnemyArmJoint, EnemyElbowJoint, EnemyHandVisual, EnemyHeadJoint, EnemyHipJoint,
    EnemyKneeJoint, EnemyPosePivot, EnemyTargetHighlight, EnemyTorsoJoint, EnemyVisualRoot,
    EnemyVisualSpec, EnemyWeaponVisual, HumanoidMeshAssets, PlayerAnkleJoint, PlayerArmJoint,
    PlayerElbowJoint, PlayerHandVisual, PlayerHeadJoint, PlayerHipJoint, PlayerKneeJoint,
    PlayerPosePivot, PlayerTorsoJoint, PlayerVisualRoot,
};
use crate::state::{
    find_replay_exit_blocking_enemy, ClientState, HudSnapshot, LiveCameraMode, ReplayCameraMode,
    UiLocale,
};

/// Marker for the primary 3D scene camera (`Camera3d`).
#[derive(Component, Debug, Clone, Copy)]
pub struct MainSceneCamera;

/// Anchor entity centered at the player's ground coordinate carrying 3D distance ring meshes.
#[derive(Component, Debug, Clone, Copy)]
pub struct RangeRingAnchor;

/// Root entity owning all spawned 3D visuals for the active [`TerrainMap`]
/// (floor slab, perimeter landmarks, obstacles, exit structures, and exit tactical highlights).
#[derive(Component, Debug, Clone, Copy)]
pub struct TerrainVisualRoot {
    pub preset: TerrainPreset,
}

/// Marker on each spawned 3D obstacle group (`Wall`, `Furniture`, `Pillar`) mapped from `TerrainMap.obstacles`.
#[derive(Component, Debug, Clone, Copy)]
pub struct TerrainObstacleVisual {
    pub obstacle_id: u32,
    pub kind: ObstacleKind,
}

/// Marker on each spawned 3D physical exit structure (`Door`, `StreetEnd`) mapped from `TerrainMap.exits`.
#[derive(Component, Debug, Clone, Copy)]
pub struct TerrainExitVisual {
    pub exit_id: u32,
    pub kind: ExitKind,
}

/// Visual highlight state of an exit zone's floor marker and overhead beacon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExitHighlightState {
    /// Physical doorway / open alley end is visible in 3D, but tactical neon highlights remain off.
    Undiscovered,
    /// Exit has been spotted and the path is clear (emerald escape signal).
    DiscoveredClear,
    /// Exit has been spotted, but an active enemy is obstructing the escape corridor (orange-red warning).
    DiscoveredBlocked,
}

/// Dynamic highlight material handle attached to each exit's tactical floor zone or beacon.
#[derive(Component, Debug, Clone)]
pub struct TerrainExitHighlight {
    pub exit_id: u32,
    pub material: Handle<StandardMaterial>,
    pub is_beacon: bool,
    pub state: ExitHighlightState,
}

/// Structural layout signature of a [`TerrainMap`] (ignoring mutable `exit.discovered` flags)
/// so static 3D geometry is respawned only when the terrain layout itself changes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TerrainLayoutSignature {
    pub preset: TerrainPreset,
    pub bounds_mm: [i32; 4],
    pub obstacles: Vec<(u32, u8, [i32; 5])>,
    pub exits: Vec<(u32, u8, [i32; 4])>,
}

impl TerrainLayoutSignature {
    pub fn from_terrain(terrain: &TerrainMap) -> Self {
        let q = |v: f32| (v * 1000.0).round() as i32;
        let obstacles = terrain
            .obstacles
            .iter()
            .map(|o| {
                let kind_code = match o.kind {
                    ObstacleKind::Wall => 0,
                    ObstacleKind::Furniture => 1,
                    ObstacleKind::Pillar => 2,
                };
                (
                    o.id,
                    kind_code,
                    [q(o.min.x), q(o.min.y), q(o.max.x), q(o.max.y), q(o.height_m)],
                )
            })
            .collect();
        let exits = terrain
            .exits
            .iter()
            .map(|e| {
                let kind_code = match e.kind {
                    ExitKind::Door => 0,
                    ExitKind::StreetEnd => 1,
                };
                (
                    e.id,
                    kind_code,
                    [
                        q(e.center.x),
                        q(e.center.y),
                        q(e.half_extents.x),
                        q(e.half_extents.y),
                    ],
                )
            })
            .collect();
        Self {
            preset: terrain.preset,
            bounds_mm: [
                q(terrain.bounds_min.x),
                q(terrain.bounds_min.y),
                q(terrain.bounds_max.x),
                q(terrain.bounds_max.y),
            ],
            obstacles,
            exits,
        }
    }
}

/// Resource tracking which [`TerrainLayoutSignature`] is currently spawned in the 3D scene.
#[derive(Resource, Default, Debug, Clone)]
pub struct ActiveTerrainScene {
    pub signature: Option<TerrainLayoutSignature>,
}

/// Builds an angular VF1-style flat-shaded cuboid mesh using
/// `Mesh::duplicate_vertices()` and `Mesh::compute_flat_normals()`.
pub fn build_flat_shaded_cuboid(width_x: f32, height_y: f32, depth_z: f32) -> Mesh {
    let mut mesh = Cuboid::new(width_x.max(0.01), height_y.max(0.01), depth_z.max(0.01))
        .mesh()
        .build();
    mesh.duplicate_vertices();
    mesh.compute_flat_normals();
    mesh
}

/// Returns `(base_color, emissive)` for an exit highlight mesh given its discovery/blocking state.
pub fn exit_highlight_colors(
    state: ExitHighlightState,
    is_beacon: bool,
) -> (Color, bevy::color::LinearRgba) {
    match (state, is_beacon) {
        (ExitHighlightState::Undiscovered, false) => (
            Color::srgba(0.28, 0.32, 0.38, 0.14),
            bevy::color::LinearRgba::BLACK,
        ),
        (ExitHighlightState::Undiscovered, true) => (
            Color::srgb(0.26, 0.30, 0.36),
            bevy::color::LinearRgba::BLACK,
        ),
        (ExitHighlightState::DiscoveredClear, false) => (
            Color::srgba(0.14, 0.94, 0.54, 0.56),
            bevy::color::LinearRgba::rgb(0.10, 0.85, 0.42),
        ),
        (ExitHighlightState::DiscoveredClear, true) => (
            Color::srgb(0.20, 1.0, 0.60),
            bevy::color::LinearRgba::rgb(0.26, 1.70, 0.72),
        ),
        (ExitHighlightState::DiscoveredBlocked, false) => (
            Color::srgba(0.98, 0.34, 0.14, 0.62),
            bevy::color::LinearRgba::rgb(0.96, 0.24, 0.06),
        ),
        (ExitHighlightState::DiscoveredBlocked, true) => (
            Color::srgb(1.0, 0.38, 0.16),
            bevy::color::LinearRgba::rgb(1.90, 0.44, 0.10),
        ),
    }
}

/// Computes the current [`ExitHighlightState`] for `exit_id` from either a [`ReplayFrame`]
/// or the live [`SimulationWorld`].
pub fn compute_exit_highlight_state(
    exit_id: u32,
    terrain: &TerrainMap,
    replay_frame: Option<&game_core::replay::ReplayFrame>,
    world: &game_core::SimulationWorld,
) -> ExitHighlightState {
    let (discovered, blocked) = if let Some(frame) = replay_frame {
        let disc = frame.discovered_exit_ids.contains(&exit_id);
        let blk = disc
            && terrain
                .exit_by_id(exit_id)
                .and_then(|ex| find_replay_exit_blocking_enemy(frame, ex, terrain))
                .is_some();
        (disc, blk)
    } else {
        let disc = terrain
            .exit_by_id(exit_id)
            .map(|e| e.discovered)
            .unwrap_or(false);
        let blk = disc
            && terrain
                .exit_by_id(exit_id)
                .and_then(|ex| find_exit_blocking_enemy(world.player.pos, &world.enemies, ex, terrain))
                .is_some();
        (disc, blk)
    };

    if !discovered {
        ExitHighlightState::Undiscovered
    } else if blocked {
        ExitHighlightState::DiscoveredBlocked
    } else {
        ExitHighlightState::DiscoveredClear
    }
}

/// Spawns all VF1 flat-shaded 3D geometry for `terrain` under a single [`TerrainVisualRoot`].
pub fn spawn_terrain_visuals(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    terrain: &TerrainMap,
) -> Entity {
    spawn_terrain_visuals_with_states(commands, meshes, materials, terrain, &|exit| {
        if exit.discovered {
            ExitHighlightState::DiscoveredClear
        } else {
            ExitHighlightState::Undiscovered
        }
    })
}

fn spawn_terrain_visuals_with_states(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    terrain: &TerrainMap,
    resolve_state: &dyn Fn(&ExitZone) -> ExitHighlightState,
) -> Entity {
    let span_x = (terrain.bounds_max.x - terrain.bounds_min.x).max(1.0);
    let span_z = (terrain.bounds_max.y - terrain.bounds_min.y).max(1.0);
    let center_sim = SimVec2::new(
        (terrain.bounds_min.x + terrain.bounds_max.x) * 0.5,
        (terrain.bounds_min.y + terrain.bounds_max.y) * 0.5,
    );
    let floor_center = sim_to_world_3d(center_sim, -0.02);

    let (floor_color, floor_roughness, floor_pad) = match terrain.preset {
        TerrainPreset::OpenField => (Color::srgb(0.16, 0.19, 0.23), 0.82, 1.0),
        TerrainPreset::RoomWithDoor => (Color::srgb(0.28, 0.24, 0.20), 0.76, 0.0),
        TerrainPreset::AlleyDeadEnd => (Color::srgb(0.16, 0.17, 0.19), 0.90, 0.0),
    };

    let floor_mesh = meshes.add(build_flat_shaded_cuboid(
        span_x + floor_pad,
        0.04,
        span_z + floor_pad,
    ));
    let floor_mat = materials.add(StandardMaterial {
        base_color: floor_color,
        perceptual_roughness: floor_roughness,
        ..default()
    });

    commands
        .spawn((
            TerrainVisualRoot {
                preset: terrain.preset,
            },
            Transform::default(),
            Visibility::Visible,
        ))
        .with_children(|root| {
            // Playable terrain floor slab
            root.spawn((
                Mesh3d(floor_mesh),
                MeshMaterial3d(floor_mat),
                Transform::from_translation(floor_center),
            ));

            // Preset-specific floor trim / open-field perimeter landmarks / fill lights
            match terrain.preset {
                TerrainPreset::OpenField => {
                    let pillar_mesh = meshes.add(build_lofted_prism(
                        8,
                        &[
                            (0.0, 0.15, 0.15, 0.0),
                            (0.18, 0.12, 0.12, 0.0),
                            (2.65, 0.12, 0.12, 0.0),
                            (2.80, 0.15, 0.15, 0.0),
                        ],
                        0.0,
                    ));
                    let pillar_mat = materials.add(StandardMaterial {
                        base_color: Color::srgb(0.24, 0.28, 0.34),
                        perceptual_roughness: 0.65,
                        ..default()
                    });
                    let cap_mesh = meshes.add(build_lofted_prism(
                        8,
                        &[
                            (-0.12, 0.10, 0.10, 0.0),
                            (0.0, 0.16, 0.16, 0.0),
                            (0.12, 0.10, 0.10, 0.0),
                        ],
                        0.0,
                    ));
                    let pillar_radius = (span_x.max(span_z) * 0.5) + 0.7;
                    for i in 0..8 {
                        let angle = (i as f32) * TAU / 8.0;
                        let px = center_sim.x + angle.cos() * pillar_radius;
                        let pz = -center_sim.y + angle.sin() * pillar_radius;
                        let cap_color = match i {
                            0 => Color::srgb(0.25, 0.85, 0.55), // +X Front reference
                            4 => Color::srgb(0.92, 0.32, 0.32), // -X Rear reference
                            _ => Color::srgb(0.38, 0.52, 0.72),
                        };
                        let cap_mat = materials.add(StandardMaterial {
                            base_color: cap_color,
                            emissive: cap_color.to_linear() * 0.25,
                            ..default()
                        });
                        root.spawn((
                            Mesh3d(pillar_mesh.clone()),
                            MeshMaterial3d(pillar_mat.clone()),
                            Transform::from_xyz(px, 0.0, pz),
                        ));
                        root.spawn((
                            Mesh3d(cap_mesh.clone()),
                            MeshMaterial3d(cap_mat),
                            Transform::from_xyz(px, 2.92, pz),
                        ));
                    }
                }
                TerrainPreset::RoomWithDoor => {
                    // Overhead warm interior room fill light so flat-shaded walls & furniture read clearly
                    root.spawn((
                        PointLight {
                            color: Color::srgb(1.0, 0.96, 0.88),
                            intensity: 320_000.0,
                            range: 18.0,
                            shadows_enabled: false,
                            ..default()
                        },
                        Transform::from_translation(sim_to_world_3d(center_sim, 3.6)),
                    ));
                    // Subtle low-poly interior floor planks / center carpet mat for spatial reading
                    let rug_mesh = meshes.add(build_flat_shaded_cuboid(
                        (span_x * 0.48).max(2.0),
                        0.012,
                        (span_z * 0.44).max(1.8),
                    ));
                    let rug_mat = materials.add(StandardMaterial {
                        base_color: Color::srgb(0.22, 0.26, 0.32),
                        perceptual_roughness: 0.90,
                        ..default()
                    });
                    root.spawn((
                        Mesh3d(rug_mesh),
                        MeshMaterial3d(rug_mat),
                        Transform::from_translation(sim_to_world_3d(center_sim, 0.006)),
                    ));
                }
                TerrainPreset::AlleyDeadEnd => {
                    // Overhead urban alley streetlamps distributed proportionally along terrain X span
                    for frac in [0.27_f32, 0.62, 0.93] {
                        let x_sim = terrain.bounds_min.x + span_x * frac;
                        root.spawn((
                            PointLight {
                                color: if frac > 0.80 {
                                    Color::srgb(0.92, 0.97, 1.0)
                                } else {
                                    Color::srgb(1.0, 0.88, 0.72)
                                },
                                intensity: 260_000.0,
                                range: 16.0,
                                shadows_enabled: false,
                                ..default()
                            },
                            Transform::from_translation(sim_to_world_3d(
                                SimVec2::new(x_sim, center_sim.y),
                                3.4,
                            )),
                        ));
                    }
                    // Concrete side curbs + center alley drainage seam
                    let curb_mesh = meshes.add(build_flat_shaded_cuboid(span_x, 0.05, 0.22));
                    let curb_mat = materials.add(StandardMaterial {
                        base_color: Color::srgb(0.34, 0.35, 0.37),
                        perceptual_roughness: 0.85,
                        ..default()
                    });
                    for side in [-1.0_f32, 1.0_f32] {
                        let y_sim = if side > 0.0 {
                            terrain.bounds_max.y - 0.36
                        } else {
                            terrain.bounds_min.y + 0.36
                        };
                        root.spawn((
                            Mesh3d(curb_mesh.clone()),
                            MeshMaterial3d(curb_mat.clone()),
                            Transform::from_translation(sim_to_world_3d(
                                SimVec2::new(center_sim.x, y_sim),
                                0.025,
                            )),
                        ));
                    }
                    let seam_mesh = meshes.add(build_flat_shaded_cuboid(span_x - 0.8, 0.01, 0.08));
                    let seam_mat = materials.add(StandardMaterial {
                        base_color: Color::srgb(0.24, 0.25, 0.28),
                        perceptual_roughness: 0.92,
                        ..default()
                    });
                    root.spawn((
                        Mesh3d(seam_mesh),
                        MeshMaterial3d(seam_mat),
                        Transform::from_translation(sim_to_world_3d(center_sim, 0.005)),
                    ));
                }
            }

            // Static terrain obstacles driven directly by TerrainMap.obstacles
            for obs in &terrain.obstacles {
                spawn_obstacle_visual(root, meshes, materials, obs, terrain.preset);
            }

            // Spatial exit structures and dynamic highlights driven directly by TerrainMap.exits
            for exit in &terrain.exits {
                let initial_state = resolve_state(exit);
                spawn_exit_visual(root, meshes, materials, exit, terrain, initial_state);
            }
        })
        .id()
}

fn spawn_obstacle_visual(
    parent: &mut ChildBuilder,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    obs: &ObstacleRect,
    preset: TerrainPreset,
) {
    let w = (obs.max.x - obs.min.x).max(0.05);
    let d = (obs.max.y - obs.min.y).max(0.05);
    let h = obs.height_m.max(0.10);
    let center_sim = obs.center();
    let base_pos = sim_to_world_3d(center_sim, 0.0);

    parent
        .spawn((
            TerrainObstacleVisual {
                obstacle_id: obs.id,
                kind: obs.kind,
            },
            Transform::from_translation(base_pos),
            Visibility::Visible,
        ))
        .with_children(|node| match obs.kind {
            ObstacleKind::Wall => {
                let (wall_col, base_col, cap_col) = match preset {
                    TerrainPreset::AlleyDeadEnd => (
                        Color::srgb(0.39, 0.33, 0.31),
                        Color::srgb(0.23, 0.22, 0.23),
                        Color::srgb(0.50, 0.49, 0.46),
                    ),
                    _ => (
                        Color::srgb(0.52, 0.50, 0.46),
                        Color::srgb(0.26, 0.27, 0.30),
                        Color::srgb(0.38, 0.40, 0.44),
                    ),
                };
                let base_h = (h * 0.14).min(0.35);
                let cap_h = (h * 0.06).min(0.14);
                let main_h = (h - base_h - cap_h).max(0.1);

                let base_mesh = meshes.add(build_flat_shaded_cuboid(w, base_h, d));
                let main_mesh = meshes.add(build_flat_shaded_cuboid(w, main_h, d));
                let cap_mesh = meshes.add(build_flat_shaded_cuboid(w + 0.03, cap_h, d + 0.03));

                node.spawn((
                    Mesh3d(base_mesh),
                    MeshMaterial3d(materials.add(StandardMaterial {
                        base_color: base_col,
                        perceptual_roughness: 0.85,
                        ..default()
                    })),
                    Transform::from_xyz(0.0, base_h * 0.5, 0.0),
                ));
                node.spawn((
                    Mesh3d(main_mesh),
                    MeshMaterial3d(materials.add(StandardMaterial {
                        base_color: wall_col,
                        perceptual_roughness: 0.78,
                        ..default()
                    })),
                    Transform::from_xyz(0.0, base_h + main_h * 0.5, 0.0),
                ));
                node.spawn((
                    Mesh3d(cap_mesh),
                    MeshMaterial3d(materials.add(StandardMaterial {
                        base_color: cap_col,
                        perceptual_roughness: 0.68,
                        ..default()
                    })),
                    Transform::from_xyz(0.0, base_h + main_h + cap_h * 0.5, 0.0),
                ));
            }
            ObstacleKind::Pillar => {
                let ped_h = (h * 0.12).min(0.28);
                let cap_h = (h * 0.10).min(0.22);
                let shaft_h = (h - ped_h - cap_h).max(0.1);

                let concrete_mat = materials.add(StandardMaterial {
                    base_color: Color::srgb(0.52, 0.54, 0.57),
                    perceptual_roughness: 0.80,
                    ..default()
                });
                let trim_mat = materials.add(StandardMaterial {
                    base_color: Color::srgb(0.36, 0.38, 0.42),
                    perceptual_roughness: 0.74,
                    ..default()
                });
                let hazard_mat = materials.add(StandardMaterial {
                    base_color: Color::srgb(0.88, 0.70, 0.14),
                    perceptual_roughness: 0.55,
                    ..default()
                });

                node.spawn((
                    Mesh3d(meshes.add(build_flat_shaded_cuboid(w, ped_h, d))),
                    MeshMaterial3d(trim_mat.clone()),
                    Transform::from_xyz(0.0, ped_h * 0.5, 0.0),
                ));
                node.spawn((
                    Mesh3d(meshes.add(build_flat_shaded_cuboid(w * 0.88, shaft_h, d * 0.88))),
                    MeshMaterial3d(concrete_mat),
                    Transform::from_xyz(0.0, ped_h + shaft_h * 0.5, 0.0),
                ));
                node.spawn((
                    Mesh3d(meshes.add(build_flat_shaded_cuboid(w * 0.92, 0.16, d * 0.92))),
                    MeshMaterial3d(hazard_mat),
                    Transform::from_xyz(0.0, (h * 0.46).clamp(0.4, h - 0.3), 0.0),
                ));
                node.spawn((
                    Mesh3d(meshes.add(build_flat_shaded_cuboid(w, cap_h, d))),
                    MeshMaterial3d(trim_mat),
                    Transform::from_xyz(0.0, ped_h + shaft_h + cap_h * 0.5, 0.0),
                ));
            }
            ObstacleKind::Furniture => {
                let lower_label = obs.label.to_ascii_lowercase();
                if lower_label.contains("dumpster") || preset == TerrainPreset::AlleyDeadEnd {
                    // Alley dumpster: industrial olive-green bin with darker angled top lid & steel ribs
                    let body_h = h * 0.84;
                    let lid_h = h - body_h;
                    let bin_mat = materials.add(StandardMaterial {
                        base_color: Color::srgb(0.20, 0.39, 0.25),
                        perceptual_roughness: 0.68,
                        ..default()
                    });
                    let lid_mat = materials.add(StandardMaterial {
                        base_color: Color::srgb(0.14, 0.16, 0.19),
                        perceptual_roughness: 0.60,
                        ..default()
                    });
                    let rim_mat = materials.add(StandardMaterial {
                        base_color: Color::srgb(0.28, 0.48, 0.32),
                        perceptual_roughness: 0.62,
                        ..default()
                    });
                    node.spawn((
                        Mesh3d(meshes.add(build_flat_shaded_cuboid(w * 0.94, body_h, d * 0.94))),
                        MeshMaterial3d(bin_mat),
                        Transform::from_xyz(0.0, body_h * 0.5, 0.0),
                    ));
                    node.spawn((
                        Mesh3d(meshes.add(build_flat_shaded_cuboid(w, 0.10, d))),
                        MeshMaterial3d(rim_mat),
                        Transform::from_xyz(0.0, body_h - 0.05, 0.0),
                    ));
                    node.spawn((
                        Mesh3d(meshes.add(build_flat_shaded_cuboid(w * 0.98, lid_h, d * 0.96))),
                        MeshMaterial3d(lid_mat),
                        Transform::from_xyz(0.0, body_h + lid_h * 0.5, 0.0),
                    ));
                } else if !obs.blocks_los || h <= 0.95 || lower_label.contains("table") {
                    // Waist-high dining table: flat-shaded oak tabletop + 4 angular corner legs
                    let top_h = (h * 0.14).clamp(0.07, 0.13);
                    let leg_h = (h - top_h).max(0.15);
                    let leg_w = (w.min(d) * 0.12).clamp(0.07, 0.12);
                    let top_mat = materials.add(StandardMaterial {
                        base_color: Color::srgb(0.60, 0.40, 0.23),
                        perceptual_roughness: 0.66,
                        ..default()
                    });
                    let leg_mat = materials.add(StandardMaterial {
                        base_color: Color::srgb(0.36, 0.23, 0.14),
                        perceptual_roughness: 0.72,
                        ..default()
                    });
                    node.spawn((
                        Mesh3d(meshes.add(build_flat_shaded_cuboid(w, top_h, d))),
                        MeshMaterial3d(top_mat),
                        Transform::from_xyz(0.0, leg_h + top_h * 0.5, 0.0),
                    ));
                    let leg_mesh = meshes.add(build_flat_shaded_cuboid(leg_w, leg_h, leg_w));
                    let ox = (w * 0.5 - leg_w * 0.7).max(0.05);
                    let oz = (d * 0.5 - leg_w * 0.7).max(0.05);
                    for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                        node.spawn((
                            Mesh3d(leg_mesh.clone()),
                            MeshMaterial3d(leg_mat.clone()),
                            Transform::from_xyz(sx * ox, leg_h * 0.5, sz * oz),
                        ));
                    }
                } else if h >= 1.15 || lower_label.contains("shelf") {
                    // Tall storage shelf: steel frame + layered wood shelf decks
                    let frame_mat = materials.add(StandardMaterial {
                        base_color: Color::srgb(0.32, 0.39, 0.47),
                        perceptual_roughness: 0.60,
                        ..default()
                    });
                    let deck_mat = materials.add(StandardMaterial {
                        base_color: Color::srgb(0.56, 0.43, 0.29),
                        perceptual_roughness: 0.74,
                        ..default()
                    });
                    node.spawn((
                        Mesh3d(meshes.add(build_flat_shaded_cuboid(w * 0.96, h * 0.96, d * 0.94))),
                        MeshMaterial3d(frame_mat),
                        Transform::from_xyz(0.0, h * 0.48, 0.0),
                    ));
                    let deck_mesh = meshes.add(build_flat_shaded_cuboid(w, 0.07, d));
                    for frac in [0.30_f32, 0.64, 0.96] {
                        node.spawn((
                            Mesh3d(deck_mesh.clone()),
                            MeshMaterial3d(deck_mat.clone()),
                            Transform::from_xyz(0.0, h * frac, 0.0),
                        ));
                    }
                } else {
                    // Side counter / solid cabinet: darker base cabinet + light bevelled countertop
                    let top_h = (h * 0.12).clamp(0.08, 0.14);
                    let body_h = (h - top_h).max(0.2);
                    let cabinet_mat = materials.add(StandardMaterial {
                        base_color: Color::srgb(0.42, 0.38, 0.34),
                        perceptual_roughness: 0.74,
                        ..default()
                    });
                    let counter_mat = materials.add(StandardMaterial {
                        base_color: Color::srgb(0.68, 0.64, 0.58),
                        perceptual_roughness: 0.56,
                        ..default()
                    });
                    node.spawn((
                        Mesh3d(meshes.add(build_flat_shaded_cuboid(w * 0.96, body_h, d * 0.96))),
                        MeshMaterial3d(cabinet_mat),
                        Transform::from_xyz(0.0, body_h * 0.5, 0.0),
                    ));
                    node.spawn((
                        Mesh3d(meshes.add(build_flat_shaded_cuboid(w, top_h, d))),
                        MeshMaterial3d(counter_mat),
                        Transform::from_xyz(0.0, body_h + top_h * 0.5, 0.0),
                    ));
                }
            }
        });
}

fn spawn_exit_visual(
    parent: &mut ChildBuilder,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    exit: &ExitZone,
    terrain: &TerrainMap,
    initial_state: ExitHighlightState,
) {
    let zone_w = (exit.half_extents.x * 2.0).max(0.20);
    let zone_d = (exit.half_extents.y * 2.0).max(0.20);
    let center_3d = sim_to_world_3d(exit.center, 0.0);

    let (floor_col, floor_emissive) = exit_highlight_colors(initial_state, false);
    let (beacon_col, beacon_emissive) = exit_highlight_colors(initial_state, true);

    let floor_hl_mat = materials.add(StandardMaterial {
        base_color: floor_col,
        emissive: floor_emissive,
        alpha_mode: AlphaMode::Blend,
        perceptual_roughness: 0.45,
        ..default()
    });
    let beacon_hl_mat = materials.add(StandardMaterial {
        base_color: beacon_col,
        emissive: beacon_emissive,
        perceptual_roughness: 0.35,
        ..default()
    });

    parent
        .spawn((
            TerrainExitVisual {
                exit_id: exit.id,
                kind: exit.kind,
            },
            Transform::from_translation(center_3d),
            Visibility::Visible,
        ))
        .with_children(|node| {
            // Dynamic floor escape zone highlight slab (always flat-shaded cuboid)
            node.spawn((
                TerrainExitHighlight {
                    exit_id: exit.id,
                    material: floor_hl_mat.clone(),
                    is_beacon: false,
                    state: initial_state,
                },
                Mesh3d(meshes.add(build_flat_shaded_cuboid(zone_w, 0.022, zone_d))),
                MeshMaterial3d(floor_hl_mat),
                Transform::from_xyz(0.0, 0.014, 0.0),
            ));

            match exit.kind {
                ExitKind::Door => {
                    // Align door assembly with West, East, North, or South perimeter edge.
                    let on_west = exit.min().x <= terrain.bounds_min.x + 0.15;
                    let on_east = exit.max().x >= terrain.bounds_max.x - 0.15;
                    let on_north = !on_west && !on_east && exit.max().y >= terrain.bounds_max.y - 0.15;
                    let on_south = !on_west && !on_east && exit.min().y <= terrain.bounds_min.y + 0.15;
                    let (arch_yaw_rad, wall_offset_x, outward_sign, opening_d) = if on_west {
                        (
                            0.0_f32,
                            (terrain.bounds_min.x + 0.125) - exit.center.x,
                            -1.0_f32,
                            (zone_d + 0.10).max(1.2),
                        )
                    } else if on_east {
                        (
                            0.0_f32,
                            (terrain.bounds_max.x - 0.125) - exit.center.x,
                            1.0_f32,
                            (zone_d + 0.10).max(1.2),
                        )
                    } else if on_north {
                        // Local +X rotates to Bevy -Z (+sim Y, North) via +FRAC_PI_2 around Y
                        (
                            FRAC_PI_2,
                            (terrain.bounds_max.y - 0.125) - exit.center.y,
                            1.0_f32,
                            (zone_w + 0.10).max(1.2),
                        )
                    } else if on_south {
                        (
                            FRAC_PI_2,
                            (terrain.bounds_min.y + 0.125) - exit.center.y,
                            -1.0_f32,
                            (zone_w + 0.10).max(1.2),
                        )
                    } else {
                        (0.0_f32, 0.0_f32, 1.0_f32, (zone_d + 0.10).max(1.2))
                    };
                    let door_h = 2.28_f32;
                    let jamb_z = opening_d * 0.5;

                    let frame_mat = materials.add(StandardMaterial {
                        base_color: Color::srgb(0.30, 0.25, 0.20),
                        perceptual_roughness: 0.65,
                        ..default()
                    });
                    let transom_mat = materials.add(StandardMaterial {
                        base_color: Color::srgb(0.50, 0.48, 0.44),
                        perceptual_roughness: 0.78,
                        ..default()
                    });
                    let threshold_mat = materials.add(StandardMaterial {
                        base_color: Color::srgb(0.60, 0.63, 0.68),
                        metallic: 0.45,
                        perceptual_roughness: 0.45,
                        ..default()
                    });
                    let door_leaf_mat = materials.add(StandardMaterial {
                        base_color: Color::srgb(0.33, 0.42, 0.52),
                        perceptual_roughness: 0.58,
                        ..default()
                    });
                    let outside_apron_mat = materials.add(StandardMaterial {
                        base_color: Color::srgb(0.36, 0.39, 0.44),
                        perceptual_roughness: 0.80,
                        ..default()
                    });

                    node.spawn((
                        Transform::from_rotation(Quat::from_rotation_y(arch_yaw_rad)),
                        Visibility::Inherited,
                    ))
                    .with_children(|door| {
                        // Two physical door jamb posts + lintel + transom wall header above doorway
                        let jamb_mesh = meshes.add(build_flat_shaded_cuboid(0.28, door_h, 0.12));
                        for side in [-1.0_f32, 1.0_f32] {
                            door.spawn((
                                Mesh3d(jamb_mesh.clone()),
                                MeshMaterial3d(frame_mat.clone()),
                                Transform::from_xyz(wall_offset_x, door_h * 0.5, side * jamb_z),
                            ));
                        }
                        door.spawn((
                            Mesh3d(meshes.add(build_flat_shaded_cuboid(
                                0.30,
                                0.14,
                                opening_d + 0.24,
                            ))),
                            MeshMaterial3d(frame_mat),
                            Transform::from_xyz(wall_offset_x, door_h + 0.07, 0.0),
                        ));
                        door.spawn((
                            Mesh3d(meshes.add(build_flat_shaded_cuboid(
                                0.25,
                                0.38,
                                opening_d + 0.12,
                            ))),
                            MeshMaterial3d(transom_mat),
                            Transform::from_xyz(wall_offset_x, door_h + 0.33, 0.0),
                        ));

                        // Metallic door threshold strip + exterior hallway apron
                        door.spawn((
                            Mesh3d(meshes.add(build_flat_shaded_cuboid(0.24, 0.026, opening_d))),
                            MeshMaterial3d(threshold_mat),
                            Transform::from_xyz(wall_offset_x, 0.013, 0.0),
                        ));
                        door.spawn((
                            Mesh3d(meshes.add(build_flat_shaded_cuboid(
                                1.20,
                                0.036,
                                opening_d + 0.5,
                            ))),
                            MeshMaterial3d(outside_apron_mat),
                            Transform::from_xyz(wall_offset_x + outward_sign * 0.72, -0.018, 0.0),
                        ));

                        // Slightly open door leaf swinging outward so doorway is unmistakable even before discovery
                        let leaf_w = 0.88_f32;
                        let leaf_angle = outward_sign * 0.92;
                        let hinge_x = wall_offset_x + outward_sign * 0.12;
                        let hinge_z = -jamb_z + 0.06;
                        let leaf_center_x = hinge_x + outward_sign * (leaf_w * 0.45);
                        let leaf_center_z = hinge_z + (leaf_w * 0.26);
                        door.spawn((
                            Mesh3d(meshes.add(build_flat_shaded_cuboid(
                                0.07,
                                door_h - 0.08,
                                leaf_w,
                            ))),
                            MeshMaterial3d(door_leaf_mat),
                            Transform::from_xyz(
                                leaf_center_x,
                                (door_h - 0.08) * 0.5,
                                leaf_center_z,
                            )
                            .with_rotation(Quat::from_rotation_y(leaf_angle)),
                        ));

                        // Overhead EXIT beacon sign bar + vertical jamb light strips
                        door.spawn((
                            TerrainExitHighlight {
                                exit_id: exit.id,
                                material: beacon_hl_mat.clone(),
                                is_beacon: true,
                                state: initial_state,
                            },
                            Mesh3d(meshes.add(build_flat_shaded_cuboid(0.14, 0.22, 0.96))),
                            MeshMaterial3d(beacon_hl_mat.clone()),
                            Transform::from_xyz(
                                wall_offset_x - outward_sign * 0.18,
                                door_h + 0.25,
                                0.0,
                            ),
                        ));
                        let strip_mesh =
                            meshes.add(build_flat_shaded_cuboid(0.05, door_h - 0.10, 0.05));
                        for side in [-1.0_f32, 1.0_f32] {
                            door.spawn((
                                TerrainExitHighlight {
                                    exit_id: exit.id,
                                    material: beacon_hl_mat.clone(),
                                    is_beacon: true,
                                    state: initial_state,
                                },
                                Mesh3d(strip_mesh.clone()),
                                MeshMaterial3d(beacon_hl_mat.clone()),
                                Transform::from_xyz(
                                    wall_offset_x - outward_sign * 0.15,
                                    (door_h - 0.10) * 0.5,
                                    side * (jamb_z - 0.07),
                                ),
                            ));
                        }
                    });
                }
                ExitKind::StreetEnd => {
                    let on_east = exit.max().x >= terrain.bounds_max.x - 0.15;
                    let on_west = exit.min().x <= terrain.bounds_min.x + 0.15;
                    let on_north = !on_west && !on_east && exit.max().y >= terrain.bounds_max.y - 0.15;
                    let on_south = !on_west && !on_east && exit.min().y <= terrain.bounds_min.y + 0.15;
                    let (arch_yaw_rad, edge_offset_x, outward_sign, span_opening) = if on_east {
                        (
                            0.0_f32,
                            (terrain.bounds_max.x - 0.08) - exit.center.x,
                            1.0_f32,
                            zone_d,
                        )
                    } else if on_west {
                        (
                            0.0_f32,
                            (terrain.bounds_min.x + 0.08) - exit.center.x,
                            -1.0_f32,
                            zone_d,
                        )
                    } else if on_north {
                        (
                            FRAC_PI_2,
                            (terrain.bounds_max.y - 0.08) - exit.center.y,
                            1.0_f32,
                            zone_w,
                        )
                    } else if on_south {
                        (
                            FRAC_PI_2,
                            (terrain.bounds_min.y + 0.08) - exit.center.y,
                            -1.0_f32,
                            zone_w,
                        )
                    } else {
                        (0.0_f32, 0.0_f32, 1.0_f32, zone_d)
                    };
                    let post_z = (span_opening * 0.5 - 0.12).max(0.6);

                    let post_mat = materials.add(StandardMaterial {
                        base_color: Color::srgb(0.32, 0.35, 0.40),
                        metallic: 0.35,
                        perceptual_roughness: 0.55,
                        ..default()
                    });
                    let street_mat = materials.add(StandardMaterial {
                        base_color: Color::srgb(0.28, 0.30, 0.34),
                        perceptual_roughness: 0.85,
                        ..default()
                    });
                    let stripe_mat = materials.add(StandardMaterial {
                        base_color: Color::srgb(0.84, 0.85, 0.82),
                        perceptual_roughness: 0.72,
                        ..default()
                    });

                    node.spawn((
                        Transform::from_rotation(Quat::from_rotation_y(arch_yaw_rad)),
                        Visibility::Inherited,
                    ))
                    .with_children(|street| {
                        // Twin street-end bollards + tall arch posts + overhead street frame
                        let bollard_mesh = meshes.add(build_flat_shaded_cuboid(0.22, 1.05, 0.22));
                        let arch_post_mesh = meshes.add(build_flat_shaded_cuboid(0.14, 2.70, 0.14));
                        let beacon_cap_mesh =
                            meshes.add(build_flat_shaded_cuboid(0.24, 0.18, 0.24));
                        for side in [-1.0_f32, 1.0_f32] {
                            street.spawn((
                                Mesh3d(bollard_mesh.clone()),
                                MeshMaterial3d(post_mat.clone()),
                                Transform::from_xyz(
                                    edge_offset_x - outward_sign * 0.28,
                                    0.525,
                                    side * (post_z - 0.24),
                                ),
                            ));
                            street.spawn((
                                TerrainExitHighlight {
                                    exit_id: exit.id,
                                    material: beacon_hl_mat.clone(),
                                    is_beacon: true,
                                    state: initial_state,
                                },
                                Mesh3d(beacon_cap_mesh.clone()),
                                MeshMaterial3d(beacon_hl_mat.clone()),
                                Transform::from_xyz(
                                    edge_offset_x - outward_sign * 0.28,
                                    1.14,
                                    side * (post_z - 0.24),
                                ),
                            ));
                            street.spawn((
                                Mesh3d(arch_post_mesh.clone()),
                                MeshMaterial3d(post_mat.clone()),
                                Transform::from_xyz(edge_offset_x, 1.35, side * post_z),
                            ));
                        }
                        // Overhead gantry beam + street exit beacon bar
                        street.spawn((
                            Mesh3d(meshes.add(build_flat_shaded_cuboid(
                                0.18,
                                0.16,
                                post_z * 2.0 + 0.16,
                            ))),
                            MeshMaterial3d(post_mat),
                            Transform::from_xyz(edge_offset_x, 2.74, 0.0),
                        ));
                        street.spawn((
                            TerrainExitHighlight {
                                exit_id: exit.id,
                                material: beacon_hl_mat.clone(),
                                is_beacon: true,
                                state: initial_state,
                            },
                            Mesh3d(meshes.add(build_flat_shaded_cuboid(0.16, 0.20, 1.60))),
                            MeshMaterial3d(beacon_hl_mat),
                            Transform::from_xyz(edge_offset_x - outward_sign * 0.14, 2.54, 0.0),
                        ));

                        // Open street crosswalk apron outside the alley mouth
                        street.spawn((
                            Mesh3d(meshes.add(build_flat_shaded_cuboid(
                                2.20,
                                0.036,
                                span_opening + 1.2,
                            ))),
                            MeshMaterial3d(street_mat),
                            Transform::from_xyz(edge_offset_x + outward_sign * 1.18, -0.018, 0.0),
                        ));
                        let stripe_mesh = meshes.add(build_flat_shaded_cuboid(1.20, 0.012, 0.28));
                        for idx in -2..=2 {
                            street.spawn((
                                Mesh3d(stripe_mesh.clone()),
                                MeshMaterial3d(stripe_mat.clone()),
                                Transform::from_xyz(
                                    edge_offset_x + outward_sign * 0.90,
                                    0.008,
                                    (idx as f32) * 0.62,
                                ),
                            ));
                        }
                    });
                }
            }
        });
}

/// Synchronizes 3D terrain geometry (`TerrainVisualRoot`) on preset change / restart / title / replay,
/// and updates every [`TerrainExitHighlight`] material to reflect live or replay exit discovery
/// and enemy path blocking.
pub fn sync_terrain_visuals(
    mut commands: Commands,
    client: Res<ClientState>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut active_terrain: ResMut<ActiveTerrainScene>,
    terrain_roots: Query<Entity, With<TerrainVisualRoot>>,
    mut exit_highlights: Query<&mut TerrainExitHighlight>,
) {
    let replay_frame = if client.is_replay_mode() {
        client.active_replay_frame()
    } else {
        None
    };

    let terrain_owned: TerrainMap;
    let terrain_ref: &TerrainMap = if let Some(frame) = replay_frame {
        if frame.terrain_preset == client.world.terrain.preset {
            &client.world.terrain
        } else {
            terrain_owned = TerrainMap::from_preset(frame.terrain_preset);
            &terrain_owned
        }
    } else {
        &client.world.terrain
    };

    let desired_sig = TerrainLayoutSignature::from_terrain(terrain_ref);
    let root_count = terrain_roots.iter().count();
    let needs_respawn = active_terrain.signature.as_ref() != Some(&desired_sig) || root_count != 1;

    if needs_respawn {
        for entity in &terrain_roots {
            commands.entity(entity).despawn_recursive();
        }
        spawn_terrain_visuals_with_states(
            &mut commands,
            &mut meshes,
            &mut materials,
            terrain_ref,
            &|exit| compute_exit_highlight_state(exit.id, terrain_ref, replay_frame, &client.world),
        );
        active_terrain.signature = Some(desired_sig);
        return;
    }

    for mut hl in &mut exit_highlights {
        let next_state =
            compute_exit_highlight_state(hl.exit_id, terrain_ref, replay_frame, &client.world);

        if hl.state != next_state {
            hl.state = next_state;
            let (base_col, emissive) = exit_highlight_colors(next_state, hl.is_beacon);
            if let Some(mat) = materials.get_mut(&hl.material) {
                mat.base_color = base_col;
                mat.emissive = emissive;
            }
        }
    }
}

/// Range ring metadata `(radius_m, inner_thickness_m, srgb_color)`.
pub const TACTICAL_RINGS: [(f32, f32, [f32; 3]); 4] = [
    (GRAPPLE_RANGE_M, 0.024, [0.92, 0.30, 0.82]),      // Grapple / Clinch
    (CLOSE_COMBAT_RANGE_M, 0.026, [0.98, 0.72, 0.18]), // 1.0m Close-combat
    (MELEE_RANGE_M, 0.030, [0.96, 0.28, 0.26]),        // 1.5m Melee strike
    (ESCAPE_DISTANCE_M, 0.036, [0.22, 0.88, 0.56]),    // 4.0m Escape window
];

/// Spawns the 3D dojo floor, tactical range ring meshes, lighting, `Camera3d`,
/// player humanoid, and initial enemy humanoids.
pub fn setup_3d_scene(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    client: Res<ClientState>,
) {
    let humanoid_assets = HumanoidMeshAssets::new(&mut meshes, &mut materials);

    // Ambient + studio dojo lighting
    commands.insert_resource(AmbientLight {
        color: Color::srgb(0.76, 0.82, 0.92),
        brightness: 320.0,
    });

    commands.spawn((
        DirectionalLight {
            color: Color::srgb(1.0, 0.97, 0.92),
            illuminance: 9_500.0,
            shadows_enabled: true,
            ..default()
        },
        Transform::from_xyz(5.5, 11.0, 4.5).looking_at(Vec3::ZERO, Vec3::Y),
    ));

    commands.spawn((
        PointLight {
            color: Color::srgb(0.55, 0.75, 1.0),
            intensity: 180_000.0,
            range: 24.0,
            shadows_enabled: false,
            ..default()
        },
        Transform::from_xyz(-4.0, 5.5, -4.0),
    ));

    // Outer backdrop plane beneath all terrain presets
    let outer_floor_mesh = meshes.add(Plane3d::default().mesh().size(32.0, 32.0));
    let outer_floor_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.09, 0.11, 0.14),
        perceptual_roughness: 0.90,
        ..default()
    });
    commands.spawn((
        Mesh3d(outer_floor_mesh),
        MeshMaterial3d(outer_floor_mat),
        Transform::from_xyz(0.0, -0.045, 0.0),
    ));

    // Active terrain 3D floor, walls, furniture, pillars, and exits (VF1 flat-shaded)
    let init_replay_frame = if client.is_replay_mode() {
        client.active_replay_frame()
    } else {
        None
    };
    spawn_terrain_visuals_with_states(
        &mut commands,
        &mut meshes,
        &mut materials,
        &client.world.terrain,
        &|exit| {
            compute_exit_highlight_state(
                exit.id,
                &client.world.terrain,
                init_replay_frame,
                &client.world,
            )
        },
    );
    commands.insert_resource(ActiveTerrainScene {
        signature: Some(TerrainLayoutSignature::from_terrain(&client.world.terrain)),
    });

    // Player-centered 3D range ring meshes (0.5m, 1.0m, 1.5m, 4.0m)
    let initial_player_3d = sim_to_world_3d(client.world.player.pos, 0.0);
    commands
        .spawn((
            RangeRingAnchor,
            Transform::from_translation(initial_player_3d),
            Visibility::Visible,
        ))
        .with_children(|anchor| {
            for (idx, (radius, half_width, rgb)) in TACTICAL_RINGS.iter().copied().enumerate() {
                let ring_mesh = meshes.add(Annulus::new(
                    (radius - half_width).max(0.02),
                    radius + half_width,
                ));
                let ring_mat = materials.add(StandardMaterial {
                    base_color: Color::srgba(rgb[0], rgb[1], rgb[2], 0.72),
                    emissive: bevy::color::LinearRgba::rgb(
                        rgb[0] * 0.35,
                        rgb[1] * 0.35,
                        rgb[2] * 0.35,
                    ),
                    alpha_mode: AlphaMode::Blend,
                    unlit: true,
                    cull_mode: None,
                    ..default()
                });
                anchor.spawn((
                    Mesh3d(ring_mesh),
                    MeshMaterial3d(ring_mat),
                    Transform::from_xyz(0.0, 0.012 + (idx as f32) * 0.002, 0.0)
                        .with_rotation(Quat::from_rotation_x(-FRAC_PI_2)),
                ));
            }
        });

    // Primary Camera3d (defaults to tight 3rd-person over-the-shoulder view; `C` toggles 1st-person ±55° FOV)
    let (initial_cam_tf, initial_vfov) = match client.live_camera {
        LiveCameraMode::FirstPerson => (
            first_person_camera_transform(
                client.world.player.pos,
                client.world.player.look_angle_deg,
            ),
            vertical_fov_from_horizontal_deg(PLAYER_HORIZONTAL_FOV_DEG, DEFAULT_ASPECT_RATIO),
        ),
        LiveCameraMode::ThirdPerson => (
            third_person_camera_transform(
                client.world.player.pos,
                client.world.player.look_angle_deg,
            ),
            60.0_f32.to_radians(),
        ),
    };
    commands.spawn((
        MainSceneCamera,
        Camera3d::default(),
        Tonemapping::ReinhardLuminance,
        Projection::Perspective(PerspectiveProjection {
            fov: initial_vfov,
            aspect_ratio: DEFAULT_ASPECT_RATIO,
            near: 0.08,
            far: 80.0,
        }),
        initial_cam_tf,
    ));

    // Player 3D humanoid (shown in 3rd-person & 3D Replay)
    let player_tf = Transform::from_translation(initial_player_3d)
        .with_rotation(look_quat_from_angle_deg(client.world.player.look_angle_deg));
    spawn_player_humanoid(&mut commands, &mut materials, &humanoid_assets, player_tf);

    // Enemy 3D humanoids
    for enemy in &client.world.enemies {
        let tf = Transform::from_translation(sim_to_world_3d(enemy.pos, 0.0))
            .with_rotation(facing_quat_from_sim(enemy.pos, client.world.player.pos));
        spawn_enemy_humanoid(&mut commands, &mut materials, &humanoid_assets, enemy, tf);
    }

    commands.insert_resource(humanoid_assets);
}

/// Keeps `PerspectiveProjection` vertical FOV synchronized with the window aspect ratio
/// so horizontal FOV in 1st-person mode is always exact `±55° = 110°`.
pub fn sync_camera_projection_fov(
    client: Res<ClientState>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mut cam_q: Query<&mut Projection, With<MainSceneCamera>>,
) {
    let aspect = windows
        .get_single()
        .ok()
        .and_then(|w| {
            let h = w.height();
            if h > 1.0 {
                Some(w.width() / h)
            } else {
                None
            }
        })
        .unwrap_or(DEFAULT_ASPECT_RATIO);

    let desired_vfov = if !client.is_title_phase()
        && !client.is_replay_mode()
        && client.live_camera == LiveCameraMode::FirstPerson
    {
        vertical_fov_from_horizontal_deg(PLAYER_HORIZONTAL_FOV_DEG, aspect)
    } else {
        // Overview camera in Title, 3rd-person, or 3D Replay uses a balanced 60° vertical FOV
        60.0_f32.to_radians()
    };

    for mut proj in &mut cam_q {
        if let Projection::Perspective(ref mut persp) = *proj {
            persp.aspect_ratio = aspect;
            persp.fov = desired_vfov;
        }
    }
}

#[derive(Clone)]
struct ActiveEnemyTarget {
    id: EntityId,
    pos: SimVec2,
    profile: EnemyProfile,
    spec: EnemyVisualSpec,
    action_phase: Option<f32>,
    last_impact: Option<ImpactPhysics>,
    is_selected_target: bool,
    template: Option<Enemy>,
}

#[inline]
fn lerp_sim_vec2(a: SimVec2, b: SimVec2, t: f32) -> SimVec2 {
    SimVec2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)
}

#[inline]
fn lerp_angle_deg(a_deg: f32, b_deg: f32, t: f32) -> f32 {
    let delta = (b_deg - a_deg + 180.0).rem_euclid(360.0) - 180.0;
    a_deg + delta * t
}

/// Framerate-independent exponential smoothing factor (`1 - e^(-rate * dt)`) so 60Hz Windows
/// and 120Hz MacBook ProMotion produce identical, stutter-free motion curves.
#[inline]
fn exp_smoothing_alpha(rate: f32, dt: f32) -> f32 {
    if dt <= 0.0 {
        1.0
    } else {
        (1.0 - (-rate * dt.min(0.1)).exp()).clamp(0.0, 1.0)
    }
}

/// Computes the 3D player humanoid facing angle in degrees so active strikes, grapples, blocks,
/// and close-range duels aim directly at the engaged opponent instead of punching empty air
/// when `look_angle_deg` is slightly offset from the target bearing.
fn compute_player_body_facing_deg(
    player_pos: SimVec2,
    look_angle_deg: f32,
    player_pose_code: &str,
    player_target_id: Option<EntityId>,
    enemies: &[ActiveEnemyTarget],
) -> f32 {
    let engaged_enemy = player_target_id
        .and_then(|tid| {
            enemies
                .iter()
                .find(|e| e.id == tid && e.spec.state_code != "NEUTRALIZED")
        })
        .or_else(|| {
            enemies
                .iter()
                .filter(|e| e.spec.state_code != "NEUTRALIZED")
                .filter(|e| player_pos.distance(e.pos) <= MELEE_RANGE_M + 0.35)
                .min_by(|a, b| {
                    player_pos
                        .distance(a.pos)
                        .total_cmp(&player_pos.distance(b.pos))
                })
        });

    let Some(target) = engaged_enemy else {
        return look_angle_deg;
    };
    let dist = player_pos.distance(target.pos);
    if dist <= 1e-4 {
        return look_angle_deg;
    }

    let bearing_to_target = player_pos.angle_to_deg(target.pos);
    let rel_deg = (bearing_to_target - look_angle_deg + 180.0).rem_euclid(360.0) - 180.0;

    let is_committed_engagement = player_pose_code.starts_with("STRIKE")
        || matches!(
            player_pose_code,
            "APPROACH"
                | "FEINT"
                | "GRAPPLE"
                | "DISARM"
                | "GUARD_COUNTER"
                | "PARRY_SLIP"
                | "PARRY_SLIP_LEFT"
                | "PARRY_SLIP_RIGHT"
        );

    if is_committed_engagement && rel_deg.abs() <= 105.0 {
        bearing_to_target
    } else if dist <= 2.4 && rel_deg.abs() <= 70.0 {
        // Square up naturally toward a close in-FOV opponent while keeping subtle gaze lead
        look_angle_deg + (rel_deg * 0.82).clamp(-55.0, 55.0)
    } else {
        look_angle_deg
    }
}

/// Synchronizes the 3D camera, range rings, player humanoid, and enemy humanoids
/// with either the live `SimulationWorld` or the active `ReplayFrame` (when combat has ended).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn sync_3d_world_visuals(
    mut commands: Commands,
    time: Res<Time>,
    mut client: ResMut<ClientState>,
    humanoid_assets: Option<Res<HumanoidMeshAssets>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut cam_q: Query<
        &mut Transform,
        (
            With<MainSceneCamera>,
            Without<PlayerVisualRoot>,
            Without<EnemyVisualRoot>,
            Without<RangeRingAnchor>,
        ),
    >,
    mut ring_q: Query<
        &mut Transform,
        (
            With<RangeRingAnchor>,
            Without<MainSceneCamera>,
            Without<PlayerVisualRoot>,
            Without<EnemyVisualRoot>,
        ),
    >,
    mut player_q: Query<
        (&mut PlayerVisualRoot, &mut Transform, &mut Visibility),
        (
            Without<MainSceneCamera>,
            Without<EnemyVisualRoot>,
            Without<RangeRingAnchor>,
        ),
    >,
    mut enemy_roots: Query<
        (Entity, &mut EnemyVisualRoot, &mut Transform),
        (
            Without<MainSceneCamera>,
            Without<PlayerVisualRoot>,
            Without<RangeRingAnchor>,
        ),
    >,
    mut joints: ParamSet<(
        Query<
            (
                &mut Transform,
                Option<&EnemyPosePivot>,
                Option<&EnemyTorsoJoint>,
                Option<&EnemyHeadJoint>,
                Option<&EnemyArmJoint>,
                Option<&EnemyElbowJoint>,
                Option<&EnemyHipJoint>,
                Option<&EnemyKneeJoint>,
                Option<&EnemyAnkleJoint>,
            ),
            (
                Without<MainSceneCamera>,
                Without<PlayerVisualRoot>,
                Without<RangeRingAnchor>,
                Without<EnemyVisualRoot>,
            ),
        >,
        Query<
            (
                &mut Transform,
                Option<&PlayerPosePivot>,
                Option<&PlayerTorsoJoint>,
                Option<&PlayerHeadJoint>,
                Option<&PlayerArmJoint>,
                Option<&PlayerElbowJoint>,
                Option<&PlayerHipJoint>,
                Option<&PlayerKneeJoint>,
                Option<&PlayerAnkleJoint>,
            ),
            (
                Without<MainSceneCamera>,
                Without<PlayerVisualRoot>,
                Without<RangeRingAnchor>,
                Without<EnemyVisualRoot>,
            ),
        >,
    )>,
    mut target_highlights: Query<
        (&EnemyTargetHighlight, &mut Visibility),
        (
            Without<PlayerVisualRoot>,
            Without<PlayerHandVisual>,
            Without<EnemyHandVisual>,
            Without<EnemyWeaponVisual>,
        ),
    >,
    mut player_hands: Query<
        (&PlayerHandVisual, &mut Visibility),
        (
            Without<PlayerVisualRoot>,
            Without<EnemyTargetHighlight>,
            Without<EnemyHandVisual>,
            Without<EnemyWeaponVisual>,
        ),
    >,
    mut enemy_hands: Query<
        (&EnemyHandVisual, &mut Visibility),
        (
            Without<PlayerVisualRoot>,
            Without<EnemyTargetHighlight>,
            Without<PlayerHandVisual>,
            Without<EnemyWeaponVisual>,
        ),
    >,
    mut enemy_weapons: Query<
        (&EnemyWeaponVisual, &mut Visibility),
        (
            Without<PlayerVisualRoot>,
            Without<EnemyTargetHighlight>,
            Without<PlayerHandVisual>,
            Without<EnemyHandVisual>,
        ),
    >,
) {
    client.sync_mode_transition();

    let dt = time.delta_secs();
    if client.is_replay_mode() {
        let total = client.world.replay.frames().len();
        let delta = time.delta();
        client.replay.advance_by_delta(delta, total);
        if client.replay.playing && client.replay.camera_mode == ReplayCameraMode::ThirdPersonOrbit {
            let speed = client.replay.playback_speed.clamp(0.05, 4.0);
            client.replay.orbit_angle_rad =
                (client.replay.orbit_angle_rad + dt * 0.28 * speed) % TAU;
        }
    }

    let snap = client.snap_visuals;
    client.snap_visuals = false;
    let blend = if snap || dt <= 0.0 {
        1.0
    } else {
        exp_smoothing_alpha(16.0, dt)
    };
    let elapsed_s = time.elapsed_secs();
    let time_flowing = dt >= (1.0 / 240.0)
        && (client.is_title_phase()
            || (client.is_replay_mode() && client.replay.playing)
            || (!client.is_replay_mode() && !client.rts_paused));

    // Extract target spatial & visual state from either ReplayFrame (with sub-tick interpolation) or live SimulationWorld
    let (
        player_pos,
        look_angle_deg,
        player_pose_code,
        player_action_phase,
        player_target_id,
        enemy_targets,
    ): (
        SimVec2,
        f32,
        String,
        Option<f32>,
        Option<EntityId>,
        Vec<ActiveEnemyTarget>,
    ) = if client.is_replay_mode() {
        let frames = client.world.replay.frames();
        if let Some(frame) = client.active_replay_frame() {
            let sub_alpha = if snap {
                0.0
            } else {
                client.replay_sub_tick_alpha()
            };
            let next_frame = frames.get((client.replay.cursor + 1).min(frames.len().saturating_sub(1)));
            let interp_player_pos = match next_frame {
                Some(nf) if sub_alpha > 0.0 => lerp_sim_vec2(frame.player_pos, nf.player_pos, sub_alpha),
                _ => frame.player_pos,
            };
            let interp_look_deg = match next_frame {
                Some(nf) if sub_alpha > 0.0 => {
                    lerp_angle_deg(frame.look_angle_deg, nf.look_angle_deg, sub_alpha)
                }
                _ => frame.look_angle_deg,
            };
            let p_phase = if snap {
                None
            } else {
                client.replay_player_action_phase()
            };

            let targets = frame
                .enemies
                .iter()
                .map(|snap_e| {
                    let spec = if snap_e.hp <= 0 {
                        pose_and_style_for_state_label("NEUTRALIZED")
                    } else {
                        pose_and_style_for_profile_state_label(&snap_e.state_label, snap_e.profile)
                    };
                    let interp_e_pos = next_frame
                        .and_then(|nf| nf.enemies.iter().find(|ne| ne.id == snap_e.id))
                        .map(|ne| {
                            if sub_alpha > 0.0 {
                                lerp_sim_vec2(snap_e.pos, ne.pos, sub_alpha)
                            } else {
                                snap_e.pos
                            }
                        })
                        .unwrap_or(snap_e.pos);
                    let e_phase = if snap {
                        None
                    } else {
                        client.replay_enemy_action_phase(snap_e.id)
                    };
                    let template = client
                        .world
                        .enemies
                        .iter()
                        .find(|w_e| w_e.id == snap_e.id)
                        .cloned()
                        .map(|mut w_e| {
                            w_e.profile = snap_e.profile;
                            w_e
                        });
                    ActiveEnemyTarget {
                        id: snap_e.id,
                        pos: interp_e_pos,
                        profile: snap_e.profile,
                        spec,
                        action_phase: e_phase,
                        last_impact: snap_e.last_impact,
                        is_selected_target: frame.player_target_id == Some(snap_e.id)
                            && snap_e.hp > 0,
                        template,
                    }
                })
                .collect();
            (
                interp_player_pos,
                interp_look_deg,
                frame.player_pose_label.clone(),
                p_phase,
                frame.player_target_id,
                targets,
            )
        } else {
            (
                client.world.player.pos,
                client.world.player.look_angle_deg,
                game_core::replay::player_visual_pose_label(&client.world.player.state).to_string(),
                None,
                client.world.player.target_id,
                Vec::new(),
            )
        }
    } else {
        let p_phase = if snap {
            None
        } else {
            client.live_player_action_phase()
        };
        // Continuous sub-tick spatial interpolation during live RTS playback so 7.1Hz sim ticks
        // render smoothly at 60/120/144Hz without stop-and-go sawtooth stutter.
        let frames = client.world.replay.frames();
        let prev_live_frame = if !snap && !client.rts_paused && frames.len() >= 2 {
            Some(&frames[frames.len() - 2])
        } else {
            None
        };
        let live_sub_alpha = if prev_live_frame.is_some() {
            (client.rts_tick_accum_s / crate::state::RTS_TICK_INTERVAL_S).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let interp_player_pos = match prev_live_frame {
            Some(pf) => lerp_sim_vec2(pf.player_pos, client.world.player.pos, live_sub_alpha),
            None => client.world.player.pos,
        };
        let interp_look_deg = match prev_live_frame {
            Some(pf) => lerp_angle_deg(
                pf.look_angle_deg,
                client.world.player.look_angle_deg,
                live_sub_alpha,
            ),
            None => client.world.player.look_angle_deg,
        };
        let targets = client
            .world
            .enemies
            .iter()
            .map(|e| {
                let interp_e_pos = prev_live_frame
                    .and_then(|pf| pf.enemies.iter().find(|pe| pe.id == e.id))
                    .map(|pe| lerp_sim_vec2(pe.pos, e.pos, live_sub_alpha))
                    .unwrap_or(e.pos);
                ActiveEnemyTarget {
                    id: e.id,
                    pos: interp_e_pos,
                    profile: e.profile,
                    spec: pose_and_style_for_enemy_profile_state(&e.state, e.profile),
                    action_phase: if snap {
                        None
                    } else {
                        client.live_enemy_action_phase_for_enemy(e)
                    },
                    last_impact: e.last_impact,
                    is_selected_target: client.world.player.target_id == Some(e.id) && e.is_active(),
                    template: Some(e.clone()),
                }
            })
            .collect();
        (
            interp_player_pos,
            interp_look_deg,
            game_core::replay::player_visual_pose_label(&client.world.player.state).to_string(),
            p_phase,
            client.world.player.target_id,
            targets,
        )
    };

    // 1. Update RangeRingAnchor position
    let player_ground_3d = sim_to_world_3d(player_pos, 0.0);
    for mut ring_tf in &mut ring_q {
        ring_tf.translation = ring_tf.translation.lerp(player_ground_3d, blend);
    }

    // 2. Update PlayerVisualRoot (visible in 3rd-person and 3D Replay, hidden in 1st-person)
    let show_player_body =
        client.is_replay_mode() || client.live_camera == LiveCameraMode::ThirdPerson;
    let body_facing_deg = if snap {
        look_angle_deg
    } else {
        compute_player_body_facing_deg(
            player_pos,
            look_angle_deg,
            &player_pose_code,
            player_target_id,
            &enemy_targets,
        )
    };
    let desired_player_rot = look_quat_from_angle_deg(body_facing_deg);
    let base_player_pose = player_pose_for_state_label(&player_pose_code);
    let phased_player_pose = match player_action_phase {
        Some(phase_t) if !snap => pose_for_action_phase(&player_pose_code, base_player_pose, phase_t),
        _ => base_player_pose,
    };
    let player_pose_blend = if snap || dt <= 0.0 {
        1.0
    } else if player_pose_code.starts_with("STRIKE")
        || player_pose_code == "GRAPPLE"
        || player_pose_code == "DISARM"
        || player_pose_code == "FEINT"
    {
        exp_smoothing_alpha(26.0, dt)
    } else {
        exp_smoothing_alpha(16.0, dt)
    };
    let mut active_player_pose = None;
    for (mut p_root, mut p_tf, mut p_vis) in &mut player_q {
        *p_vis = if show_player_body {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
        if snap {
            p_tf.translation = player_ground_3d;
            p_tf.rotation = desired_player_rot;
            p_root.gait.reset(player_ground_3d);
            p_root.current_pose = base_player_pose;
            active_player_pose = Some(base_player_pose);
        } else {
            p_tf.translation = p_tf.translation.lerp(player_ground_3d, blend);
            p_tf.rotation = p_tf
                .rotation
                .slerp(desired_player_rot, exp_smoothing_alpha(18.0, dt));
            p_root.gait.update(p_tf.translation, p_tf.rotation, dt, true);
            p_root.current_pose = p_root.current_pose.lerp(phased_player_pose, player_pose_blend);
            let with_gait = apply_locomotion_gait(
                p_root.current_pose,
                &player_pose_code,
                p_root.gait.phase_rad,
                p_root.gait.blend,
                p_root.gait.strafe_ratio,
            );
            let idle_weight = if time_flowing {
                (1.0 - p_root.gait.blend)
                    * if matches!(
                        player_pose_code.as_str(),
                        "OBSERVE" | "TARGET_SELECT" | "GUARD_COUNTER"
                    ) {
                        1.0
                    } else {
                        0.35
                    }
            } else {
                0.0
            };
            active_player_pose = Some(apply_idle_combat_rhythm(
                with_gait,
                &player_pose_code,
                elapsed_s,
                idle_weight,
            ));
        }
        if let Some(mat) = materials.get_mut(&p_root.body_material) {
            mat.base_color = player_state_color_from_label(&player_pose_code);
        }
    }

    // 3. Update MainSceneCamera transform
    let is_replay_free_cam =
        client.is_replay_mode() && client.replay.camera_mode == ReplayCameraMode::Free;
    if is_replay_free_cam && !client.replay.free_camera.initialized {
        client.replay.free_camera.look_at_focus(player_pos);
    }

    let desired_cam_tf = if client.is_title_phase() {
        let title_orbit = (time.elapsed_secs() * 0.22) % TAU;
        replay_orbit_camera_transform(player_pos, title_orbit)
    } else if client.is_replay_mode() {
        match client.replay.camera_mode {
            ReplayCameraMode::TopDown => replay_topdown_camera_transform(player_pos),
            ReplayCameraMode::ThirdPersonOrbit => {
                replay_orbit_camera_transform(player_pos, client.replay.orbit_angle_rad)
            }
            ReplayCameraMode::Free => replay_free_camera_transform(
                client.replay.free_camera.position,
                client.replay.free_camera.yaw_rad,
                client.replay.free_camera.pitch_rad,
            ),
        }
    } else {
        match client.live_camera {
            LiveCameraMode::FirstPerson => {
                first_person_camera_transform(player_pos, look_angle_deg)
            }
            LiveCameraMode::ThirdPerson => {
                third_person_camera_transform(player_pos, look_angle_deg)
            }
        }
    };

    for mut cam_tf in &mut cam_q {
        if snap || is_replay_free_cam {
            *cam_tf = desired_cam_tf;
        } else {
            cam_tf.translation = cam_tf.translation.lerp(desired_cam_tf.translation, blend);
            cam_tf.rotation = cam_tf.rotation.slerp(desired_cam_tf.rotation, blend);
        }
    }

    // 4. Reconcile spawned EnemyVisualRoot entities (spawn missing, despawn stale or duplicate)
    let active_ids: HashSet<EntityId> = enemy_targets.iter().map(|t| t.id).collect();
    let mut existing_ids = HashSet::new();
    for (entity, root, _) in &enemy_roots {
        if !active_ids.contains(&root.enemy_id) || !existing_ids.insert(root.enemy_id) {
            commands.entity(entity).despawn_recursive();
        }
    }

    if let Some(ref assets) = humanoid_assets {
        for target in &enemy_targets {
            if !existing_ids.contains(&target.id) {
                if let Some(ref enemy_template) = target.template {
                    let tf = Transform::from_translation(sim_to_world_3d(target.pos, 0.0))
                        .with_rotation(facing_quat_from_sim(target.pos, player_pos));
                    spawn_enemy_humanoid(&mut commands, &mut materials, assets, enemy_template, tf);
                }
            }
        }
    }

    // 5. Interpolate enemy root transforms, material colors, and pose joints
    let mut interpolated_poses = std::collections::HashMap::new();
    for (_, mut root, mut tf) in &mut enemy_roots {
        if let Some(target) = enemy_targets.iter().find(|t| t.id == root.enemy_id) {
            root.profile = target.profile;
            let desired_pos = sim_to_world_3d(target.pos, 0.0);
            let is_downed = matches!(target.spec.state_code, "NEUTRALIZED" | "KNOCKDOWN");

            if snap {
                let snapped_pose = if target.spec.state_code.starts_with("STAGGER") {
                    if let Some(impact) = target.last_impact {
                        apply_action_reaction_physics(
                            target.spec.pose,
                            impact.impulse,
                            impact.height_factor,
                            impact.lateral_torque,
                            target.action_phase.unwrap_or(0.0),
                        )
                    } else {
                        target.spec.pose
                    }
                } else {
                    target.spec.pose
                };
                tf.translation = desired_pos;
                tf.rotation = facing_quat_from_sim(target.pos, player_pos);
                root.gait.reset(desired_pos);
                root.was_downed = is_downed;
                root.downed_progress = if is_downed { 1.0 } else { 0.0 };
                root.fall_start_pose = snapped_pose;
                root.current_pose = snapped_pose;
                root.current_srgb = target.spec.base_srgb;
                root.current_emissive = target.spec.emissive_linear;
                interpolated_poses.insert(root.enemy_id, root.current_pose);
            } else {
                tf.translation = tf.translation.lerp(desired_pos, blend);
                // Once downed on the dojo mat, freeze ground yaw so the fallen body doesn't spin as the player walks around it
                if !is_downed || root.downed_progress < 0.25 {
                    let desired_rot = facing_quat_from_sim(target.pos, player_pos);
                    tf.rotation = tf.rotation.slerp(desired_rot, blend);
                }

                root.gait.update(tf.translation, tf.rotation, dt, !is_downed);

                let final_pose = if is_downed {
                    if !root.was_downed {
                        root.was_downed = true;
                        root.downed_progress = 0.0;
                        root.fall_start_pose = root.current_pose;
                    }
                    root.downed_progress = (root.downed_progress + dt * 2.35).clamp(0.0, 1.0);
                    let collapsed = collapse_pose_for_progress(
                        root.fall_start_pose,
                        target.spec.pose,
                        root.downed_progress,
                    );
                    root.current_pose = if target.spec.state_code == "KNOCKDOWN" {
                        if let Some(phase_t) = target.action_phase {
                            if phase_t >= 0.76 {
                                let recover_pose = pose_and_style_for_profile_state_label(
                                    "RECOVER",
                                    target.profile,
                                )
                                .pose;
                                let u = ((phase_t - 0.76) / 0.24).clamp(0.0, 1.0);
                                getup_pose_for_progress(collapsed, recover_pose, u)
                            } else {
                                collapsed
                            }
                        } else {
                            collapsed
                        }
                    } else {
                        collapsed
                    };
                    root.current_pose
                } else {
                    root.was_downed = false;
                    root.downed_progress = 0.0;
                    let mut phased_target = match target.action_phase {
                        Some(phase_t) => enemy_pose_for_profile_action_phase(
                            target.spec.state_code,
                            target.spec.pose,
                            target.profile,
                            phase_t,
                        ),
                        None => target.spec.pose,
                    };
                    if target.spec.state_code.starts_with("STAGGER") {
                        if let Some(impact) = target.last_impact {
                            phased_target = apply_action_reaction_physics(
                                phased_target,
                                impact.impulse,
                                impact.height_factor,
                                impact.lateral_torque,
                                target.action_phase.unwrap_or(0.0),
                            );
                        }
                    }
                    let e_pose_blend = if target.spec.state_code == "STRIKE"
                        || target.spec.state_code.starts_with("STAGGER")
                    {
                        exp_smoothing_alpha(24.0, dt)
                    } else {
                        blend
                    };
                    root.current_pose = root.current_pose.lerp(phased_target, e_pose_blend);
                    let with_gait = apply_locomotion_gait(
                        root.current_pose,
                        target.spec.state_code,
                        root.gait.phase_rad,
                        root.gait.blend,
                        root.gait.strafe_ratio,
                    );
                    let phase_offset = (root.enemy_id as f32) * 1.37;
                    let idle_weight = if time_flowing {
                        (1.0 - root.gait.blend)
                            * if matches!(target.spec.state_code, "STALK" | "GUARD" | "BLOCKED") {
                                1.0
                            } else {
                                0.35
                            }
                    } else {
                        0.0
                    };
                    apply_idle_combat_rhythm(
                        with_gait,
                        target.spec.state_code,
                        elapsed_s + phase_offset,
                        idle_weight,
                    )
                };

                for c in 0..3 {
                    root.current_srgb[c] +=
                        (target.spec.base_srgb[c] - root.current_srgb[c]) * blend;
                    root.current_emissive[c] +=
                        (target.spec.emissive_linear[c] - root.current_emissive[c]) * blend;
                }
                interpolated_poses.insert(root.enemy_id, final_pose);
            }

            if let Some(mat) = materials.get_mut(&root.body_material) {
                mat.base_color = Color::srgb(
                    root.current_srgb[0],
                    root.current_srgb[1],
                    root.current_srgb[2],
                );
                mat.emissive = bevy::color::LinearRgba::rgb(
                    root.current_emissive[0],
                    root.current_emissive[1],
                    root.current_emissive[2],
                );
            }
        }
    }

    for (mut j_tf, pivot, torso, head, arm, elbow, hip, knee, ankle) in &mut joints.p0() {
        if let Some(pivot) = pivot {
            if let Some(pose) = interpolated_poses.get(&pivot.enemy_id) {
                j_tf.translation = pose.pivot_translation();
                j_tf.rotation = pose.pivot_rotation();
            }
        } else if let Some(torso) = torso {
            if let Some(pose) = interpolated_poses.get(&torso.enemy_id) {
                j_tf.rotation = pose.waist_rotation();
            }
        } else if let Some(head) = head {
            if let Some(pose) = interpolated_poses.get(&head.enemy_id) {
                j_tf.rotation = pose.head_rotation();
            }
        } else if let Some(arm) = arm {
            if let Some(pose) = interpolated_poses.get(&arm.enemy_id) {
                j_tf.rotation = if arm.is_left {
                    pose.left_arm_rotation()
                } else {
                    pose.right_arm_rotation()
                };
            }
        } else if let Some(elbow) = elbow {
            if let Some(pose) = interpolated_poses.get(&elbow.enemy_id) {
                j_tf.rotation = if elbow.is_left {
                    pose.left_elbow_rotation()
                } else {
                    pose.right_elbow_rotation()
                };
            }
        } else if let Some(hip) = hip {
            if let Some(pose) = interpolated_poses.get(&hip.enemy_id) {
                j_tf.rotation = if hip.is_left {
                    pose.left_hip_rotation()
                } else {
                    pose.right_hip_rotation()
                };
            }
        } else if let Some(knee) = knee {
            if let Some(pose) = interpolated_poses.get(&knee.enemy_id) {
                j_tf.rotation = if knee.is_left {
                    pose.left_knee_rotation()
                } else {
                    pose.right_knee_rotation()
                };
            }
        } else if let Some(ankle) = ankle {
            if let Some(pose) = interpolated_poses.get(&ankle.enemy_id) {
                j_tf.rotation = if ankle.is_left {
                    pose.left_ankle_rotation()
                } else {
                    pose.right_ankle_rotation()
                };
            }
        }
    }

    if let Some(pose) = active_player_pose {
        for (mut j_tf, pivot, torso, head, arm, elbow, hip, knee, ankle) in &mut joints.p1() {
            if pivot.is_some() {
                j_tf.translation = pose.pivot_translation();
                j_tf.rotation = pose.pivot_rotation();
            } else if torso.is_some() {
                j_tf.rotation = pose.waist_rotation();
            } else if head.is_some() {
                j_tf.rotation = pose.head_rotation();
            } else if let Some(arm) = arm {
                j_tf.rotation = if arm.is_left {
                    pose.left_arm_rotation()
                } else {
                    pose.right_arm_rotation()
                };
            } else if let Some(elbow) = elbow {
                j_tf.rotation = if elbow.is_left {
                    pose.left_elbow_rotation()
                } else {
                    pose.right_elbow_rotation()
                };
            } else if let Some(hip) = hip {
                j_tf.rotation = if hip.is_left {
                    pose.left_hip_rotation()
                } else {
                    pose.right_hip_rotation()
                };
            } else if let Some(knee) = knee {
                j_tf.rotation = if knee.is_left {
                    pose.left_knee_rotation()
                } else {
                    pose.right_knee_rotation()
                };
            } else if let Some(ankle) = ankle {
                j_tf.rotation = if ankle.is_left {
                    pose.left_ankle_rotation()
                } else {
                    pose.right_ankle_rotation()
                };
            }
        }
    }

    for (hl, mut vis) in &mut target_highlights {
        let selected = enemy_targets
            .iter()
            .any(|t| t.id == hl.enemy_id && t.is_selected_target);
        vis.set_if_neq(if selected {
            Visibility::Visible
        } else {
            Visibility::Hidden
        });
    }

    // 6. Toggle Open-Palm vs Clenched-Fist visuals for player (Krav Maga default open-hand) and enemies
    let desired_player_hand = player_hand_shape_for_state_label(&player_pose_code);
    for (hand, mut vis) in &mut player_hands {
        vis.set_if_neq(if hand.shape == desired_player_hand {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
    for (hand, mut vis) in &mut enemy_hands {
        let desired_enemy_hand = enemy_targets
            .iter()
            .find(|t| t.id == hand.enemy_id)
            .map(|t| {
                enemy_hand_shape_for_profile_state_label(
                    t.spec.state_code,
                    t.profile,
                    hand.is_left,
                )
            })
            .unwrap_or(crate::model::HandShape::Fist);
        vis.set_if_neq(if hand.shape == desired_enemy_hand {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }

    // 7. Synchronize right-hand 3D weapon visibility with live/replay EnemyProfile.weapon
    //    (disarming to EnemyWeapon::Unarmed hides all weapon assemblies immediately).
    for (weapon_vis, mut vis) in &mut enemy_weapons {
        let active_weapon = enemy_targets
            .iter()
            .find(|t| t.id == weapon_vis.enemy_id)
            .map(|t| t.profile.weapon)
            .unwrap_or(EnemyWeapon::Unarmed);
        vis.set_if_neq(if active_weapon == weapon_vis.weapon {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
}

/// Renders the terrain-bounded 1m floor grid, crisp concentric distance rings (`0.5m`, `1.0m`, `1.5m`, `4.0m`),
/// discovered exit zone outlines, forward-FOV range markers, `±55°` FOV boundary rays,
/// blind-spot warning arcs, and replay trail.
pub fn draw_dojo_and_range_gizmos(mut gizmos: Gizmos, client: Res<ClientState>) {
    let replay_frame = if client.is_replay_mode() {
        client.active_replay_frame()
    } else {
        None
    };
    let terrain_owned: TerrainMap;
    let terrain: &TerrainMap = if let Some(frame) = replay_frame {
        if frame.terrain_preset == client.world.terrain.preset {
            &client.world.terrain
        } else {
            terrain_owned = TerrainMap::from_preset(frame.terrain_preset);
            &terrain_owned
        }
    } else {
        &client.world.terrain
    };
    let min_x = terrain.bounds_min.x;
    let max_x = terrain.bounds_max.x;
    let min_z = -terrain.bounds_max.y;
    let max_z = -terrain.bounds_min.y;

    // 1. Terrain-fitted 1m x 1m floor grid
    let grid_y = 0.004;
    let ix_min = min_x.ceil() as i32;
    let ix_max = max_x.floor() as i32;
    let iz_min = min_z.ceil() as i32;
    let iz_max = max_z.floor() as i32;

    for i in ix_min..=ix_max {
        let x = i as f32;
        let line_color = if i == 0 {
            Color::srgba(0.38, 0.50, 0.66, 0.60)
        } else {
            Color::srgba(0.26, 0.32, 0.40, 0.36)
        };
        gizmos.line(Vec3::new(x, grid_y, min_z), Vec3::new(x, grid_y, max_z), line_color);
    }
    for k in iz_min..=iz_max {
        let z = k as f32;
        let line_color = if k == 0 {
            Color::srgba(0.38, 0.50, 0.66, 0.60)
        } else {
            Color::srgba(0.26, 0.32, 0.40, 0.36)
        };
        gizmos.line(Vec3::new(min_x, grid_y, z), Vec3::new(max_x, grid_y, z), line_color);
    }

    // 1b. Discovered exit floor perimeter gizmo (never drawn for undiscovered exits)
    for exit in &terrain.exits {
        let (discovered, blocked) = if let Some(frame) = replay_frame {
            let disc = frame.discovered_exit_ids.contains(&exit.id);
            let blk = disc && find_replay_exit_blocking_enemy(frame, exit, terrain).is_some();
            (disc, blk)
        } else {
            let disc = exit.discovered;
            let blk = disc
                && find_exit_blocking_enemy(client.world.player.pos, &client.world.enemies, exit, terrain)
                    .is_some();
            (disc, blk)
        };
        if discovered {
            let e_min = exit.min();
            let e_max = exit.max();
            let y_g = 0.032;
            let c0 = sim_to_world_3d(SimVec2::new(e_min.x, e_min.y), y_g);
            let c1 = sim_to_world_3d(SimVec2::new(e_max.x, e_min.y), y_g);
            let c2 = sim_to_world_3d(SimVec2::new(e_max.x, e_max.y), y_g);
            let c3 = sim_to_world_3d(SimVec2::new(e_min.x, e_max.y), y_g);
            let col = if blocked {
                Color::srgba(1.0, 0.38, 0.16, 0.96)
            } else {
                Color::srgba(0.18, 0.98, 0.58, 0.96)
            };
            gizmos.linestrip([c0, c1, c2, c3, c0], col);
        }
    }

    let (player_pos, look_angle_deg) = if client.is_replay_mode() {
        client
            .active_replay_frame()
            .map(|f| (f.player_pos, f.look_angle_deg))
            .unwrap_or((client.world.player.pos, client.world.player.look_angle_deg))
    } else {
        (client.world.player.pos, client.world.player.look_angle_deg)
    };

    let center = sim_to_world_3d(player_pos, 0.02);

    // 2. Concentric 3D gizmo circles at 0.5m, 1.0m, 1.5m, 4.0m + forward-FOV elevated ticks
    for (radius, _, rgb) in TACTICAL_RINGS {
        let color = Color::srgba(rgb[0], rgb[1], rgb[2], 0.92);
        let iso = Isometry3d::new(center, Quat::from_rotation_x(FRAC_PI_2));
        gizmos.circle(iso, radius, color).resolution(64);

        // Subtle forward-arc waist-height holo-ticks for close rings (0.5m & 1.0m) so they remain
        // visible in 1st-person view even at y = 1.65m eye height.
        if radius <= 1.05 {
            let arc_y = if radius <= 0.55 { 1.08 } else { 0.78 };
            let arc_points: Vec<Vec3> = (-6..=6)
                .map(|step| {
                    let ang = look_angle_deg + (step as f32) * 5.0;
                    let dir = forward_dir_from_look_deg(ang);
                    sim_to_world_3d(player_pos, arc_y) + dir * radius
                })
                .collect();
            gizmos.linestrip(
                arc_points,
                Color::srgba(rgb[0], rgb[1], rgb[2], 0.55),
            );
        }
    }

    // 3. Player ±55° FOV boundary rays on the dojo floor
    let left_ray = forward_dir_from_look_deg(look_angle_deg + FOV_HALF_ANGLE_DEG);
    let right_ray = forward_dir_from_look_deg(look_angle_deg - FOV_HALF_ANGLE_DEG);
    let fov_color = Color::srgba(0.45, 0.86, 1.0, 0.65);
    gizmos.line(center, center + left_ray * ESCAPE_DISTANCE_M, fov_color);
    gizmos.line(center, center + right_ray * ESCAPE_DISTANCE_M, fov_color);

    // 4. Blind-spot directional warning arcs around player during combat
    if !client.is_replay_mode() {
        let snap = HudSnapshot::from_world(&client.world, UiLocale::En);
        let draw_sector_arc =
            |gizmos: &mut Gizmos, base_deg: f32, half_span: f32, urgent: bool| {
                let col = if urgent {
                    Color::srgba(1.0, 0.22, 0.22, 0.95)
                } else {
                    Color::srgba(1.0, 0.72, 0.16, 0.85)
                };
                let pts: Vec<Vec3> = (-8..=8)
                    .map(|k| {
                        let a = look_angle_deg + base_deg + (k as f32 / 8.0) * half_span;
                        sim_to_world_3d(player_pos, 0.95) + forward_dir_from_look_deg(a) * 0.72
                    })
                    .collect();
                gizmos.linestrip(pts, col);
            };

        if snap.blind_spot.has_left_warning() {
            draw_sector_arc(&mut gizmos, 95.0, 32.0, snap.blind_spot.left_urgent_cue);
        }
        if snap.blind_spot.has_right_warning() {
            draw_sector_arc(&mut gizmos, -95.0, 32.0, snap.blind_spot.right_urgent_cue);
        }
        if snap.blind_spot.has_rear_warning() {
            draw_sector_arc(&mut gizmos, 180.0, 38.0, snap.blind_spot.rear_urgent_cue);
        }
    } else {
        // 5. Replay mode: draw player's movement trail across recorded ReplayBuffer frames
        let trail: Vec<Vec3> = client
            .world
            .replay
            .frames()
            .iter()
            .map(|f| sim_to_world_3d(f.player_pos, 0.05))
            .collect();
        if trail.len() >= 2 {
            gizmos.linestrip(trail, Color::srgba(0.28, 0.92, 0.72, 0.80));
        }
    }
}
