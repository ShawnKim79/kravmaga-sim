//! 1st-person / 3rd-person / 3D Replay `Camera3d`, dojo floor plane, distance rings
//! (`0.5m` grapple, `1.0m` close combat, `1.5m` melee, `4.0m` escape), 3D gizmos,
//! and real-time / replay `SimulationWorld` -> ECS transform & pose synchronization.

use std::collections::HashSet;
use std::f32::consts::{FRAC_PI_2, TAU};

use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::math::Isometry3d;
use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use game_core::combat::{CLOSE_COMBAT_RANGE_M, ESCAPE_DISTANCE_M, GRAPPLE_RANGE_M, MELEE_RANGE_M};
use game_core::fov::FOV_HALF_ANGLE_DEG;
use game_core::state::{Enemy, EnemyProfile, EnemyWeapon, EntityId, ImpactPhysics, Vec2 as SimVec2};

use crate::coords::{
    facing_quat_from_sim, first_person_camera_transform, forward_dir_from_look_deg,
    look_quat_from_angle_deg, replay_free_camera_transform, replay_orbit_camera_transform,
    replay_topdown_camera_transform, sim_to_world_3d, third_person_camera_transform,
    vertical_fov_from_horizontal_deg, DEFAULT_ASPECT_RATIO, PLAYER_HORIZONTAL_FOV_DEG,
};
use crate::model::{
    apply_action_reaction_physics, apply_idle_combat_rhythm, apply_locomotion_gait,
    collapse_pose_for_progress, enemy_hand_shape_for_profile_state_label,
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
use crate::state::{ClientState, HudSnapshot, LiveCameraMode, ReplayCameraMode, UiLocale};

/// Marker for the primary 3D scene camera (`Camera3d`).
#[derive(Component, Debug, Clone, Copy)]
pub struct MainSceneCamera;

/// Anchor entity centered at the player's ground coordinate carrying 3D distance ring meshes.
#[derive(Component, Debug, Clone, Copy)]
pub struct RangeRingAnchor;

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

    // Outer dojo floor + inner tatami mat plane
    let outer_floor_mesh = meshes.add(Plane3d::default().mesh().size(28.0, 28.0));
    let outer_floor_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.11, 0.13, 0.16),
        perceptual_roughness: 0.88,
        ..default()
    });
    commands.spawn((
        Mesh3d(outer_floor_mesh),
        MeshMaterial3d(outer_floor_mat),
        Transform::from_xyz(0.0, -0.005, 0.0),
    ));

    let tatami_mesh = meshes.add(Plane3d::default().mesh().size(14.0, 14.0));
    let tatami_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.16, 0.19, 0.23),
        perceptual_roughness: 0.82,
        ..default()
    });
    commands.spawn((
        Mesh3d(tatami_mesh),
        MeshMaterial3d(tatami_mat),
        Transform::from_xyz(0.0, 0.0, 0.0),
    ));

    // Dojo perimeter pillars (8 landmarks around r = 7.2m for clear spatial orientation on head turns)
    let pillar_mesh = meshes.add(Cylinder::new(0.12, 2.8));
    let pillar_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.24, 0.28, 0.34),
        perceptual_roughness: 0.65,
        ..default()
    });
    let cap_mesh = meshes.add(Sphere::new(0.15));
    for i in 0..8 {
        let angle = (i as f32) * TAU / 8.0;
        let px = angle.cos() * 7.2;
        let pz = angle.sin() * 7.2;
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
        commands.spawn((
            Mesh3d(pillar_mesh.clone()),
            MeshMaterial3d(pillar_mat.clone()),
            Transform::from_xyz(px, 1.4, pz),
        ));
        commands.spawn((
            Mesh3d(cap_mesh.clone()),
            MeshMaterial3d(cap_mat),
            Transform::from_xyz(px, 2.88, pz),
        ));
    }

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

/// Renders the 3D dojo floor grid, crisp concentric distance rings (`0.5m`, `1.0m`, `1.5m`, `4.0m`),
/// forward-FOV range markers, `±55°` FOV boundary rays, blind-spot warning arcs, and replay trail.
pub fn draw_dojo_and_range_gizmos(mut gizmos: Gizmos, client: Res<ClientState>) {
    // 1. Dojo 1m x 1m floor grid (-7m..=7m)
    let grid_half = 7;
    let grid_y = 0.004;
    for i in -grid_half..=grid_half {
        let coord = i as f32;
        let is_axis = i == 0;
        let line_color = if is_axis {
            Color::srgba(0.38, 0.50, 0.66, 0.65)
        } else {
            Color::srgba(0.26, 0.32, 0.40, 0.40)
        };
        gizmos.line(
            Vec3::new(-grid_half as f32, grid_y, coord),
            Vec3::new(grid_half as f32, grid_y, coord),
            line_color,
        );
        gizmos.line(
            Vec3::new(coord, grid_y, -grid_half as f32),
            Vec3::new(coord, grid_y, grid_half as f32),
            line_color,
        );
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
