//! Unit and headless Bevy ECS integration tests for `bevy_client`:
//! - `game_core::Vec2` <-> Bevy 3D coordinate, yaw/facing quaternion, and ±55° horizontal-to-vertical FOV math
//! - All 10 `EnemyState` color & articulated humanoid pose mappings + interpolation
//! - `HudSnapshot` blind-spot (`OUT_OF_FOV`) sector warnings, `ESCAPE` unlock, and `is_healthy()` anomaly badges
//! - Headless Bevy `App` 3D scene & `ReplayBuffer` frame synchronization (`step_prev`, `step_next`, `autoplay`)

use std::collections::HashSet;
use std::time::Duration;

use bevy::prelude::*;
use game_core::combat::{
    GameOutcome, CLOSE_COMBAT_RANGE_M, ESCAPE_DISTANCE_M, GRAPPLE_RANGE_M, MELEE_RANGE_M,
};
use game_core::fov::{audio_sector, AudioSector, BlindSpotCue, FOV_HALF_ANGLE_DEG};
use game_core::log::enemy_state_label;
use game_core::state::{Enemy, EnemyRole, EnemyState, HitReactionKind, Player, StrikeZone, Vec2 as SimVec2};
use game_core::timeline::PlayerCommand;
use game_core::SimulationWorld;

use crate::coords::{
    facing_quat_from_sim, first_person_camera_transform, forward_dir_from_look_deg,
    look_quat_from_angle_deg, sim_to_world_3d, third_person_camera_transform,
    vertical_fov_from_horizontal_deg, world_3d_to_sim, DEFAULT_ASPECT_RATIO, PLAYER_EYE_HEIGHT_M,
    PLAYER_HORIZONTAL_FOV_DEG,
};
use crate::model::{
    player_guard_pose, player_pose_for_state_label, pose_and_style_for_enemy_state,
    pose_and_style_for_state_label, validate_pose_biomechanics, validate_rig_global_transforms,
    EnemyArmJoint, EnemyElbowJoint, EnemyHeadJoint, EnemyHipJoint, EnemyKneeJoint, EnemyPosePivot,
    EnemyPoseSpec, EnemyTorsoJoint, EnemyVisualRoot, HumanoidMeshAssets, PlayerArmJoint,
    PlayerElbowJoint, PlayerHeadJoint, PlayerHipJoint, PlayerKneeJoint, PlayerPosePivot,
    PlayerTorsoJoint, PlayerVisualRoot, RigKinematicsMetrics,
};
use crate::scene::{MainSceneCamera, RangeRingAnchor, TACTICAL_RINGS};
use crate::state::{replay_frame_at, ClientState, HudSnapshot, LiveCameraMode, ReplayCameraMode, UiLocale};
use crate::{ClientSystemSet, CoreScenePlugin};

#[test]
fn sim_to_world_3d_roundtrip_preserves_distances_and_camera_handedness() {
    let samples = [
        SimVec2::new(0.0, 0.0),
        SimVec2::new(2.2, 0.2),
        SimVec2::new(1.5, 2.4),
        SimVec2::new(3.2, -1.8),
        SimVec2::new(-4.5, -2.75),
    ];

    for p in samples {
        let w = sim_to_world_3d(p, PLAYER_EYE_HEIGHT_M);
        assert!((w.y - 1.65).abs() < 1e-6);
        let back = world_3d_to_sim(w);
        assert!((back.x - p.x).abs() < 1e-6);
        assert!((back.y - p.y).abs() < 1e-6);
    }

    // Isometric ground distance preservation
    let a = SimVec2::new(-1.2, 0.8);
    let b = SimVec2::new(2.4, -1.9);
    let d_sim = a.distance(b);
    let d_3d = sim_to_world_3d(a, 0.0).distance(sim_to_world_3d(b, 0.0));
    assert!((d_sim - d_3d).abs() < 1e-5);

    // Verify 0° faces +X, +90° (Left) faces -Z, and AudioSector::Left projects onto camera-left (-X in camera local space)
    let player_pos = SimVec2::ZERO;
    let look_deg = 0.0;
    let cam_yaw_tf = Transform::from_translation(sim_to_world_3d(player_pos, PLAYER_EYE_HEIGHT_M))
        .with_rotation(look_quat_from_angle_deg(look_deg));

    let fwd = cam_yaw_tf.forward().as_vec3();
    assert!((fwd - Vec3::X).length() < 1e-5, "0° must face +X, got {fwd:?}");
    assert!(
        (forward_dir_from_look_deg(90.0) - Vec3::NEG_Z).length() < 1e-5,
        "+90° (TurnHead Left) must point along -Z"
    );

    let left_enemy = SimVec2::new(0.5, 2.0);
    let right_enemy = SimVec2::new(0.5, -2.0);
    assert_eq!(audio_sector(player_pos, look_deg, left_enemy), AudioSector::Left);
    assert_eq!(audio_sector(player_pos, look_deg, right_enemy), AudioSector::Right);

    let inv_cam = cam_yaw_tf.compute_matrix().inverse();
    let left_in_cam = inv_cam.transform_point3(sim_to_world_3d(left_enemy, PLAYER_EYE_HEIGHT_M));
    let right_in_cam = inv_cam.transform_point3(sim_to_world_3d(right_enemy, PLAYER_EYE_HEIGHT_M));
    assert!(
        left_in_cam.x < 0.0,
        "AudioSector::Left enemy must lie on camera's left (-X), got {left_in_cam:?}"
    );
    assert!(
        right_in_cam.x > 0.0,
        "AudioSector::Right enemy must lie on camera's right (+X), got {right_in_cam:?}"
    );

    // Enemy facing quaternion aims enemy's local -Z directly toward player
    let enemy_pos = SimVec2::new(2.2, 1.4);
    let enemy_rot = facing_quat_from_sim(enemy_pos, player_pos);
    let enemy_fwd = (enemy_rot * Vec3::NEG_Z).normalize();
    let expected_dir = (sim_to_world_3d(player_pos, 0.0) - sim_to_world_3d(enemy_pos, 0.0)).normalize();
    assert!((enemy_fwd - expected_dir).length() < 1e-5);
}

#[test]
fn horizontal_fov_110_deg_converts_accurately_to_vertical_fov_across_aspects() {
    assert!((PLAYER_HORIZONTAL_FOV_DEG - 110.0).abs() < 1e-5);
    assert!((FOV_HALF_ANGLE_DEG - 55.0).abs() < 1e-5);

    for aspect in [4.0 / 3.0, DEFAULT_ASPECT_RATIO, 21.0 / 9.0] {
        let vfov = vertical_fov_from_horizontal_deg(PLAYER_HORIZONTAL_FOV_DEG, aspect);
        let recovered_tan_half_h = aspect * (vfov * 0.5).tan();
        let expected_tan_half_h = FOV_HALF_ANGLE_DEG.to_radians().tan();
        assert!(
            (recovered_tan_half_h - expected_tan_half_h).abs() < 1e-5,
            "aspect={aspect}: recovered tan(hfov/2)={recovered_tan_half_h} != {expected_tan_half_h}"
        );
    }

    let cam_tf = first_person_camera_transform(SimVec2::new(1.0, -2.0), 35.0);
    assert!((cam_tf.translation.y - 1.65).abs() < 1e-6);
}

#[test]
fn tactical_rings_match_game_core_range_constants() {
    let radii: Vec<f32> = TACTICAL_RINGS.iter().map(|(r, _, _)| *r).collect();
    assert_eq!(
        radii,
        vec![
            GRAPPLE_RANGE_M,
            CLOSE_COMBAT_RANGE_M,
            MELEE_RANGE_M,
            ESCAPE_DISTANCE_M
        ]
    );
}

#[test]
fn all_ten_enemy_states_have_distinct_colors_and_coherent_3d_poses() {
    let states = [
        EnemyState::Stalk,
        EnemyState::Advance { remaining_ticks: 3 },
        EnemyState::Guard { remaining_ticks: 4 },
        EnemyState::Telegraph { remaining_ticks: 5 },
        EnemyState::Strike { remaining_ticks: 1 },
        EnemyState::Grapple { remaining_ticks: 4 },
        EnemyState::Recover { remaining_ticks: 6 },
        EnemyState::Stagger {
            remaining_ticks: 12,
            reaction: HitReactionKind::SnapBack,
        },
        EnemyState::Knockdown {
            remaining_ticks: 24,
        },
        EnemyState::Blocked,
        EnemyState::Neutralized,
    ];

    let mut color_keys = HashSet::new();
    for state in &states {
        let spec = pose_and_style_for_enemy_state(state);
        let label = enemy_state_label(state);
        let by_label = pose_and_style_for_state_label(label);
        assert_eq!(
            spec, by_label,
            "live EnemyState and ReplayFrame state_label must map to identical 3D visual spec"
        );
        let quantized = (
            (spec.base_srgb[0] * 1000.0).round() as i32,
            (spec.base_srgb[1] * 1000.0).round() as i32,
            (spec.base_srgb[2] * 1000.0).round() as i32,
        );
        assert!(
            color_keys.insert(quantized),
            "every EnemyState must have a distinct base color, duplicate on {label}"
        );
    }

    let stalk = pose_and_style_for_enemy_state(&EnemyState::Stalk).pose;
    let guard = pose_and_style_for_enemy_state(&EnemyState::Guard { remaining_ticks: 4 }).pose;
    let telegraph =
        pose_and_style_for_enemy_state(&EnemyState::Telegraph { remaining_ticks: 4 }).pose;
    let strike = pose_and_style_for_enemy_state(&EnemyState::Strike { remaining_ticks: 1 }).pose;
    let grapple = pose_and_style_for_enemy_state(&EnemyState::Grapple { remaining_ticks: 3 }).pose;
    let stagger = pose_and_style_for_enemy_state(&EnemyState::Stagger {
        remaining_ticks: 8,
        reaction: HitReactionKind::SnapBack,
    })
    .pose;
    let neutralized = pose_and_style_for_enemy_state(&EnemyState::Neutralized).pose;

    // Guard raises both arms significantly above Stalk stance and folds elbows into high shell
    assert!(guard.left_arm_euler[0] > stalk.left_arm_euler[0] + 0.8);
    assert!(guard.right_arm_euler[0] > stalk.right_arm_euler[0] + 0.8);
    assert!(guard.left_elbow_pitch_rad > 1.2 && guard.right_elbow_pitch_rad > 1.2);

    // Telegraph leans backward (> 0), coils waist, loads rear knee, and cocks right arm back (< 0)
    assert!(telegraph.torso_pitch_rad > 0.2);
    assert!(telegraph.right_arm_euler[0] < 0.0);
    assert!(telegraph.waist_euler[1] < -0.2);
    assert!(telegraph.right_knee_pitch_rad < -0.5);
    assert!(telegraph.head_euler[1] > 0.4);

    // Strike lunges forward (< 0), twists waist into extended right punch, and bends front knee
    assert!(strike.torso_pitch_rad < -0.25);
    assert!(strike.lunge_offset_z < -0.2);
    assert!(strike.right_arm_euler[0] > 1.5);
    assert!(strike.waist_euler[1] > 0.3);
    assert!(strike.right_elbow_pitch_rad < 0.2);
    assert!(strike.left_knee_pitch_rad < -0.7 && strike.right_knee_pitch_rad > -0.3);

    // Grapple drops hips & bends both knees deeply; Stagger snaps head & torso back; Neutralized lies flat
    assert!(grapple.hip_offset_y < -0.10 && grapple.torso_pitch_rad < -0.30);
    assert!(grapple.left_knee_pitch_rad < -0.9 && grapple.right_knee_pitch_rad < -0.9);
    assert!(stagger.torso_pitch_rad > 0.35 && stagger.lunge_offset_z > 0.10);
    assert!(stagger.head_euler[0] > 0.3 && stagger.waist_euler[0] > 0.1);
    assert!(neutralized.torso_pitch_rad > 1.40);

    // Pose interpolation midpoint check across shoulders, elbows, waist, hips, and knees
    let mid = stalk.lerp(guard, 0.5);
    assert!((mid.left_arm_euler[0] - (stalk.left_arm_euler[0] + guard.left_arm_euler[0]) * 0.5).abs() < 1e-5);
    assert!(
        (mid.left_elbow_pitch_rad
            - (stalk.left_elbow_pitch_rad + guard.left_elbow_pitch_rad) * 0.5)
            .abs()
            < 1e-5
    );
    assert!(
        (mid.waist_euler[0] - (stalk.waist_euler[0] + guard.waist_euler[0]) * 0.5).abs() < 1e-5
    );
    assert!(
        (mid.left_hip_euler[0] - (stalk.left_hip_euler[0] + guard.left_hip_euler[0]) * 0.5).abs()
            < 1e-5
    );
    assert!(
        (mid.left_knee_pitch_rad
            - (stalk.left_knee_pitch_rad + guard.left_knee_pitch_rad) * 0.5)
            .abs()
            < 1e-5
    );
}

#[test]
fn procedural_vf1_meshes_are_flat_shaded_with_outward_normals() {
    let mut meshes = Assets::<Mesh>::default();
    let mut materials = Assets::<StandardMaterial>::default();
    let assets = HumanoidMeshAssets::new(&mut meshes, &mut materials);

    let part_handles = [
        ("pelvis", &assets.pelvis_mesh),
        ("belt", &assets.belt_mesh),
        ("torso", &assets.torso_mesh),
        ("crest", &assets.crest_mesh),
        ("head", &assets.head_mesh),
        ("visor", &assets.visor_mesh),
        ("upper_arm", &assets.upper_arm_mesh),
        ("forearm", &assets.forearm_mesh),
        ("fist", &assets.fist_mesh),
        ("open_palm", &assets.open_palm_mesh),
        ("thumb", &assets.thumb_mesh),
        ("thigh", &assets.thigh_mesh),
        ("shin", &assets.shin_mesh),
        ("foot", &assets.foot_mesh),
        ("shoulder_joint", &assets.shoulder_joint_mesh),
        ("elbow_joint", &assets.elbow_joint_mesh),
        ("hip_joint", &assets.hip_joint_mesh),
        ("knee_joint", &assets.knee_joint_mesh),
    ];

    for (name, handle) in part_handles {
        let mesh = meshes.get(handle).expect("procedural mesh asset must exist");
        assert!(
            mesh.indices().is_none(),
            "{name} mesh must have duplicated non-indexed vertices for flat shading"
        );
        let positions = mesh
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .and_then(|a| a.as_float3())
            .expect("mesh must have float3 positions");
        let normals = mesh
            .attribute(Mesh::ATTRIBUTE_NORMAL)
            .and_then(|a| a.as_float3())
            .expect("mesh must have flat-computed float3 normals");
        assert_eq!(positions.len(), normals.len());
        assert!(positions.len() >= 12 && positions.len() % 3 == 0);

        let centroid = positions
            .iter()
            .fold(Vec3::ZERO, |acc, &p| acc + Vec3::from(p))
            / (positions.len() as f32);

        for tri in 0..(positions.len() / 3) {
            let base = tri * 3;
            let n0 = Vec3::from(normals[base]);
            let n1 = Vec3::from(normals[base + 1]);
            let n2 = Vec3::from(normals[base + 2]);
            assert!((n0.length() - 1.0).abs() < 1e-4, "{name} normal must be unit length");
            assert!(
                (n0 - n1).length() < 1e-4 && (n0 - n2).length() < 1e-4,
                "{name} triangle vertices must share flat normal"
            );

            let face_center = (Vec3::from(positions[base])
                + Vec3::from(positions[base + 1])
                + Vec3::from(positions[base + 2]))
                / 3.0;
            assert!(
                n0.dot(face_center - centroid) > 0.0,
                "{name} triangle {tri} normal {n0:?} points inward relative to centroid {centroid:?}"
            );
        }
    }
}

#[test]
fn hud_snapshot_tracks_blind_spot_cues_escape_unlock_and_anomaly_badges() {
    let mut world = SimulationWorld::default_1v3_scenario();
    world.pending_cues.push(BlindSpotCue::TelegraphAudio {
        enemy_id: 2,
        sector: AudioSector::Left,
    });

    let snap = HudSnapshot::from_world(&world, UiLocale::Ko);
    assert!(snap.is_healthy);
    assert!(!snap.escape_unlocked);
    assert_eq!(snap.visible_enemies.len(), 2); // Engager (#1) and Circler (#3) are within ±55°
    assert_eq!(snap.blind_spot.left_enemies, 1); // Flanker (#2) at (1.5, 2.4) is ~+58° -> Left blind spot
    assert!(snap.blind_spot.left_urgent_cue);
    assert!(snap.blind_spot.has_left_warning());

    // Unlock ESCAPE by moving all active enemies >= 4.0m away
    for e in &mut world.enemies {
        e.pos = SimVec2::new(5.0, 0.0);
    }
    let escaped_snap = HudSnapshot::from_world(&world, UiLocale::En);
    assert!(escaped_snap.escape_unlocked);

    // Inject minimum combat distance violation (< 0.35m) and verify anomaly badge detection
    world.enemies[0].pos = SimVec2::new(0.10, 0.0);
    world.audit_anomalies();
    let unhealthy_snap = HudSnapshot::from_world(&world, UiLocale::Ko);
    assert!(!unhealthy_snap.is_healthy);
    assert!(unhealthy_snap.health_report.anomaly_count >= 1);
}

#[test]
fn headless_bevy_app_synchronizes_3d_scene_and_post_combat_replay_frames() {
    let mut player = Player::new(SimVec2::ZERO, 0.0, 100);
    player.target_id = Some(1);
    let enemy = Enemy::new(1, "CloseDuelist", SimVec2::new(0.45, 0.0), 40, EnemyRole::Engager);
    let world = SimulationWorld::new(player, vec![enemy]);

    let mut app = App::new();
    app.add_plugins(MinimalPlugins)
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .insert_resource(ClientState::from_world(world))
        .add_plugins(CoreScenePlugin);

    // Initial Startup + Update tick
    app.update();

    // 1. Verify default live camera is tight 3rd-person over-the-shoulder view (60° vFOV)
    {
        assert_eq!(
            app.world().resource::<ClientState>().live_camera,
            LiveCameraMode::ThirdPerson
        );
        let mut cam_q = app
            .world_mut()
            .query_filtered::<(&Transform, &Projection), With<MainSceneCamera>>();
        let (cam_tf, proj) = cam_q.single(app.world());
        let expected_cam = third_person_camera_transform(SimVec2::ZERO, 0.0);
        assert!(
            (cam_tf.translation - expected_cam.translation).length() < 1e-5,
            "default camera must match tight 3rd-person view, got {:?}",
            cam_tf.translation
        );
        assert!((cam_tf.translation.y - 1.95).abs() < 1e-5);
        match proj {
            Projection::Perspective(persp) => {
                assert!((persp.fov - 60.0_f32.to_radians()).abs() < 1e-5);
            }
            other => panic!("expected Perspective projection, got {other:?}"),
        }

        let mut p_q = app
            .world_mut()
            .query_filtered::<&Visibility, With<PlayerVisualRoot>>();
        assert_eq!(*p_q.single(app.world()), Visibility::Visible);
    }

    // 2. Verify RangeRingAnchor has 4 child ring meshes & Enemy/Player rigs have 15+ articulated segments
    {
        let mut ring_q = app
            .world_mut()
            .query_filtered::<&Children, With<RangeRingAnchor>>();
        let children = ring_q.single(app.world());
        assert_eq!(children.len(), 4);

        let mut enemy_q = app
            .world_mut()
            .query::<(Entity, &EnemyVisualRoot, &Transform)>();
        let (e_entity, e_root, e_tf) = enemy_q.single(app.world());
        assert_eq!(e_root.enemy_id, 1);
        assert!(
            (e_tf.translation - Vec3::new(game_core::combat::MIN_COMBAT_DISTANCE_M, 0.0, 0.0))
                .length()
                < 1e-5
        );

        let pivot_count = app.world_mut().query::<&EnemyPosePivot>().iter(app.world()).count();
        let torso_count = app.world_mut().query::<&EnemyTorsoJoint>().iter(app.world()).count();
        let head_count = app.world_mut().query::<&EnemyHeadJoint>().iter(app.world()).count();
        let arm_count = app.world_mut().query::<&EnemyArmJoint>().iter(app.world()).count();
        let elbow_count = app.world_mut().query::<&EnemyElbowJoint>().iter(app.world()).count();
        let hip_count = app.world_mut().query::<&EnemyHipJoint>().iter(app.world()).count();
        let knee_count = app.world_mut().query::<&EnemyKneeJoint>().iter(app.world()).count();
        assert_eq!(pivot_count, 1);
        assert_eq!(torso_count, 1);
        assert_eq!(head_count, 1);
        assert_eq!(arm_count, 2);
        assert_eq!(elbow_count, 2);
        assert_eq!(hip_count, 2);
        assert_eq!(knee_count, 2);

        // Count mesh-bearing descendants on both enemy and player VF1 segmented rigs (>= 15)
        fn count_descendant_meshes(world: &World, root: Entity) -> usize {
            let mut count = usize::from(world.get::<Mesh3d>(root).is_some());
            if let Some(children) = world.get::<Children>(root) {
                for &child in children {
                    count += count_descendant_meshes(world, child);
                }
            }
            count
        }
        let enemy_mesh_count = count_descendant_meshes(app.world(), e_entity);
        assert!(
            enemy_mesh_count >= 15,
            "enemy VF1 rig must have >= 15 mesh segments, got {enemy_mesh_count}"
        );

        let p_entity = app
            .world_mut()
            .query_filtered::<Entity, With<PlayerVisualRoot>>()
            .single(app.world());
        let player_mesh_count = count_descendant_meshes(app.world(), p_entity);
        assert!(
            player_mesh_count >= 15,
            "player VF1 rig must have >= 15 mesh segments, got {player_mesh_count}"
        );
    }

    // 3. Toggle 1st-person live camera ('C') and verify eye height, ±55° hFOV, and hidden PlayerVisualRoot
    {
        let mut client = app.world_mut().resource_mut::<ClientState>();
        client.live_camera = LiveCameraMode::FirstPerson;
        client.snap_visuals = true;
    }
    app.update();
    {
        let mut cam_q = app
            .world_mut()
            .query_filtered::<(&Transform, &Projection), With<MainSceneCamera>>();
        let (cam_tf, proj) = cam_q.single(app.world());
        assert!((cam_tf.translation.y - PLAYER_EYE_HEIGHT_M).abs() < 1e-5);
        match proj {
            Projection::Perspective(persp) => {
                let expected_vfov =
                    vertical_fov_from_horizontal_deg(PLAYER_HORIZONTAL_FOV_DEG, DEFAULT_ASPECT_RATIO);
                assert!((persp.fov - expected_vfov).abs() < 1e-5);
            }
            other => panic!("expected Perspective projection, got {other:?}"),
        }

        let mut p_q = app
            .world_mut()
            .query_filtered::<&Visibility, With<PlayerVisualRoot>>();
        assert_eq!(*p_q.single(app.world()), Visibility::Hidden);
    }

    // Toggle back to 3rd-person live camera ('C') and verify PlayerVisualRoot becomes Visible
    {
        let mut client = app.world_mut().resource_mut::<ClientState>();
        client.live_camera = LiveCameraMode::ThirdPerson;
        client.snap_visuals = true;
    }
    app.update();
    {
        let mut p_q = app
            .world_mut()
            .query_filtered::<&Visibility, With<PlayerVisualRoot>>();
        assert_eq!(*p_q.single(app.world()), Visibility::Visible);
    }

    // 4. Drive combat to VictoryAllNeutralized via RTS stepping (Grapple -> High Strike)
    {
        let mut client = app.world_mut().resource_mut::<ClientState>();
        client.execute_command(PlayerCommand::Grapple { target_id: 1 });
        client.world.run_until_decision(40);
        for _ in 0..8 {
            if client.world.outcome != GameOutcome::Ongoing {
                break;
            }
            if matches!(client.world.player.state, game_core::state::PlayerState::Observe) {
                client.execute_command(PlayerCommand::Strike {
                    target_id: 1,
                    zone: StrikeZone::High,
                });
            }
            client.world.run_until_decision(40);
        }
        client.sync_mode_transition();
        assert_eq!(client.world.outcome, GameOutcome::VictoryAllNeutralized);
        assert!(client.is_replay_mode());
        // Pause auto-play at frame 0 first to test deterministic frame stepping
        client.replay.playing = false;
        client.replay.cursor = 0;
        client.replay.camera_mode = ReplayCameraMode::TopDown;
        client.snap_visuals = true;
    }
    app.update();

    let total_frames = app.world().resource::<ClientState>().world.replay.frames().len();
    assert!(total_frames >= 5, "expected multi-tick replay buffer, got {total_frames}");

    // Step forward (→) to the final frame and verify enemy humanoid adopts NEUTRALIZED downed pose
    {
        let mut client = app.world_mut().resource_mut::<ClientState>();
        for _ in 0..total_frames {
            client.replay.step_next(total_frames);
        }
        assert_eq!(client.replay.cursor, total_frames - 1);
        client.snap_visuals = true;
    }
    app.update();

    {
        let client = app.world().resource::<ClientState>();
        let last_frame = replay_frame_at(&client.world.replay, client.replay.cursor)
            .expect("last replay frame must exist");
        assert_eq!(last_frame.enemies[0].state_label, "NEUTRALIZED");
        let expected_enemy_3d = sim_to_world_3d(last_frame.enemies[0].pos, 0.0);

        let mut enemy_q = app
            .world_mut()
            .query::<(&EnemyVisualRoot, &Transform)>();
        let (e_root, e_tf) = enemy_q.single(app.world());
        assert!((e_tf.translation - expected_enemy_3d).length() < 1e-4);
        assert!(
            e_root.current_pose.torso_pitch_rad > 1.40,
            "final replay frame must synchronize enemy rig to NEUTRALIZED downed pose"
        );

        let expected_neutralized = pose_and_style_for_state_label("NEUTRALIZED").pose;
        let assert_rot_eq = |actual: Quat, expected: Quat, label: &str| {
            let dot_err = (1.0 - actual.dot(expected).abs()).abs();
            let angle = actual.angle_between(expected);
            assert!(
                dot_err < 1e-5 && angle < 2e-3,
                "{label} rotation mismatch: actual={actual:?} expected={expected:?} dot_err={dot_err} angle={angle}"
            );
        };

        let torso_tf = app
            .world_mut()
            .query_filtered::<&Transform, With<EnemyTorsoJoint>>()
            .single(app.world());
        assert_rot_eq(torso_tf.rotation, expected_neutralized.waist_rotation(), "torso");

        let head_tf = app
            .world_mut()
            .query_filtered::<&Transform, With<EnemyHeadJoint>>()
            .single(app.world());
        assert_rot_eq(head_tf.rotation, expected_neutralized.head_rotation(), "head");

        for (elbow, e_tf) in app
            .world_mut()
            .query::<(&EnemyElbowJoint, &Transform)>()
            .iter(app.world())
        {
            let target_rot = if elbow.is_left {
                expected_neutralized.left_elbow_rotation()
            } else {
                expected_neutralized.right_elbow_rotation()
            };
            assert_rot_eq(e_tf.rotation, target_rot, "elbow");
        }

        for (hip, h_tf) in app
            .world_mut()
            .query::<(&EnemyHipJoint, &Transform)>()
            .iter(app.world())
        {
            let target_rot = if hip.is_left {
                expected_neutralized.left_hip_rotation()
            } else {
                expected_neutralized.right_hip_rotation()
            };
            assert_rot_eq(h_tf.rotation, target_rot, "hip");
        }

        for (knee, k_tf) in app
            .world_mut()
            .query::<(&EnemyKneeJoint, &Transform)>()
            .iter(app.world())
        {
            let target_rot = if knee.is_left {
                expected_neutralized.left_knee_rotation()
            } else {
                expected_neutralized.right_knee_rotation()
            };
            assert_rot_eq(k_tf.rotation, target_rot, "knee");
        }

        let mut cam_q = app
            .world_mut()
            .query_filtered::<&Transform, With<MainSceneCamera>>();
        let cam_tf = cam_q.single(app.world());
        assert!(
            cam_tf.translation.y > 8.0,
            "TopDown 3D replay camera must be elevated above dojo, got y={}",
            cam_tf.translation.y
        );
    }

    // Step backward (←) and test Space auto-play timer progression
    {
        let mut client = app.world_mut().resource_mut::<ClientState>();
        client.replay.step_prev(total_frames);
        assert_eq!(client.replay.cursor, total_frames - 2);

        // Move to end, then toggle_autoplay (Space) -> must rewind to 0 and start playing
        client.replay.step_next(total_frames);
        assert_eq!(client.replay.cursor, total_frames - 1);
        client.replay.toggle_autoplay(total_frames);
        assert!(client.replay.playing);
        assert_eq!(client.replay.cursor, 0);

        client
            .replay
            .advance_by_delta(Duration::from_millis(250), total_frames);
        assert_eq!(client.replay.cursor, 2);
    }
}

#[derive(Resource, Default)]
struct TestPoseOverride(Option<EnemyPoseSpec>);

#[allow(clippy::type_complexity)]
fn apply_test_pose_override(
    override_pose: Res<TestPoseOverride>,
    mut joints: Query<(
        &mut Transform,
        Option<&EnemyPosePivot>,
        Option<&EnemyTorsoJoint>,
        Option<&EnemyHeadJoint>,
        Option<&EnemyArmJoint>,
        Option<&EnemyElbowJoint>,
        Option<&EnemyHipJoint>,
        Option<&EnemyKneeJoint>,
        Option<&crate::model::EnemyAnkleJoint>,
    )>,
) {
    let Some(pose) = override_pose.0 else {
        return;
    };
    for (mut j_tf, pivot, torso, head, arm, elbow, hip, knee, ankle) in &mut joints {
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

fn combat_transition_sequences() -> Vec<(&'static str, &'static str, bool)> {
    vec![
        // Stalk -> Telegraph -> Strike -> Recover -> Stalk
        ("STALK", "TELEGRAPH", true),
        ("TELEGRAPH", "STRIKE", true),
        ("STRIKE", "RECOVER", true),
        ("RECOVER", "STALK", true),
        // Stalk -> Guard -> Stagger -> Neutralized
        ("STALK", "GUARD", true),
        ("GUARD", "STAGGER", true),
        ("STALK", "STAGGER_DOUBLE_OVER", true),
        ("STALK", "STAGGER_GROIN_CLUTCH", true),
        ("STALK", "STAGGER_KNOCKBACK", true),
        ("STAGGER_KNOCKBACK", "KNOCKDOWN", false),
        ("KNOCKDOWN", "RECOVER", false),
        ("GUARD", "STAGGER_GUARD_FLINCH", true),
        ("STAGGER", "NEUTRALIZED", false),
        // Advance -> Grapple -> Recover
        ("ADVANCE", "GRAPPLE", true),
        ("GRAPPLE", "RECOVER", true),
    ]
}

#[test]
fn all_poses_and_combat_transitions_pass_biomechanical_rom_limits() {
    let all_states = [
        EnemyState::Stalk,
        EnemyState::Advance { remaining_ticks: 3 },
        EnemyState::Guard { remaining_ticks: 4 },
        EnemyState::Telegraph { remaining_ticks: 5 },
        EnemyState::Strike { remaining_ticks: 1 },
        EnemyState::Grapple { remaining_ticks: 4 },
        EnemyState::Recover { remaining_ticks: 6 },
        EnemyState::Stagger {
            remaining_ticks: 12,
            reaction: HitReactionKind::SnapBack,
        },
        EnemyState::Knockdown {
            remaining_ticks: 24,
        },
        EnemyState::Blocked,
        EnemyState::Neutralized,
    ];

    for state in &all_states {
        let label = enemy_state_label(state);
        let pose = pose_and_style_for_enemy_state(state).pose;
        let is_downed = matches!(
            state,
            EnemyState::Knockdown { .. } | EnemyState::Neutralized
        );
        validate_pose_biomechanics(label, &pose, is_downed)
            .unwrap_or_else(|e| panic!("ROM check failed: {e}"));
    }

    validate_pose_biomechanics("PLAYER_GUARD", &player_guard_pose(), false)
        .unwrap_or_else(|e| panic!("ROM check failed: {e}"));

    for (from_label, to_label, both_standing) in combat_transition_sequences() {
        let from_pose = pose_and_style_for_state_label(from_label).pose;
        let to_pose = pose_and_style_for_state_label(to_label).pose;
        let is_downed = !both_standing;
        for t in [0.25_f32, 0.50, 0.75] {
            let mid = from_pose.lerp(to_pose, t);
            let tag = format!("{from_label}->{to_label}@t={t:.2}");
            validate_pose_biomechanics(&tag, &mid, is_downed)
                .unwrap_or_else(|e| panic!("Transition ROM check failed: {e}"));
        }
    }

    // Negative sanity checks: validator must reject hyperextension
    let mut bad_elbow = player_guard_pose();
    bad_elbow.right_elbow_pitch_rad = -0.30;
    assert!(validate_pose_biomechanics("BAD_ELBOW", &bad_elbow, false).is_err());

    let mut bad_knee = player_guard_pose();
    bad_knee.left_knee_pitch_rad = 0.25;
    assert!(validate_pose_biomechanics("BAD_KNEE", &bad_knee, false).is_err());
}

#[test]
fn headless_rig_global_transform_validates_grounding_clipping_and_silhouette() {
    let mut player = Player::new(SimVec2::ZERO, 0.0, 100);
    player.target_id = Some(1);
    let enemy = Enemy::new(1, "KinematicsRig", SimVec2::new(1.2, 0.0), 60, EnemyRole::Engager);
    let world = SimulationWorld::new(player, vec![enemy]);

    let mut app = App::new();
    app.add_plugins((MinimalPlugins, HierarchyPlugin, TransformPlugin))
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .init_resource::<TestPoseOverride>()
        .insert_resource(ClientState::from_world(world))
        .add_plugins(CoreScenePlugin)
        .add_systems(
            Update,
            apply_test_pose_override.after(ClientSystemSet::SyncScene),
        );

    app.update();

    let extract_rig_metrics = |app: &mut App, label: &str, check_grounding: bool| -> Result<(RigKinematicsMetrics, Vec3, Vec3), String> {
        let world = app.world_mut();
        let torso_gtf = *world
            .query_filtered::<&GlobalTransform, With<EnemyTorsoJoint>>()
            .single(world);
        let head_gtf = *world
            .query_filtered::<&GlobalTransform, With<EnemyHeadJoint>>()
            .single(world);

        let mut left_elbow = None;
        let mut right_elbow = None;
        for (elbow, gtf) in world.query::<(&EnemyElbowJoint, &GlobalTransform)>().iter(world) {
            if elbow.is_left {
                left_elbow = Some(*gtf);
            } else {
                right_elbow = Some(*gtf);
            }
        }
        let mut left_knee = None;
        let mut right_knee = None;
        for (knee, gtf) in world.query::<(&EnemyKneeJoint, &GlobalTransform)>().iter(world) {
            if knee.is_left {
                left_knee = Some(*gtf);
            } else {
                right_knee = Some(*gtf);
            }
        }

        let metrics = validate_rig_global_transforms(
            label,
            &torso_gtf,
            &head_gtf,
            &left_elbow.expect("left elbow GlobalTransform"),
            &right_elbow.expect("right elbow GlobalTransform"),
            &left_knee.expect("left knee GlobalTransform"),
            &right_knee.expect("right knee GlobalTransform"),
            check_grounding,
        )?;
        Ok((metrics, torso_gtf.translation(), head_gtf.translation()))
    };

    // 1. Validate all 10 EnemyState poses driven by CoreScenePlugin
    let all_states = [
        EnemyState::Stalk,
        EnemyState::Advance { remaining_ticks: 3 },
        EnemyState::Guard { remaining_ticks: 4 },
        EnemyState::Telegraph { remaining_ticks: 5 },
        EnemyState::Strike { remaining_ticks: 1 },
        EnemyState::Grapple { remaining_ticks: 4 },
        EnemyState::Recover { remaining_ticks: 6 },
        EnemyState::Stagger {
            remaining_ticks: 12,
            reaction: HitReactionKind::SnapBack,
        },
        EnemyState::Knockdown {
            remaining_ticks: 24,
        },
        EnemyState::Blocked,
        EnemyState::Neutralized,
    ];

    let mut errors = Vec::new();
    let mut pose_signatures: std::collections::HashMap<&'static str, (RigKinematicsMetrics, Vec3, Vec3)> =
        std::collections::HashMap::new();

    for state in &all_states {
        let label = enemy_state_label(state);
        let is_downed = matches!(
            state,
            EnemyState::Knockdown { .. } | EnemyState::Neutralized
        );
        {
            app.world_mut().resource_mut::<TestPoseOverride>().0 = None;
            let mut client = app.world_mut().resource_mut::<ClientState>();
            client.world.enemies[0].state = state.clone();
            client.snap_visuals = true;
        }
        app.update();

        match extract_rig_metrics(&mut app, label, !is_downed) {
            Ok(sig) => {
                pose_signatures.insert(label, sig);
            }
            Err(err) => errors.push(err),
        }
    }

    // 2. Validate player_guard_pose() through the real VF1 rig & GlobalTransform,
    //    and confirm PlayerVisualRoot's spawned pivot matches player_guard_pose().
    {
        app.world_mut().resource_mut::<TestPoseOverride>().0 = Some(player_guard_pose());
    }
    app.update();
    if let Err(err) = extract_rig_metrics(&mut app, "PLAYER_GUARD", true) {
        errors.push(err);
    }
    {
        let p_root = app
            .world_mut()
            .query_filtered::<&Children, With<PlayerVisualRoot>>()
            .single(app.world());
        let pivot_tf = app
            .world()
            .get::<Transform>(p_root[0])
            .expect("PlayerVisualRoot must have VF1 pelvis pivot child");
        let expected_pivot = player_guard_pose().pivot_translation();
        assert!(
            (pivot_tf.translation - expected_pivot).length() < 0.02,
            "PlayerVisualRoot pivot mismatch: {:?} != {:?}",
            pivot_tf.translation,
            expected_pivot
        );
    }

    // 3. Validate all combat transition lerp midpoints (t = 0.25, 0.50, 0.75)
    for (from_label, to_label, check_grounding) in combat_transition_sequences() {
        let from_pose = pose_and_style_for_state_label(from_label).pose;
        let to_pose = pose_and_style_for_state_label(to_label).pose;
        for t in [0.25_f32, 0.50, 0.75] {
            let mid = from_pose.lerp(to_pose, t);
            let tag = format!("{from_label}->{to_label}@t={t:.2}");
            app.world_mut().resource_mut::<TestPoseOverride>().0 = Some(mid);
            app.update();
            if let Err(err) = extract_rig_metrics(&mut app, &tag, check_grounding) {
                errors.push(err);
            }
        }
    }

    assert!(
        errors.is_empty(),
        "3D FK rig kinematic violations detected ({}):\n{}",
        errors.len(),
        errors.join("\n")
    );

    // 4. Pose Silhouette Separation across key combat states
    let key_states = [
        "STALK",
        "GUARD",
        "TELEGRAPH",
        "STRIKE",
        "GRAPPLE",
        "STAGGER",
        "NEUTRALIZED",
    ];
    for i in 0..key_states.len() {
        for j in (i + 1)..key_states.len() {
            let a_name = key_states[i];
            let b_name = key_states[j];
            let (ma, ta, ha) = pose_signatures[a_name];
            let (mb, tb, hb) = pose_signatures[b_name];
            let silhouette_delta = (ma.left_fist_world - mb.left_fist_world).length()
                + (ma.right_fist_world - mb.right_fist_world).length()
                + (ta - tb).length()
                + (ha - hb).length();
            assert!(
                silhouette_delta >= 0.35,
                "Key poses {a_name} and {b_name} lack silhouette separation (delta={silhouette_delta:.3}m)"
            );
        }
    }

    // Semantic 3D world-space silhouette checks (enemy at x=+1.2 facing player at origin along -X)
    let (stalk_m, stalk_t, _) = pose_signatures["STALK"];
    let (guard_m, _, _) = pose_signatures["GUARD"];
    let (tele_m, _, _) = pose_signatures["TELEGRAPH"];
    let (strike_m, _, _) = pose_signatures["STRIKE"];
    let (_, grapple_t, _) = pose_signatures["GRAPPLE"];
    let (_, stagger_t, stagger_h) = pose_signatures["STAGGER"];
    let (_, neut_t, neut_h) = pose_signatures["NEUTRALIZED"];

    assert!(
        guard_m.left_fist_world.y > stalk_m.left_fist_world.y + 0.15
            && guard_m.right_fist_world.y > stalk_m.right_fist_world.y + 0.15,
        "GUARD must raise both fists clearly above STALK"
    );
    assert!(
        tele_m.right_fist_world.x > stalk_m.right_fist_world.x + 0.15,
        "TELEGRAPH must cock right fist backward away from player"
    );
    assert!(
        strike_m.right_fist_world.x < stalk_m.right_fist_world.x - 0.25,
        "STRIKE must extend right fist significantly closer toward player"
    );
    assert!(
        grapple_t.y < stalk_t.y - 0.10,
        "GRAPPLE must lower torso clearly below STALK"
    );
    assert!(
        stagger_h.x > stalk_t.x + 0.15 && stagger_t.x > stalk_t.x + 0.10,
        "STAGGER must snap torso & head backward away from player"
    );
    assert!(
        neut_t.y < 0.35 && neut_h.y < 0.35,
        "NEUTRALIZED must lie flat near the dojo floor (torso_y={:.3}, head_y={:.3})",
        neut_t.y,
        neut_h.y
    );

    // 5. Negative sanity checks for FK validator: must catch floor sinking and torso self-clipping
    let mut sinking_pose = pose_and_style_for_state_label("STALK").pose;
    sinking_pose.hip_offset_y = -0.30;
    app.world_mut().resource_mut::<TestPoseOverride>().0 = Some(sinking_pose);
    app.update();
    assert!(
        extract_rig_metrics(&mut app, "SINKING_TEST", true).is_err(),
        "FK validator must reject floor-sinking pose"
    );

    let mut clipping_pose = pose_and_style_for_state_label("TELEGRAPH").pose;
    clipping_pose.right_arm_euler = [-0.62, 0.34, -0.42];
    app.world_mut().resource_mut::<TestPoseOverride>().0 = Some(clipping_pose);
    app.update();
    assert!(
        extract_rig_metrics(&mut app, "CLIPPING_TEST", true).is_err(),
        "FK validator must reject torso-clipping fist pose"
    );
}

#[test]
fn enemy_overhead_tags_spawn_and_highlight_active_target() {
    use crate::hud::{
        enemy_overhead_anchor_world, sync_enemy_overhead_tags, EnemyOverheadTag,
        EnemyOverheadTagText,
    };

    // Standing enemy anchor sits above head (~1.98m); downed enemy anchor drops near floor (~0.55m)
    let standing_anchor = enemy_overhead_anchor_world(Vec3::new(1.5, 0.0, 0.0), 0.1);
    let downed_anchor = enemy_overhead_anchor_world(Vec3::new(1.5, 0.0, 0.0), 1.5);
    assert!((standing_anchor.y - 1.98).abs() < 1e-5);
    assert!((downed_anchor.y - 0.55).abs() < 1e-5);

    let mut player = Player::new(SimVec2::ZERO, 0.0, 100);
    player.target_id = Some(1);
    let enemies = vec![
        Enemy::new(1, "Alpha", SimVec2::new(2.0, 0.3), 50, EnemyRole::Engager),
        Enemy::new(2, "Bravo", SimVec2::new(2.0, -0.5), 50, EnemyRole::Circler),
    ];
    let world = SimulationWorld::new(player, enemies);

    let mut app = App::new();
    app.add_plugins((MinimalPlugins, HierarchyPlugin, TransformPlugin))
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .insert_resource(ClientState::from_world(world))
        .add_plugins(CoreScenePlugin)
        .add_systems(Update, sync_enemy_overhead_tags.after(crate::ClientSystemSet::SyncScene));

    // Two updates: first spawns tags, second updates child text & target highlight
    app.update();
    app.update();

    let tag_count = app.world_mut().query::<&EnemyOverheadTag>().iter(app.world()).count();
    assert_eq!(tag_count, 2, "must spawn one overhead tag per enemy");

    let mut labels: Vec<(u32, String)> = app
        .world_mut()
        .query::<(&EnemyOverheadTagText, &Text)>()
        .iter(app.world())
        .map(|(t, txt)| (t.enemy_id, txt.0.clone()))
        .collect();
    labels.sort_by_key(|(id, _)| *id);
    assert_eq!(
        labels,
        vec![(1, "★ #1".to_string()), (2, "#2".to_string())]
    );
}

#[test]
fn hit_reaction_kinds_branch_by_strike_zone_and_pass_rom_validation() {
    use crate::model::validate_pose_biomechanics;
    use game_core::combat::resolve_player_strike;

    let player = Player::new(SimVec2::ZERO, 0.0, 100);
    let mut enemy = Enemy::new(1, "Target", SimVec2::new(1.0, 0.0), 100, EnemyRole::Engager);

    // High -> SnapBack, Mid -> DoubleOver, Low -> GroinClutch (when enemy is in Recover/Stagger)
    for (zone, expected) in [
        (StrikeZone::High, HitReactionKind::SnapBack),
        (StrikeZone::Mid, HitReactionKind::DoubleOver),
        (StrikeZone::Low, HitReactionKind::GroinClutch),
    ] {
        enemy.state = EnemyState::Recover { remaining_ticks: 4 };
        resolve_player_strike(&player, &mut enemy, zone, false);
        match enemy.state {
            EnemyState::Stagger { reaction, .. } => assert_eq!(reaction, expected),
            other => panic!("expected Stagger for {zone:?}, got {other:?}"),
        }
    }

    // Frontal guard penetrated by Low strike -> GuardFlinch
    enemy.state = EnemyState::Guard { remaining_ticks: 4 };
    resolve_player_strike(&player, &mut enemy, StrikeZone::Low, false);
    match enemy.state {
        EnemyState::Stagger { reaction, .. } => assert_eq!(reaction, HitReactionKind::GuardFlinch),
        other => panic!("expected GuardFlinch Stagger, got {other:?}"),
    }

        // All 5 HitReactionKind 3D poses must pass biomechanical ROM validation
    for reaction in [
        HitReactionKind::SnapBack,
        HitReactionKind::DoubleOver,
        HitReactionKind::GroinClutch,
        HitReactionKind::Knockback,
        HitReactionKind::GuardFlinch,
    ] {
        let state = EnemyState::Stagger {
            remaining_ticks: 10,
            reaction,
        };
        let spec = pose_and_style_for_enemy_state(&state);
        validate_pose_biomechanics(spec.state_code, &spec.pose, false)
            .unwrap_or_else(|e| panic!("ROM failed for {reaction:?}: {e}"));
    }
}

#[test]
fn krav_strike_poses_pass_rom_fk_grounding_and_hud_formatting() {
    use crate::state::{format_command, format_player_state};
    use game_core::state::{EngagingState, OffenseState, PlayerState, StrikeTechnique};

    let labels = [
        "STRIKE_PALM_HEEL",
        "STRIKE_PUSH_KICK",
        "STRIKE_GROIN_KICK",
        "STRIKE_ELBOW",
        "STRIKE_HAMMER_FIST",
    ];

    // 1. Validate ROM limits for all 4 techniques and transitions from/to STALK
    let stalk_pose = pose_and_style_for_state_label("STALK").pose;
    for label in labels {
        let spec = pose_and_style_for_state_label(label);
        assert_eq!(spec.state_code, label);
        validate_pose_biomechanics(label, &spec.pose, false)
            .unwrap_or_else(|e| panic!("ROM failed for {label}: {e}"));
        for t in [0.25_f32, 0.50, 0.75] {
            let mid = stalk_pose.lerp(spec.pose, t);
            let tag = format!("STALK->{label}@t={t:.2}");
            validate_pose_biomechanics(&tag, &mid, false)
                .unwrap_or_else(|e| panic!("Transition ROM failed for {tag}: {e}"));
        }
    }

    // 2. Headless Bevy rig FK validation (standing foot grounding + zero self-clipping)
    let mut player = Player::new(SimVec2::ZERO, 0.0, 100);
    player.target_id = Some(1);
    let enemy = Enemy::new(1, "KravRig", SimVec2::new(1.2, 0.0), 80, EnemyRole::Engager);
    let world = SimulationWorld::new(player, vec![enemy]);

    let mut app = App::new();
    app.add_plugins((MinimalPlugins, HierarchyPlugin, TransformPlugin))
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .init_resource::<TestPoseOverride>()
        .insert_resource(ClientState::from_world(world))
        .add_plugins(CoreScenePlugin)
        .add_systems(
            Update,
            apply_test_pose_override.after(ClientSystemSet::SyncScene),
        );
    app.update();

    let mut errors = Vec::new();
    let mut rig_metrics = std::collections::HashMap::new();
    for label in labels {
        let pose = pose_and_style_for_state_label(label).pose;
        app.world_mut().resource_mut::<TestPoseOverride>().0 = Some(pose);
        app.update();

        let w = app.world_mut();
        let torso_gtf = *w
            .query_filtered::<&GlobalTransform, With<EnemyTorsoJoint>>()
            .single(w);
        let head_gtf = *w
            .query_filtered::<&GlobalTransform, With<EnemyHeadJoint>>()
            .single(w);
        let mut left_elbow = None;
        let mut right_elbow = None;
        for (elbow, gtf) in w.query::<(&EnemyElbowJoint, &GlobalTransform)>().iter(w) {
            if elbow.is_left {
                left_elbow = Some(*gtf);
            } else {
                right_elbow = Some(*gtf);
            }
        }
        let mut left_knee = None;
        let mut right_knee = None;
        for (knee, gtf) in w.query::<(&EnemyKneeJoint, &GlobalTransform)>().iter(w) {
            if knee.is_left {
                left_knee = Some(*gtf);
            } else {
                right_knee = Some(*gtf);
            }
        }
        let left_knee_gtf = left_knee.expect("left knee GlobalTransform");
        let right_knee_gtf = right_knee.expect("right knee GlobalTransform");
        match validate_rig_global_transforms(
            label,
            &torso_gtf,
            &head_gtf,
            &left_elbow.expect("left elbow GlobalTransform"),
            &right_elbow.expect("right elbow GlobalTransform"),
            &left_knee_gtf,
            &right_knee_gtf,
            true,
        ) {
            Ok(m) => {
                rig_metrics.insert(
                    label,
                    (
                        m,
                        torso_gtf.translation(),
                        head_gtf.translation(),
                        right_knee_gtf.translation(),
                    ),
                );
            }
            Err(err) => errors.push(err),
        }

        // Also verify transition midpoints pass FK checks
        for t in [0.25_f32, 0.50, 0.75] {
            let mid = stalk_pose.lerp(pose, t);
            app.world_mut().resource_mut::<TestPoseOverride>().0 = Some(mid);
            app.update();
            let w = app.world_mut();
            let torso_gtf = *w
                .query_filtered::<&GlobalTransform, With<EnemyTorsoJoint>>()
                .single(w);
            let head_gtf = *w
                .query_filtered::<&GlobalTransform, With<EnemyHeadJoint>>()
                .single(w);
            let mut left_elbow = None;
            let mut right_elbow = None;
            for (elbow, gtf) in w.query::<(&EnemyElbowJoint, &GlobalTransform)>().iter(w) {
                if elbow.is_left {
                    left_elbow = Some(*gtf);
                } else {
                    right_elbow = Some(*gtf);
                }
            }
            let mut left_knee = None;
            let mut right_knee = None;
            for (knee, gtf) in w.query::<(&EnemyKneeJoint, &GlobalTransform)>().iter(w) {
                if knee.is_left {
                    left_knee = Some(*gtf);
                } else {
                    right_knee = Some(*gtf);
                }
            }
            let tag = format!("STALK->{label}@t={t:.2}");
            if let Err(err) = validate_rig_global_transforms(
                &tag,
                &torso_gtf,
                &head_gtf,
                &left_elbow.expect("left elbow GlobalTransform"),
                &right_elbow.expect("right elbow GlobalTransform"),
                &left_knee.expect("left knee GlobalTransform"),
                &right_knee.expect("right knee GlobalTransform"),
                true,
            ) {
                errors.push(err);
            }
        }
    }

    assert!(
        errors.is_empty(),
        "KravStrike FK rig violations ({}):\n{}",
        errors.len(),
        errors.join("\n")
    );

    // Confirm PushKick drives the kicking knee & foot substantially higher than GroinKick
    // while leaning the upper body significantly further back to counter-balance the push thrust.
    let (push_m, _, _, push_rk) = rig_metrics["STRIKE_PUSH_KICK"];
    let (groin_m, _, _, groin_rk) = rig_metrics["STRIKE_GROIN_KICK"];
    assert!(
        push_rk.y > groin_rk.y + 0.22,
        "PushKick kicking knee ({:.3}m) must be substantially higher than GroinKick ({:.3}m)",
        push_rk.y,
        groin_rk.y
    );
    assert!(
        push_m.right_ankle_y > groin_m.right_ankle_y + 0.40 && push_m.right_ankle_y > 1.00,
        "PushKick kicking foot ({:.3}m) must thrust at chest height well above GroinKick ({:.3}m)",
        push_m.right_ankle_y,
        groin_m.right_ankle_y
    );
    let push_pose = pose_and_style_for_state_label("STRIKE_PUSH_KICK").pose;
    let groin_pose = pose_and_style_for_state_label("STRIKE_GROIN_KICK").pose;
    let push_lean = push_pose.torso_pitch_rad + push_pose.waist_euler[0];
    let groin_lean = groin_pose.torso_pitch_rad + groin_pose.waist_euler[0];
    assert!(
        push_lean > groin_lean + 0.55,
        "PushKick upper-body backward counter-lean ({push_lean:.3} rad) must be much deeper than GroinKick ({groin_lean:.3} rad)"
    );

    // 3. Verify Ko and En formatting for all 4 techniques
    for tech in StrikeTechnique::ALL {
        let cmd = PlayerCommand::KravStrike {
            target_id: 1,
            technique: tech,
        };
        let state = PlayerState::Engaging(EngagingState::Offense(OffenseState::KravStrike {
            target_id: 1,
            technique: tech,
            remaining_ticks: 3,
            after_feint: false,
        }));
        let ko_cmd = format_command(&cmd, UiLocale::Ko);
        let en_cmd = format_command(&cmd, UiLocale::En);
        let ko_state = format_player_state(&state, UiLocale::Ko);
        let en_state = format_player_state(&state, UiLocale::En);
        assert!(ko_cmd.contains('#') && en_cmd.contains("Enemy #1"));
        assert!(!ko_state.is_empty() && en_state == tech.state_label());
    }
}

#[test]
fn switching_opponent_presets_reconciles_enemy_visuals_and_overhead_tags() {
    use crate::hud::{sync_enemy_overhead_tags, EnemyOverheadTag};

    let mut app = App::new();
    app.add_plugins((MinimalPlugins, HierarchyPlugin, TransformPlugin))
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .add_plugins(CoreScenePlugin)
        .add_systems(
            Update,
            sync_enemy_overhead_tags.after(ClientSystemSet::SyncScene),
        );

    let sorted_ids = |app: &mut App| -> (Vec<u32>, Vec<u32>) {
        let mut visual_ids: Vec<u32> = app
            .world_mut()
            .query::<&EnemyVisualRoot>()
            .iter(app.world())
            .map(|r| r.enemy_id)
            .collect();
        visual_ids.sort_unstable();

        let mut tag_ids: Vec<u32> = app
            .world_mut()
            .query::<&EnemyOverheadTag>()
            .iter(app.world())
            .map(|t| t.enemy_id)
            .collect();
        tag_ids.sort_unstable();

        (visual_ids, tag_ids)
    };

    // Initial default preset: 1v3
    app.update();
    app.update();
    assert_eq!(
        app.world().resource::<ClientState>().enemy_count_preset,
        3
    );
    assert_eq!(sorted_ids(&mut app), (vec![1, 2, 3], vec![1, 2, 3]));

    // Switch 3 -> 1: enemies #2 and #3 (and their overhead tags) must be despawned
    app.world_mut()
        .resource_mut::<ClientState>()
        .restart_with_preset(1);
    app.update();
    app.update();
    assert_eq!(
        app.world().resource::<ClientState>().enemy_count_preset,
        1
    );
    assert_eq!(
        app.world().resource::<ClientState>().world.player.target_id,
        Some(1)
    );
    assert_eq!(sorted_ids(&mut app), (vec![1], vec![1]));

    // Switch 1 -> 2: enemy #2 (and its overhead tag) must be spawned without #3
    app.world_mut()
        .resource_mut::<ClientState>()
        .restart_with_preset(2);
    app.update();
    app.update();
    assert_eq!(
        app.world().resource::<ClientState>().enemy_count_preset,
        2
    );
    assert_eq!(sorted_ids(&mut app), (vec![1, 2], vec![1, 2]));

    // restart_default_scenario() must preserve the active preset (2)
    app.world_mut()
        .resource_mut::<ClientState>()
        .restart_default_scenario();
    app.update();
    app.update();
    assert_eq!(
        app.world().resource::<ClientState>().world.enemies.len(),
        2
    );
    assert_eq!(sorted_ids(&mut app), (vec![1, 2], vec![1, 2]));
}

#[test]
fn third_person_camera_is_tight_over_the_shoulder_and_excludes_rear_enemies() {
    let player_pos = SimVec2::ZERO;
    let cam_tf = third_person_camera_transform(player_pos, 0.0);
    // ~1.7m behind player (-X), height ~1.95m (+Y)
    assert!((cam_tf.translation.x - (-1.7)).abs() < 1e-4);
    assert!((cam_tf.translation.y - 1.95).abs() < 1e-4);

    let inv_cam = cam_tf.compute_matrix().inverse();
    // Forward melee target at (1.5, 0.0) must be well in front (-Z in camera space)
    let front_in_cam = inv_cam.transform_point3(sim_to_world_3d(SimVec2::new(1.5, 0.0), 1.1));
    assert!(front_in_cam.z < -2.0, "front enemy must be in camera view, got {front_in_cam:?}");

    // Rear OUT_OF_FOV enemy at (-2.0, 0.0) must lie behind the camera (+Z in camera space)
    let rear_in_cam = inv_cam.transform_point3(sim_to_world_3d(SimVec2::new(-2.0, 0.0), 1.1));
    assert!(rear_in_cam.z > 0.0, "rear enemy must stay behind camera, got {rear_in_cam:?}");
}

#[test]
fn player_poses_pass_biomechanics_and_articulate_in_headless_app() {
    use game_core::state::{
        DefenseState, EngagingState, OffenseState, PlayerState, StrikeTechnique,
    };

    let all_labels = [
        "OBSERVE",
        "APPROACH",
        "STRIKE",
        "STRIKE_PALM_HEEL",
        "STRIKE_PUSH_KICK",
        "STRIKE_GROIN_KICK",
        "STRIKE_ELBOW",
        "FEINT",
        "GRAPPLE",
        "DISARM",
        "GUARD_COUNTER",
        "PARRY_SLIP",
        "RECOVERY",
        "STAGGER",
        "TURN_HEAD",
        "INTERCEPT_REACT",
    ];

    let observe_pose = player_pose_for_state_label("OBSERVE");
    for label in all_labels {
        let pose = player_pose_for_state_label(label);
        validate_pose_biomechanics(&format!("PLAYER_{label}"), &pose, false)
            .unwrap_or_else(|e| panic!("ROM failed for player pose {label}: {e}"));
        for t in [0.25_f32, 0.50, 0.75] {
            let mid = observe_pose.lerp(pose, t);
            validate_pose_biomechanics(&format!("PLAYER_OBSERVE->{label}@t={t:.2}"), &mid, false)
                .unwrap_or_else(|e| panic!("Transition ROM failed for player {label}@{t}: {e}"));
        }
    }

    let mut player = Player::new(SimVec2::ZERO, 0.0, 100);
    player.target_id = Some(1);
    let enemy = Enemy::new(1, "SparPartner", SimVec2::new(1.2, 0.0), 80, EnemyRole::Engager);
    let world = SimulationWorld::new(player, vec![enemy]);

    let mut app = App::new();
    app.add_plugins((MinimalPlugins, HierarchyPlugin, TransformPlugin))
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .insert_resource(ClientState::from_world(world))
        .add_plugins(CoreScenePlugin);
    app.update();

    // Confirm Player*Joint hierarchy counts are complete and isolated from Enemy*Joint counts
    assert_eq!(app.world_mut().query::<&PlayerPosePivot>().iter(app.world()).count(), 1);
    assert_eq!(app.world_mut().query::<&PlayerTorsoJoint>().iter(app.world()).count(), 1);
    assert_eq!(app.world_mut().query::<&PlayerHeadJoint>().iter(app.world()).count(), 1);
    assert_eq!(app.world_mut().query::<&PlayerArmJoint>().iter(app.world()).count(), 2);
    assert_eq!(app.world_mut().query::<&PlayerElbowJoint>().iter(app.world()).count(), 2);
    assert_eq!(app.world_mut().query::<&PlayerHipJoint>().iter(app.world()).count(), 2);
    assert_eq!(app.world_mut().query::<&PlayerKneeJoint>().iter(app.world()).count(), 2);
    assert_eq!(app.world_mut().query::<&EnemyPosePivot>().iter(app.world()).count(), 1);
    assert_eq!(app.world_mut().query::<&EnemyArmJoint>().iter(app.world()).count(), 2);

    let assert_rot_eq = |actual: Quat, expected: Quat, label: &str| {
        let angle = actual.angle_between(expected);
        assert!(
            angle < 2e-3,
            "{label} rotation mismatch: actual={actual:?} expected={expected:?} angle={angle}"
        );
    };

    let sequence = [
        ("OBSERVE", PlayerState::Observe),
        (
            "STRIKE_PUSH_KICK",
            PlayerState::Engaging(EngagingState::Offense(OffenseState::KravStrike {
                target_id: 1,
                technique: StrikeTechnique::PushKick,
                remaining_ticks: 2,
                after_feint: false,
            })),
        ),
        (
            "GUARD_COUNTER",
            PlayerState::Engaging(EngagingState::Defense(DefenseState::GuardCounter {
                remaining_ticks: 4,
                counter_ready: false,
            })),
        ),
        (
            "DISARM",
            PlayerState::Engaging(EngagingState::Offense(OffenseState::Disarm {
                target_id: 1,
                remaining_ticks: 3,
                after_feint: false,
            })),
        ),
        (
            "STAGGER",
            PlayerState::Stagger {
                remaining_ticks: 3,
                blind_hits_taken: 0,
            },
        ),
    ];

    for (label, state) in sequence {
        {
            let mut client = app.world_mut().resource_mut::<ClientState>();
            client.world.player.state = state;
            client.snap_visuals = true;
        }
        app.update();

        let expected = player_pose_for_state_label(label);
        let p_root = app
            .world_mut()
            .query::<&PlayerVisualRoot>()
            .single(app.world());
        assert!(
            (p_root.current_pose.torso_pitch_rad - expected.torso_pitch_rad).abs() < 1e-5
                && (p_root.current_pose.right_hip_euler[0] - expected.right_hip_euler[0]).abs()
                    < 1e-5,
            "{label}: current_pose={:?} != expected={:?}",
            p_root.current_pose,
            expected
        );

        let pivot_tf = app
            .world_mut()
            .query_filtered::<&Transform, With<PlayerPosePivot>>()
            .single(app.world());
        assert!((pivot_tf.translation - expected.pivot_translation()).length() < 1e-4);
        assert_rot_eq(pivot_tf.rotation, expected.pivot_rotation(), &format!("{label}.pivot"));

        let torso_tf = app
            .world_mut()
            .query_filtered::<&Transform, With<PlayerTorsoJoint>>()
            .single(app.world());
        assert_rot_eq(torso_tf.rotation, expected.waist_rotation(), &format!("{label}.torso"));

        let head_tf = app
            .world_mut()
            .query_filtered::<&Transform, With<PlayerHeadJoint>>()
            .single(app.world());
        assert_rot_eq(head_tf.rotation, expected.head_rotation(), &format!("{label}.head"));

        for (arm, tf) in app
            .world_mut()
            .query::<(&PlayerArmJoint, &Transform)>()
            .iter(app.world())
        {
            let target = if arm.is_left {
                expected.left_arm_rotation()
            } else {
                expected.right_arm_rotation()
            };
            assert_rot_eq(tf.rotation, target, &format!("{label}.arm"));
        }

        for (hip, tf) in app
            .world_mut()
            .query::<(&PlayerHipJoint, &Transform)>()
            .iter(app.world())
        {
            let target = if hip.is_left {
                expected.left_hip_rotation()
            } else {
                expected.right_hip_rotation()
            };
            assert_rot_eq(tf.rotation, target, &format!("{label}.hip"));
        }

        // Validate player FK grounding & zero self-clipping via GlobalTransform
        let w = app.world_mut();
        let torso_gtf = *w
            .query_filtered::<&GlobalTransform, With<PlayerTorsoJoint>>()
            .single(w);
        let head_gtf = *w
            .query_filtered::<&GlobalTransform, With<PlayerHeadJoint>>()
            .single(w);
        let mut left_elbow = None;
        let mut right_elbow = None;
        for (e, gtf) in w.query::<(&PlayerElbowJoint, &GlobalTransform)>().iter(w) {
            if e.is_left {
                left_elbow = Some(*gtf);
            } else {
                right_elbow = Some(*gtf);
            }
        }
        let mut left_knee = None;
        let mut right_knee = None;
        for (k, gtf) in w.query::<(&PlayerKneeJoint, &GlobalTransform)>().iter(w) {
            if k.is_left {
                left_knee = Some(*gtf);
            } else {
                right_knee = Some(*gtf);
            }
        }
        validate_rig_global_transforms(
            &format!("PLAYER_{label}"),
            &torso_gtf,
            &head_gtf,
            &left_elbow.expect("player left elbow"),
            &right_elbow.expect("player right elbow"),
            &left_knee.expect("player left knee"),
            &right_knee.expect("player right knee"),
            true,
        )
        .unwrap_or_else(|e| panic!("Player FK failed for {label}: {e}"));
    }
}

#[test]
fn title_screen_lifecycle_previews_presets_and_transitions_cleanly() {
    use crate::state::AppPhase;

    let default_state = ClientState::default();
    assert_eq!(default_state.phase, AppPhase::Title);
    assert_eq!(default_state.enemy_count_preset, 3);
    assert!(default_state.is_title_phase());
    assert!(!default_state.is_replay_mode());

    let mut app = App::new();
    app.add_plugins((MinimalPlugins, HierarchyPlugin, TransformPlugin))
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .add_plugins(CoreScenePlugin);

    // Default ClientState starts in Title with 3 preview enemies
    app.update();
    assert_eq!(
        app.world_mut()
            .query::<&EnemyVisualRoot>()
            .iter(app.world())
            .count(),
        3
    );

    // Selecting 1v1 on Title updates 3D background preview immediately while staying in Title
    app.world_mut()
        .resource_mut::<ClientState>()
        .select_title_preset(1);
    app.update();
    assert!(app.world().resource::<ClientState>().is_title_phase());
    assert_eq!(
        app.world_mut()
            .query::<&EnemyVisualRoot>()
            .iter(app.world())
            .count(),
        1
    );

    // Starting combat transitions cleanly to Playing with selected preset (1v1)
    app.world_mut()
        .resource_mut::<ClientState>()
        .start_combat_from_title();
    app.update();
    assert_eq!(app.world().resource::<ClientState>().phase, AppPhase::Playing);
    assert_eq!(app.world().resource::<ClientState>().world.enemies.len(), 1);

    // Returning to Title restores Title phase and keeps chosen preset
    app.world_mut()
        .resource_mut::<ClientState>()
        .return_to_title();
    app.update();
    assert!(app.world().resource::<ClientState>().is_title_phase());
    assert_eq!(app.world().resource::<ClientState>().enemy_count_preset, 1);
}

#[test]
fn rts_active_pause_advances_ticks_and_interrupts_on_threat() {
    let mut client = ClientState::default();
    client.select_title_preset(1);
    client.start_combat_from_title();
    assert!(!client.rts_paused);
    assert_eq!(client.world.tick, 0);

    // Step RTS frames until an interrupt pauses the simulation (enemy enters melee or telegraphs)
    for _ in 0..80 {
        client.step_rts_frame(0.14);
        if client.rts_paused {
            break;
        }
    }
    assert!(client.world.tick > 0, "RTS mode should advance ticks automatically");
    assert!(
        client.rts_paused,
        "RTS mode should auto-pause on melee entry / telegraph interrupt"
    );
    assert!(client.last_interrupt.is_some());
}

#[test]
fn physical_stats_and_hp_affect_command_success_probability() {
    use game_core::state::StrikeTechnique;

    let mut world = SimulationWorld::preset_scenario(1);
    let grapple = PlayerCommand::Grapple { target_id: 1 };
    let groin = PlayerCommand::KravStrike {
        target_id: 1,
        technique: StrikeTechnique::GroinKick,
    };

    // Engager has higher strength (74 vs 62) -> Grapple should have lower chance than GroinKick
    let grapple_base = world.command_success_chance_pct(&grapple).unwrap();
    let groin_base = world.command_success_chance_pct(&groin).unwrap();
    assert!(
        groin_base > grapple_base,
        "GroinKick ({groin_base}%) should exceed strength-heavy Grapple ({grapple_base}%) against stronger Engager"
    );

    // Raising player strength & lowering enemy HP should increase Grapple probability
    world.player.stats.strength = 90;
    world.enemies[0].hp = 20;
    let grapple_adv = world.command_success_chance_pct(&grapple).unwrap();
    assert!(
        grapple_adv > grapple_base,
        "Higher strength & enemy HP loss should boost Grapple chance ({grapple_base}% -> {grapple_adv}%)"
    );
}

#[test]
fn dynamic_action_arcs_locomotion_gait_and_collapse_pass_biomechanics_and_fk() {
    use crate::model::{
        apply_idle_combat_rhythm, apply_locomotion_gait, chamber_pose_for_action,
        collapse_pose_for_progress, pose_for_action_phase,
    };
    use std::f32::consts::TAU;

    let mut player = Player::new(SimVec2::ZERO, 0.0, 100);
    player.target_id = Some(1);
    // Spawn enemy at minimum 0.60m clinch distance to verify downed corpse legs never clip into player at (0,0)
    let enemy = Enemy::new(
        1,
        "ClinchPartner",
        SimVec2::new(game_core::combat::MIN_COMBAT_DISTANCE_M, 0.0),
        80,
        EnemyRole::Engager,
    );
    let world = SimulationWorld::new(player, vec![enemy]);

    let mut app = App::new();
    app.add_plugins((MinimalPlugins, HierarchyPlugin, TransformPlugin))
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .init_resource::<TestPoseOverride>()
        .insert_resource(ClientState::from_world(world))
        .add_plugins(CoreScenePlugin)
        .add_systems(
            Update,
            apply_test_pose_override.after(ClientSystemSet::SyncScene),
        );
    app.update();

    let eval_pose_fk = |app: &mut App, tag: &str, pose: EnemyPoseSpec, check_grounding: bool| {
        app.world_mut().resource_mut::<TestPoseOverride>().0 = Some(pose);
        app.update();
        let w = app.world_mut();
        let torso_gtf = *w
            .query_filtered::<&GlobalTransform, With<EnemyTorsoJoint>>()
            .single(w);
        let head_gtf = *w
            .query_filtered::<&GlobalTransform, With<EnemyHeadJoint>>()
            .single(w);
        let mut left_elbow = None;
        let mut right_elbow = None;
        for (elbow, gtf) in w.query::<(&EnemyElbowJoint, &GlobalTransform)>().iter(w) {
            if elbow.is_left {
                left_elbow = Some(*gtf);
            } else {
                right_elbow = Some(*gtf);
            }
        }
        let mut left_knee = None;
        let mut right_knee = None;
        for (knee, gtf) in w.query::<(&EnemyKneeJoint, &GlobalTransform)>().iter(w) {
            if knee.is_left {
                left_knee = Some(*gtf);
            } else {
                right_knee = Some(*gtf);
            }
        }
        let lk = left_knee.expect("left knee");
        let rk = right_knee.expect("right knee");
        let metrics = validate_rig_global_transforms(
            tag,
            &torso_gtf,
            &head_gtf,
            &left_elbow.expect("left elbow"),
            &right_elbow.expect("right elbow"),
            &lk,
            &rk,
            check_grounding,
        )
        .unwrap_or_else(|e| panic!("FK check failed for {tag}: {e}"));
        (metrics, lk, rk)
    };

    // 1. Extended directional & zone-specific player poses + transitions from OBSERVE
    let observe = player_pose_for_state_label("OBSERVE");
    let extended_player_labels = [
        "STRIKE_MID",
        "STRIKE_LOW",
        "PARRY_SLIP_LEFT",
        "PARRY_SLIP_RIGHT",
        "TURN_HEAD_LEFT",
        "TURN_HEAD_RIGHT",
        "TURN_HEAD_BACK",
        "STAGGER",
    ];
    for label in extended_player_labels {
        let pose = player_pose_for_state_label(label);
        validate_pose_biomechanics(label, &pose, false)
            .unwrap_or_else(|e| panic!("ROM failed for {label}: {e}"));
        eval_pose_fk(&mut app, label, pose, true);
        for t in [0.25_f32, 0.50, 0.75] {
            let mid = observe.lerp(pose, t);
            let tag = format!("OBSERVE->{label}@t={t:.2}");
            validate_pose_biomechanics(&tag, &mid, false)
                .unwrap_or_else(|e| panic!("ROM failed for {tag}: {e}"));
            eval_pose_fk(&mut app, &tag, mid, true);
        }
    }

    // 2. Multi-phase action curves (chamber -> whip impact -> follow-through / damped hit-recoil)
    let phased_labels = [
        "STRIKE",
        "STRIKE_MID",
        "STRIKE_LOW",
        "STRIKE_PALM_HEEL",
        "STRIKE_PUSH_KICK",
        "STRIKE_GROIN_KICK",
        "STRIKE_ELBOW",
        "TELEGRAPH",
        "FEINT",
        "GRAPPLE",
        "STAGGER",
        "STAGGER_SNAP_BACK",
        "STAGGER_DOUBLE_OVER",
        "STAGGER_GROIN_CLUTCH",
        "STAGGER_KNOCKBACK",
        "RECOVER",
    ];
    for label in phased_labels {
        let chamber = chamber_pose_for_action(label);
        validate_pose_biomechanics(&format!("CHAMBER_{label}"), &chamber, false)
            .unwrap_or_else(|e| panic!("Chamber ROM failed for {label}: {e}"));
        eval_pose_fk(&mut app, &format!("CHAMBER_{label}"), chamber, true);

        let base = if label.starts_with("STAGGER_") || label == "TELEGRAPH" || label == "RECOVER" {
            pose_and_style_for_state_label(label).pose
        } else {
            player_pose_for_state_label(label)
        };
        for step in 0..=6 {
            let phase_t = (step as f32) / 6.0;
            let p = pose_for_action_phase(label, base, phase_t);
            let tag = format!("PHASE_{label}@{phase_t:.2}");
            validate_pose_biomechanics(&tag, &p, false)
                .unwrap_or_else(|e| panic!("Action phase ROM failed for {tag}: {e}"));
            eval_pose_fk(&mut app, &tag, p, true);
        }
    }

    // 3. Velocity-driven stepping gait across full 0..2pi stride cycle and idle rhythm
    for label in ["STALK", "ADVANCE", "APPROACH", "GUARD_COUNTER", "PARRY_SLIP_LEFT"] {
        let base = player_pose_for_state_label(label);
        for step in 0..16 {
            let phase_rad = (step as f32) * TAU / 16.0;
            let walked = apply_locomotion_gait(base, label, phase_rad, 1.0, 0.35);
            let tag = format!("GAIT_{label}_step{step}");
            validate_pose_biomechanics(&tag, &walked, false)
                .unwrap_or_else(|e| panic!("Gait ROM failed for {tag}: {e}"));
            eval_pose_fk(&mut app, &tag, walked, true);
        }
        let breathed = apply_idle_combat_rhythm(base, label, 1.25, 1.0);
        validate_pose_biomechanics(&format!("IDLE_{label}"), &breathed, false)
            .expect("idle rhythm ROM");
        eval_pose_fk(&mut app, &format!("IDLE_{label}"), breathed, true);
    }

    // 4. Two-stage gravity knockdown collapse + clinch leg-clearance guarantee (no leg clipping through player at x=0)
    let stagger_start = pose_and_style_for_state_label("STAGGER_GROIN_CLUTCH").pose;
    let neutralized = pose_and_style_for_state_label("NEUTRALIZED").pose;
    for p in [0.0_f32, 0.25, 0.48, 0.75, 1.0] {
        let collapsed = collapse_pose_for_progress(stagger_start, neutralized, p);
        let tag = format!("COLLAPSE@{p:.2}");
        validate_pose_biomechanics(&tag, &collapsed, true)
            .unwrap_or_else(|e| panic!("Collapse ROM failed for {tag}: {e}"));
        let (_, lk, rk) = eval_pose_fk(&mut app, &tag, collapsed, false);

        if (p - 1.0).abs() < 1e-5 {
            let left_ankle = lk.transform_point(Vec3::new(0.0, -crate::model::SHIN_LEN_M, 0.0));
            let right_ankle = rk.transform_point(Vec3::new(0.0, -crate::model::SHIN_LEN_M, 0.0));
            assert!(
                left_ankle.x >= 0.45 && right_ankle.x >= 0.45,
                "Downed enemy ankles ({:.3}m, {:.3}m) must stay well clear of player at x=0.0m",
                left_ankle.x,
                right_ankle.x
            );
        }
    }
}

#[test]
fn replay_buffer_preserves_distinct_player_combat_pose_labels_without_dropping_to_engaging() {
    use game_core::state::Direction;

    let mut player = Player::new(SimVec2::ZERO, 0.0, 100);
    player.target_id = Some(1);
    let enemy = Enemy::new(1, "ReplayTarget", SimVec2::new(0.75, 0.0), 100, EnemyRole::Engager);
    let mut world = SimulationWorld::new(player, vec![enemy]);

    world.apply_command(PlayerCommand::Strike {
        target_id: 1,
        zone: StrikeZone::Low,
    });
    world.step_tick();

    let mut saw_low_strike = false;
    for f in world.replay.frames() {
        assert_ne!(
            f.player_state_label, "ENGAGING",
            "ReplayFrame must record concrete HFSM label instead of generic ENGAGING"
        );
        if f.player_pose_label == "STRIKE_LOW" || f.player_pose_label == "STRIKE_LOW_CLOSE" {
            saw_low_strike = true;
            assert_eq!(f.player_state_label, "STRIKE");
            assert_eq!(f.player_target_id, Some(1));
        }
    }
    assert!(saw_low_strike, "ReplayFrame must preserve STRIKE_LOW visual pose label");

    // Verify directional slip pose labels mirror properly
    world.player.state = game_core::state::PlayerState::Observe;
    world.apply_command(PlayerCommand::ParrySlip {
        dir: Direction::Right,
    });
    world.step_tick();
    assert!(
        world
            .replay
            .frames()
            .iter()
            .any(|f| f.player_pose_label == "PARRY_SLIP_RIGHT"),
        "ReplayFrame must preserve PARRY_SLIP_RIGHT visual pose label"
    );
}

#[test]
fn action_reaction_physics_produces_distinct_directional_height_poses_and_passes_fk() {
    use crate::model::apply_action_reaction_physics;
    use game_core::state::ImpactPhysics;

    // 1. Verify distinct height_factor, lateral_torque, impulse, and damping modulation
    let base = pose_and_style_for_state_label("STAGGER_SNAP_BACK").pose;
    let high_hit = apply_action_reaction_physics(base, 0.30, 1.0, 0.0, 0.0);
    let mid_hit = apply_action_reaction_physics(base, 0.30, 0.0, 0.0, 0.0);
    let low_hit = apply_action_reaction_physics(base, 0.30, -1.0, 0.0, 0.0);

    // High impact snaps head & waist further backward than Mid/Low; Low folds forward and bends knees deeper
    assert!(
        high_hit.head_euler[0] > mid_hit.head_euler[0] + 0.15
            && high_hit.waist_euler[0] > low_hit.waist_euler[0] + 0.15,
        "High impact must produce greater upper-body snap-back than mid/low: high={:?}, mid={:?}, low={:?}",
        high_hit.waist_euler,
        mid_hit.waist_euler,
        low_hit.waist_euler
    );
    assert!(
        low_hit.torso_pitch_rad < high_hit.torso_pitch_rad - 0.15
            && low_hit.left_knee_pitch_rad < high_hit.left_knee_pitch_rad - 0.05,
        "Low impact must fold torso forward and buckle knees more than high impact"
    );

    // Opposite lateral torque twists pelvis, waist, and head in opposite directions
    let left_torque = apply_action_reaction_physics(base, 0.30, 0.0, 0.9, 0.0);
    let right_torque = apply_action_reaction_physics(base, 0.30, 0.0, -0.9, 0.0);
    assert!(
        left_torque.torso_yaw_rad > right_torque.torso_yaw_rad + 0.30
            && left_torque.waist_euler[1] > right_torque.waist_euler[1] + 0.30
            && left_torque.head_euler[1] > right_torque.head_euler[1] + 0.30,
        "Opposite lateral torques must twist torso/waist/head in opposite yaw directions"
    );
    assert!(
        left_torque.torso_roll_rad > right_torque.torso_roll_rad + 0.10,
        "Opposite lateral torques must produce opposite lateral roll"
    );

    // Damping over stagger_progress reduces modulation smoothly toward base pose
    let peak = apply_action_reaction_physics(base, 0.40, 1.0, 0.8, 0.0);
    let late = apply_action_reaction_physics(base, 0.40, 1.0, 0.8, 0.85);
    assert!(
        (peak.lunge_offset_z - base.lunge_offset_z).abs()
            > (late.lunge_offset_z - base.lunge_offset_z).abs() + 0.05,
        "Action-reaction recoil must damp over stagger_progress"
    );

    // 2. Full ROM + headless Bevy GlobalTransform FK (grounding + self-clipping) sweep
    let mut player = Player::new(SimVec2::ZERO, 0.0, 100);
    player.target_id = Some(1);
    let enemy = Enemy::new(1, "PhysicsRig", SimVec2::new(1.2, 0.0), 80, EnemyRole::Engager);
    let world = SimulationWorld::new(player, vec![enemy]);

    let mut app = App::new();
    app.add_plugins((MinimalPlugins, HierarchyPlugin, TransformPlugin))
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .init_resource::<TestPoseOverride>()
        .insert_resource(ClientState::from_world(world))
        .add_plugins(CoreScenePlugin)
        .add_systems(
            Update,
            apply_test_pose_override.after(ClientSystemSet::SyncScene),
        );
    app.update();

    let stagger_labels = [
        "STAGGER_SNAP_BACK",
        "STAGGER_DOUBLE_OVER",
        "STAGGER_GROIN_CLUTCH",
        "STAGGER_KNOCKBACK",
        "STAGGER_GUARD_FLINCH",
    ];

    for label in stagger_labels {
        let stagger_base = pose_and_style_for_state_label(label).pose;
        for impulse in [0.12_f32, 0.30, 0.55] {
            for height in [-1.0_f32, 0.0, 1.0] {
                for torque in [-1.0_f32, 0.0, 1.0] {
                    for progress in [0.0_f32, 0.35, 0.75, 1.0] {
                        let modulated = apply_action_reaction_physics(
                            stagger_base,
                            impulse,
                            height,
                            torque,
                            progress,
                        );
                        let tag = format!(
                            "AR_{label}_imp{impulse:.2}_h{height:.1}_t{torque:.1}_p{progress:.2}"
                        );
                        validate_pose_biomechanics(&tag, &modulated, false)
                            .unwrap_or_else(|e| panic!("ROM failed for {tag}: {e}"));

                        app.world_mut().resource_mut::<TestPoseOverride>().0 = Some(modulated);
                        app.update();

                        let w = app.world_mut();
                        let torso_gtf = *w
                            .query_filtered::<&GlobalTransform, With<EnemyTorsoJoint>>()
                            .single(w);
                        let head_gtf = *w
                            .query_filtered::<&GlobalTransform, With<EnemyHeadJoint>>()
                            .single(w);
                        let mut left_elbow = None;
                        let mut right_elbow = None;
                        for (elbow, gtf) in
                            w.query::<(&EnemyElbowJoint, &GlobalTransform)>().iter(w)
                        {
                            if elbow.is_left {
                                left_elbow = Some(*gtf);
                            } else {
                                right_elbow = Some(*gtf);
                            }
                        }
                        let mut left_knee = None;
                        let mut right_knee = None;
                        for (knee, gtf) in w.query::<(&EnemyKneeJoint, &GlobalTransform)>().iter(w)
                        {
                            if knee.is_left {
                                left_knee = Some(*gtf);
                            } else {
                                right_knee = Some(*gtf);
                            }
                        }
                        validate_rig_global_transforms(
                            &tag,
                            &torso_gtf,
                            &head_gtf,
                            &left_elbow.expect("left elbow"),
                            &right_elbow.expect("right elbow"),
                            &left_knee.expect("left knee"),
                            &right_knee.expect("right knee"),
                            true,
                        )
                        .unwrap_or_else(|e| panic!("FK check failed for {tag}: {e}"));
                    }
                }
            }
        }
    }

    // 3. Verify scene.rs wires last_impact into both Live and Replay 3D poses
    let mut live_app = App::new();
    let mut p = Player::new(SimVec2::ZERO, 0.0, 100);
    p.target_id = Some(1);
    let mut e = Enemy::new(1, "LiveImpact", SimVec2::new(1.2, 0.0), 80, EnemyRole::Engager);
    e.state = EnemyState::Stagger {
        remaining_ticks: 16,
        reaction: HitReactionKind::SnapBack,
    };
    e.last_impact = Some(ImpactPhysics {
        impulse: 0.42,
        height_factor: 1.0,
        lateral_torque: 0.90,
        dir_world: SimVec2::new(1.0, 0.0),
    });
    let mut live_world = SimulationWorld::new(p, vec![e]);
    live_world.outcome = GameOutcome::Ongoing;

    live_app
        .add_plugins((MinimalPlugins, HierarchyPlugin, TransformPlugin))
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .insert_resource(ClientState::from_world(live_world))
        .add_plugins(CoreScenePlugin);
    live_app.update();

    let live_pose = live_app
        .world_mut()
        .query::<&EnemyVisualRoot>()
        .single(live_app.world())
        .current_pose;
    let plain_stagger = pose_and_style_for_state_label("STAGGER_SNAP_BACK").pose;
    assert!(
        live_pose.waist_euler[1] > plain_stagger.waist_euler[1] + 0.15,
        "Live scene sync must apply last_impact lateral torque to staggered enemy rig"
    );

    // Switch to replay mode (match ended) and verify replay frame reproduces the same modulated pose
    {
        let mut client = live_app.world_mut().resource_mut::<ClientState>();
        client.world.outcome = GameOutcome::VictoryEscape;
        client.replay.cursor = 0;
        client.snap_visuals = true;
    }
    live_app.update();
    let replay_pose = live_app
        .world_mut()
        .query::<&EnemyVisualRoot>()
        .single(live_app.world())
        .current_pose;
    assert_eq!(
        live_pose, replay_pose,
        "Replay mode must reproduce exact action-reaction pose from recorded last_impact"
    );
}

#[test]
fn headless_bevy_realtime_flow_pauses_on_melee_entry_and_resumes_on_command() {
    use crate::hud::{
        setup_hud, sync_command_menu_buttons, sync_hud_panels, CommandMenuCache, HudBoxSlot,
        HudTextSlot, UiFontHandle,
    };
    use crate::state::{AppPhase, RTS_TICK_INTERVAL_S};
    use game_core::timeline::DecisionPoint;

    let mut app = App::new();
    app.add_plugins((MinimalPlugins, HierarchyPlugin, TransformPlugin))
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .init_resource::<Assets<Font>>()
        .init_resource::<CommandMenuCache>()
        .insert_resource(UiFontHandle {
            font: Handle::default(),
            supports_korean: true,
        })
        .insert_resource(ClientState::default())
        .add_plugins(CoreScenePlugin)
        .add_systems(Startup, setup_hud)
        .add_systems(
            Update,
            (sync_command_menu_buttons, sync_hud_panels)
                .chain()
                .after(ClientSystemSet::SyncScene),
        );

    // 1. Start combat from Title -> immediately enters continuous real-time flow (rts_paused = false)
    app.update();
    {
        let mut client = app.world_mut().resource_mut::<ClientState>();
        assert_eq!(client.phase, AppPhase::Title);
        client.start_combat_from_title();
        assert_eq!(client.phase, AppPhase::Playing);
        assert!(!client.rts_paused, "Combat start must flow in real time immediately");
        assert!(client.last_interrupt.is_none());
        let cmds = client.world.available_commands();
        assert!(
            !cmds.iter().any(|c| matches!(c, PlayerCommand::Wait { .. })),
            "Turn-based Wait must not appear in real-time available_commands()"
        );
    }
    app.update();

    // Verify HUD displays live real-time banner before melee entry
    {
        let mut banner_q = app.world_mut().query::<(&HudTextSlot, &Text)>();
        let left_title = banner_q
            .iter(app.world())
            .find(|(slot, _)| **slot == HudTextSlot::LeftTitle)
            .map(|(_, t)| t.0.clone())
            .expect("LeftTitle slot must exist");
        assert!(
            left_title.contains("실시간 진행 중") && left_title.contains("1.5m"),
            "Expected live real-time banner, got: {left_title}"
        );
    }

    // 2. Advance real-time frames: must flow continuously while all enemies are > MELEE_RANGE_M,
    //    then auto-pause the exact tick Engager #1 crosses <= MELEE_RANGE_M.
    let mut live_ticks_before_pause = 0u64;
    let mut paused = false;
    for _ in 0..30 {
        {
            let mut client = app.world_mut().resource_mut::<ClientState>();
            let tick_before = client.world.tick;
            let e1_dist_before = client.world.player.pos.distance(client.world.enemies[0].pos);
            client.step_rts_frame(RTS_TICK_INTERVAL_S);
            assert_eq!(
                client.world.tick,
                tick_before + 1,
                "Each unpaused RTS interval must advance 1 simulation tick"
            );
            let e1_dist_after = client.world.player.pos.distance(client.world.enemies[0].pos);
            if e1_dist_after > MELEE_RANGE_M {
                assert!(
                    !client.rts_paused,
                    "Must keep flowing in real time while enemy #1 is outside MELEE_RANGE_M ({e1_dist_before:.2}m -> {e1_dist_after:.2}m)"
                );
                live_ticks_before_pause += 1;
            }
            if client.rts_paused {
                assert!(
                    e1_dist_after <= MELEE_RANGE_M,
                    "Auto-pause must trigger once enemy enters MELEE_RANGE_M, got {e1_dist_after:.2}m"
                );
                assert_eq!(
                    client.last_interrupt,
                    Some(DecisionPoint::InFovThreatStarted { enemy_id: 1 })
                );
                paused = true;
                break;
            }
        }
        app.update();
    }
    assert!(
        live_ticks_before_pause >= 2,
        "Expected multiple uninterrupted real-time ticks before melee entry, got {live_ticks_before_pause}"
    );
    assert!(paused, "ClientState must auto-pause when enemy enters melee range");

    // Verify ticks freeze while paused and HUD banner + CommandPanel border reflect auto-pause
    app.update();
    {
        let mut client = app.world_mut().resource_mut::<ClientState>();
        let frozen_tick = client.world.tick;
        client.step_rts_frame(RTS_TICK_INTERVAL_S * 3.0);
        assert_eq!(client.world.tick, frozen_tick, "Paused state must not advance ticks");
    }
    {
        let mut banner_q = app.world_mut().query::<(&HudTextSlot, &Text)>();
        let left_title = banner_q
            .iter(app.world())
            .find(|(slot, _)| **slot == HudTextSlot::LeftTitle)
            .map(|(_, t)| t.0.clone())
            .expect("LeftTitle slot must exist");
        assert!(
            left_title.contains("자동 정지") && left_title.contains("#1"),
            "Expected auto-pause melee interrupt banner, got: {left_title}"
        );

        let mut box_q = app.world_mut().query::<(&HudBoxSlot, &BorderColor)>();
        let cmd_border = box_q
            .iter(app.world())
            .find(|(slot, _)| **slot == HudBoxSlot::CommandPanel)
            .map(|(_, b)| b.0)
            .expect("CommandPanel box slot must exist");
        assert_eq!(cmd_border, Color::srgb(0.98, 0.78, 0.24));
    }

    // 3. Execute a combat command -> must immediately resume real-time flow and advance ticks
    let tick_at_command = {
        let mut client = app.world_mut().resource_mut::<ClientState>();
        let tick_now = client.world.tick;
        client.execute_command(PlayerCommand::GuardCounter);
        assert!(!client.rts_paused, "Executing a combat command must immediately resume real-time flow");
        assert!(client.last_interrupt.is_none());
        client.step_rts_frame(RTS_TICK_INTERVAL_S);
        assert_eq!(
            client.world.tick,
            tick_now + 1,
            "Simulation tick must resume immediately on the next frame after command execution"
        );
        tick_now
    };
    app.update();
    assert!(app.world().resource::<ClientState>().world.tick > tick_at_command);

    // 4. Restarting with a preset (1v1) also begins immediately in real-time flow
    {
        let mut client = app.world_mut().resource_mut::<ClientState>();
        client.restart_with_preset(1);
        assert_eq!(client.phase, AppPhase::Playing);
        assert!(!client.rts_paused);
        assert_eq!(client.world.enemies.len(), 1);
    }
}

#[test]
fn manual_pause_select_target_banners_and_empty_commands_are_safe() {
    use game_core::timeline::DecisionPoint;

    let mut client = ClientState::from_world(SimulationWorld::default_1v3_scenario());
    assert!(!client.rts_paused);

    // Space toggles manual pause on and off cleanly
    client.toggle_manual_pause();
    assert!(client.rts_paused);
    assert!(client.last_interrupt.is_none());
    assert!(client.format_interrupt_banner().contains("수동 일시정지"));

    client.locale = UiLocale::En;
    assert!(client.format_interrupt_banner().contains("MANUAL PAUSE"));

    // SelectTarget while paused stays paused for immediate follow-up command choice
    client.execute_command(PlayerCommand::SelectTarget { target_id: 1 });
    assert!(client.rts_paused);

    // Space resumes real-time flow
    client.toggle_manual_pause();
    assert!(!client.rts_paused);
    assert!(client.format_interrupt_banner().contains("LIVE"));

    // All interrupt reasons render clear banners in both locales
    for (dp, ko_key, en_key) in [
        (DecisionPoint::InFovThreatStarted { enemy_id: 1 }, "공격 반경", "melee range"),
        (DecisionPoint::BlindSpotAudioCue { enemy_id: 2 }, "사각지대", "Blind-spot"),
        (DecisionPoint::ThirdPartyIntercept { intruder_id: 3 }, "제3자 난입", "third-party"),
        (DecisionPoint::PlayerActionComplete, "동작 완료", "Action complete"),
    ] {
        client.rts_paused = true;
        client.last_interrupt = Some(dp);
        client.locale = UiLocale::Ko;
        assert!(client.format_interrupt_banner().contains(ko_key));
        client.locale = UiLocale::En;
        assert!(client.format_interrupt_banner().contains(en_key));
    }

    // Empty command list and out-of-bounds selected_idx never panic
    client.world.player.hp = 0;
    client.selected_idx = 99;
    assert!(client.world.available_commands().is_empty());
    client.execute_selected_command();
}

#[test]
fn replay_segment_range_looping_and_slow_motion_speed_control() {
    use crate::state::{ReplayController, REPLAY_SPEED_PRESETS};

    let total_frames = 20usize;
    let mut ctrl = ReplayController::default();
    assert!((ctrl.playback_speed - 1.0).abs() < 1e-5);
    assert_eq!(ctrl.effective_range(total_frames), (0, 19));
    assert!(!ctrl.has_custom_segment());
    assert!(!ctrl.loop_playback);

    // Slow down through presets down to minimum (0.1x)
    ctrl.decrease_speed();
    assert!((ctrl.playback_speed - 0.75).abs() < 1e-5);
    ctrl.decrease_speed();
    assert!((ctrl.playback_speed - 0.5).abs() < 1e-5);
    ctrl.decrease_speed();
    assert!((ctrl.playback_speed - 0.25).abs() < 1e-5);
    ctrl.decrease_speed();
    assert!((ctrl.playback_speed - REPLAY_SPEED_PRESETS[0]).abs() < 1e-5);
    ctrl.decrease_speed();
    assert!((ctrl.playback_speed - REPLAY_SPEED_PRESETS[0]).abs() < 1e-5);

    // Speed up to 0.25x and verify slow-motion timer takes 4x longer per tick (400ms/tick)
    ctrl.increase_speed();
    assert!((ctrl.playback_speed - 0.25).abs() < 1e-5);
    ctrl.playing = true;
    ctrl.cursor = 0;
    ctrl.advance_by_delta(Duration::from_millis(250), total_frames);
    assert_eq!(
        ctrl.cursor, 0,
        "250ms at 0.25x (=62.5ms scaled) must not advance a 100ms tick yet"
    );
    ctrl.advance_by_delta(Duration::from_millis(200), total_frames);
    assert_eq!(
        ctrl.cursor, 1,
        "450ms total at 0.25x (=112.5ms scaled) must advance exactly 1 tick"
    );

    // Set A-B segment [5..=8] and verify automatic looping inside range
    ctrl.set_speed(1.0);
    ctrl.playing = false;
    ctrl.cursor = 5;
    ctrl.set_segment_start(total_frames);
    ctrl.cursor = 8;
    ctrl.set_segment_end(total_frames);
    assert!(ctrl.has_custom_segment());
    assert!(ctrl.loop_playback);
    assert_eq!(ctrl.effective_range(total_frames), (5, 8));

    // Pressing Space at/outside end jumps to segment start and plays
    ctrl.toggle_autoplay(total_frames);
    assert!(ctrl.playing);
    assert_eq!(ctrl.cursor, 5);

    // Advance 3 ticks (5 -> 8): stays playing at 8 because loop_playback is true
    ctrl.advance_by_delta(Duration::from_millis(310), total_frames);
    assert_eq!(ctrl.cursor, 8);
    assert!(ctrl.playing);

    // Advance 1 more tick (8 -> wraps to 5)
    ctrl.advance_by_delta(Duration::from_millis(100), total_frames);
    assert_eq!(ctrl.cursor, 5);
    assert!(ctrl.playing);

    // Clearing segment restores full range and disables loop
    ctrl.clear_segment();
    assert!(!ctrl.has_custom_segment());
    assert!(!ctrl.loop_playback);
    assert_eq!(ctrl.effective_range(total_frames), (0, 19));
}

#[test]
fn replay_free_camera_mode_allows_arbitrary_user_position_and_orientation() {
    use crate::coords::replay_free_camera_transform;

    // Verify 3-way camera mode cycling: Orbit -> TopDown -> Free -> Orbit
    assert_eq!(
        ReplayCameraMode::ThirdPersonOrbit.toggle(),
        ReplayCameraMode::TopDown
    );
    assert_eq!(ReplayCameraMode::TopDown.toggle(), ReplayCameraMode::Free);
    assert_eq!(
        ReplayCameraMode::Free.toggle(),
        ReplayCameraMode::ThirdPersonOrbit
    );

    let mut world = SimulationWorld::preset_scenario(1);
    world.outcome = GameOutcome::VictoryEscape;

    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        AssetPlugin::default(),
        TransformPlugin,
        HierarchyPlugin,
    ))
    .init_asset::<Mesh>()
    .init_asset::<StandardMaterial>()
    .insert_resource(ClientState::from_world(world))
    .add_plugins(CoreScenePlugin);
    app.update();

    let custom_pos = Vec3::new(-3.25, 2.40, 4.10);
    let custom_yaw = 1.15_f32;
    let custom_pitch = -0.32_f32;
    {
        let mut client = app.world_mut().resource_mut::<ClientState>();
        client.replay.camera_mode = ReplayCameraMode::Free;
        client.replay.free_camera.position = custom_pos;
        client.replay.free_camera.yaw_rad = custom_yaw;
        client.replay.free_camera.pitch_rad = custom_pitch;
        client.replay.free_camera.initialized = true;
        // Move locally and rotate slightly, then verify floor clamping
        client.replay.free_camera.move_local(0.5, -0.25, 0.2);
        client.replay.free_camera.rotate(0.1, -0.05);
    }
    app.update();

    let (expected_tf, actual_tf) = {
        let client = app.world().resource::<ClientState>();
        let fc = client.replay.free_camera;
        let expected = replay_free_camera_transform(fc.position, fc.yaw_rad, fc.pitch_rad);
        let actual = *app
            .world_mut()
            .query_filtered::<&Transform, With<MainSceneCamera>>()
            .single(app.world());
        (expected, actual)
    };
    assert!(
        (actual_tf.translation - expected_tf.translation).length() < 1e-4,
        "MainSceneCamera translation must match ReplayFreeCamera position: actual={:?} expected={:?}",
        actual_tf.translation,
        expected_tf.translation
    );
    let dot_err = (1.0 - actual_tf.rotation.dot(expected_tf.rotation).abs()).abs();
    let rot_err = actual_tf.rotation.angle_between(expected_tf.rotation);
    assert!(
        dot_err < 1e-5 && rot_err < 2e-3,
        "MainSceneCamera rotation must match ReplayFreeCamera yaw/pitch: actual={:?} expected={:?} dot_err={dot_err} err={rot_err}",
        actual_tf.rotation,
        expected_tf.rotation
    );

    // Verify floor height clamping (cannot sink below y = 0.25m)
    {
        let mut client = app.world_mut().resource_mut::<ClientState>();
        client.replay.free_camera.move_local(0.0, 0.0, -100.0);
        assert!(
            client.replay.free_camera.position.y >= 0.25 - 1e-5,
            "Free camera must clamp above floor, got y={}",
            client.replay.free_camera.position.y
        );
    }
}

#[test]
fn playtest_groin_kick_low_strike_crouch_and_close_uppercut_combo_pass_biomechanics_and_fk() {
    use crate::model::{
        player_pose_for_state_label, pose_for_action_phase, validate_pose_biomechanics,
    };

    // 1. Groin Kick aims squarely at opponent's groin (high hip flexion, straight snapping leg, centered)
    let groin = pose_and_style_for_state_label("STRIKE_GROIN_KICK").pose;
    assert!(
        groin.right_hip_euler[0] >= 1.25,
        "GroinKick right hip flexion must drive upward to groin height, got {:.2}",
        groin.right_hip_euler[0]
    );
    assert!(
        groin.right_knee_pitch_rad >= -0.20,
        "GroinKick knee must extend cleanly at impact, got {:.2}",
        groin.right_knee_pitch_rad
    );
    assert!(
        groin.right_hip_euler[1].abs() <= 0.05 && groin.right_hip_euler[2].abs() <= 0.05,
        "GroinKick must stay aligned on centerline toward groin"
    );

    // 2. Low Strike uses a deep knee-bent lowered crouch stance
    let low = player_pose_for_state_label("STRIKE_LOW");
    assert!(
        low.hip_offset_y <= -0.16,
        "STRIKE_LOW must lower hips into crouch, got hip_offset_y={:.2}",
        low.hip_offset_y
    );
    assert!(
        low.left_knee_pitch_rad <= -1.25 && low.right_knee_pitch_rad <= -1.10,
        "STRIKE_LOW must bend both knees deeply, got L={:.2}, R={:.2}",
        low.left_knee_pitch_rad,
        low.right_knee_pitch_rad
    );

    // 3. Close-range strike combos automatically include Right Uppercut finisher and pass ROM + FK
    let uppercut = player_pose_for_state_label("STRIKE_UPPERCUT");
    validate_pose_biomechanics("STRIKE_UPPERCUT", &uppercut, false)
        .expect("STRIKE_UPPERCUT must pass ROM biomechanics");
    assert!(
        (1.10..=1.55).contains(&uppercut.right_arm_euler[0])
            && uppercut.right_elbow_pitch_rad >= 1.25,
        "Uppercut must keep upper arm angled forward-below-shoulder and elbow bent ~90 deg so forearm drives UP & FORWARD to chin, got arm_pitch={:.2}, elbow={:.2}",
        uppercut.right_arm_euler[0],
        uppercut.right_elbow_pitch_rad
    );

    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        AssetPlugin::default(),
        TransformPlugin,
        HierarchyPlugin,
    ))
    .init_asset::<Mesh>()
    .init_asset::<StandardMaterial>()
    .insert_resource(ClientState::from_world(SimulationWorld::preset_scenario(1)))
    .init_resource::<TestPoseOverride>()
    .add_plugins(CoreScenePlugin)
    .add_systems(
        Update,
        apply_test_pose_override.after(crate::ClientSystemSet::SyncScene),
    );

    for label in [
        "STRIKE_GROIN_KICK",
        "STRIKE_LOW",
        "STRIKE_UPPERCUT",
        "STRIKE_CLOSE",
        "STRIKE_MID_CLOSE",
        "STRIKE_LOW_CLOSE",
    ] {
        let base = player_pose_for_state_label(label);
        for &phase_t in &[0.0_f32, 0.25, 0.50, 0.78, 0.90, 1.0] {
            let p = pose_for_action_phase(label, base, phase_t);
            validate_pose_biomechanics(label, &p, false)
                .unwrap_or_else(|e| panic!("ROM failed for {label}@{phase_t:.2}: {e}"));
            app.world_mut().resource_mut::<TestPoseOverride>().0 = Some(p);
            app.update();
            let w = app.world_mut();
            let torso_gtf = *w
                .query_filtered::<&GlobalTransform, With<EnemyTorsoJoint>>()
                .single(w);
            let head_gtf = *w
                .query_filtered::<&GlobalTransform, With<EnemyHeadJoint>>()
                .single(w);
            let mut left_elbow = None;
            let mut right_elbow = None;
            for (elbow, gtf) in w.query::<(&EnemyElbowJoint, &GlobalTransform)>().iter(w) {
                if elbow.is_left {
                    left_elbow = Some(*gtf);
                } else {
                    right_elbow = Some(*gtf);
                }
            }
            let mut left_knee = None;
            let mut right_knee = None;
            for (knee, gtf) in w.query::<(&EnemyKneeJoint, &GlobalTransform)>().iter(w) {
                if knee.is_left {
                    left_knee = Some(*gtf);
                } else {
                    right_knee = Some(*gtf);
                }
            }
            validate_rig_global_transforms(
                label,
                &torso_gtf,
                &head_gtf,
                &left_elbow.expect("left elbow"),
                &right_elbow.expect("right elbow"),
                &left_knee.expect("left knee"),
                &right_knee.expect("right knee"),
                true,
            )
            .unwrap_or_else(|e| panic!("FK failed for {label}@{phase_t:.2}: {e}"));
        }
    }
}

#[test]
fn fixed_biomechanics_grounding_uppercut_elbow_clutch_and_getup_pass_physics_audit() {
    use crate::model::{
        apply_action_reaction_physics, apply_locomotion_gait, collapse_pose_for_progress,
        getup_pose_for_progress, player_pose_for_state_label, pose_and_style_for_state_label,
        EnemyAnkleJoint,
    };

    // 1. apply_action_reaction_physics must never lift STAGGER_GROIN_CLUTCH pelvis upward
    let groin_clutch = pose_and_style_for_state_label("STAGGER_GROIN_CLUTCH").pose;
    let reacted = apply_action_reaction_physics(groin_clutch, 0.35, -1.0, 0.0, 0.0);
    assert!(
        reacted.hip_offset_y <= groin_clutch.hip_offset_y + 1e-4,
        "Low-impact reaction must not pop crouched hip upward: base={:.3}, reacted={:.3}",
        groin_clutch.hip_offset_y,
        reacted.hip_offset_y
    );

    // 2. apply_locomotion_gait must not overlay walking legs onto committed strikes, grapples, staggers, or knockdowns
    for label in [
        "STRIKE",
        "STRIKE_ELBOW",
        "STRIKE_PALM_HEEL",
        "GRAPPLE",
        "STAGGER_SNAP_BACK",
        "KNOCKDOWN",
        "PARRY_SLIP_LEFT",
    ] {
        let base = player_pose_for_state_label(label);
        let after = apply_locomotion_gait(base, label, 1.2, 1.0, 0.4);
        assert_eq!(
            after, base,
            "Locomotion gait must be suppressed during committed combat state {label}"
        );
    }

    // 3. live_enemy_action_phase must progress monotonically across EnemyState::Strike 3 -> 2 -> 1
    let mut client = ClientState::from_world(SimulationWorld::preset_scenario(1));
    client.rts_paused = true;
    let p3 = client
        .live_enemy_action_phase(&EnemyState::Strike { remaining_ticks: 3 })
        .unwrap();
    let p2 = client
        .live_enemy_action_phase(&EnemyState::Strike { remaining_ticks: 2 })
        .unwrap();
    let p1 = client
        .live_enemy_action_phase(&EnemyState::Strike { remaining_ticks: 1 })
        .unwrap();
    assert!(
        p3 < p2 && p2 < p1,
        "Enemy Strike action phase must advance monotonically without stalling: p3={p3:.2}, p2={p2:.2}, p1={p1:.2}"
    );

    // 4. Headless FK verification of fixed poses, ankle joints, collapse, and 2-stage get-up
    let mut player = Player::new(SimVec2::ZERO, 0.0, 100);
    player.target_id = Some(1);
    let enemy = Enemy::new(1, "AuditRig", SimVec2::new(1.2, 0.0), 80, EnemyRole::Engager);
    let world = SimulationWorld::new(player, vec![enemy]);

    let mut app = App::new();
    app.add_plugins((MinimalPlugins, HierarchyPlugin, TransformPlugin))
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .init_resource::<TestPoseOverride>()
        .insert_resource(ClientState::from_world(world))
        .add_plugins(CoreScenePlugin)
        .add_systems(
            Update,
            apply_test_pose_override.after(ClientSystemSet::SyncScene),
        );
    app.update();

    // Verify ankle joints exist (2 per enemy)
    let ankle_count = app
        .world_mut()
        .query::<&EnemyAnkleJoint>()
        .iter(app.world())
        .count();
    assert_eq!(ankle_count, 2, "Each enemy rig must have 2 EnemyAnkleJoints");

    let eval_rig = |app: &mut App, name: &str, pose: EnemyPoseSpec, check_grounding: bool| {
        app.world_mut().resource_mut::<TestPoseOverride>().0 = Some(pose);
        app.update();
        let w = app.world_mut();
        let torso_gtf = *w
            .query_filtered::<&GlobalTransform, With<EnemyTorsoJoint>>()
            .single(w);
        let head_gtf = *w
            .query_filtered::<&GlobalTransform, With<EnemyHeadJoint>>()
            .single(w);
        let (mut l_el, mut r_el) = (None, None);
        for (el, gtf) in w.query::<(&EnemyElbowJoint, &GlobalTransform)>().iter(w) {
            if el.is_left {
                l_el = Some(*gtf);
            } else {
                r_el = Some(*gtf);
            }
        }
        let (mut l_kn, mut r_kn) = (None, None);
        for (kn, gtf) in w.query::<(&EnemyKneeJoint, &GlobalTransform)>().iter(w) {
            if kn.is_left {
                l_kn = Some(*gtf);
            } else {
                r_kn = Some(*gtf);
            }
        }
        let m = validate_rig_global_transforms(
            name,
            &torso_gtf,
            &head_gtf,
            &l_el.unwrap(),
            &r_el.unwrap(),
            &l_kn.unwrap(),
            &r_kn.unwrap(),
            check_grounding,
        )
        .unwrap_or_else(|e| panic!("FK validation failed for {name}: {e}"));
        (m, r_el.unwrap().translation())
    };

    // Uppercut: right fist drives UP and FORWARD (enemy at x=+1.2 facing -X, so forward = smaller X)
    let (uc_m, uc_rel) = eval_rig(
        &mut app,
        "AUDIT_UPPERCUT",
        player_pose_for_state_label("STRIKE_UPPERCUT"),
        true,
    );
    assert!(
        uc_m.right_fist_world.y > uc_rel.y + 0.20,
        "Uppercut fist must rise clearly above elbow: fist_y={:.2}, elbow_y={:.2}",
        uc_m.right_fist_world.y,
        uc_rel.y
    );
    assert!(
        uc_m.right_fist_world.x < uc_rel.x,
        "Uppercut fist must drive forward toward opponent (-X), not backward toward own face: fist_x={:.2}, elbow_x={:.2}",
        uc_m.right_fist_world.x,
        uc_rel.x
    );

    // Elbow strike: elbow leads forward in front of fist (smaller X when facing -X)
    let (el_m, el_rel) = eval_rig(
        &mut app,
        "AUDIT_ELBOW",
        pose_and_style_for_state_label("STRIKE_ELBOW").pose,
        true,
    );
    assert!(
        el_rel.x <= el_m.right_fist_world.x + 0.02,
        "Horizontal elbow point must lead forward toward target: elbow_x={:.2}, fist_x={:.2}",
        el_rel.x,
        el_m.right_fist_world.x
    );

    // DoubleOver & GroinClutch: hands drawn inward clutching body (fist separation < 0.35m)
    for clutch_label in ["STAGGER_DOUBLE_OVER", "STAGGER_GROIN_CLUTCH"] {
        let (cm, _) = eval_rig(
            &mut app,
            clutch_label,
            pose_and_style_for_state_label(clutch_label).pose,
            true,
        );
        let sep = (cm.left_fist_world - cm.right_fist_world).length();
        assert!(
            sep <= 0.35 && sep >= 0.08,
            "{clutch_label} fists must clutch inward without colliding or spreading wide, got sep={sep:.3}m"
        );
    }

    // ParrySlip left/right: zero fist collision (sep >= 0.15m)
    for parry_label in ["PARRY_SLIP_LEFT", "PARRY_SLIP_RIGHT"] {
        let (pm, _) = eval_rig(
            &mut app,
            parry_label,
            player_pose_for_state_label(parry_label),
            true,
        );
        let sep = (pm.left_fist_world - pm.right_fist_world).length();
        assert!(
            sep >= 0.15,
            "{parry_label} fists must stay separated, got sep={sep:.3}m"
        );
    }

    // Collapse and 2-stage tactical get-up: boots must never stab deeply underground (> -0.08m)
    let kb = pose_and_style_for_state_label("STAGGER_KNOCKBACK").pose;
    let kd = pose_and_style_for_state_label("KNOCKDOWN").pose;
    let neut = pose_and_style_for_state_label("NEUTRALIZED").pose;
    let rec = pose_and_style_for_state_label("RECOVER").pose;
    for &p in &[0.0_f32, 0.25, 0.48, 0.75, 1.0] {
        let (cm, _) = eval_rig(
            &mut app,
            &format!("AUDIT_COLLAPSE@{p:.2}"),
            collapse_pose_for_progress(kb, neut, p),
            false,
        );
        assert!(
            cm.lowest_foot_y >= -0.08,
            "Collapse@{p:.2} foot stabbed underground: lowest_foot_y={:.3}m",
            cm.lowest_foot_y
        );

        let (gm, _) = eval_rig(
            &mut app,
            &format!("AUDIT_GETUP@{p:.2}"),
            getup_pose_for_progress(kd, rec, p),
            false,
        );
        assert!(
            gm.lowest_foot_y >= -0.08,
            "GetUp@{p:.2} foot stabbed underground: lowest_foot_y={:.3}m",
            gm.lowest_foot_y
        );
    }

    // 5. Player ready stance must be an authentic Krav Maga Passive/Semi-Passive ("Fence") stance,
    //    not a bladed high-elbow boxing fighting guard.
    let ready = player_guard_pose();
    assert!(
        ready.torso_yaw_rad.abs() <= 0.12 && ready.waist_euler[1].abs() <= 0.10,
        "Krav Maga passive ready stance must keep torso nearly square (non-bladed), got torso_yaw={:.2}, waist_yaw={:.2}",
        ready.torso_yaw_rad,
        ready.waist_euler[1]
    );
    assert!(
        ready.left_arm_euler[0] <= 0.50 && ready.right_arm_euler[0] <= 0.50,
        "Krav Maga passive ready stance must keep elbows relaxed down by ribs (not raised boxing guard), got L={:.2}, R={:.2}",
        ready.left_arm_euler[0],
        ready.right_arm_euler[0]
    );
    let (ready_m, _) = eval_rig(&mut app, "AUDIT_KRAV_PASSIVE_READY", ready, true);
    let ready_sep = (ready_m.left_fist_world - ready_m.right_fist_world).length();
    assert!(
        (1.12..=1.32).contains(&ready_m.left_fist_world.y)
            && (1.12..=1.32).contains(&ready_m.right_fist_world.y)
            && ready_sep >= 0.30,
        "Krav Maga passive fence hands must sit at chest height (~1.12..1.32m) and shoulder-width apart, got L_y={:.2}, R_y={:.2}, sep={:.2}m",
        ready_m.left_fist_world.y,
        ready_m.right_fist_world.y,
        ready_sep
    );

    // 6. Enemies must retain a conventional bladed fighting stance (STALK) and transition
    //    their action phases from/to STALK rather than the player's Krav Maga passive stance.
    let enemy_stalk = pose_and_style_for_state_label("STALK").pose;
    assert!(
        enemy_stalk.torso_yaw_rad >= 0.20
            && enemy_stalk.left_arm_euler[0] >= 0.70
            && enemy_stalk.right_arm_euler[0] >= 0.70,
        "Enemy STALK must remain a conventional bladed fighting stance with raised guard arms"
    );
    let enemy_tele_start = crate::model::enemy_pose_for_action_phase(
        "TELEGRAPH",
        pose_and_style_for_state_label("TELEGRAPH").pose,
        0.0,
    );
    assert!(
        (enemy_tele_start.left_arm_euler[0] - enemy_stalk.left_arm_euler[0]).abs() < 0.02,
        "Enemy TELEGRAPH@0.0 must start from enemy fighting stance (STALK), not player passive stance"
    );

    // 7. Hand shape distinction: Krav Maga player defaults to OpenPalm in ready/defense/palm-heel/grapple
    //    and clenches Fist only on punch strikes & punch feints; enemies default to Fist.
    use crate::model::{
        enemy_hand_shape_for_state_label, player_hand_shape_for_state_label, EnemyHandVisual,
        HandShape, PlayerHandVisual,
    };
    for open_label in [
        "OBSERVE",
        "TARGET_SELECT",
        "TURN_HEAD_LEFT",
        "GUARD_COUNTER",
        "PARRY_SLIP_LEFT",
        "STRIKE_PALM_HEEL",
        "STRIKE_ELBOW",
        "STRIKE_GROIN_KICK",
        "GRAPPLE",
    ] {
        assert_eq!(
            player_hand_shape_for_state_label(open_label),
            HandShape::OpenPalm,
            "Player state {open_label} must use OpenPalm hand shape"
        );
    }
    for fist_label in [
        "STRIKE",
        "STRIKE_MID",
        "STRIKE_LOW",
        "STRIKE_CLOSE",
        "STRIKE_UPPERCUT",
        "FEINT",
    ] {
        assert_eq!(
            player_hand_shape_for_state_label(fist_label),
            HandShape::Fist,
            "Player state {fist_label} must clench Fist"
        );
    }
    assert_eq!(enemy_hand_shape_for_state_label("STALK"), HandShape::Fist);
    assert_eq!(enemy_hand_shape_for_state_label("STRIKE"), HandShape::Fist);
    assert_eq!(enemy_hand_shape_for_state_label("GRAPPLE"), HandShape::OpenPalm);

    // Verify ECS PlayerHandVisual toggles from OpenPalm (Observe) -> Fist (Strike)
    {
        app.world_mut().resource_mut::<TestPoseOverride>().0 = None;
        let mut client = app.world_mut().resource_mut::<ClientState>();
        client.world.player.state = game_core::state::PlayerState::Observe;
        client.snap_visuals = true;
    }
    app.update();
    let mut p_open_vis = 0;
    let mut p_fist_hidden = 0;
    for (hand, vis) in app
        .world_mut()
        .query::<(&PlayerHandVisual, &Visibility)>()
        .iter(app.world())
    {
        match hand.shape {
            HandShape::OpenPalm if *vis == Visibility::Inherited => p_open_vis += 1,
            HandShape::Fist if *vis == Visibility::Hidden => p_fist_hidden += 1,
            _ => {}
        }
    }
    assert_eq!(p_open_vis, 2, "Player Observe must show 2 OpenPalm hands");
    assert_eq!(p_fist_hidden, 2, "Player Observe must hide 2 Fist hands");

    {
        let mut client = app.world_mut().resource_mut::<ClientState>();
        client.world.player.state = game_core::state::PlayerState::Engaging(
            game_core::state::EngagingState::Offense(game_core::state::OffenseState::Strike {
                target_id: 1,
                zone: game_core::state::StrikeZone::High,
                remaining_ticks: 3,
                after_feint: false,
                close_uppercut: false,
            }),
        );
        client.snap_visuals = true;
    }
    app.update();
    let mut p_fist_vis = 0;
    let mut p_open_hidden = 0;
    for (hand, vis) in app
        .world_mut()
        .query::<(&PlayerHandVisual, &Visibility)>()
        .iter(app.world())
    {
        match hand.shape {
            HandShape::Fist if *vis == Visibility::Inherited => p_fist_vis += 1,
            HandShape::OpenPalm if *vis == Visibility::Hidden => p_open_hidden += 1,
            _ => {}
        }
    }
    assert_eq!(p_fist_vis, 2, "Player Strike must show 2 clenched Fist hands");
    assert_eq!(p_open_hidden, 2, "Player Strike must hide 2 OpenPalm hands");

    let enemy_hand_count = app
        .world_mut()
        .query::<&EnemyHandVisual>()
        .iter(app.world())
        .count();
    assert_eq!(
        enemy_hand_count, 4,
        "Each enemy must spawn 2 Fist + 2 OpenPalm hand visuals"
    );

    // 8. GroinKick forward fold + HammerFist downward nape smash biomechanics & FK verification
    let groin_clutch = pose_and_style_for_state_label("STAGGER_GROIN_CLUTCH").pose;
    let groin_reacted = apply_action_reaction_physics(groin_clutch, 0.22, -1.0, 0.0, 0.0);
    assert!(
        groin_clutch.torso_pitch_rad + groin_clutch.waist_euler[0] <= -0.90
            && groin_reacted.torso_pitch_rad + groin_reacted.waist_euler[0] <= -0.95
            && groin_reacted.lunge_offset_z <= 0.05,
        "Groin-kick hit reaction must fold opponent deeply forward (not backward): base_pitch={:.2}, reacted_pitch={:.2}, lunge_z={:.3}",
        groin_clutch.torso_pitch_rad + groin_clutch.waist_euler[0],
        groin_reacted.torso_pitch_rad + groin_reacted.waist_euler[0],
        groin_reacted.lunge_offset_z
    );

    assert_eq!(
        player_hand_shape_for_state_label("STRIKE_HAMMER_FIST"),
        HandShape::Fist,
        "HammerFist must clench the fist for downward nape impact"
    );
    let hf_base = player_pose_for_state_label("STRIKE_HAMMER_FIST");
    let hf_chamber = crate::model::chamber_pose_for_action("STRIKE_HAMMER_FIST");
    let (hf_ch_m, _) = eval_rig(&mut app, "AUDIT_HAMMER_CHAMBER", hf_chamber, true);
    let (hf_imp_m, _) = eval_rig(&mut app, "AUDIT_HAMMER_IMPACT", hf_base, true);
    assert!(
        hf_ch_m.right_fist_world.y > 1.70 && hf_imp_m.right_fist_world.y < 1.15,
        "HammerFist must wind up high overhead (>1.70m) and chop sharply downward to nape height (<1.15m): chamber_y={:.2}m, impact_y={:.2}m",
        hf_ch_m.right_fist_world.y,
        hf_imp_m.right_fist_world.y
    );
    for &phase_t in &[0.0_f32, 0.25, 0.50, 0.75, 1.0] {
        let p = crate::model::pose_for_action_phase("STRIKE_HAMMER_FIST", hf_base, phase_t);
        validate_pose_biomechanics("STRIKE_HAMMER_FIST", &p, false)
            .unwrap_or_else(|e| panic!("HammerFist ROM failed @{phase_t:.2}: {e}"));
        let _ = eval_rig(&mut app, &format!("AUDIT_HAMMER@{phase_t:.2}"), p, true);
    }
}

#[test]
fn combat_style_skill_and_weapon_poses_and_lerps_pass_rom_and_headless_fk() {
    use crate::model::{
        enemy_hand_shape_for_profile_state_label, enemy_pose_for_profile_action_phase,
        pose_and_style_for_enemy_profile_state, pose_and_style_for_profile_state_label, HandShape,
    };
    use game_core::state::{CombatStyle, EnemyProfile, EnemyWeapon, SkillTier};

    let standing_states = [
        ("STALK", EnemyState::Stalk),
        ("ADVANCE", EnemyState::Advance { remaining_ticks: 3 }),
        ("GUARD", EnemyState::Guard { remaining_ticks: 5 }),
        ("TELEGRAPH", EnemyState::Telegraph { remaining_ticks: 4 }),
        ("STRIKE", EnemyState::Strike { remaining_ticks: 2 }),
        ("GRAPPLE", EnemyState::Grapple { remaining_ticks: 3 }),
        ("RECOVER", EnemyState::Recover { remaining_ticks: 5 }),
    ];
    let transitions = [
        ("STALK", "GUARD"),
        ("STALK", "TELEGRAPH"),
        ("TELEGRAPH", "STRIKE"),
        ("STRIKE", "RECOVER"),
        ("RECOVER", "STALK"),
        ("ADVANCE", "GRAPPLE"),
        ("GRAPPLE", "RECOVER"),
        ("STALK", "STAGGER_SNAP_BACK"),
        ("STALK", "STAGGER_DOUBLE_OVER"),
        ("STALK", "STAGGER_GROIN_CLUTCH"),
        ("STALK", "STAGGER_KNOCKBACK"),
        ("GUARD", "STAGGER_SNAP_BACK"),
        ("GUARD", "STAGGER_DOUBLE_OVER"),
        ("GUARD", "STAGGER_GROIN_CLUTCH"),
        ("GUARD", "STAGGER_GUARD_FLINCH"),
        ("TELEGRAPH", "STAGGER_SNAP_BACK"),
        ("TELEGRAPH", "STAGGER_DOUBLE_OVER"),
        ("TELEGRAPH", "STAGGER_GROIN_CLUTCH"),
        ("STRIKE", "STAGGER_SNAP_BACK"),
        ("STRIKE", "STAGGER_DOUBLE_OVER"),
        ("STRIKE", "STAGGER_GROIN_CLUTCH"),
        ("STRIKE", "STAGGER_KNOCKBACK"),
    ];

    let mut player = Player::new(SimVec2::ZERO, 0.0, 100);
    player.target_id = Some(1);
    let enemy = Enemy::new(1, "ProfileRig", SimVec2::new(1.2, 0.0), 80, EnemyRole::Engager);
    let world = SimulationWorld::new(player, vec![enemy]);

    let mut app = App::new();
    app.add_plugins((MinimalPlugins, HierarchyPlugin, TransformPlugin))
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .init_resource::<TestPoseOverride>()
        .insert_resource(ClientState::from_world(world))
        .add_plugins(CoreScenePlugin)
        .add_systems(
            Update,
            apply_test_pose_override.after(ClientSystemSet::SyncScene),
        );
    app.update();

    let eval_fk = |app: &mut App,
                   tag: &str,
                   pose: EnemyPoseSpec|
     -> Result<(RigKinematicsMetrics, Vec3, Vec3, Vec3, Vec3), String> {
        validate_pose_biomechanics(tag, &pose, false)?;
        app.world_mut().resource_mut::<TestPoseOverride>().0 = Some(pose);
        app.update();
        let w = app.world_mut();
        let torso_gtf = *w
            .query_filtered::<&GlobalTransform, With<EnemyTorsoJoint>>()
            .single(w);
        let head_gtf = *w
            .query_filtered::<&GlobalTransform, With<EnemyHeadJoint>>()
            .single(w);
        let (mut l_el, mut r_el) = (None, None);
        for (el, gtf) in w.query::<(&EnemyElbowJoint, &GlobalTransform)>().iter(w) {
            if el.is_left {
                l_el = Some(*gtf);
            } else {
                r_el = Some(*gtf);
            }
        }
        let (mut l_kn, mut r_kn) = (None, None);
        for (kn, gtf) in w.query::<(&EnemyKneeJoint, &GlobalTransform)>().iter(w) {
            if kn.is_left {
                l_kn = Some(*gtf);
            } else {
                r_kn = Some(*gtf);
            }
        }
        let l_kn_g = l_kn.expect("left knee");
        let r_kn_g = r_kn.expect("right knee");
        let metrics = validate_rig_global_transforms(
            tag,
            &torso_gtf,
            &head_gtf,
            &l_el.expect("left elbow"),
            &r_el.expect("right elbow"),
            &l_kn_g,
            &r_kn_g,
            true,
        )?;
        Ok((
            metrics,
            torso_gtf.translation(),
            head_gtf.translation(),
            l_kn_g.translation(),
            r_kn_g.translation(),
        ))
    };

    let mut errors = Vec::new();

    // 1. Sweep all 5 CombatStyle x 4 SkillTier (unarmed) across standing states, lerp transitions, and action phases
    let mut guard_sigs = std::collections::HashMap::new();
    let mut strike_sigs = std::collections::HashMap::new();

    for style in CombatStyle::ALL {
        for skill in SkillTier::ALL {
            let profile = EnemyProfile::new(style, skill, EnemyWeapon::Unarmed);
            for (label, state) in &standing_states {
                let live_spec = pose_and_style_for_enemy_profile_state(state, profile);
                let replay_spec = pose_and_style_for_profile_state_label(label, profile);
                let canonical = pose_and_style_for_state_label(label);
                assert_eq!(
                    live_spec, replay_spec,
                    "Live and replay specs must match for {style:?}/{skill:?}/{label}"
                );
                assert_eq!(
                    live_spec.base_srgb, canonical.base_srgb,
                    "Profile pose must preserve canonical state color for {label}"
                );
                let tag = format!("{style:?}_{skill:?}_{label}");
                match eval_fk(&mut app, &tag, live_spec.pose) {
                    Ok(sig) => {
                        if skill == SkillTier::Trained {
                            if *label == "GUARD" {
                                guard_sigs.insert(style.label(), sig);
                            } else if *label == "STRIKE" {
                                strike_sigs.insert(style.label(), sig);
                            }
                        }
                    }
                    Err(e) => errors.push(e),
                }
            }

            // Verify combat transition lerps (0.25 / 0.50 / 0.75) for every style & skill tier
            for (from_l, to_l) in transitions {
                let p_from = pose_and_style_for_profile_state_label(from_l, profile).pose;
                let p_to = pose_and_style_for_profile_state_label(to_l, profile).pose;
                for &t in &[0.25_f32, 0.50, 0.75] {
                    let mid = p_from.lerp(p_to, t);
                    let tag = format!("{style:?}_{skill:?}_{from_l}->{to_l}@t={t:.2}");
                    if let Err(e) = eval_fk(&mut app, &tag, mid) {
                        errors.push(e);
                    }
                }
            }

            // Verify multi-phase action curves for STRIKE and TELEGRAPH
            for action in ["TELEGRAPH", "STRIKE"] {
                let base = pose_and_style_for_profile_state_label(action, profile).pose;
                for &phase_t in &[0.0_f32, 0.25, 0.50, 0.75, 1.0] {
                    let p = enemy_pose_for_profile_action_phase(action, base, profile, phase_t);
                    let tag = format!("{style:?}_{skill:?}_PHASE_{action}@{phase_t:.2}");
                    if let Err(e) = eval_fk(&mut app, &tag, p) {
                        errors.push(e);
                    }
                }
            }
        }
    }

    // 2. Sweep all 3 armed EnemyWeapons (Blunt, Bladed, Firearm) x 4 SkillTier across states, lerps, and action phases
    let mut weapon_sigs = std::collections::HashMap::new();
    for weapon in [EnemyWeapon::Blunt, EnemyWeapon::Bladed, EnemyWeapon::Firearm] {
        for skill in SkillTier::ALL {
            let profile = EnemyProfile::new(CombatStyle::Thug, skill, weapon);
            for (label, state) in &standing_states {
                let live_spec = pose_and_style_for_enemy_profile_state(state, profile);
                let replay_spec = pose_and_style_for_profile_state_label(label, profile);
                assert_eq!(live_spec, replay_spec);
                let tag = format!("{weapon:?}_{skill:?}_{label}");
                match eval_fk(&mut app, &tag, live_spec.pose) {
                    Ok(sig) => {
                        if skill == SkillTier::Novice {
                            weapon_sigs.insert((weapon.label(), *label), sig);
                        }
                    }
                    Err(e) => errors.push(e),
                }
            }

            for (from_l, to_l) in transitions {
                let p_from = pose_and_style_for_profile_state_label(from_l, profile).pose;
                let p_to = pose_and_style_for_profile_state_label(to_l, profile).pose;
                for &t in &[0.25_f32, 0.50, 0.75] {
                    let mid = p_from.lerp(p_to, t);
                    let tag = format!("{weapon:?}_{skill:?}_{from_l}->{to_l}@t={t:.2}");
                    if let Err(e) = eval_fk(&mut app, &tag, mid) {
                        errors.push(e);
                    }
                }
            }

            for action in ["TELEGRAPH", "STRIKE"] {
                let base = pose_and_style_for_profile_state_label(action, profile).pose;
                for &phase_t in &[0.0_f32, 0.25, 0.50, 0.75, 1.0] {
                    let p = enemy_pose_for_profile_action_phase(action, base, profile, phase_t);
                    let tag = format!("{weapon:?}_{skill:?}_PHASE_{action}@{phase_t:.2}");
                    if let Err(e) = eval_fk(&mut app, &tag, p) {
                        errors.push(e);
                    }
                }
            }

            // Verify Armed -> Unarmed disarm transitions across all 5 underlying CombatStyles
            for style in CombatStyle::ALL {
                let unarmed = EnemyProfile::new(style, skill, EnemyWeapon::Unarmed);
                for from_l in ["STALK", "GUARD", "TELEGRAPH", "STRIKE"] {
                    let p_from = pose_and_style_for_profile_state_label(from_l, profile).pose;
                    for to_l in ["STAGGER_DOUBLE_OVER", "RECOVER", "STALK"] {
                        let p_to = pose_and_style_for_profile_state_label(to_l, unarmed).pose;
                        for &t in &[0.25_f32, 0.50, 0.75] {
                            let mid = p_from.lerp(p_to, t);
                            let tag = format!(
                                "DISARM_{weapon:?}_{skill:?}_{from_l}->{style:?}_{to_l}@t={t:.2}"
                            );
                            if let Err(e) = eval_fk(&mut app, &tag, mid) {
                                errors.push(e);
                            }
                        }
                    }
                }
            }
        }
    }

    // Verify downed transitions from profile poses pass downed ROM limits
    for profile in [
        EnemyProfile::new(CombatStyle::Boxer, SkillTier::Trained, EnemyWeapon::Unarmed),
        EnemyProfile::new(CombatStyle::Thug, SkillTier::Novice, EnemyWeapon::Blunt),
        EnemyProfile::new(CombatStyle::Mixed, SkillTier::Veteran, EnemyWeapon::Firearm),
    ] {
        let p_stagger = pose_and_style_for_profile_state_label("STAGGER_SNAP_BACK", profile).pose;
        let p_neut = pose_and_style_for_profile_state_label("NEUTRALIZED", profile).pose;
        let p_kd = pose_and_style_for_profile_state_label("KNOCKDOWN", profile).pose;
        let p_rec = pose_and_style_for_profile_state_label("RECOVER", profile).pose;
        for &t in &[0.25_f32, 0.50, 0.75] {
            if let Err(e) = validate_pose_biomechanics(
                "PROFILE_STAGGER->NEUTRALIZED",
                &p_stagger.lerp(p_neut, t),
                true,
            ) {
                errors.push(e);
            }
            if let Err(e) = validate_pose_biomechanics(
                "PROFILE_KNOCKDOWN->RECOVER",
                &p_kd.lerp(p_rec, t),
                true,
            ) {
                errors.push(e);
            }
        }
    }

    assert!(
        errors.is_empty(),
        "Style/Skill/Weapon ROM & FK violations ({}):\n{}",
        errors.len(),
        errors.join("\n")
    );

    // 3. Silhouette separation across all 5 CombatStyles in both GUARD and STRIKE
    let styles = CombatStyle::ALL;
    for (mode_name, sig_map) in [("GUARD", &guard_sigs), ("STRIKE", &strike_sigs)] {
        for i in 0..styles.len() {
            for j in (i + 1)..styles.len() {
                let sa = styles[i];
                let sb = styles[j];
                let (ma, ta, ha, lka, rka) = sig_map[sa.label()];
                let (mb, tb, hb, lkb, rkb) = sig_map[sb.label()];
                let delta = (ma.left_fist_world - mb.left_fist_world).length()
                    + (ma.right_fist_world - mb.right_fist_world).length()
                    + (ta - tb).length()
                    + (ha - hb).length()
                    + (lka - lkb).length()
                    + (rka - rkb).length();
                assert!(
                    delta >= 0.25,
                    "{mode_name}: styles {sa:?} and {sb:?} lack silhouette separation (delta={delta:.3}m)"
                );
            }
        }
    }

    // 4. Semantic posture checks for styles, skill tiers, weapons, and hand shapes
    // Kickboxer GUARD raises lead knee high for shin-check; Grappler GUARD lowers torso well below Kickboxer
    let (_, kb_torso, _, kb_lk, _) = guard_sigs[CombatStyle::Kickboxer.label()];
    let (_, gr_torso, _, gr_lk, _) = guard_sigs[CombatStyle::Grappler.label()];
    assert!(
        kb_lk.y > gr_lk.y + 0.18,
        "Kickboxer shin-check knee ({:.3}m) must sit well above Grappler knee ({:.3}m)",
        kb_lk.y,
        gr_lk.y
    );
    assert!(
        gr_torso.y < kb_torso.y - 0.12,
        "Grappler low guard torso ({:.3}m) must crouch clearly below Kickboxer ({:.3}m)",
        gr_torso.y,
        kb_torso.y
    );

    // Kickboxer STRIKE lifts kicking foot high; Grappler uses OpenPalm unarmed, Fist on weapon hand when armed
    let (kb_strike_m, _, _, _, _) = strike_sigs[CombatStyle::Kickboxer.label()];
    assert!(
        kb_strike_m.right_ankle_y > 0.85,
        "Kickboxer STRIKE must execute an elevated kick (right_ankle_y={:.3}m)",
        kb_strike_m.right_ankle_y
    );
    assert_eq!(
        enemy_hand_shape_for_profile_state_label(
            "GUARD",
            EnemyProfile::new(CombatStyle::Grappler, SkillTier::Trained, EnemyWeapon::Unarmed),
            false
        ),
        HandShape::OpenPalm
    );
    assert_eq!(
        enemy_hand_shape_for_profile_state_label(
            "GUARD",
            EnemyProfile::new(CombatStyle::Grappler, SkillTier::Trained, EnemyWeapon::Bladed),
            false
        ),
        HandShape::Fist
    );

    // Weapon semantic poses: Blunt backswing rises high; Bladed thrust drives forward; Firearm recoil kicks upward
    let (blunt_tele_m, _, _, _, _) = weapon_sigs[&(EnemyWeapon::Blunt.label(), "TELEGRAPH")];
    let (blunt_strike_m, _, _, _, _) = weapon_sigs[&(EnemyWeapon::Blunt.label(), "STRIKE")];
    assert!(
        blunt_tele_m.right_fist_world.y > 1.35 && blunt_strike_m.right_fist_world.x < blunt_tele_m.right_fist_world.x - 0.35,
        "Blunt TELEGRAPH must wind up high over shoulder and STRIKE must drive forward"
    );

    let (blade_tele_m, _, _, _, _) = weapon_sigs[&(EnemyWeapon::Bladed.label(), "TELEGRAPH")];
    let (blade_strike_m, _, _, _, _) = weapon_sigs[&(EnemyWeapon::Bladed.label(), "STRIKE")];
    assert!(
        blade_strike_m.right_fist_world.x < blade_tele_m.right_fist_world.x - 0.45,
        "Bladed STRIKE must thrust knife hand sharply forward toward player"
    );

    let (gun_aim_m, _, _, _, _) = weapon_sigs[&(EnemyWeapon::Firearm.label(), "TELEGRAPH")];
    let (gun_recoil_m, _, _, _, _) = weapon_sigs[&(EnemyWeapon::Firearm.label(), "STRIKE")];
    let gun_aim_sep = (gun_aim_m.left_fist_world - gun_aim_m.right_fist_world).length();
    assert!(
        (0.08..=0.22).contains(&gun_aim_sep),
        "Firearm two-handed aim must keep hands closely paired without colliding (sep={gun_aim_sep:.3}m)"
    );
    assert!(
        gun_recoil_m.right_fist_world.y > gun_aim_m.right_fist_world.y + 0.12
            && gun_recoil_m.left_fist_world.y > gun_aim_m.left_fist_world.y + 0.12,
        "Firearm STRIKE must kick both hands upward in firing recoil"
    );

    // SkillTier posture difference: Veteran tucks chin tighter than Untrained in GUARD
    let untrained_guard = pose_and_style_for_profile_state_label(
        "GUARD",
        EnemyProfile::new(CombatStyle::Boxer, SkillTier::Untrained, EnemyWeapon::Unarmed),
    )
    .pose;
    let veteran_guard = pose_and_style_for_profile_state_label(
        "GUARD",
        EnemyProfile::new(CombatStyle::Boxer, SkillTier::Veteran, EnemyWeapon::Unarmed),
    )
    .pose;
    assert!(
        veteran_guard.head_euler[0] < untrained_guard.head_euler[0] - 0.08,
        "Veteran must tuck chin tighter than Untrained"
    );
}

#[test]
fn procedural_weapon_meshes_are_flat_shaded_and_sync_with_live_replay_and_disarm() {
    use crate::model::EnemyWeaponVisual;
    use game_core::state::{CombatStyle, EnemyProfile, EnemyWeapon, SkillTier};

    // 1. Verify all procedural 3D weapon meshes use flat-shaded duplicated vertices and outward normals
    let mut meshes = Assets::<Mesh>::default();
    let mut materials = Assets::<StandardMaterial>::default();
    let assets = HumanoidMeshAssets::new(&mut meshes, &mut materials);

    let weapon_parts = [
        ("weapon_blunt_grip", &assets.weapon_blunt_grip_mesh),
        ("weapon_blunt_barrel", &assets.weapon_blunt_barrel_mesh),
        ("weapon_bladed_handle", &assets.weapon_bladed_handle_mesh),
        ("weapon_bladed_guard", &assets.weapon_bladed_guard_mesh),
        ("weapon_bladed_blade", &assets.weapon_bladed_blade_mesh),
        ("weapon_firearm_grip", &assets.weapon_firearm_grip_mesh),
        ("weapon_firearm_slide", &assets.weapon_firearm_slide_mesh),
    ];

    for (name, handle) in weapon_parts {
        let mesh = meshes.get(handle).expect("weapon mesh must exist");
        assert!(
            mesh.indices().is_none(),
            "{name} must use duplicated non-indexed vertices for flat shading"
        );
        let positions = mesh
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .and_then(|a| a.as_float3())
            .expect("positions");
        let normals = mesh
            .attribute(Mesh::ATTRIBUTE_NORMAL)
            .and_then(|a| a.as_float3())
            .expect("flat normals");
        assert_eq!(positions.len(), normals.len());
        assert!(positions.len() >= 12 && positions.len() % 3 == 0);
        let centroid = positions
            .iter()
            .fold(Vec3::ZERO, |acc, &p| acc + Vec3::from(p))
            / (positions.len() as f32);
        for tri in 0..(positions.len() / 3) {
            let b = tri * 3;
            let n0 = Vec3::from(normals[b]);
            let n1 = Vec3::from(normals[b + 1]);
            let n2 = Vec3::from(normals[b + 2]);
            assert!((n0.length() - 1.0).abs() < 1e-4);
            assert!((n0 - n1).length() < 1e-4 && (n0 - n2).length() < 1e-4);
            let center =
                (Vec3::from(positions[b]) + Vec3::from(positions[b + 1]) + Vec3::from(positions[b + 2]))
                    / 3.0;
            assert!(
                n0.dot(center - centroid) > 0.0,
                "{name} triangle {tri} normal points inward"
            );
        }
    }

    // Verify Firearm grip transform seats grip top into slide underside without piercing slide top,
    // and extends grip bottom downward (+Z) and ergonomically backward (+Y) through the clenched fist.
    let grip_tf = crate::model::firearm_grip_local_transform();
    let slide_tf = crate::model::firearm_slide_local_transform();
    let grip_top = grip_tf.transform_point(Vec3::new(0.0, 0.025, 0.0));
    let grip_bottom = grip_tf.transform_point(Vec3::new(0.0, -0.095, 0.0));
    let slide_top_z = slide_tf.translation.z - 0.026;
    assert!(
        grip_top.z > slide_top_z + 0.01 && grip_top.z < 0.0,
        "Firearm grip top ({grip_top:?}) must seat below slide top (z={slide_top_z:.3}) without piercing through slide"
    );
    assert!(
        grip_bottom.z > 0.05 && grip_bottom.y > 0.0,
        "Firearm grip bottom ({grip_bottom:?}) must extend downward (+Z) and backward (+Y) from fist"
    );

    // Armed downed enemy keeps right weapon hand clenched (Fist) to avoid OpenPalm-weapon overlap,
    // while unarmed downed enemy opens both palms naturally.
    assert_eq!(
        crate::model::enemy_hand_shape_for_profile_state_label(
            "NEUTRALIZED",
            EnemyProfile::new(CombatStyle::Thug, SkillTier::Novice, EnemyWeapon::Firearm),
            false
        ),
        crate::model::HandShape::Fist
    );
    assert_eq!(
        crate::model::enemy_hand_shape_for_profile_state_label(
            "NEUTRALIZED",
            EnemyProfile::new(CombatStyle::Thug, SkillTier::Novice, EnemyWeapon::Firearm),
            true
        ),
        crate::model::HandShape::OpenPalm
    );
    assert_eq!(
        crate::model::enemy_hand_shape_for_profile_state_label(
            "NEUTRALIZED",
            EnemyProfile::new(CombatStyle::Thug, SkillTier::Novice, EnemyWeapon::Unarmed),
            false
        ),
        crate::model::HandShape::OpenPalm
    );

    // Profiled enemy Telegraph action phase uses profile.telegraph_ticks() so Untrained+Firearm (8t)
    // progresses monotonically from tick 8 -> 7 -> 6 without stalling at 0.0.
    let slow_profile =
        EnemyProfile::new(CombatStyle::Thug, SkillTier::Untrained, EnemyWeapon::Firearm);
    let mut slow_client = ClientState::from_world(SimulationWorld::profiled_duel(slow_profile, 2.5));
    slow_client.rts_paused = true;
    slow_client.world.enemies[0].state = EnemyState::Telegraph { remaining_ticks: 8 };
    let t8 = slow_client
        .live_enemy_action_phase_for_enemy(&slow_client.world.enemies[0])
        .unwrap();
    slow_client.world.enemies[0].state = EnemyState::Telegraph { remaining_ticks: 7 };
    let t7 = slow_client
        .live_enemy_action_phase_for_enemy(&slow_client.world.enemies[0])
        .unwrap();
    slow_client.world.enemies[0].state = EnemyState::Telegraph { remaining_ticks: 6 };
    let t6 = slow_client
        .live_enemy_action_phase_for_enemy(&slow_client.world.enemies[0])
        .unwrap();
    assert!(
        t8 < t7 && t7 < t6,
        "Untrained+Firearm telegraph phase must progress from the first tick without stalling: t8={t8:.3}, t7={t7:.3}, t6={t6:.3}"
    );

    // 2. Verify live & replay weapon visibility synchronization and immediate hiding upon Disarm
    let armed_profile = EnemyProfile::new(CombatStyle::Boxer, SkillTier::Trained, EnemyWeapon::Firearm);
    let world = SimulationWorld::profiled_duel(armed_profile, 1.1);

    let mut app = App::new();
    app.add_plugins((MinimalPlugins, HierarchyPlugin, TransformPlugin))
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .insert_resource(ClientState::from_world(world))
        .add_plugins(CoreScenePlugin);
    app.update();

    // Rig invariants remain intact: 1 pivot, 2 arms, 3 weapon visual slots per enemy
    assert_eq!(app.world_mut().query::<&EnemyPosePivot>().iter(app.world()).count(), 1);
    assert_eq!(app.world_mut().query::<&EnemyArmJoint>().iter(app.world()).count(), 2);
    assert_eq!(app.world_mut().query::<&EnemyWeaponVisual>().iter(app.world()).count(), 3);

    let visible_weapons = |app: &mut App| -> Vec<EnemyWeapon> {
        app.world_mut()
            .query::<(&EnemyWeaponVisual, &Visibility)>()
            .iter(app.world())
            .filter(|(_, v)| **v == Visibility::Inherited)
            .map(|(w, _)| w.weapon)
            .collect()
    };

    // Initial live Firearm is visible; Blunt & Bladed are hidden
    assert_eq!(visible_weapons(&mut app), vec![EnemyWeapon::Firearm]);

    // Switching weapon to Blunt and Bladed toggles 3D weapon visibility cleanly
    for weapon in [EnemyWeapon::Blunt, EnemyWeapon::Bladed] {
        {
            let mut client = app.world_mut().resource_mut::<ClientState>();
            client.world.enemies[0].set_weapon(weapon);
            client.snap_visuals = true;
        }
        app.update();
        assert_eq!(visible_weapons(&mut app), vec![weapon]);
    }

    // Disarming to Unarmed hides all 3D weapons immediately in live mode and records post-disarm replay frame
    {
        let mut client = app.world_mut().resource_mut::<ClientState>();
        let w = &mut client.world;
        w.enemies[0].set_weapon(EnemyWeapon::Unarmed);
        w.tick += 1;
        w.replay.record(w.tick, &w.player, &w.enemies);
        client.snap_visuals = true;
    }
    app.update();
    assert!(
        visible_weapons(&mut app).is_empty(),
        "Disarming to Unarmed must immediately hide all 3D weapon visuals"
    );

    // Replay mode: frame 0 has Firearm visible, frame 1 (post-disarm) hides all weapons
    {
        let mut client = app.world_mut().resource_mut::<ClientState>();
        client.world.outcome = GameOutcome::VictoryEscape;
        client.replay.playing = false;
        client.replay.cursor = 0;
        client.snap_visuals = true;
    }
    app.update();
    assert_eq!(
        visible_weapons(&mut app),
        vec![EnemyWeapon::Firearm],
        "Pre-disarm replay frame must restore Firearm 3D weapon visual"
    );

    {
        let mut client = app.world_mut().resource_mut::<ClientState>();
        client.replay.cursor = 1;
        client.snap_visuals = true;
    }
    app.update();
    assert!(
        visible_weapons(&mut app).is_empty(),
        "Post-disarm replay frame must hide 3D weapon visual"
    );
}

#[test]
fn hud_and_overhead_tags_display_enemy_profile_and_disarm_in_ko_and_en() {
    use crate::hud::{
        setup_hud, sync_command_menu_buttons, sync_enemy_overhead_tags, sync_hud_panels,
        CommandButtonItem, CommandMenuCache, EnemyOverheadTagText, HudTextSlot, UiFontHandle,
    };
    use crate::state::{format_enemy_overhead_tag, format_enemy_profile};
    use game_core::state::{CombatStyle, EnemyProfile, EnemyWeapon, SkillTier};

    let profile = EnemyProfile::new(CombatStyle::Boxer, SkillTier::Trained, EnemyWeapon::Firearm);
    assert_eq!(format_enemy_profile(profile, UiLocale::Ko), "복서·숙련·권총");
    assert_eq!(format_enemy_profile(profile, UiLocale::En), "Boxer·Trained·Gun");
    assert_eq!(
        format_enemy_overhead_tag(1, EnemyProfile::default(), true, UiLocale::Ko),
        "★ #1"
    );
    assert_eq!(
        format_enemy_overhead_tag(1, profile, true, UiLocale::Ko),
        "★ #1 복서·숙련 [권총]"
    );
    assert_eq!(
        format_enemy_overhead_tag(1, profile, false, UiLocale::En),
        "#1 Boxer·Trained [Gun]"
    );

    let world = SimulationWorld::profiled_duel(profile, 1.2);
    let snap = HudSnapshot::from_world(&world, UiLocale::Ko);
    assert_eq!(snap.visible_enemies.len(), 1);
    assert_eq!(snap.visible_enemies[0].profile, profile);

    let mut app = App::new();
    app.add_plugins((MinimalPlugins, HierarchyPlugin, TransformPlugin))
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .init_resource::<Assets<Font>>()
        .init_resource::<CommandMenuCache>()
        .insert_resource(UiFontHandle {
            font: Handle::default(),
            supports_korean: true,
        })
        .insert_resource(ClientState::from_world(world))
        .add_plugins(CoreScenePlugin)
        .add_systems(Startup, setup_hud)
        .add_systems(
            Update,
            (sync_command_menu_buttons, sync_hud_panels, sync_enemy_overhead_tags)
                .chain()
                .after(ClientSystemSet::SyncScene),
        );

    app.update();
    app.update();

    // 1. Verify Korean HUD target summary, visible threats, overhead tag, and Disarm command button
    {
        let summary = app
            .world_mut()
            .query::<(&HudTextSlot, &Text)>()
            .iter(app.world())
            .find(|(s, _)| **s == HudTextSlot::PlayerStateSummary)
            .map(|(_, t)| t.0.clone())
            .expect("PlayerStateSummary");
        assert!(
            summary.contains("복서·숙련·권총"),
            "Target summary must show enemy profile in Ko, got: {summary}"
        );

        let threats = app
            .world_mut()
            .query::<(&HudTextSlot, &Text)>()
            .iter(app.world())
            .find(|(s, _)| **s == HudTextSlot::VisibleThreatsBody)
            .map(|(_, t)| t.0.clone())
            .expect("VisibleThreatsBody");
        assert!(
            threats.contains("복서·숙련·권총"),
            "VisibleThreatsBody must show enemy profile in Ko, got: {threats}"
        );

        let tag = app
            .world_mut()
            .query::<(&EnemyOverheadTagText, &Text)>()
            .single(app.world())
            .1
            .0
            .clone();
        assert_eq!(tag, "★ #1 복서·숙련 [권총]");

        let disarm_idx = app
            .world()
            .resource::<CommandMenuCache>()
            .commands
            .iter()
            .position(|c| matches!(c, PlayerCommand::Disarm { target_id: 1 }))
            .expect("Disarm command must appear in HUD menu against armed enemy");
        let has_disarm_btn = app
            .world_mut()
            .query::<&CommandButtonItem>()
            .iter(app.world())
            .any(|b| b.index == disarm_idx);
        assert!(has_disarm_btn, "Disarm command must have a clickable HUD button");
    }

    // 2. Switch locale to English & disarm weapon -> HUD and overhead tag update cleanly
    {
        let mut client = app.world_mut().resource_mut::<ClientState>();
        client.locale = UiLocale::En;
        let w = &mut client.world;
        w.enemies[0].set_weapon(EnemyWeapon::Unarmed);
        w.tick += 1;
        w.replay.record(w.tick, &w.player, &w.enemies);
    }
    app.update();
    app.update();

    {
        let tag = app
            .world_mut()
            .query::<(&EnemyOverheadTagText, &Text)>()
            .single(app.world())
            .1
            .0
            .clone();
        assert_eq!(tag, "★ #1 Boxer·Trained [Unarmed]");

        let summary = app
            .world_mut()
            .query::<(&HudTextSlot, &Text)>()
            .iter(app.world())
            .find(|(s, _)| **s == HudTextSlot::PlayerStateSummary)
            .map(|(_, t)| t.0.clone())
            .expect("PlayerStateSummary");
        assert!(summary.contains("Boxer·Trained·Unarmed"));
    }

    // 3. In 3D Replay mode, PlayerStateSummary tracks the active replay frame's weapon profile
    {
        let mut client = app.world_mut().resource_mut::<ClientState>();
        client.world.outcome = GameOutcome::VictoryEscape;
        client.replay.playing = false;
        client.replay.cursor = 0;
        client.snap_visuals = true;
    }
    app.update();
    app.update();
    {
        let summary_f0 = app
            .world_mut()
            .query::<(&HudTextSlot, &Text)>()
            .iter(app.world())
            .find(|(s, _)| **s == HudTextSlot::PlayerStateSummary)
            .map(|(_, t)| t.0.clone())
            .expect("PlayerStateSummary");
        assert!(
            summary_f0.contains("Boxer·Trained·Gun"),
            "Replay frame 0 PlayerStateSummary must show pre-disarm Gun profile, got: {summary_f0}"
        );
    }
    {
        let mut client = app.world_mut().resource_mut::<ClientState>();
        client.replay.cursor = 1;
        client.snap_visuals = true;
    }
    app.update();
    app.update();
    {
        let summary_f1 = app
            .world_mut()
            .query::<(&HudTextSlot, &Text)>()
            .iter(app.world())
            .find(|(s, _)| **s == HudTextSlot::PlayerStateSummary)
            .map(|(_, t)| t.0.clone())
            .expect("PlayerStateSummary");
        assert!(
            summary_f1.contains("Boxer·Trained·Unarmed"),
            "Replay frame 1 PlayerStateSummary must show post-disarm Unarmed profile, got: {summary_f1}"
        );
    }
}

#[test]
fn terrain_procedural_meshes_are_flat_shaded_with_outward_normals() {
    use crate::scene::build_flat_shaded_cuboid;

    for (name, dims) in [
        ("room_wall", (9.0_f32, 2.8_f32, 0.25_f32)),
        ("dining_table_top", (1.8_f32, 0.10_f32, 1.0_f32)),
        ("alley_pillar", (0.8_f32, 2.4_f32, 0.8_f32)),
        ("exit_beacon", (0.14_f32, 0.22_f32, 0.96_f32)),
    ] {
        let mesh = build_flat_shaded_cuboid(dims.0, dims.1, dims.2);
        assert!(
            mesh.indices().is_none(),
            "{name} cuboid must have duplicated non-indexed vertices for VF1 flat shading"
        );
        let positions = mesh
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .and_then(|a| a.as_float3())
            .expect("positions");
        let normals = mesh
            .attribute(Mesh::ATTRIBUTE_NORMAL)
            .and_then(|a| a.as_float3())
            .expect("flat normals");
        assert_eq!(positions.len(), normals.len());
        assert_eq!(positions.len(), 36, "{name} cuboid must have 12 flat triangles (36 verts)");

        for tri in 0..(positions.len() / 3) {
            let base = tri * 3;
            let n0 = Vec3::from(normals[base]);
            let n1 = Vec3::from(normals[base + 1]);
            let n2 = Vec3::from(normals[base + 2]);
            assert!((n0.length() - 1.0).abs() < 1e-4, "{name} normal must be unit length");
            assert!(
                (n0 - n1).length() < 1e-4 && (n0 - n2).length() < 1e-4,
                "{name} triangle {tri} vertices must share identical flat normal"
            );
            let face_center = (Vec3::from(positions[base])
                + Vec3::from(positions[base + 1])
                + Vec3::from(positions[base + 2]))
                / 3.0;
            assert!(
                n0.dot(face_center) > 0.0,
                "{name} triangle {tri} flat normal must face outward"
            );
        }
    }
}

#[test]
fn terrain_3d_scene_spawns_obstacles_exits_and_despawns_cleanly_on_preset_switch() {
    use crate::scene::{
        ExitHighlightState, TerrainExitHighlight, TerrainExitVisual, TerrainObstacleVisual,
        TerrainVisualRoot,
    };
    use game_core::terrain::{ExitKind, ObstacleKind, TerrainPreset};

    let mut app = App::new();
    app.add_plugins((MinimalPlugins, HierarchyPlugin, TransformPlugin))
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .add_plugins(CoreScenePlugin);

    // 1. Default Title state uses OpenField (0 obstacles, 0 exits, 3 enemies)
    app.update();
    assert_eq!(
        app.world().resource::<ClientState>().terrain_preset,
        TerrainPreset::OpenField
    );
    assert_eq!(
        app.world_mut()
            .query::<&TerrainVisualRoot>()
            .iter(app.world())
            .count(),
        1
    );
    assert_eq!(
        app.world_mut()
            .query::<&TerrainObstacleVisual>()
            .iter(app.world())
            .count(),
        0
    );
    assert_eq!(
        app.world_mut()
            .query::<&TerrainExitVisual>()
            .iter(app.world())
            .count(),
        0
    );
    // Preserve 3D rig invariants: 1 EnemyPosePivot & 2 EnemyArmJoints per enemy
    assert_eq!(
        app.world_mut()
            .query::<&EnemyPosePivot>()
            .iter(app.world())
            .count(),
        3
    );
    assert_eq!(
        app.world_mut()
            .query::<&EnemyArmJoint>()
            .iter(app.world())
            .count(),
        6
    );

    // 2. Select RoomWithDoor on Title -> old TerrainVisualRoot despawned, walls/furniture/door spawned
    app.world_mut()
        .resource_mut::<ClientState>()
        .select_title_terrain(TerrainPreset::RoomWithDoor);
    app.update();

    let room_expected_obs = app.world().resource::<ClientState>().world.terrain.obstacles.len();
    let roots: Vec<TerrainPreset> = app
        .world_mut()
        .query::<&TerrainVisualRoot>()
        .iter(app.world())
        .map(|r| r.preset)
        .collect();
    assert_eq!(roots, vec![TerrainPreset::RoomWithDoor]);
    assert_eq!(
        app.world_mut()
            .query::<&TerrainObstacleVisual>()
            .iter(app.world())
            .count(),
        room_expected_obs
    );
    let room_exits: Vec<ExitKind> = app
        .world_mut()
        .query::<&TerrainExitVisual>()
        .iter(app.world())
        .map(|e| e.kind)
        .collect();
    assert_eq!(room_exits, vec![ExitKind::Door]);
    assert!(
        app.world_mut()
            .query::<&TerrainExitHighlight>()
            .iter(app.world())
            .all(|h| h.state == ExitHighlightState::Undiscovered),
        "RoomWithDoor exits must start Undiscovered in 3D before scanning"
    );

    // 3. Start combat, then switch to AlleyDeadEnd -> clean despawn + Pillar/Wall/Furniture/StreetEnd spawn
    app.world_mut()
        .resource_mut::<ClientState>()
        .start_combat_from_title();
    app.update();
    assert_eq!(
        app.world_mut()
            .query::<&TerrainVisualRoot>()
            .iter(app.world())
            .count(),
        1
    );

    app.world_mut()
        .resource_mut::<ClientState>()
        .restart_with_terrain(TerrainPreset::AlleyDeadEnd);
    app.update();

    let alley_expected_obs = app.world().resource::<ClientState>().world.terrain.obstacles.len();
    let roots_alley: Vec<TerrainPreset> = app
        .world_mut()
        .query::<&TerrainVisualRoot>()
        .iter(app.world())
        .map(|r| r.preset)
        .collect();
    assert_eq!(roots_alley, vec![TerrainPreset::AlleyDeadEnd]);
    let obs_kinds: Vec<ObstacleKind> = app
        .world_mut()
        .query::<&TerrainObstacleVisual>()
        .iter(app.world())
        .map(|o| o.kind)
        .collect();
    assert_eq!(obs_kinds.len(), alley_expected_obs);
    assert!(obs_kinds.contains(&ObstacleKind::Wall));
    assert!(obs_kinds.contains(&ObstacleKind::Pillar));
    assert!(obs_kinds.contains(&ObstacleKind::Furniture));
    let alley_exits: Vec<ExitKind> = app
        .world_mut()
        .query::<&TerrainExitVisual>()
        .iter(app.world())
        .map(|e| e.kind)
        .collect();
    assert_eq!(alley_exits, vec![ExitKind::StreetEnd]);

    // 4. Return to Title and cycle back to OpenField -> zero duplicate roots or lingering obstacles
    app.world_mut()
        .resource_mut::<ClientState>()
        .return_to_title();
    app.update();
    assert_eq!(
        app.world_mut()
            .query::<&TerrainVisualRoot>()
            .iter(app.world())
            .count(),
        1
    );
    app.world_mut()
        .resource_mut::<ClientState>()
        .cycle_terrain_preset();
    app.update();
    assert_eq!(
        app.world().resource::<ClientState>().terrain_preset,
        TerrainPreset::OpenField
    );
    assert_eq!(
        app.world_mut()
            .query::<&TerrainObstacleVisual>()
            .iter(app.world())
            .count(),
        0
    );
    assert_eq!(
        app.world_mut()
            .query::<&EnemyPosePivot>()
            .iter(app.world())
            .count(),
        3
    );
    assert_eq!(
        app.world_mut()
            .query::<&EnemyArmJoint>()
            .iter(app.world())
            .count(),
        6
    );
}

#[test]
fn exit_discovery_blocking_attrition_and_replay_sync_3d_highlights_and_hud() {
    use crate::hud::{
        setup_hud, sync_command_menu_buttons, sync_hud_panels, CommandMenuCache, HudTextSlot,
        UiFontHandle,
    };
    use crate::scene::{ExitHighlightState, TerrainExitHighlight};
    use crate::state::{format_attrition_status, format_terrain_exit_hud};
    use game_core::terrain::TerrainPreset;

    let world = SimulationWorld::preset_scenario_with_terrain(2, TerrainPreset::RoomWithDoor);
    let mut client = ClientState::from_world(world);
    client.locale = UiLocale::Ko;
    assert_eq!(client.terrain_preset, TerrainPreset::RoomWithDoor);

    let mut app = App::new();
    app.add_plugins((MinimalPlugins, HierarchyPlugin, TransformPlugin))
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .init_resource::<Assets<Font>>()
        .init_resource::<CommandMenuCache>()
        .insert_resource(UiFontHandle {
            font: Handle::default(),
            supports_korean: true,
        })
        .add_plugins(CoreScenePlugin)
        .insert_resource(client)
        .add_systems(Startup, setup_hud)
        .add_systems(
            Update,
            (sync_command_menu_buttons, sync_hud_panels)
                .chain()
                .after(ClientSystemSet::SyncScene),
        );

    // 1. Undiscovered exit: HUD must NOT leak bearing/direction/distance; 3D highlight is Undiscovered
    app.update();
    {
        let c = app.world().resource::<ClientState>();
        let snap_ko = HudSnapshot::from_world(&c.world, UiLocale::Ko);
        let snap_en = HudSnapshot::from_world(&c.world, UiLocale::En);
        assert!(snap_ko.has_exits);
        assert!(!snap_ko.exits[0].discovered);

        let hud_ko = format_terrain_exit_hud(&snap_ko, UiLocale::Ko);
        let hud_en = format_terrain_exit_hud(&snap_en, UiLocale::En);
        assert!(hud_ko.contains("출구 미발견"));
        assert!(hud_en.contains("Exit undiscovered"));
        assert!(!hud_ko.contains("후방") && !hud_ko.contains("180°"));
        assert!(!hud_en.contains("Back") && !hud_en.contains("180°"));

        let hl_states: Vec<ExitHighlightState> = app
            .world_mut()
            .query::<&TerrainExitHighlight>()
            .iter(app.world())
            .map(|h| h.state)
            .collect();
        assert!(!hl_states.is_empty());
        assert!(hl_states.iter().all(|&s| s == ExitHighlightState::Undiscovered));
    }

    // 2. Discover exit while enemy #2 blocks corridor -> DiscoveredBlocked + orange-red warning
    {
        let mut c = app.world_mut().resource_mut::<ClientState>();
        c.world.player.look_angle_deg = 180.0;
        c.world.enemies[1].pos = SimVec2::new(-2.4, 0.0);
        c.world.update_exit_discovery();
        c.world.attrition_level = 2;
        c.world.tick += 1;
        let tick = c.world.tick;
        let player = c.world.player.clone();
        let enemies = c.world.enemies.clone();
        let terrain = c.world.terrain.clone();
        let attrition = c.world.attrition_level;
        c.world
            .replay
            .record_with_terrain(tick, &player, &enemies, &terrain, attrition);
    }
    app.update();
    {
        let c = app.world().resource::<ClientState>();
        let snap_ko = HudSnapshot::from_world(&c.world, UiLocale::Ko);
        let snap_en = HudSnapshot::from_world(&c.world, UiLocale::En);
        assert!(snap_ko.exits[0].discovered);
        assert_eq!(snap_ko.exits[0].blocker_enemy_id, Some(2));
        let hud_ko = format_terrain_exit_hud(&snap_ko, UiLocale::Ko);
        let hud_en = format_terrain_exit_hud(&snap_en, UiLocale::En);
        assert!(hud_ko.contains("적 #2 차단 중"), "got: {hud_ko}");
        assert!(hud_ko.contains("장기전 압박 Lv.2/4"), "got: {hud_ko}");
        assert!(hud_en.contains("Blocked by Enemy #2"), "got: {hud_en}");
        assert!(hud_en.contains("Attrition Lv.2/4"), "got: {hud_en}");
        assert!(format_attrition_status(0, UiLocale::Ko).is_none());

        assert!(
            app.world_mut()
                .query::<&TerrainExitHighlight>()
                .iter(app.world())
                .all(|h| h.state == ExitHighlightState::DiscoveredBlocked),
            "Blocked discovered exit must switch 3D highlights to DiscoveredBlocked"
        );
    }

    // 3. Clear enemy #2 out of exit corridor -> DiscoveredClear (emerald) + MoveTowardExit hint
    {
        let mut c = app.world_mut().resource_mut::<ClientState>();
        c.world.enemies[1].pos = SimVec2::new(2.0, -1.2);
        c.world.tick += 1;
        let tick = c.world.tick;
        let player = c.world.player.clone();
        let enemies = c.world.enemies.clone();
        let terrain = c.world.terrain.clone();
        let attrition = c.world.attrition_level;
        c.world
            .replay
            .record_with_terrain(tick, &player, &enemies, &terrain, attrition);
    }
    app.update();
    {
        let c = app.world().resource::<ClientState>();
        let snap_ko = HudSnapshot::from_world(&c.world, UiLocale::Ko);
        let hud_ko = format_terrain_exit_hud(&snap_ko, UiLocale::Ko);
        assert!(hud_ko.contains("경로 열림") && hud_ko.contains("MoveTowardExit"));
        assert!(
            app.world_mut()
                .query::<&TerrainExitHighlight>()
                .iter(app.world())
                .all(|h| h.state == ExitHighlightState::DiscoveredClear),
            "Unblocked discovered exit must switch 3D highlights to DiscoveredClear"
        );
    }

    // 4. Enter 3D Replay (VictoryEscape) and scrub frames 0 -> 1 -> 2 to verify 3D & HUD sync
    {
        let mut c = app.world_mut().resource_mut::<ClientState>();
        c.world.outcome = GameOutcome::VictoryEscape;
        c.replay.playing = false;
        c.replay.cursor = 0; // Frame 0: undiscovered, attrition 0
        c.snap_visuals = true;
    }
    app.update();
    app.update();
    {
        assert!(
            app.world_mut()
                .query::<&TerrainExitHighlight>()
                .iter(app.world())
                .all(|h| h.state == ExitHighlightState::Undiscovered),
            "Replay frame 0 (before discovery) must dim 3D exit highlights to Undiscovered"
        );
        let replay_body = app
            .world_mut()
            .query::<(&HudTextSlot, &Text)>()
            .iter(app.world())
            .find(|(s, _)| **s == HudTextSlot::ReplayFrameBody)
            .map(|(_, t)| t.0.clone())
            .expect("ReplayFrameBody");
        assert!(replay_body.contains("문이 있는 방") && replay_body.contains("미발견"));
    }

    // Scrub to Frame 1 (discovered, blocked by #2, attrition Lv.2)
    {
        let mut c = app.world_mut().resource_mut::<ClientState>();
        c.replay.cursor = 1;
        c.snap_visuals = true;
    }
    app.update();
    app.update();
    {
        assert!(
            app.world_mut()
                .query::<&TerrainExitHighlight>()
                .iter(app.world())
                .all(|h| h.state == ExitHighlightState::DiscoveredBlocked),
            "Replay frame 1 must show DiscoveredBlocked in 3D"
        );
        let terrain_hud = app
            .world_mut()
            .query::<(&HudTextSlot, &Text)>()
            .iter(app.world())
            .find(|(s, _)| **s == HudTextSlot::TerrainExitSummary)
            .map(|(_, t)| t.0.clone())
            .expect("TerrainExitSummary");
        assert!(terrain_hud.contains("적 #2 차단 중") && terrain_hud.contains("Lv.2/4"));
    }

    // Scrub to Frame 2 (discovered, clear)
    {
        let mut c = app.world_mut().resource_mut::<ClientState>();
        c.replay.cursor = 2;
        c.snap_visuals = true;
    }
    app.update();
    app.update();
    assert!(
        app.world_mut()
            .query::<&TerrainExitHighlight>()
            .iter(app.world())
            .all(|h| h.state == ExitHighlightState::DiscoveredClear),
        "Replay frame 2 must show DiscoveredClear in 3D"
    );
}

#[test]
fn replay_exit_blocking_excludes_trailing_pursuer_inside_exit_matching_game_core() {
    use crate::scene::{ExitHighlightState, TerrainExitHighlight};
    use crate::state::find_replay_exit_blocking_enemy;
    use game_core::combat::find_exit_blocking_enemy;
    use game_core::terrain::TerrainPreset;

    // 1. RoomWithDoor (West exit at x=-4.05, escape dir = -X):
    //    Player inside exit at (-3.95, 0.0), pursuer trailing 0.70m behind at (-3.25, 0.0).
    let mut room = SimulationWorld::preset_scenario_with_terrain(1, TerrainPreset::RoomWithDoor);
    room.player.pos = SimVec2::new(-3.95, 0.0);
    room.player.look_angle_deg = 180.0;
    room.enemies[0].pos = SimVec2::new(-3.25, 0.0);
    room.update_exit_discovery();
    let room_exit = &room.terrain.exits[0];
    assert_eq!(
        find_exit_blocking_enemy(room.player.pos, &room.enemies, room_exit, &room.terrain),
        None,
        "game_core must allow escaping past a trailing pursuer inside RoomWithDoor exit"
    );
    room.tick += 1;
    let tick = room.tick;
    let player = room.player.clone();
    let enemies = room.enemies.clone();
    let terrain = room.terrain.clone();
    room.replay
        .record_with_terrain(tick, &player, &enemies, &terrain, 0);
    let room_frame = room.replay.frames().last().unwrap();
    assert_eq!(
        find_replay_exit_blocking_enemy(room_frame, room_exit, &room.terrain),
        None,
        "Replay exit blocker must match game_core and exclude trailing pursuer behind -X exit"
    );

    // 2. AlleyDeadEnd (East exit at x=+5.90, escape dir = +X):
    //    Player inside exit at (5.45, 0.0), pursuer trailing 0.70m behind at (4.75, 0.0).
    let mut alley = SimulationWorld::preset_scenario_with_terrain(1, TerrainPreset::AlleyDeadEnd);
    alley.player.pos = SimVec2::new(5.45, 0.0);
    alley.player.look_angle_deg = 0.0;
    alley.enemies[0].pos = SimVec2::new(4.75, 0.0);
    alley.update_exit_discovery();
    let alley_exit = &alley.terrain.exits[0];
    assert_eq!(
        find_exit_blocking_enemy(alley.player.pos, &alley.enemies, alley_exit, &alley.terrain),
        None
    );
    alley.tick += 1;
    let tick = alley.tick;
    let player = alley.player.clone();
    let enemies = alley.enemies.clone();
    let terrain = alley.terrain.clone();
    alley
        .replay
        .record_with_terrain(tick, &player, &enemies, &terrain, 0);
    let alley_frame = alley.replay.frames().last().unwrap();
    assert_eq!(
        find_replay_exit_blocking_enemy(alley_frame, alley_exit, &alley.terrain),
        None,
        "Replay exit blocker must exclude trailing pursuer behind +X alley exit"
    );

    // Enemy positioned directly ahead along the escape direction (+X) inside the exit still blocks
    alley.enemies[0].pos = SimVec2::new(5.95, 0.0);
    alley.tick += 1;
    let tick = alley.tick;
    let player = alley.player.clone();
    let enemies = alley.enemies.clone();
    let terrain = alley.terrain.clone();
    alley
        .replay
        .record_with_terrain(tick, &player, &enemies, &terrain, 0);
    let blocked_frame = alley.replay.frames().last().unwrap();
    assert_eq!(
        find_replay_exit_blocking_enemy(blocked_frame, alley_exit, &alley.terrain),
        Some(1)
    );

    // Verify 3D Replay renders DiscoveredClear (not DiscoveredBlocked) on the RoomWithDoor VictoryEscape frame
    room.outcome = GameOutcome::VictoryEscape;
    let mut client = ClientState::from_world(room);
    client.replay.playing = false;
    client.replay.cursor = client.world.replay.frames().len() - 1;
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, HierarchyPlugin, TransformPlugin))
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .add_plugins(CoreScenePlugin)
        .insert_resource(client);
    app.update();
    app.update();
    assert!(
        app.world_mut()
            .query::<&TerrainExitHighlight>()
            .iter(app.world())
            .all(|h| h.state == ExitHighlightState::DiscoveredClear),
        "3D Replay on VictoryEscape frame with trailing pursuer must stay DiscoveredClear"
    );
}
