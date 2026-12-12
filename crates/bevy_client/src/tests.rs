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
use game_core::state::{Enemy, EnemyRole, EnemyState, Player, StrikeZone, Vec2 as SimVec2};
use game_core::timeline::PlayerCommand;
use game_core::SimulationWorld;

use crate::coords::{
    facing_quat_from_sim, first_person_camera_transform, forward_dir_from_look_deg,
    look_quat_from_angle_deg, sim_to_world_3d, vertical_fov_from_horizontal_deg, world_3d_to_sim,
    DEFAULT_ASPECT_RATIO, PLAYER_EYE_HEIGHT_M, PLAYER_HORIZONTAL_FOV_DEG,
};
use crate::model::{
    pose_and_style_for_enemy_state, pose_and_style_for_state_label, EnemyArmJoint,
    EnemyElbowJoint, EnemyHeadJoint, EnemyHipJoint, EnemyKneeJoint, EnemyPosePivot,
    EnemyTorsoJoint, EnemyVisualRoot, HumanoidMeshAssets, PlayerVisualRoot,
};
use crate::scene::{MainSceneCamera, RangeRingAnchor, TACTICAL_RINGS};
use crate::state::{replay_frame_at, ClientState, HudSnapshot, LiveCameraMode, ReplayCameraMode, UiLocale};
use crate::CoreScenePlugin;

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
        EnemyState::Stagger { remaining_ticks: 12 },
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
    let stagger = pose_and_style_for_enemy_state(&EnemyState::Stagger { remaining_ticks: 8 }).pose;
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

    // 1. Verify Camera3d eye height (1.65m) and ±55° horizontal FOV projection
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
        assert!((e_tf.translation - Vec3::new(0.45, 0.0, 0.0)).length() < 1e-5);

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

    // 3. Toggle 3rd-person live camera ('C') and verify PlayerVisualRoot becomes Visible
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

    // 4. Drive combat to VictoryAllNeutralized (Grapple 15 dmg -> High Strike 30 dmg)
    {
        let mut client = app.world_mut().resource_mut::<ClientState>();
        client.execute_command(PlayerCommand::Grapple { target_id: 1 });
        while !matches!(client.world.player.state, game_core::state::PlayerState::Observe)
            && client.world.outcome == GameOutcome::Ongoing
        {
            client.execute_command(PlayerCommand::Continue);
        }
        client.execute_command(PlayerCommand::Strike {
            target_id: 1,
            zone: StrikeZone::High,
        });
        while client.world.outcome == GameOutcome::Ongoing {
            client.execute_command(PlayerCommand::Continue);
        }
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
