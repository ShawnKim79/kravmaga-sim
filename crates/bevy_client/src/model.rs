//! 3D articulated capsule humanoid models (head, torso, legs, left/right arm joints)
//! and deterministic `EnemyState` -> color & pose mapping with smooth interpolation.

use bevy::color::Color;
use bevy::math::{EulerRot, Quat};
use bevy::prelude::*;
use game_core::state::{Enemy, EnemyRole, EnemyState, EntityId, PlayerState};

/// Target joint angles and offsets for an enemy humanoid rig.
///
/// Rotation sign conventions (relative to local `-Z` forward toward the player, `+Y` up):
/// - `torso_pitch_rad < 0.0`: leans forward toward the player (`-Z`).
/// - `torso_pitch_rad > 0.0`: leans/falls backward (`+Z`).
/// - `arm_pitch_rad = 0.0`: arm hangs straight down (`-Y`); `+1.57`: punches straight forward (`-Z`);
///   `+2.25`: raised high in front of temple/jaw (Krav Maga high guard).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnemyPoseSpec {
    /// Vertical offset (meters) applied to the ankle/root pivot.
    pub hip_offset_y: f32,
    /// Forward/backward offset along local `Z` (`negative` = lunging forward toward player).
    pub lunge_offset_z: f32,
    /// Whole-body pitch around local `+X` (radians).
    pub torso_pitch_rad: f32,
    /// Whole-body yaw twist around local `+Y` (radians).
    pub torso_yaw_rad: f32,
    /// Whole-body roll tilt around local `+Z` (radians).
    pub torso_roll_rad: f32,
    /// Left shoulder Euler `(pitch_x, yaw_y, roll_z)` in radians.
    pub left_arm_euler: [f32; 3],
    /// Right shoulder Euler `(pitch_x, yaw_y, roll_z)` in radians.
    pub right_arm_euler: [f32; 3],
}

impl EnemyPoseSpec {
    /// Linearly interpolates all joint angles and offsets by `t` in `[0.0, 1.0]`.
    pub fn lerp(self, target: Self, t: f32) -> Self {
        let a = t.clamp(0.0, 1.0);
        let lerp_f = |x: f32, y: f32| x + (y - x) * a;
        let lerp_arr = |u: [f32; 3], v: [f32; 3]| {
            [
                lerp_f(u[0], v[0]),
                lerp_f(u[1], v[1]),
                lerp_f(u[2], v[2]),
            ]
        };
        Self {
            hip_offset_y: lerp_f(self.hip_offset_y, target.hip_offset_y),
            lunge_offset_z: lerp_f(self.lunge_offset_z, target.lunge_offset_z),
            torso_pitch_rad: lerp_f(self.torso_pitch_rad, target.torso_pitch_rad),
            torso_yaw_rad: lerp_f(self.torso_yaw_rad, target.torso_yaw_rad),
            torso_roll_rad: lerp_f(self.torso_roll_rad, target.torso_roll_rad),
            left_arm_euler: lerp_arr(self.left_arm_euler, target.left_arm_euler),
            right_arm_euler: lerp_arr(self.right_arm_euler, target.right_arm_euler),
        }
    }

    pub fn pivot_rotation(&self) -> Quat {
        Quat::from_euler(
            EulerRot::YXZ,
            self.torso_yaw_rad,
            self.torso_pitch_rad,
            self.torso_roll_rad,
        )
    }

    pub fn left_arm_rotation(&self) -> Quat {
        Quat::from_euler(
            EulerRot::YXZ,
            self.left_arm_euler[1],
            self.left_arm_euler[0],
            self.left_arm_euler[2],
        )
    }

    pub fn right_arm_rotation(&self) -> Quat {
        Quat::from_euler(
            EulerRot::YXZ,
            self.right_arm_euler[1],
            self.right_arm_euler[0],
            self.right_arm_euler[2],
        )
    }
}

/// Complete visual specification (canonical label, sRGB color, linear emissive glow, and 3D pose)
/// for a given [`EnemyState`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnemyVisualSpec {
    pub state_code: &'static str,
    pub base_srgb: [f32; 3],
    pub emissive_linear: [f32; 3],
    pub pose: EnemyPoseSpec,
}

impl EnemyVisualSpec {
    pub fn base_color(&self) -> Color {
        Color::srgb(self.base_srgb[0], self.base_srgb[1], self.base_srgb[2])
    }
}

/// Maps any [`EnemyState`] variant to its distinct 3D color, emissive highlight, and articulated pose.
pub fn pose_and_style_for_enemy_state(state: &EnemyState) -> EnemyVisualSpec {
    let code = match state {
        EnemyState::Stalk => "STALK",
        EnemyState::Advance { .. } => "ADVANCE",
        EnemyState::Guard { .. } => "GUARD",
        EnemyState::Telegraph { .. } => "TELEGRAPH",
        EnemyState::Strike { .. } => "STRIKE",
        EnemyState::Grapple { .. } => "GRAPPLE",
        EnemyState::Recover { .. } => "RECOVER",
        EnemyState::Stagger { .. } => "STAGGER",
        EnemyState::Blocked => "BLOCKED",
        EnemyState::Neutralized => "NEUTRALIZED",
    };
    pose_and_style_for_state_label(code)
}

/// Maps a canonical state label (as stored in `ReplayFrame` snapshots and combat logs)
/// to its 3D color and articulated humanoid pose.
pub fn pose_and_style_for_state_label(label: &str) -> EnemyVisualSpec {
    match label {
        "STALK" => EnemyVisualSpec {
            state_code: "STALK",
            base_srgb: [0.42, 0.56, 0.74],
            emissive_linear: [0.02, 0.04, 0.08],
            pose: EnemyPoseSpec {
                hip_offset_y: 0.0,
                lunge_offset_z: 0.0,
                torso_pitch_rad: -0.06,
                torso_yaw_rad: 0.14,
                torso_roll_rad: 0.0,
                left_arm_euler: [1.05, -0.18, 0.18],
                right_arm_euler: [0.92, 0.18, -0.18],
            },
        },
        "ADVANCE" => EnemyVisualSpec {
            state_code: "ADVANCE",
            base_srgb: [0.94, 0.58, 0.16],
            emissive_linear: [0.18, 0.07, 0.01],
            pose: EnemyPoseSpec {
                hip_offset_y: -0.04,
                lunge_offset_z: -0.12,
                torso_pitch_rad: -0.24,
                torso_yaw_rad: 0.08,
                torso_roll_rad: 0.0,
                left_arm_euler: [1.35, -0.15, 0.15],
                right_arm_euler: [1.10, 0.15, -0.15],
            },
        },
        "GUARD" => EnemyVisualSpec {
            state_code: "GUARD",
            base_srgb: [0.16, 0.78, 0.96],
            emissive_linear: [0.02, 0.18, 0.28],
            pose: EnemyPoseSpec {
                hip_offset_y: -0.05,
                lunge_offset_z: 0.04,
                torso_pitch_rad: -0.10,
                torso_yaw_rad: 0.0,
                torso_roll_rad: 0.0,
                // Both arms raised high & angled inward in a tight Krav Maga shell guard
                left_arm_euler: [2.22, -0.45, 0.36],
                right_arm_euler: [2.22, 0.45, -0.36],
            },
        },
        "TELEGRAPH" => EnemyVisualSpec {
            state_code: "TELEGRAPH",
            base_srgb: [1.00, 0.80, 0.10],
            emissive_linear: [0.55, 0.34, 0.02],
            pose: EnemyPoseSpec {
                hip_offset_y: -0.03,
                lunge_offset_z: 0.10,
                // Chambered wind-up: torso leaned back & coiled to load the right cross
                torso_pitch_rad: 0.28,
                torso_yaw_rad: -0.46,
                torso_roll_rad: -0.08,
                left_arm_euler: [1.45, -0.20, 0.15],
                right_arm_euler: [-0.55, 0.32, -0.42],
            },
        },
        "STRIKE" => EnemyVisualSpec {
            state_code: "STRIKE",
            base_srgb: [0.96, 0.16, 0.18],
            emissive_linear: [0.75, 0.05, 0.06],
            pose: EnemyPoseSpec {
                hip_offset_y: -0.06,
                lunge_offset_z: -0.26,
                // Explosive forward lunge + right arm fully extended toward the player
                torso_pitch_rad: -0.34,
                torso_yaw_rad: 0.38,
                torso_roll_rad: 0.06,
                left_arm_euler: [1.75, -0.35, 0.28],
                right_arm_euler: [1.62, 0.05, -0.04],
            },
        },
        "GRAPPLE" => EnemyVisualSpec {
            state_code: "GRAPPLE",
            base_srgb: [0.88, 0.24, 0.78],
            emissive_linear: [0.42, 0.05, 0.36],
            pose: EnemyPoseSpec {
                hip_offset_y: -0.14,
                lunge_offset_z: -0.20,
                // Low clinch shoot with both arms reaching wide & forward
                torso_pitch_rad: -0.40,
                torso_yaw_rad: 0.0,
                torso_roll_rad: 0.0,
                left_arm_euler: [1.55, -0.38, -0.26],
                right_arm_euler: [1.55, 0.38, 0.26],
            },
        },
        "RECOVER" => EnemyVisualSpec {
            state_code: "RECOVER",
            base_srgb: [0.64, 0.68, 0.36],
            emissive_linear: [0.05, 0.06, 0.02],
            pose: EnemyPoseSpec {
                hip_offset_y: -0.05,
                lunge_offset_z: -0.06,
                torso_pitch_rad: -0.18,
                torso_yaw_rad: 0.10,
                torso_roll_rad: 0.08,
                left_arm_euler: [0.45, -0.10, 0.12],
                right_arm_euler: [0.38, 0.10, -0.12],
            },
        },
        "STAGGER" => EnemyVisualSpec {
            state_code: "STAGGER",
            base_srgb: [0.76, 0.34, 0.98],
            emissive_linear: [0.30, 0.08, 0.48],
            pose: EnemyPoseSpec {
                hip_offset_y: -0.04,
                lunge_offset_z: 0.16,
                // Hit-stunned backward reel with arms flung wide open
                torso_pitch_rad: 0.42,
                torso_yaw_rad: -0.22,
                torso_roll_rad: 0.22,
                left_arm_euler: [0.55, -0.50, -0.78],
                right_arm_euler: [0.48, 0.50, 0.78],
            },
        },
        "BLOCKED" => EnemyVisualSpec {
            state_code: "BLOCKED",
            base_srgb: [0.35, 0.40, 0.47],
            emissive_linear: [0.01, 0.01, 0.02],
            pose: EnemyPoseSpec {
                hip_offset_y: -0.02,
                lunge_offset_z: 0.0,
                torso_pitch_rad: -0.04,
                torso_yaw_rad: -0.18,
                torso_roll_rad: -0.16,
                left_arm_euler: [0.85, -0.20, 0.16],
                right_arm_euler: [0.85, 0.20, -0.16],
            },
        },
        "NEUTRALIZED" => EnemyVisualSpec {
            state_code: "NEUTRALIZED",
            base_srgb: [0.22, 0.23, 0.26],
            emissive_linear: [0.0, 0.0, 0.0],
            pose: EnemyPoseSpec {
                // Incapacitated / downed flat on the dojo floor
                hip_offset_y: 0.04,
                lunge_offset_z: 0.25,
                torso_pitch_rad: 1.48,
                torso_yaw_rad: 0.12,
                torso_roll_rad: 0.10,
                left_arm_euler: [0.15, 0.0, -0.52],
                right_arm_euler: [0.15, 0.0, 0.52],
            },
        },
        _ => EnemyVisualSpec {
            state_code: "STALK",
            base_srgb: [0.42, 0.56, 0.74],
            emissive_linear: [0.02, 0.04, 0.08],
            pose: EnemyPoseSpec {
                hip_offset_y: 0.0,
                lunge_offset_z: 0.0,
                torso_pitch_rad: -0.06,
                torso_yaw_rad: 0.0,
                torso_roll_rad: 0.0,
                left_arm_euler: [1.0, 0.0, 0.15],
                right_arm_euler: [1.0, 0.0, -0.15],
            },
        },
    }
}

/// Role accent color for the chest crest on enemy humanoids.
pub fn role_accent_color(role: EnemyRole) -> Color {
    match role {
        EnemyRole::Engager => Color::srgb(0.95, 0.36, 0.28),
        EnemyRole::Flanker => Color::srgb(0.96, 0.76, 0.22),
        EnemyRole::Circler => Color::srgb(0.32, 0.82, 0.78),
    }
}

/// Maps `PlayerState` (or replay state label) to a distinct player body tint for 3rd-person / replay view.
pub fn player_state_color_from_label(label: &str) -> Color {
    match label {
        "STRIKE" | "FEINT" | "GRAPPLE" | "ENGAGING" => Color::srgb(0.24, 0.86, 0.54),
        "GUARD_COUNTER" | "PARRY_SLIP" => Color::srgb(0.24, 0.74, 0.98),
        "STAGGER" => Color::srgb(0.95, 0.28, 0.36),
        "TURN_HEAD" => Color::srgb(0.92, 0.82, 0.28),
        _ => Color::srgb(0.22, 0.78, 0.62),
    }
}

pub fn player_state_short_label(state: &PlayerState) -> &'static str {
    game_core::log::player_state_label(state)
}

/// Root entity of an enemy's 3D humanoid rig.
#[derive(Component, Debug, Clone)]
pub struct EnemyVisualRoot {
    pub enemy_id: EntityId,
    pub body_material: Handle<StandardMaterial>,
    pub current_srgb: [f32; 3],
    pub current_emissive: [f32; 3],
    pub current_pose: EnemyPoseSpec,
}

/// Ankle-level whole-body pose pivot child of [`EnemyVisualRoot`].
#[derive(Component, Debug, Clone, Copy)]
pub struct EnemyPosePivot {
    pub enemy_id: EntityId,
}

/// Left or right shoulder joint child of [`EnemyPosePivot`].
#[derive(Component, Debug, Clone, Copy)]
pub struct EnemyArmJoint {
    pub enemy_id: EntityId,
    pub is_left: bool,
}

/// Floor highlight ring child under an enemy that is visible when selected as `player.target_id`.
#[derive(Component, Debug, Clone, Copy)]
pub struct EnemyTargetHighlight {
    pub enemy_id: EntityId,
}

/// Root entity of the player's 3D humanoid rig (shown in 3rd-person and 3D Replay modes).
#[derive(Component, Debug, Clone)]
pub struct PlayerVisualRoot {
    pub body_material: Handle<StandardMaterial>,
}

/// Shared mesh handles for humanoid parts so spawning or resetting creates zero duplicate GPU meshes.
#[derive(Resource, Clone)]
pub struct HumanoidMeshAssets {
    pub head_mesh: Handle<Mesh>,
    pub visor_mesh: Handle<Mesh>,
    pub torso_mesh: Handle<Mesh>,
    pub crest_mesh: Handle<Mesh>,
    pub leg_mesh: Handle<Mesh>,
    pub arm_mesh: Handle<Mesh>,
    pub fist_mesh: Handle<Mesh>,
    pub target_ring_mesh: Handle<Mesh>,
    pub dark_trim_mat: Handle<StandardMaterial>,
    pub target_ring_mat: Handle<StandardMaterial>,
}

impl HumanoidMeshAssets {
    pub fn new(
        meshes: &mut Assets<Mesh>,
        materials: &mut Assets<StandardMaterial>,
    ) -> Self {
        Self {
            head_mesh: meshes.add(Sphere::new(0.14)),
            visor_mesh: meshes.add(Cuboid::new(0.20, 0.055, 0.08)),
            torso_mesh: meshes.add(Capsule3d::new(0.175, 0.44)),
            crest_mesh: meshes.add(Cuboid::new(0.16, 0.18, 0.04)),
            leg_mesh: meshes.add(Capsule3d::new(0.08, 0.50)),
            arm_mesh: meshes.add(Capsule3d::new(0.062, 0.38)),
            fist_mesh: meshes.add(Sphere::new(0.072)),
            target_ring_mesh: meshes.add(Annulus::new(0.36, 0.44)),
            dark_trim_mat: materials.add(StandardMaterial {
                base_color: Color::srgb(0.10, 0.12, 0.15),
                perceptual_roughness: 0.45,
                metallic: 0.35,
                ..default()
            }),
            target_ring_mat: materials.add(StandardMaterial {
                base_color: Color::srgb(1.0, 0.86, 0.18),
                emissive: bevy::color::LinearRgba::rgb(0.85, 0.65, 0.05),
                unlit: true,
                cull_mode: None,
                ..default()
            }),
        }
    }
}

/// Spawns an articulated 3D humanoid capsule rig for `enemy`.
pub fn spawn_enemy_humanoid(
    commands: &mut Commands,
    materials: &mut Assets<StandardMaterial>,
    assets: &HumanoidMeshAssets,
    enemy: &Enemy,
    initial_transform: Transform,
) -> Entity {
    let spec = pose_and_style_for_enemy_state(&enemy.state);
    let body_mat = materials.add(StandardMaterial {
        base_color: spec.base_color(),
        emissive: bevy::color::LinearRgba::rgb(
            spec.emissive_linear[0],
            spec.emissive_linear[1],
            spec.emissive_linear[2],
        ),
        perceptual_roughness: 0.52,
        metallic: 0.15,
        ..default()
    });
    let role_mat = materials.add(StandardMaterial {
        base_color: role_accent_color(enemy.role),
        perceptual_roughness: 0.4,
        ..default()
    });

    let enemy_id = enemy.id;
    commands
        .spawn((
            EnemyVisualRoot {
                enemy_id,
                body_material: body_mat.clone(),
                current_srgb: spec.base_srgb,
                current_emissive: spec.emissive_linear,
                current_pose: spec.pose,
            },
            initial_transform,
            Visibility::Visible,
        ))
        .with_children(|root| {
            // Selected-target highlight ring on the dojo floor
            root.spawn((
                EnemyTargetHighlight { enemy_id },
                Mesh3d(assets.target_ring_mesh.clone()),
                MeshMaterial3d(assets.target_ring_mat.clone()),
                Transform::from_xyz(0.0, 0.025, 0.0)
                    .with_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)),
                Visibility::Hidden,
            ));

            // Ankle-level pose pivot so leans & neutralizations move the whole body coherently
            root.spawn((
                EnemyPosePivot { enemy_id },
                Transform::from_xyz(0.0, 0.14 + spec.pose.hip_offset_y, spec.pose.lunge_offset_z)
                    .with_rotation(spec.pose.pivot_rotation()),
                Visibility::Inherited,
            ))
            .with_children(|pivot| {
                // Left & right legs
                for x_leg in [-0.12_f32, 0.12_f32] {
                    pivot.spawn((
                        Mesh3d(assets.leg_mesh.clone()),
                        MeshMaterial3d(body_mat.clone()),
                        Transform::from_xyz(x_leg, 0.34, 0.0),
                    ));
                }

                // Torso + front role crest
                pivot.spawn((
                    Mesh3d(assets.torso_mesh.clone()),
                    MeshMaterial3d(body_mat.clone()),
                    Transform::from_xyz(0.0, 0.96, 0.0),
                ));
                pivot.spawn((
                    Mesh3d(assets.crest_mesh.clone()),
                    MeshMaterial3d(role_mat),
                    Transform::from_xyz(0.0, 1.00, -0.165),
                ));

                // Head + directional visor band on local -Z (forward)
                pivot.spawn((
                    Mesh3d(assets.head_mesh.clone()),
                    MeshMaterial3d(body_mat.clone()),
                    Transform::from_xyz(0.0, 1.48, 0.0),
                ));
                pivot.spawn((
                    Mesh3d(assets.visor_mesh.clone()),
                    MeshMaterial3d(assets.dark_trim_mat.clone()),
                    Transform::from_xyz(0.0, 1.50, -0.11),
                ));

                // Left shoulder & articulated arm + fist
                pivot
                    .spawn((
                        EnemyArmJoint {
                            enemy_id,
                            is_left: true,
                        },
                        Transform::from_xyz(-0.26, 1.20, 0.0)
                            .with_rotation(spec.pose.left_arm_rotation()),
                        Visibility::Inherited,
                    ))
                    .with_children(|shoulder| {
                        shoulder.spawn((
                            Mesh3d(assets.arm_mesh.clone()),
                            MeshMaterial3d(body_mat.clone()),
                            Transform::from_xyz(0.0, -0.21, 0.0),
                        ));
                        shoulder.spawn((
                            Mesh3d(assets.fist_mesh.clone()),
                            MeshMaterial3d(assets.dark_trim_mat.clone()),
                            Transform::from_xyz(0.0, -0.43, 0.0),
                        ));
                    });

                // Right shoulder & articulated arm + fist
                pivot
                    .spawn((
                        EnemyArmJoint {
                            enemy_id,
                            is_left: false,
                        },
                        Transform::from_xyz(0.26, 1.20, 0.0)
                            .with_rotation(spec.pose.right_arm_rotation()),
                        Visibility::Inherited,
                    ))
                    .with_children(|shoulder| {
                        shoulder.spawn((
                            Mesh3d(assets.arm_mesh.clone()),
                            MeshMaterial3d(body_mat.clone()),
                            Transform::from_xyz(0.0, -0.21, 0.0),
                        ));
                        shoulder.spawn((
                            Mesh3d(assets.fist_mesh.clone()),
                            MeshMaterial3d(assets.dark_trim_mat.clone()),
                            Transform::from_xyz(0.0, -0.43, 0.0),
                        ));
                    });
            });
        })
        .id()
}

/// Spawns the player's 3D humanoid capsule rig (visible in 3rd-person and 3D Replay views).
pub fn spawn_player_humanoid(
    commands: &mut Commands,
    materials: &mut Assets<StandardMaterial>,
    assets: &HumanoidMeshAssets,
    initial_transform: Transform,
) -> Entity {
    let body_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.22, 0.78, 0.62),
        emissive: bevy::color::LinearRgba::rgb(0.03, 0.14, 0.09),
        perceptual_roughness: 0.48,
        metallic: 0.18,
        ..default()
    });

    commands
        .spawn((
            PlayerVisualRoot {
                body_material: body_mat.clone(),
            },
            initial_transform,
            Visibility::Hidden,
        ))
        .with_children(|root| {
            for x_leg in [-0.12_f32, 0.12_f32] {
                root.spawn((
                    Mesh3d(assets.leg_mesh.clone()),
                    MeshMaterial3d(body_mat.clone()),
                    Transform::from_xyz(x_leg, 0.48, 0.0),
                ));
            }
            root.spawn((
                Mesh3d(assets.torso_mesh.clone()),
                MeshMaterial3d(body_mat.clone()),
                Transform::from_xyz(0.0, 1.10, 0.0),
            ));
            root.spawn((
                Mesh3d(assets.head_mesh.clone()),
                MeshMaterial3d(body_mat.clone()),
                Transform::from_xyz(0.0, 1.62, 0.0),
            ));
            root.spawn((
                Mesh3d(assets.visor_mesh.clone()),
                MeshMaterial3d(assets.dark_trim_mat.clone()),
                Transform::from_xyz(0.0, 1.64, -0.11),
            ));
            for (x_arm, yaw, roll) in [(-0.26_f32, -0.25_f32, 0.22_f32), (0.26_f32, 0.25_f32, -0.22_f32)] {
                root.spawn((
                    Transform::from_xyz(x_arm, 1.34, 0.0)
                        .with_rotation(Quat::from_euler(EulerRot::YXZ, yaw, 1.65, roll)),
                    Visibility::Inherited,
                ))
                .with_children(|shoulder| {
                    shoulder.spawn((
                        Mesh3d(assets.arm_mesh.clone()),
                        MeshMaterial3d(body_mat.clone()),
                        Transform::from_xyz(0.0, -0.21, 0.0),
                    ));
                    shoulder.spawn((
                        Mesh3d(assets.fist_mesh.clone()),
                        MeshMaterial3d(assets.dark_trim_mat.clone()),
                        Transform::from_xyz(0.0, -0.43, 0.0),
                    ));
                });
            }
        })
        .id()
}
