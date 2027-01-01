//! Headless-friendly screenshot gallery of the VF1-style 3D humanoid poses
//! (`GUARD`, `TELEGRAPH`, `STRIKE`, `STAGGER`) as well as style- and weapon-specific
//! showcases rendered from the player's camera.
//!
//! Usage:
//! ```bash
//! # Default 4-state gallery (backwards-compatible)
//! KRAV_SCREENSHOT_PATH=vf1_poses.png cargo run -p bevy_client --example pose_gallery
//!
//! # 5 CombatStyle showcase (GUARD by default, or KRAV_GALLERY_STATE=strike|stalk)
//! KRAV_GALLERY_MODE=styles KRAV_SCREENSHOT_PATH=captures/styles.png cargo run -p bevy_client --example pose_gallery
//!
//! # 3 EnemyWeapon showcase (Blunt, Bladed, Firearm: Telegraph + Strike pairs)
//! KRAV_GALLERY_MODE=weapons KRAV_SCREENSHOT_PATH=captures/weapons.png cargo run -p bevy_client --example pose_gallery
//! ```

use std::num::NonZeroU8;
use std::path::Path;

use bevy::app::AppExit;
use bevy::prelude::*;
use bevy::render::view::screenshot::{save_to_disk, Screenshot, ScreenshotCaptured};
use bevy::window::WindowResolution;
use bevy_client::hud::{load_ui_font, sync_enemy_overhead_tags};
use bevy_client::scene::draw_dojo_and_range_gizmos;
use bevy_client::state::{ClientState, LiveCameraMode};
use bevy_client::{ClientSystemSet, CoreScenePlugin};
use game_core::state::{
    CombatStyle, Enemy, EnemyProfile, EnemyRole, EnemyState, EnemyWeapon, Player, SkillTier,
    Vec2 as SimVec2,
};
use game_core::SimulationWorld;

const GALLERY_DISTANCE_M: f32 = 2.0;
const STYLES_DISTANCE_M: f32 = 2.65;
const STYLES_STRIKE_DISTANCE_M: f32 = 2.90;
const WEAPONS_DISTANCE_M: f32 = 3.15;
const CAPTURE_TRIGGER_FRAME: u32 = 8;
const SAFETY_TIMEOUT_FRAMES: u32 = 300;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GalleryMode {
    Default,
    Styles,
    Weapons,
}

impl GalleryMode {
    fn from_env() -> Self {
        match std::env::var("KRAV_GALLERY_MODE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "styles" | "style" => Self::Styles,
            "weapons" | "weapon" => Self::Weapons,
            _ => Self::Default,
        }
    }
}

fn enemy_at_bearing_with_profile(
    id: u32,
    name: &str,
    distance_m: f32,
    bearing_deg: f32,
    role: EnemyRole,
    profile: EnemyProfile,
    state: EnemyState,
) -> Enemy {
    let rad = bearing_deg.to_radians();
    let pos = SimVec2::new(distance_m * rad.cos(), distance_m * rad.sin());
    let mut enemy = Enemy::new_with_profile(id, name, pos, 80, role, profile);
    enemy.state = state;
    enemy
}

fn enemy_at_bearing(
    id: u32,
    name: &str,
    bearing_deg: f32,
    role: EnemyRole,
    state: EnemyState,
) -> Enemy {
    enemy_at_bearing_with_profile(
        id,
        name,
        GALLERY_DISTANCE_M,
        bearing_deg,
        role,
        EnemyProfile::default(),
        state,
    )
}

fn build_pose_gallery_world() -> SimulationWorld {
    // Player at (0, 0) looking along +X (0 deg) with 110-deg horizontal FOV (+/-55 deg).
    let player = Player::new(SimVec2::ZERO, 0.0, 100);

    // Arrange 4 poses left-to-right across the 110-deg FOV at ~2.0m distance:
    // +Y in game_core maps to Bevy -Z (screen left when facing +X).
    let enemies = vec![
        enemy_at_bearing(
            1,
            "Guard",
            39.0,
            EnemyRole::Circler,
            EnemyState::Guard { remaining_ticks: 8 },
        ),
        enemy_at_bearing(
            2,
            "Telegraph",
            13.0,
            EnemyRole::Flanker,
            EnemyState::Telegraph { remaining_ticks: 5 },
        ),
        enemy_at_bearing(
            3,
            "Strike",
            -13.0,
            EnemyRole::Engager,
            EnemyState::Strike { remaining_ticks: 3 },
        ),
        enemy_at_bearing(
            4,
            "Stagger",
            -39.0,
            EnemyRole::Circler,
            EnemyState::Stagger {
                remaining_ticks: 12,
                reaction: game_core::state::HitReactionKind::SnapBack,
            },
        ),
    ];

    SimulationWorld::new(player, enemies)
}

fn styles_gallery_state() -> EnemyState {
    match std::env::var("KRAV_GALLERY_STATE")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "stalk" | "ready" => EnemyState::Stalk,
        "telegraph" => EnemyState::Telegraph { remaining_ticks: 4 },
        "strike" | "attack" => EnemyState::Strike { remaining_ticks: 2 },
        _ => EnemyState::Guard { remaining_ticks: 6 },
    }
}

fn build_styles_gallery_world() -> SimulationWorld {
    let player = Player::new(SimVec2::ZERO, 0.0, 100);
    let state = styles_gallery_state();
    // Showcase all 5 CombatStyles + representative SkillTiers side-by-side in 1st-person 110-deg FOV:
    // Left -> Right: Thug (Untrained), Boxer (Trained), Kickboxer (Trained), Grappler (Trained), Mixed (Veteran)
    let specs = [
        (
            1,
            "Thug",
            40.0,
            EnemyRole::Engager,
            EnemyProfile::new(CombatStyle::Thug, SkillTier::Untrained, EnemyWeapon::Unarmed),
        ),
        (
            2,
            "Boxer",
            20.0,
            EnemyRole::Flanker,
            EnemyProfile::new(CombatStyle::Boxer, SkillTier::Trained, EnemyWeapon::Unarmed),
        ),
        (
            3,
            "Kickboxer",
            0.0,
            EnemyRole::Circler,
            EnemyProfile::new(
                CombatStyle::Kickboxer,
                SkillTier::Trained,
                EnemyWeapon::Unarmed,
            ),
        ),
        (
            4,
            "Grappler",
            -20.0,
            EnemyRole::Engager,
            EnemyProfile::new(
                CombatStyle::Grappler,
                SkillTier::Trained,
                EnemyWeapon::Unarmed,
            ),
        ),
        (
            5,
            "Mixed",
            -40.0,
            EnemyRole::Flanker,
            EnemyProfile::new(CombatStyle::Mixed, SkillTier::Veteran, EnemyWeapon::Unarmed),
        ),
    ];

    let dist = if matches!(state, EnemyState::Strike { .. }) {
        STYLES_STRIKE_DISTANCE_M
    } else {
        STYLES_DISTANCE_M
    };
    let enemies = specs
        .into_iter()
        .map(|(id, name, bearing, role, profile)| {
            enemy_at_bearing_with_profile(
                id,
                name,
                dist,
                bearing,
                role,
                profile,
                state.clone(),
            )
        })
        .collect();

    SimulationWorld::new(player, enemies)
}

fn build_weapons_gallery_world() -> SimulationWorld {
    let player = Player::new(SimVec2::ZERO, 0.0, 100);
    // Showcase all 3 armed EnemyWeapons in Telegraph + Strike pairs left-to-right across 110-deg FOV:
    // Blunt (Telegraph backswing + Strike swing), Bladed (Telegraph chamber + Strike thrust),
    // Firearm (Telegraph two-handed aim + Strike recoil).
    let specs = [
        (
            1,
            "Blunt-Tele",
            47.0,
            WEAPONS_DISTANCE_M,
            EnemyRole::Engager,
            EnemyProfile::new(CombatStyle::Thug, SkillTier::Novice, EnemyWeapon::Blunt),
            EnemyState::Telegraph { remaining_ticks: 4 },
        ),
        (
            2,
            "Blunt-Strike",
            31.0,
            WEAPONS_DISTANCE_M + 0.15,
            EnemyRole::Engager,
            EnemyProfile::new(CombatStyle::Thug, SkillTier::Novice, EnemyWeapon::Blunt),
            EnemyState::Strike { remaining_ticks: 2 },
        ),
        (
            3,
            "Knife-Tele",
            11.0,
            WEAPONS_DISTANCE_M,
            EnemyRole::Flanker,
            EnemyProfile::new(CombatStyle::Boxer, SkillTier::Trained, EnemyWeapon::Bladed),
            EnemyState::Telegraph { remaining_ticks: 4 },
        ),
        (
            4,
            "Knife-Strike",
            -7.5,
            WEAPONS_DISTANCE_M + 0.15,
            EnemyRole::Flanker,
            EnemyProfile::new(CombatStyle::Boxer, SkillTier::Trained, EnemyWeapon::Bladed),
            EnemyState::Strike { remaining_ticks: 2 },
        ),
        (
            5,
            "Gun-Aim",
            -29.0,
            WEAPONS_DISTANCE_M,
            EnemyRole::Circler,
            EnemyProfile::new(CombatStyle::Mixed, SkillTier::Veteran, EnemyWeapon::Firearm),
            EnemyState::Telegraph { remaining_ticks: 4 },
        ),
        (
            6,
            "Gun-Recoil",
            -46.5,
            WEAPONS_DISTANCE_M,
            EnemyRole::Circler,
            EnemyProfile::new(CombatStyle::Mixed, SkillTier::Veteran, EnemyWeapon::Firearm),
            EnemyState::Strike { remaining_ticks: 2 },
        ),
    ];

    let enemies = specs
        .into_iter()
        .map(|(id, name, bearing, dist, role, profile, state)| {
            enemy_at_bearing_with_profile(id, name, dist, bearing, role, profile, state)
        })
        .collect();

    SimulationWorld::new(player, enemies)
}

#[derive(Resource)]
struct ScreenshotConfig {
    path: String,
    requested: bool,
    saved: bool,
}

fn image_has_rendered_content(image: &Image) -> bool {
    let data = &image.data;
    if data.len() < 16 {
        return false;
    }
    let sample = &data[..16];
    data.chunks_exact(16).any(|chunk| chunk != sample)
}

fn trigger_gallery_screenshot(
    mut commands: Commands,
    mut frame_count: Local<u32>,
    mut config: ResMut<ScreenshotConfig>,
    mut exit: EventWriter<AppExit>,
) {
    *frame_count += 1;

    if *frame_count >= CAPTURE_TRIGGER_FRAME && !config.requested && !config.saved {
        config.requested = true;
        let path = config.path.clone();
        if let Some(parent) = Path::new(&path).parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }

        let mut saver = save_to_disk(path);
        commands.spawn(Screenshot::primary_window()).observe(
            move |trigger: Trigger<ScreenshotCaptured>,
                  mut config: ResMut<ScreenshotConfig>,
                  mut exit: EventWriter<AppExit>| {
                if image_has_rendered_content(&trigger.event().0) {
                    saver(trigger);
                    config.saved = true;
                    exit.send(AppExit::Success);
                } else {
                    // Async PBR shader compilation may still be in flight on software Vulkan;
                    // retry on the next frame once the 3D scene has actually drawn.
                    config.requested = false;
                }
            },
        );
    } else if *frame_count > SAFETY_TIMEOUT_FRAMES {
        error!(
            "Timed out after {} frames waiting for screenshot capture",
            *frame_count
        );
        exit.send(AppExit::Error(NonZeroU8::new(1).unwrap()));
    }
}

/// Keeps `snap_visuals = true` every frame so gallery captures render exact target keyframe poses
/// rather than interpolating mid-action curves across the warmup frames before capture.
fn lock_gallery_keyframe_poses(mut client: ResMut<ClientState>) {
    client.snap_visuals = true;
}

fn main() {
    let mode = GalleryMode::from_env();
    let default_path = match mode {
        GalleryMode::Default => "vf1_poses.png",
        GalleryMode::Styles => "captures/styles.png",
        GalleryMode::Weapons => "captures/weapons.png",
    };
    let screenshot_path =
        std::env::var("KRAV_SCREENSHOT_PATH").unwrap_or_else(|_| default_path.to_string());

    let world = match mode {
        GalleryMode::Default => build_pose_gallery_world(),
        GalleryMode::Styles => build_styles_gallery_world(),
        GalleryMode::Weapons => build_weapons_gallery_world(),
    };

    let mut client = ClientState::from_world(world);
    if mode != GalleryMode::Default {
        // Use 1st-person 110-deg FOV camera so all profiled/armed fighters stand unobstructed up close
        client.live_camera = LiveCameraMode::FirstPerson;
    }
    client.snap_visuals = true;

    let mut app = App::new();
    app.insert_resource(ClearColor(Color::srgb(0.06, 0.08, 0.11)))
        .insert_resource(ScreenshotConfig {
            path: screenshot_path,
            requested: false,
            saved: false,
        })
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "KravMagaSim — VF1 Pose Gallery".to_string(),
                resolution: WindowResolution::new(1280.0, 720.0),
                ..default()
            }),
            ..default()
        }))
        .add_plugins(CoreScenePlugin)
        .insert_resource(client)
        .add_systems(
            Update,
            draw_dojo_and_range_gizmos.after(ClientSystemSet::SyncScene),
        )
        .add_systems(
            Update,
            trigger_gallery_screenshot.after(draw_dojo_and_range_gizmos),
        );

    if mode != GalleryMode::Default {
        app.add_systems(Startup, load_ui_font)
            .add_systems(
                Update,
                lock_gallery_keyframe_poses.before(ClientSystemSet::SyncScene),
            )
            .add_systems(
                Update,
                sync_enemy_overhead_tags
                    .after(ClientSystemSet::SyncScene)
                    .before(trigger_gallery_screenshot),
            );
    }

    app.run();
}
