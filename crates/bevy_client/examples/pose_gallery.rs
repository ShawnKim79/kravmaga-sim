//! Headless-friendly 1st-person screenshot gallery of the VF1-style 3D humanoid poses
//! (`GUARD`, `TELEGRAPH`, `STRIKE`, `STAGGER`) rendered from the player's 110° FOV camera.
//!
//! Usage:
//! ```bash
//! KRAV_SCREENSHOT_PATH=vf1_poses.png cargo run -p bevy_client --example pose_gallery
//! ```

use std::num::NonZeroU8;
use std::path::Path;

use bevy::app::AppExit;
use bevy::prelude::*;
use bevy::render::view::screenshot::{save_to_disk, Screenshot, ScreenshotCaptured};
use bevy::window::WindowResolution;
use bevy_client::scene::draw_dojo_and_range_gizmos;
use bevy_client::state::ClientState;
use bevy_client::{ClientSystemSet, CoreScenePlugin};
use game_core::state::{Enemy, EnemyRole, EnemyState, Player, Vec2 as SimVec2};
use game_core::SimulationWorld;

const GALLERY_DISTANCE_M: f32 = 2.0;
const CAPTURE_TRIGGER_FRAME: u32 = 6;
const SAFETY_TIMEOUT_FRAMES: u32 = 300;

fn enemy_at_bearing(
    id: u32,
    name: &str,
    bearing_deg: f32,
    role: EnemyRole,
    state: EnemyState,
) -> Enemy {
    let rad = bearing_deg.to_radians();
    let pos = SimVec2::new(
        GALLERY_DISTANCE_M * rad.cos(),
        GALLERY_DISTANCE_M * rad.sin(),
    );
    let mut enemy = Enemy::new(id, name, pos, 80, role);
    enemy.state = state;
    enemy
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

fn main() {
    let screenshot_path =
        std::env::var("KRAV_SCREENSHOT_PATH").unwrap_or_else(|_| "vf1_poses.png".to_string());

    let mut client = ClientState::from_world(build_pose_gallery_world());
    client.snap_visuals = true;

    App::new()
        .insert_resource(ClearColor(Color::srgb(0.06, 0.08, 0.11)))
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
        )
        .run();
}
