//! First-person 3D Bevy client library for KravMagaSim (`crates/bevy_client`).

pub mod coords;
pub mod hud;
pub mod model;
pub mod scene;
pub mod state;

#[cfg(test)]
mod tests;

use bevy::prelude::*;
use bevy::window::{PresentMode, WindowResolution};

use crate::hud::{
    handle_hud_button_interactions, handle_keyboard_and_scroll_input, load_ui_font, setup_hud,
    sync_command_menu_buttons, sync_enemy_overhead_tags, sync_hud_panels, CommandMenuCache,
};
use crate::scene::{
    draw_dojo_and_range_gizmos, setup_3d_scene, sync_3d_world_visuals, sync_camera_projection_fov,
    sync_terrain_visuals, ActiveTerrainScene,
};
use crate::state::ClientState;

pub fn advance_rts_simulation(time: Res<Time>, mut client: ResMut<ClientState>) {
    client.step_rts_frame(time.delta_secs());
}

/// Ordered system sets ensuring input runs before 3D world sync, and gizmos/HUD run after.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub enum ClientSystemSet {
    Input,
    SyncScene,
    RenderUiAndGizmos,
}

/// Headless-safe simulation & 3D scene synchronization plugin (usable in tests without a GPU window).
pub struct CoreScenePlugin;

impl Plugin for CoreScenePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ClientState>()
            .init_resource::<ActiveTerrainScene>()
            .add_systems(Startup, setup_3d_scene)
            .add_systems(
                Update,
                (
                    sync_terrain_visuals,
                    sync_3d_world_visuals,
                    sync_camera_projection_fov,
                )
                    .chain()
                    .in_set(ClientSystemSet::SyncScene),
            );
    }
}

/// Full interactive 3D client plugin (window, PBR rendering, gizmos, HUD, input, and 3D replay).
pub struct KravMagaBevyPlugin;

impl Plugin for KravMagaBevyPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(ClearColor(Color::srgb(0.06, 0.08, 0.11)))
            .init_resource::<CommandMenuCache>()
            .configure_sets(
                Update,
                (
                    ClientSystemSet::Input,
                    ClientSystemSet::SyncScene,
                    ClientSystemSet::RenderUiAndGizmos,
                )
                    .chain(),
            )
            .add_plugins(CoreScenePlugin)
            .add_systems(Startup, (load_ui_font, setup_hud).chain())
            .add_systems(
                Update,
                (
                    handle_keyboard_and_scroll_input,
                    handle_hud_button_interactions,
                    advance_rts_simulation,
                )
                    .chain()
                    .in_set(ClientSystemSet::Input),
            )
            .add_systems(
                Update,
                (
                    draw_dojo_and_range_gizmos,
                    sync_command_menu_buttons,
                    sync_hud_panels,
                    sync_enemy_overhead_tags,
                )
                    .chain()
                    .in_set(ClientSystemSet::RenderUiAndGizmos),
            );
    }
}

pub fn build_app() -> App {
    let mut app = App::new();
    app.add_plugins(DefaultPlugins.set(WindowPlugin {
        primary_window: Some(Window {
            title: "KravMagaSim — 1st-Person 3D Tactical Client".to_string(),
            resolution: WindowResolution::new(1360.0, 820.0),
            present_mode: PresentMode::AutoVsync,
            ..default()
        }),
        ..default()
    }))
    .add_plugins(KravMagaBevyPlugin);
    app
}
