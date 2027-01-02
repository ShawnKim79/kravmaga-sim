//! 3D HUD overlay, scrollable & clickable command menu, `OUT_OF_FOV` blind-spot radar badges,
//! `SimulationWorld::is_healthy()` health/anomaly badge, keyboard/mouse input dispatch,
//! and post-combat 3D Replay controls.

use std::collections::{HashMap, HashSet};
use std::fs;

use bevy::input::mouse::{MouseMotion, MouseScrollUnit, MouseWheel};
use bevy::prelude::*;
use game_core::combat::GameOutcome;
use game_core::fov::relative_bearing_deg;
use game_core::state::EntityId;
use game_core::terrain::{TerrainMap, TerrainPreset};
use game_core::timeline::PlayerCommand;

use crate::model::EnemyVisualRoot;
use crate::scene::MainSceneCamera;
use crate::state::{
    find_replay_exit_blocking_enemy, format_anomaly, format_attrition_status,
    format_command_with_chance, format_direction, format_enemy_overhead_tag, format_enemy_profile,
    format_enemy_state, format_exit_kind, format_outcome, format_player_state,
    format_terrain_exit_hud, format_terrain_objective, format_terrain_preset, format_terrain_short,
    relative_direction_from_bearing, ClientState, HudSnapshot, LiveCameraMode, ReplayCameraMode,
    UiLocale,
};

const COMMAND_ROW_STRIDE_PX: f32 = 38.0;
const COMMAND_VIEWPORT_HEIGHT_PX: f32 = 340.0;

/// Loaded UI font handle (prefers system CJK-capable font such as Windows Malgun Gothic,
/// with automatic fallback to Bevy's built-in font + English locale if unavailable).
#[derive(Resource, Clone)]
pub struct UiFontHandle {
    pub font: Handle<Font>,
    pub supports_korean: bool,
}

/// Cached signature of the currently spawned command button list so buttons are only
/// rebuilt when `available_commands()`, `locale`, or replay mode changes.
#[derive(Resource, Default)]
pub struct CommandMenuCache {
    pub commands: Vec<PlayerCommand>,
    pub locale: Option<UiLocale>,
    pub in_replay: Option<bool>,
}

/// Dynamic text slots updated in-place each frame without query borrow conflicts.
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub enum HudTextSlot {
    LeftTitle,
    PlayerStateSummary,
    PresetRowLabel,
    TerrainRowLabel,
    TerrainBtnOpenLabel,
    TerrainBtnRoomLabel,
    TerrainBtnAlleyLabel,
    VisibleThreatsBody,
    FooterLegend,
    TopStatsLine,
    EscapeBadge,
    HealthBadge,
    TerrainExitSummary,
    AnomalyDetails,
    BlindLeft,
    BlindRear,
    BlindRight,
    BlindCueLine,
    RingLegend,
    RecentLogsBody,
    ReplayHeader,
    ReplayFrameBody,
    ReplayPrevBtnLabel,
    ReplayPlayBtnLabel,
    ReplayNextBtnLabel,
    ReplaySpeedDownBtnLabel,
    ReplaySpeedUpBtnLabel,
    ReplaySetStartBtnLabel,
    ReplaySetEndBtnLabel,
    ReplayClearRangeBtnLabel,
    ReplayLoopBtnLabel,
    ReplayCamBtnLabel,
    ReplayResetCamBtnLabel,
    ReplayRestartBtnLabel,
    ReplayTitleBtnLabel,
    ReplayQuitBtnLabel,
    ReplayControlsHint,
    TitleSubtitle,
    TitlePresetHint,
    TitleTerrainHint,
    TitleTerrainOpenLabel,
    TitleTerrainRoomLabel,
    TitleTerrainAlleyLabel,
    TitleTerrainObjective,
    TitleStartBtnLabel,
    TitleLocaleBtnLabel,
    TitleQuitBtnLabel,
    TitleControlsHint,
}

/// Dynamic styled container slots updated in-place each frame.
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub enum HudBoxSlot {
    EscapeBadge,
    HealthBadge,
    TerrainExitBox,
    BlindLeft,
    BlindRear,
    BlindRight,
    ReplayPanel,
    TitlePanel,
    CommandPanel,
    Crosshair,
    EdgeWarnLeft,
    EdgeWarnRight,
    EdgeWarnRear,
}

/// Marker on primary gameplay HUD panels hidden during [`crate::state::AppPhase::Title`].
#[derive(Component, Debug, Clone, Copy)]
pub struct GameplayHudPanel;

/// Interactive opponent-count preset button on the Title screen (`1v1`, `1v2`, `1v3`).
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub struct TitlePresetButton {
    pub count: usize,
}

/// Interactive terrain preset button on the Title screen (`OpenField`, `RoomWithDoor`, `AlleyDeadEnd`).
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub struct TitleTerrainButton {
    pub preset: TerrainPreset,
}

/// Interactive action buttons on the Title screen.
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub enum TitleActionButton {
    StartCombat,
    ToggleLocale,
    QuitGame,
}

/// Scrollable container holding [`CommandButtonItem`] rows.
#[derive(Component, Debug, Clone, Copy)]
pub struct CommandScrollContainer;

/// Interactive command row button inside [`CommandScrollContainer`].
#[derive(Component, Debug, Clone, Copy)]
pub struct CommandButtonItem {
    pub index: usize,
}

/// Interactive pre-game / restart opponent-count preset button (`1v1`, `1v2`, `1v3`).
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub struct PresetButtonItem {
    pub count: usize,
}

/// Interactive in-game restart terrain preset button (`OpenField`, `RoomWithDoor`, `AlleyDeadEnd`).
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub struct TerrainButtonItem {
    pub preset: TerrainPreset,
}

/// Interactive replay control buttons shown when `GameOutcome != Ongoing`.
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayActionButton {
    StepPrev,
    TogglePlay,
    StepNext,
    SpeedDown,
    SpeedUp,
    SetSegmentStart,
    SetSegmentEnd,
    ClearSegment,
    ToggleLoop,
    ToggleCamera,
    ResetFreeCamera,
    Restart,
    ReturnToTitle,
    QuitGame,
}

/// Loads a CJK-capable system font if present on disk so Korean HUD text renders crisply,
/// falling back gracefully to Bevy's default font + English locale otherwise.
pub fn load_ui_font(mut commands: Commands, mut fonts: ResMut<Assets<Font>>, mut client: ResMut<ClientState>) {
    let candidate_paths = [
        "C:/Windows/Fonts/malgun.ttf",
        "C:/Windows/Fonts/malgunbd.ttf",
        "C:/Windows/Fonts/gulim.ttc",
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    ];

    for path in candidate_paths {
        if let Ok(bytes) = fs::read(path) {
            if let Ok(font) = Font::try_from_bytes(bytes) {
                let handle = fonts.add(font);
                commands.insert_resource(UiFontHandle {
                    font: handle,
                    supports_korean: true,
                });
                return;
            }
        }
    }

    client.locale = UiLocale::En;
    commands.insert_resource(UiFontHandle {
        font: Handle::default(),
        supports_korean: false,
    });
}

/// Spawns the full HUD layout:
/// - Left: Tactical Command HUD (scrollable & clickable list + `IN_FOV` threat list)
/// - Top-Right: `Tick`, `HP`, `ESCAPE` badge, `is_healthy()` badge, `OUT_OF_FOV` Left/Rear/Right audio badges, recent logs
/// - Bottom-Center: Post-combat 3D Replay control bar & frame inspector (`GameOutcome != Ongoing`)
/// - Center & Edges: 1st-person reticle & directional blind-spot edge flashes
pub fn setup_hud(mut commands: Commands, ui_font: Res<UiFontHandle>) {
    let font = ui_font.font.clone();

    // Screen-edge blind-spot directional bars + center crosshair
    commands.spawn((
        HudBoxSlot::EdgeWarnLeft,
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(0.0),
            top: Val::Percent(25.0),
            width: Val::Px(6.0),
            height: Val::Percent(50.0),
            ..default()
        },
        BackgroundColor(Color::srgba(1.0, 0.25, 0.20, 0.85)),
        BorderColor(Color::NONE),
        Visibility::Hidden,
    ));
    commands.spawn((
        HudBoxSlot::EdgeWarnRight,
        Node {
            position_type: PositionType::Absolute,
            right: Val::Px(0.0),
            top: Val::Percent(25.0),
            width: Val::Px(6.0),
            height: Val::Percent(50.0),
            ..default()
        },
        BackgroundColor(Color::srgba(1.0, 0.25, 0.20, 0.85)),
        BorderColor(Color::NONE),
        Visibility::Hidden,
    ));
    commands.spawn((
        HudBoxSlot::EdgeWarnRear,
        Node {
            position_type: PositionType::Absolute,
            left: Val::Percent(35.0),
            bottom: Val::Px(0.0),
            width: Val::Percent(30.0),
            height: Val::Px(6.0),
            ..default()
        },
        BackgroundColor(Color::srgba(1.0, 0.25, 0.20, 0.85)),
        BorderColor(Color::NONE),
        Visibility::Hidden,
    ));
    commands.spawn((
        HudBoxSlot::Crosshair,
        Node {
            position_type: PositionType::Absolute,
            left: Val::Percent(50.0),
            top: Val::Percent(50.0),
            width: Val::Px(8.0),
            height: Val::Px(8.0),
            margin: UiRect {
                left: Val::Px(-4.0),
                top: Val::Px(-4.0),
                ..default()
            },
            border: UiRect::all(Val::Px(1.5)),
            ..default()
        },
        BackgroundColor(Color::srgba(0.85, 0.96, 1.0, 0.55)),
        BorderColor(Color::srgba(0.15, 0.25, 0.35, 0.8)),
        BorderRadius::all(Val::Px(4.0)),
        Visibility::Visible,
    ));

    // Left Panel: Scrollable Command Selection HUD + IN_FOV Threats
    commands
        .spawn((
            GameplayHudPanel,
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(14.0),
                top: Val::Px(14.0),
                bottom: Val::Px(14.0),
                width: Val::Px(360.0),
                flex_direction: FlexDirection::Column,
                padding: UiRect::all(Val::Px(12.0)),
                row_gap: Val::Px(8.0),
                border: UiRect::all(Val::Px(1.5)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.05, 0.08, 0.13, 0.84)),
            BorderColor(Color::srgba(0.26, 0.42, 0.62, 0.80)),
            BorderRadius::all(Val::Px(8.0)),
        ))
        .with_children(|left| {
            left.spawn((
                HudTextSlot::LeftTitle,
                Text::new("Krav Maga Tactical HUD"),
                TextFont {
                    font: font.clone(),
                    font_size: 17.5,
                    ..default()
                },
                TextColor(Color::srgb(0.92, 0.96, 1.0)),
            ));

            left.spawn((
                HudTextSlot::PlayerStateSummary,
                Text::new(""),
                TextFont {
                    font: font.clone(),
                    font_size: 13.5,
                    ..default()
                },
                TextColor(Color::srgb(0.68, 0.86, 0.98)),
            ));

            // Opponent-count preset row: 1v1 / 1v2 / 1v3 (clickable + F1/F2/F3)
            left.spawn(Node {
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                column_gap: Val::Px(6.0),
                ..default()
            })
            .with_children(|row| {
                row.spawn((
                    HudTextSlot::PresetRowLabel,
                    Text::new("Mode:"),
                    TextFont {
                        font: font.clone(),
                        font_size: 12.2,
                        ..default()
                    },
                    TextColor(Color::srgb(0.76, 0.85, 0.95)),
                ));
                for (count, label) in [(1, "1v1 (F1)"), (2, "1v2 (F2)"), (3, "1v3 (F3)")] {
                    row.spawn((
                        Button,
                        PresetButtonItem { count },
                        Node {
                            flex_grow: 1.0,
                            padding: UiRect::axes(Val::Px(6.0), Val::Px(4.0)),
                            border: UiRect::all(Val::Px(1.5)),
                            justify_content: JustifyContent::Center,
                            align_items: AlignItems::Center,
                            ..default()
                        },
                        BackgroundColor(Color::srgba(0.09, 0.13, 0.20, 0.88)),
                        BorderColor(Color::srgba(0.22, 0.32, 0.44, 0.70)),
                        BorderRadius::all(Val::Px(5.0)),
                    ))
                    .with_children(|b| {
                        b.spawn((
                            Text::new(label),
                            TextFont {
                                font: font.clone(),
                                font_size: 12.0,
                                ..default()
                            },
                            TextColor(Color::WHITE),
                        ));
                    });
                }
            });

            // Terrain preset row: Open / Room / Alley (clickable + F4/F5/F6)
            left.spawn(Node {
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                column_gap: Val::Px(6.0),
                ..default()
            })
            .with_children(|row| {
                row.spawn((
                    HudTextSlot::TerrainRowLabel,
                    Text::new("Map:"),
                    TextFont {
                        font: font.clone(),
                        font_size: 12.2,
                        ..default()
                    },
                    TextColor(Color::srgb(0.76, 0.85, 0.95)),
                ));
                for (preset, slot, fallback) in [
                    (
                        TerrainPreset::OpenField,
                        HudTextSlot::TerrainBtnOpenLabel,
                        "Open (F4)",
                    ),
                    (
                        TerrainPreset::RoomWithDoor,
                        HudTextSlot::TerrainBtnRoomLabel,
                        "Room (F5)",
                    ),
                    (
                        TerrainPreset::AlleyDeadEnd,
                        HudTextSlot::TerrainBtnAlleyLabel,
                        "Alley (F6)",
                    ),
                ] {
                    row.spawn((
                        Button,
                        TerrainButtonItem { preset },
                        Node {
                            flex_grow: 1.0,
                            padding: UiRect::axes(Val::Px(5.0), Val::Px(4.0)),
                            border: UiRect::all(Val::Px(1.5)),
                            justify_content: JustifyContent::Center,
                            align_items: AlignItems::Center,
                            ..default()
                        },
                        BackgroundColor(Color::srgba(0.09, 0.13, 0.20, 0.88)),
                        BorderColor(Color::srgba(0.22, 0.32, 0.44, 0.70)),
                        BorderRadius::all(Val::Px(5.0)),
                    ))
                    .with_children(|b| {
                        b.spawn((
                            slot,
                            Text::new(fallback),
                            TextFont {
                                font: font.clone(),
                                font_size: 11.6,
                                ..default()
                            },
                            TextColor(Color::WHITE),
                        ));
                    });
                }
            });

            // IN_FOV threat summary card
            left.spawn((
                Node {
                    flex_direction: FlexDirection::Column,
                    padding: UiRect::all(Val::Px(8.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.09, 0.13, 0.19, 0.88)),
                BorderColor(Color::srgba(0.22, 0.34, 0.48, 0.7)),
                BorderRadius::all(Val::Px(6.0)),
            ))
            .with_children(|fov_box| {
                fov_box.spawn((
                    HudTextSlot::VisibleThreatsBody,
                    Text::new(""),
                    TextFont {
                        font: font.clone(),
                        font_size: 12.5,
                        ..default()
                    },
                    TextColor(Color::srgb(0.86, 0.91, 0.96)),
                ));
            });

            // Scrollable Command List Container
            left.spawn((
                CommandScrollContainer,
                HudBoxSlot::CommandPanel,
                Node {
                    flex_grow: 1.0,
                    min_height: Val::Px(180.0),
                    max_height: Val::Px(COMMAND_VIEWPORT_HEIGHT_PX),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(4.0),
                    padding: UiRect::all(Val::Px(6.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    overflow: Overflow::scroll_y(),
                    ..default()
                },
                ScrollPosition::default(),
                BackgroundColor(Color::srgba(0.03, 0.05, 0.09, 0.86)),
                BorderColor(Color::srgba(0.24, 0.38, 0.54, 0.75)),
                BorderRadius::all(Val::Px(6.0)),
            ));

            left.spawn((
                HudTextSlot::FooterLegend,
                Text::new(""),
                TextFont {
                    font: font.clone(),
                    font_size: 11.8,
                    ..default()
                },
                TextColor(Color::srgb(0.64, 0.74, 0.86)),
            ));
        });

    // Top-Right Panel: Tick, HP, ESCAPE badge, Health/Anomaly badge, Blind-Spot Left/Rear/Right radar, Recent Logs
    commands
        .spawn((
            GameplayHudPanel,
            Node {
                position_type: PositionType::Absolute,
                right: Val::Px(14.0),
                top: Val::Px(14.0),
                width: Val::Px(415.0),
                flex_direction: FlexDirection::Column,
                padding: UiRect::all(Val::Px(12.0)),
                row_gap: Val::Px(8.0),
                border: UiRect::all(Val::Px(1.5)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.05, 0.08, 0.13, 0.84)),
            BorderColor(Color::srgba(0.26, 0.42, 0.62, 0.80)),
            BorderRadius::all(Val::Px(8.0)),
        ))
        .with_children(|right| {
            // Tick & HP headline
            right.spawn((
                HudTextSlot::TopStatsLine,
                Text::new(""),
                TextFont {
                    font: font.clone(),
                    font_size: 16.5,
                    ..default()
                },
                TextColor(Color::srgb(0.95, 0.97, 1.0)),
            ));

            // Row of ESCAPE badge + SimulationWorld::is_healthy() badge
            right
                .spawn(Node {
                    flex_direction: FlexDirection::Row,
                    column_gap: Val::Px(8.0),
                    ..default()
                })
                .with_children(|badge_row| {
                    badge_row
                        .spawn((
                            HudBoxSlot::EscapeBadge,
                            Node {
                                flex_grow: 1.0,
                                padding: UiRect::axes(Val::Px(8.0), Val::Px(5.0)),
                                border: UiRect::all(Val::Px(1.5)),
                                justify_content: JustifyContent::Center,
                                ..default()
                            },
                            BackgroundColor(Color::srgba(0.14, 0.18, 0.24, 0.9)),
                            BorderColor(Color::srgba(0.32, 0.40, 0.50, 0.8)),
                            BorderRadius::all(Val::Px(5.0)),
                            Visibility::Visible,
                        ))
                        .with_children(|b| {
                            b.spawn((
                                HudTextSlot::EscapeBadge,
                                Text::new(""),
                                TextFont {
                                    font: font.clone(),
                                    font_size: 12.8,
                                    ..default()
                                },
                                TextColor(Color::WHITE),
                            ));
                        });

                    badge_row
                        .spawn((
                            HudBoxSlot::HealthBadge,
                            Node {
                                flex_grow: 1.0,
                                padding: UiRect::axes(Val::Px(8.0), Val::Px(5.0)),
                                border: UiRect::all(Val::Px(1.5)),
                                justify_content: JustifyContent::Center,
                                ..default()
                            },
                            BackgroundColor(Color::srgba(0.08, 0.34, 0.20, 0.92)),
                            BorderColor(Color::srgba(0.24, 0.86, 0.52, 0.9)),
                            BorderRadius::all(Val::Px(5.0)),
                            Visibility::Visible,
                        ))
                        .with_children(|b| {
                            b.spawn((
                                HudTextSlot::HealthBadge,
                                Text::new(""),
                                TextFont {
                                    font: font.clone(),
                                    font_size: 12.8,
                                    ..default()
                                },
                                TextColor(Color::WHITE),
                            ));
                        });
                });

            // Terrain, Exit Discovery (before/after), & Attrition Tactical Card
            right
                .spawn((
                    HudBoxSlot::TerrainExitBox,
                    Node {
                        flex_direction: FlexDirection::Column,
                        padding: UiRect::axes(Val::Px(8.0), Val::Px(6.0)),
                        border: UiRect::all(Val::Px(1.5)),
                        ..default()
                    },
                    BackgroundColor(Color::srgba(0.08, 0.12, 0.18, 0.90)),
                    BorderColor(Color::srgba(0.26, 0.44, 0.64, 0.80)),
                    BorderRadius::all(Val::Px(6.0)),
                    Visibility::Visible,
                ))
                .with_children(|card| {
                    card.spawn((
                        HudTextSlot::TerrainExitSummary,
                        Text::new(""),
                        TextFont {
                            font: font.clone(),
                            font_size: 12.1,
                            ..default()
                        },
                        TextColor(Color::srgb(0.88, 0.94, 0.99)),
                    ));
                });

            // Pinned anomaly details (shown when !is_healthy)
            right.spawn((
                HudTextSlot::AnomalyDetails,
                Text::new(""),
                TextFont {
                    font: font.clone(),
                    font_size: 12.0,
                    ..default()
                },
                TextColor(Color::srgb(1.0, 0.42, 0.42)),
            ));

            // OUT_OF_FOV Blind-Spot Audio Warning Row: Left | Rear | Right
            right
                .spawn(Node {
                    flex_direction: FlexDirection::Row,
                    column_gap: Val::Px(6.0),
                    ..default()
                })
                .with_children(|radar_row| {
                    for (box_slot, txt_slot) in [
                        (HudBoxSlot::BlindLeft, HudTextSlot::BlindLeft),
                        (HudBoxSlot::BlindRear, HudTextSlot::BlindRear),
                        (HudBoxSlot::BlindRight, HudTextSlot::BlindRight),
                    ] {
                        radar_row
                            .spawn((
                                box_slot,
                                Node {
                                    flex_grow: 1.0,
                                    padding: UiRect::axes(Val::Px(6.0), Val::Px(5.0)),
                                    border: UiRect::all(Val::Px(1.5)),
                                    justify_content: JustifyContent::Center,
                                    ..default()
                                },
                                BackgroundColor(Color::srgba(0.11, 0.14, 0.19, 0.88)),
                                BorderColor(Color::srgba(0.28, 0.34, 0.42, 0.75)),
                                BorderRadius::all(Val::Px(5.0)),
                                Visibility::Visible,
                            ))
                            .with_children(|cell| {
                                cell.spawn((
                                    txt_slot,
                                    Text::new(""),
                                    TextFont {
                                        font: font.clone(),
                                        font_size: 12.2,
                                        ..default()
                                    },
                                    TextColor(Color::WHITE),
                                ));
                            });
                    }
                });

            right.spawn((
                HudTextSlot::BlindCueLine,
                Text::new(""),
                TextFont {
                    font: font.clone(),
                    font_size: 12.2,
                    ..default()
                },
                TextColor(Color::srgb(1.0, 0.78, 0.28)),
            ));

            right.spawn((
                HudTextSlot::RingLegend,
                Text::new(""),
                TextFont {
                    font: font.clone(),
                    font_size: 11.8,
                    ..default()
                },
                TextColor(Color::srgb(0.76, 0.84, 0.94)),
            ));

            // Recent combat log box
            right
                .spawn((
                    Node {
                        flex_direction: FlexDirection::Column,
                        padding: UiRect::all(Val::Px(7.0)),
                        border: UiRect::all(Val::Px(1.0)),
                        ..default()
                    },
                    BackgroundColor(Color::srgba(0.03, 0.05, 0.09, 0.84)),
                    BorderColor(Color::srgba(0.20, 0.32, 0.46, 0.7)),
                    BorderRadius::all(Val::Px(5.0)),
                ))
                .with_children(|log_box| {
                    log_box.spawn((
                        HudTextSlot::RecentLogsBody,
                        Text::new(""),
                        TextFont {
                            font: font.clone(),
                            font_size: 11.4,
                            ..default()
                        },
                        TextColor(Color::srgb(0.80, 0.87, 0.94)),
                    ));
                });
        });

    // Bottom-Right / Center Post-Combat 3D Replay Overlay Panel (visible when GameOutcome != Ongoing)
    commands
        .spawn((
            HudBoxSlot::ReplayPanel,
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(390.0),
                right: Val::Px(14.0),
                bottom: Val::Px(14.0),
                flex_direction: FlexDirection::Column,
                padding: UiRect::all(Val::Px(12.0)),
                row_gap: Val::Px(8.0),
                border: UiRect::all(Val::Px(2.0)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.06, 0.10, 0.16, 0.92)),
            BorderColor(Color::srgba(0.35, 0.78, 0.96, 0.92)),
            BorderRadius::all(Val::Px(8.0)),
            Visibility::Hidden,
        ))
        .with_children(|replay| {
            replay.spawn((
                HudTextSlot::ReplayHeader,
                Text::new(""),
                TextFont {
                    font: font.clone(),
                    font_size: 16.0,
                    ..default()
                },
                TextColor(Color::srgb(0.95, 0.98, 1.0)),
            ));

            replay.spawn((
                HudTextSlot::ReplayFrameBody,
                Text::new(""),
                TextFont {
                    font: font.clone(),
                    font_size: 12.4,
                    ..default()
                },
                TextColor(Color::srgb(0.84, 0.92, 0.98)),
            ));

            // Interactive Replay Control Buttons — Row 1: Playback, Speed & Camera
            replay
                .spawn(Node {
                    flex_direction: FlexDirection::Row,
                    column_gap: Val::Px(6.0),
                    row_gap: Val::Px(6.0),
                    flex_wrap: FlexWrap::Wrap,
                    ..default()
                })
                .with_children(|btns| {
                    spawn_replay_button(
                        btns,
                        &font,
                        ReplayActionButton::StepPrev,
                        "<- Prev",
                        Some(HudTextSlot::ReplayPrevBtnLabel),
                    );
                    spawn_replay_button(
                        btns,
                        &font,
                        ReplayActionButton::TogglePlay,
                        "Play / Pause (Space)",
                        Some(HudTextSlot::ReplayPlayBtnLabel),
                    );
                    spawn_replay_button(
                        btns,
                        &font,
                        ReplayActionButton::StepNext,
                        "Next ->",
                        Some(HudTextSlot::ReplayNextBtnLabel),
                    );
                    spawn_replay_button(
                        btns,
                        &font,
                        ReplayActionButton::SpeedDown,
                        "Slow (-)",
                        Some(HudTextSlot::ReplaySpeedDownBtnLabel),
                    );
                    spawn_replay_button(
                        btns,
                        &font,
                        ReplayActionButton::SpeedUp,
                        "Fast (+)",
                        Some(HudTextSlot::ReplaySpeedUpBtnLabel),
                    );
                    spawn_replay_button(
                        btns,
                        &font,
                        ReplayActionButton::ToggleCamera,
                        "3D Cam (C)",
                        Some(HudTextSlot::ReplayCamBtnLabel),
                    );
                    spawn_replay_button(
                        btns,
                        &font,
                        ReplayActionButton::ResetFreeCamera,
                        "Cam Reset (V)",
                        Some(HudTextSlot::ReplayResetCamBtnLabel),
                    );
                });

            // Interactive Replay Control Buttons — Row 2: Segment A-B Range & Session Actions
            replay
                .spawn(Node {
                    flex_direction: FlexDirection::Row,
                    column_gap: Val::Px(6.0),
                    row_gap: Val::Px(6.0),
                    flex_wrap: FlexWrap::Wrap,
                    ..default()
                })
                .with_children(|btns| {
                    spawn_replay_button(
                        btns,
                        &font,
                        ReplayActionButton::SetSegmentStart,
                        "Set A ([)",
                        Some(HudTextSlot::ReplaySetStartBtnLabel),
                    );
                    spawn_replay_button(
                        btns,
                        &font,
                        ReplayActionButton::SetSegmentEnd,
                        "Set B (])",
                        Some(HudTextSlot::ReplaySetEndBtnLabel),
                    );
                    spawn_replay_button(
                        btns,
                        &font,
                        ReplayActionButton::ClearSegment,
                        "Clear (\\)",
                        Some(HudTextSlot::ReplayClearRangeBtnLabel),
                    );
                    spawn_replay_button(
                        btns,
                        &font,
                        ReplayActionButton::ToggleLoop,
                        "Loop (B)",
                        Some(HudTextSlot::ReplayLoopBtnLabel),
                    );
                    spawn_replay_button(
                        btns,
                        &font,
                        ReplayActionButton::Restart,
                        "Restart (R)",
                        Some(HudTextSlot::ReplayRestartBtnLabel),
                    );
                    spawn_replay_button(
                        btns,
                        &font,
                        ReplayActionButton::ReturnToTitle,
                        "Title (T)",
                        Some(HudTextSlot::ReplayTitleBtnLabel),
                    );
                    spawn_replay_button(
                        btns,
                        &font,
                        ReplayActionButton::QuitGame,
                        "Quit (Q)",
                        Some(HudTextSlot::ReplayQuitBtnLabel),
                    );
                });

            replay.spawn((
                HudTextSlot::ReplayControlsHint,
                Text::new(""),
                TextFont {
                    font: font.clone(),
                    font_size: 11.2,
                    ..default()
                },
                TextColor(Color::srgb(0.64, 0.78, 0.90)),
            ));
        });

    // Centered Title Screen Overlay (visible when AppPhase::Title)
    commands
        .spawn((
            HudBoxSlot::TitlePanel,
            Node {
                position_type: PositionType::Absolute,
                left: Val::Percent(50.0),
                top: Val::Percent(50.0),
                width: Val::Px(500.0),
                margin: UiRect {
                    left: Val::Px(-250.0),
                    top: Val::Px(-265.0),
                    ..default()
                },
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::Center,
                padding: UiRect::all(Val::Px(22.0)),
                row_gap: Val::Px(11.0),
                border: UiRect::all(Val::Px(2.0)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.05, 0.08, 0.14, 0.90)),
            BorderColor(Color::srgba(0.35, 0.72, 0.96, 0.90)),
            BorderRadius::all(Val::Px(12.0)),
            ZIndex(20),
            Visibility::Hidden,
        ))
        .with_children(|title| {
            title.spawn((
                Text::new("KRAV MAGA SIM"),
                TextFont {
                    font: font.clone(),
                    font_size: 28.0,
                    ..default()
                },
                TextColor(Color::srgb(0.96, 0.98, 1.0)),
            ));

            title.spawn((
                HudTextSlot::TitleSubtitle,
                Text::new("1:N Tactical Krav Maga Simulation"),
                TextFont {
                    font: font.clone(),
                    font_size: 13.5,
                    ..default()
                },
                TextColor(Color::srgb(0.66, 0.82, 0.96)),
            ));

            title.spawn((
                HudTextSlot::TitlePresetHint,
                Text::new("Select Opponents (1 / 2 / 3)"),
                TextFont {
                    font: font.clone(),
                    font_size: 13.5,
                    ..default()
                },
                TextColor(Color::srgb(0.90, 0.94, 0.98)),
            ));

            title
                .spawn(Node {
                    flex_direction: FlexDirection::Row,
                    column_gap: Val::Px(10.0),
                    ..default()
                })
                .with_children(|row| {
                    for (count, label) in [(1usize, "1v1"), (2, "1v2"), (3, "1v3")] {
                        row.spawn((
                            Button,
                            TitlePresetButton { count },
                            Node {
                                width: Val::Px(96.0),
                                padding: UiRect::axes(Val::Px(12.0), Val::Px(10.0)),
                                border: UiRect::all(Val::Px(2.0)),
                                justify_content: JustifyContent::Center,
                                align_items: AlignItems::Center,
                                ..default()
                            },
                            BackgroundColor(Color::srgba(0.11, 0.16, 0.24, 0.95)),
                            BorderColor(Color::srgba(0.30, 0.42, 0.56, 0.85)),
                            BorderRadius::all(Val::Px(6.0)),
                        ))
                        .with_children(|b| {
                            b.spawn((
                                Text::new(label),
                                TextFont {
                                    font: font.clone(),
                                    font_size: 15.0,
                                    ..default()
                                },
                                TextColor(Color::WHITE),
                            ));
                        });
                    }
                });

            title.spawn((
                HudTextSlot::TitleTerrainHint,
                Text::new("Select Terrain (4 / 5 / 6)"),
                TextFont {
                    font: font.clone(),
                    font_size: 13.5,
                    ..default()
                },
                TextColor(Color::srgb(0.90, 0.94, 0.98)),
            ));

            title
                .spawn(Node {
                    flex_direction: FlexDirection::Row,
                    column_gap: Val::Px(8.0),
                    ..default()
                })
                .with_children(|row| {
                    for (preset, slot, fallback) in [
                        (
                            TerrainPreset::OpenField,
                            HudTextSlot::TitleTerrainOpenLabel,
                            "Open Field",
                        ),
                        (
                            TerrainPreset::RoomWithDoor,
                            HudTextSlot::TitleTerrainRoomLabel,
                            "Room w/ Door",
                        ),
                        (
                            TerrainPreset::AlleyDeadEnd,
                            HudTextSlot::TitleTerrainAlleyLabel,
                            "Dead-End Alley",
                        ),
                    ] {
                        row.spawn((
                            Button,
                            TitleTerrainButton { preset },
                            Node {
                                width: Val::Px(142.0),
                                padding: UiRect::axes(Val::Px(8.0), Val::Px(9.0)),
                                border: UiRect::all(Val::Px(2.0)),
                                justify_content: JustifyContent::Center,
                                align_items: AlignItems::Center,
                                ..default()
                            },
                            BackgroundColor(Color::srgba(0.11, 0.16, 0.24, 0.95)),
                            BorderColor(Color::srgba(0.30, 0.42, 0.56, 0.85)),
                            BorderRadius::all(Val::Px(6.0)),
                        ))
                        .with_children(|b| {
                            b.spawn((
                                slot,
                                Text::new(fallback),
                                TextFont {
                                    font: font.clone(),
                                    font_size: 13.0,
                                    ..default()
                                },
                                TextColor(Color::WHITE),
                            ));
                        });
                    }
                });

            title.spawn((
                HudTextSlot::TitleTerrainObjective,
                Text::new(""),
                TextFont {
                    font: font.clone(),
                    font_size: 12.0,
                    ..default()
                },
                TextColor(Color::srgb(0.62, 0.88, 0.78)),
            ));

            title
                .spawn((
                    Button,
                    TitleActionButton::StartCombat,
                    Node {
                        width: Val::Px(308.0),
                        padding: UiRect::axes(Val::Px(16.0), Val::Px(11.0)),
                        border: UiRect::all(Val::Px(2.0)),
                        justify_content: JustifyContent::Center,
                        align_items: AlignItems::Center,
                        ..default()
                    },
                    BackgroundColor(Color::srgba(0.14, 0.46, 0.28, 0.96)),
                    BorderColor(Color::srgb(0.32, 0.88, 0.56)),
                    BorderRadius::all(Val::Px(7.0)),
                ))
                .with_children(|b| {
                    b.spawn((
                        HudTextSlot::TitleStartBtnLabel,
                        Text::new("Start Combat (Enter)"),
                        TextFont {
                            font: font.clone(),
                            font_size: 15.5,
                            ..default()
                        },
                        TextColor(Color::WHITE),
                    ));
                });

            title
                .spawn(Node {
                    flex_direction: FlexDirection::Row,
                    column_gap: Val::Px(10.0),
                    ..default()
                })
                .with_children(|row| {
                    row.spawn((
                        Button,
                        TitleActionButton::ToggleLocale,
                        Node {
                            width: Val::Px(149.0),
                            padding: UiRect::axes(Val::Px(10.0), Val::Px(8.0)),
                            border: UiRect::all(Val::Px(1.5)),
                            justify_content: JustifyContent::Center,
                            align_items: AlignItems::Center,
                            ..default()
                        },
                        BackgroundColor(Color::srgba(0.12, 0.18, 0.28, 0.94)),
                        BorderColor(Color::srgba(0.34, 0.48, 0.64, 0.85)),
                        BorderRadius::all(Val::Px(6.0)),
                    ))
                    .with_children(|b| {
                        b.spawn((
                            HudTextSlot::TitleLocaleBtnLabel,
                            Text::new("Language (Tab)"),
                            TextFont {
                                font: font.clone(),
                                font_size: 13.0,
                                ..default()
                            },
                            TextColor(Color::srgb(0.90, 0.94, 0.98)),
                        ));
                    });

                    row.spawn((
                        Button,
                        TitleActionButton::QuitGame,
                        Node {
                            width: Val::Px(149.0),
                            padding: UiRect::axes(Val::Px(10.0), Val::Px(8.0)),
                            border: UiRect::all(Val::Px(1.5)),
                            justify_content: JustifyContent::Center,
                            align_items: AlignItems::Center,
                            ..default()
                        },
                        BackgroundColor(Color::srgba(0.34, 0.12, 0.15, 0.94)),
                        BorderColor(Color::srgba(0.82, 0.32, 0.36, 0.88)),
                        BorderRadius::all(Val::Px(6.0)),
                    ))
                    .with_children(|b| {
                        b.spawn((
                            HudTextSlot::TitleQuitBtnLabel,
                            Text::new("Quit (Esc)"),
                            TextFont {
                                font: font.clone(),
                                font_size: 13.0,
                                ..default()
                            },
                            TextColor(Color::srgb(0.98, 0.88, 0.90)),
                        ));
                    });
                });

            title.spawn((
                HudTextSlot::TitleControlsHint,
                Text::new(""),
                TextFont {
                    font: font.clone(),
                    font_size: 11.5,
                    ..default()
                },
                TextColor(Color::srgb(0.64, 0.74, 0.86)),
            ));
        });
}

fn spawn_replay_button(
    parent: &mut ChildBuilder,
    font: &Handle<Font>,
    action: ReplayActionButton,
    initial_label: &str,
    dynamic_slot: Option<HudTextSlot>,
) {
    parent
        .spawn((
            Button,
            action,
            Node {
                padding: UiRect::axes(Val::Px(11.0), Val::Px(6.0)),
                border: UiRect::all(Val::Px(1.5)),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            BackgroundColor(Color::srgba(0.14, 0.24, 0.36, 0.95)),
            BorderColor(Color::srgba(0.38, 0.64, 0.88, 0.85)),
            BorderRadius::all(Val::Px(5.0)),
        ))
        .with_children(|b| {
            let mut entity = b.spawn((
                Text::new(initial_label),
                TextFont {
                    font: font.clone(),
                    font_size: 12.6,
                    ..default()
                },
                TextColor(Color::WHITE),
            ));
            if let Some(slot) = dynamic_slot {
                entity.insert(slot);
            }
        });
}

/// Handles keyboard shortcuts, mouse-wheel scrolling, and 3D replay free-camera controls.
#[allow(clippy::too_many_arguments)]
pub fn handle_keyboard_and_scroll_input(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    mut mouse_motion: EventReader<MouseMotion>,
    mut mouse_wheel: EventReader<MouseWheel>,
    mut client: ResMut<ClientState>,
    ui_font: Option<Res<UiFontHandle>>,
    mut app_exit: EventWriter<AppExit>,
    mut scroll_q: Query<&mut ScrollPosition, With<CommandScrollContainer>>,
    cam_q: Query<&Transform, With<MainSceneCamera>>,
) {
    if keys.just_pressed(KeyCode::Tab) || keys.just_pressed(KeyCode::KeyL) {
        let can_ko = ui_font.as_ref().map(|f| f.supports_korean).unwrap_or(false);
        if can_ko {
            client.locale = client.locale.toggle();
        } else {
            client.locale = UiLocale::En;
        }
    }

    if client.is_title_phase() {
        for (key, preset_count) in [
            (KeyCode::Digit1, 1),
            (KeyCode::F1, 1),
            (KeyCode::Digit2, 2),
            (KeyCode::F2, 2),
            (KeyCode::Digit3, 3),
            (KeyCode::F3, 3),
        ] {
            if keys.just_pressed(key) {
                client.select_title_preset(preset_count);
                return;
            }
        }
        for (key, terrain) in [
            (KeyCode::Digit4, TerrainPreset::OpenField),
            (KeyCode::F4, TerrainPreset::OpenField),
            (KeyCode::Digit5, TerrainPreset::RoomWithDoor),
            (KeyCode::F5, TerrainPreset::RoomWithDoor),
            (KeyCode::Digit6, TerrainPreset::AlleyDeadEnd),
            (KeyCode::F6, TerrainPreset::AlleyDeadEnd),
        ] {
            if keys.just_pressed(key) {
                client.select_title_terrain(terrain);
                return;
            }
        }
        if keys.just_pressed(KeyCode::ArrowUp) {
            client.cycle_terrain_preset_prev();
            return;
        }
        if keys.just_pressed(KeyCode::ArrowDown) || keys.just_pressed(KeyCode::KeyT) {
            client.cycle_terrain_preset();
            return;
        }
        if keys.just_pressed(KeyCode::ArrowLeft) {
            let next = if client.enemy_count_preset <= 1 {
                3
            } else {
                client.enemy_count_preset - 1
            };
            client.select_title_preset(next);
            return;
        }
        if keys.just_pressed(KeyCode::ArrowRight) {
            let next = if client.enemy_count_preset >= 3 {
                1
            } else {
                client.enemy_count_preset + 1
            };
            client.select_title_preset(next);
            return;
        }
        if keys.just_pressed(KeyCode::Enter)
            || keys.just_pressed(KeyCode::NumpadEnter)
            || keys.just_pressed(KeyCode::Space)
        {
            client.start_combat_from_title();
            if let Ok(mut sp) = scroll_q.get_single_mut() {
                sp.offset_y = 0.0;
            }
            return;
        }
        if keys.just_pressed(KeyCode::Escape) || keys.just_pressed(KeyCode::KeyQ) {
            app_exit.send(AppExit::Success);
        }
        return;
    }

    // Playing phase global controls: Title (Esc), Restart (R), Opponent preset (F1/F2/F3), Camera (C)
    if keys.just_pressed(KeyCode::Escape) {
        client.return_to_title();
        if let Ok(mut sp) = scroll_q.get_single_mut() {
            sp.offset_y = 0.0;
        }
        return;
    }

    if keys.just_pressed(KeyCode::KeyR) {
        client.restart_default_scenario();
        if let Ok(mut sp) = scroll_q.get_single_mut() {
            sp.offset_y = 0.0;
        }
        return;
    }

    for (key, preset_count) in [(KeyCode::F1, 1), (KeyCode::F2, 2), (KeyCode::F3, 3)] {
        if keys.just_pressed(key) {
            client.restart_with_preset(preset_count);
            if let Ok(mut sp) = scroll_q.get_single_mut() {
                sp.offset_y = 0.0;
            }
            return;
        }
    }

    for (key, terrain) in [
        (KeyCode::F4, TerrainPreset::OpenField),
        (KeyCode::F5, TerrainPreset::RoomWithDoor),
        (KeyCode::F6, TerrainPreset::AlleyDeadEnd),
    ] {
        if keys.just_pressed(key) {
            client.restart_with_terrain(terrain);
            if let Ok(mut sp) = scroll_q.get_single_mut() {
                sp.offset_y = 0.0;
            }
            return;
        }
    }

    if keys.just_pressed(KeyCode::KeyC) {
        if client.is_replay_mode() {
            let next_mode = client.replay.camera_mode.toggle();
            if next_mode == ReplayCameraMode::Free {
                if let Ok(cam_tf) = cam_q.get_single() {
                    client.replay.free_camera.set_from_transform(*cam_tf);
                }
            }
            client.replay.camera_mode = next_mode;
        } else {
            client.live_camera = client.live_camera.toggle();
        }
        client.snap_visuals = true;
    }

    // Collect mouse wheel & motion deltas once per frame
    let mut wheel_delta_px = 0.0_f32;
    let mut wheel_lines = 0.0_f32;
    for ev in mouse_wheel.read() {
        match ev.unit {
            MouseScrollUnit::Line => {
                wheel_delta_px += ev.y * COMMAND_ROW_STRIDE_PX;
                wheel_lines += ev.y;
            }
            MouseScrollUnit::Pixel => {
                wheel_delta_px += ev.y;
                wheel_lines += ev.y / COMMAND_ROW_STRIDE_PX;
            }
        }
    }
    let mut mouse_delta = Vec2::ZERO;
    for ev in mouse_motion.read() {
        mouse_delta += ev.delta;
    }

    if !client.is_replay_mode() && wheel_delta_px.abs() > f32::EPSILON {
        if let Ok(mut sp) = scroll_q.get_single_mut() {
            let max_scroll = ((client.world.available_commands().len() as f32)
                * COMMAND_ROW_STRIDE_PX
                - COMMAND_VIEWPORT_HEIGHT_PX
                + 24.0)
                .max(0.0);
            sp.offset_y = (sp.offset_y - wheel_delta_px).clamp(0.0, max_scroll);
        }
    }

    if client.is_replay_mode() {
        let total = client.world.replay.frames().len();
        if keys.just_pressed(KeyCode::ArrowLeft) {
            client.replay.step_prev(total);
            client.snap_visuals = true;
        }
        if keys.just_pressed(KeyCode::ArrowRight) {
            client.replay.step_next(total);
            client.snap_visuals = true;
        }
        if keys.just_pressed(KeyCode::Space) {
            client.replay.toggle_autoplay(total);
        }

        // Slow-motion / playback speed controls (- / , slower, = / . faster)
        if keys.just_pressed(KeyCode::Minus)
            || keys.just_pressed(KeyCode::NumpadSubtract)
            || keys.just_pressed(KeyCode::Comma)
        {
            client.replay.decrease_speed();
        }
        if keys.just_pressed(KeyCode::Equal)
            || keys.just_pressed(KeyCode::NumpadAdd)
            || keys.just_pressed(KeyCode::Period)
        {
            client.replay.increase_speed();
        }

        // Replay A-B segment controls ([ / I: start, ] / O: end, \ / 0: clear, B: loop)
        if keys.just_pressed(KeyCode::BracketLeft) || keys.just_pressed(KeyCode::KeyI) {
            client.replay.set_segment_start(total);
        }
        if keys.just_pressed(KeyCode::BracketRight) || keys.just_pressed(KeyCode::KeyO) {
            client.replay.set_segment_end(total);
        }
        if keys.just_pressed(KeyCode::Backslash) || keys.just_pressed(KeyCode::Digit0) {
            client.replay.clear_segment();
        }
        if keys.just_pressed(KeyCode::KeyB) {
            client.replay.toggle_loop();
        }

        // Free camera reset (V / Home)
        if keys.just_pressed(KeyCode::KeyV) || keys.just_pressed(KeyCode::Home) {
            let focus = client
                .active_replay_frame()
                .map(|f| f.player_pos)
                .unwrap_or(client.world.player.pos);
            client.replay.free_camera.look_at_focus(focus);
            client.replay.camera_mode = ReplayCameraMode::Free;
        }

        // Free camera WASD + E/F (or PageUp/PageDown) movement, right/middle drag, wheel zoom
        let mut move_fwd = 0.0_f32;
        let mut move_right = 0.0_f32;
        let mut move_up = 0.0_f32;
        if keys.pressed(KeyCode::KeyW) {
            move_fwd += 1.0;
        }
        if keys.pressed(KeyCode::KeyS) {
            move_fwd -= 1.0;
        }
        if keys.pressed(KeyCode::KeyD) {
            move_right += 1.0;
        }
        if keys.pressed(KeyCode::KeyA) {
            move_right -= 1.0;
        }
        if keys.pressed(KeyCode::KeyE) || keys.pressed(KeyCode::PageUp) {
            move_up += 1.0;
        }
        if keys.pressed(KeyCode::KeyF) || keys.pressed(KeyCode::PageDown) {
            move_up -= 1.0;
        }

        let has_key_move =
            move_fwd.abs() > 0.0 || move_right.abs() > 0.0 || move_up.abs() > 0.0;
        let right_drag =
            mouse_buttons.pressed(MouseButton::Right) && mouse_delta.length_squared() > 0.0;
        let middle_drag =
            mouse_buttons.pressed(MouseButton::Middle) && mouse_delta.length_squared() > 0.0;
        let has_wheel_zoom = wheel_lines.abs() > f32::EPSILON;

        if has_key_move || right_drag || middle_drag || has_wheel_zoom {
            if client.replay.camera_mode != ReplayCameraMode::Free {
                if let Ok(cam_tf) = cam_q.get_single() {
                    client.replay.free_camera.set_from_transform(*cam_tf);
                }
                client.replay.camera_mode = ReplayCameraMode::Free;
            }

            if has_key_move {
                let dt = time.delta_secs().clamp(1.0 / 240.0, 0.1);
                let boost = if keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight)
                {
                    2.2
                } else {
                    1.0
                };
                let step = 5.0 * boost * dt;
                client
                    .replay
                    .free_camera
                    .move_local(move_fwd * step, move_right * step, move_up * step);
            }
            if right_drag {
                client
                    .replay
                    .free_camera
                    .rotate(-mouse_delta.x * 0.005, -mouse_delta.y * 0.005);
            }
            if middle_drag {
                client.replay.free_camera.move_local(
                    0.0,
                    -mouse_delta.x * 0.015,
                    mouse_delta.y * 0.015,
                );
            }
            if has_wheel_zoom {
                client.replay.free_camera.dolly(wheel_lines * 0.65);
            }
        }

        if keys.just_pressed(KeyCode::KeyT) {
            client.return_to_title();
        }
        if keys.just_pressed(KeyCode::KeyQ) {
            app_exit.send(AppExit::Success);
        }
        return;
    }

    // Live combat controls: Space manual pause/resume, ↑ / ↓ selection, Enter / Digit1..9 execution
    if keys.just_pressed(KeyCode::Space) {
        client.toggle_manual_pause();
        return;
    }

    let cmds = client.world.available_commands();
    if cmds.is_empty() {
        return;
    }

    let mut selection_changed = false;

    if keys.just_pressed(KeyCode::ArrowUp) || keys.just_pressed(KeyCode::KeyK) {
        client.selected_idx = client.selected_idx.saturating_sub(1);
        selection_changed = true;
    }
    if keys.just_pressed(KeyCode::ArrowDown) || keys.just_pressed(KeyCode::KeyJ) {
        client.selected_idx = (client.selected_idx + 1).min(cmds.len() - 1);
        selection_changed = true;
    }

    if selection_changed {
        if let Ok(mut sp) = scroll_q.get_single_mut() {
            let item_top = (client.selected_idx as f32) * COMMAND_ROW_STRIDE_PX;
            let item_bottom = item_top + COMMAND_ROW_STRIDE_PX;
            if item_top < sp.offset_y {
                sp.offset_y = item_top;
            } else if item_bottom > sp.offset_y + COMMAND_VIEWPORT_HEIGHT_PX - 16.0 {
                sp.offset_y = (item_bottom - COMMAND_VIEWPORT_HEIGHT_PX + 16.0).max(0.0);
            }
        }
    }

    let quick_keys = [
        KeyCode::Digit1,
        KeyCode::Digit2,
        KeyCode::Digit3,
        KeyCode::Digit4,
        KeyCode::Digit5,
        KeyCode::Digit6,
        KeyCode::Digit7,
        KeyCode::Digit8,
        KeyCode::Digit9,
    ];
    for (idx, code) in quick_keys.into_iter().enumerate() {
        if keys.just_pressed(code) && idx < cmds.len() {
            client.selected_idx = idx;
            client.execute_selected_command();
            if let Ok(mut sp) = scroll_q.get_single_mut() {
                sp.offset_y = 0.0;
            }
            return;
        }
    }

    if keys.just_pressed(KeyCode::Enter) || keys.just_pressed(KeyCode::NumpadEnter) {
        client.execute_selected_command();
        if let Ok(mut sp) = scroll_q.get_single_mut() {
            sp.offset_y = 0.0;
        }
    }
}

/// Handles mouse hover & click execution on Title, command rows, preset buttons, and replay control buttons.
#[allow(clippy::too_many_arguments)]
pub fn handle_hud_button_interactions(
    mut client: ResMut<ClientState>,
    ui_font: Option<Res<UiFontHandle>>,
    mut app_exit: EventWriter<AppExit>,
    title_presets: Query<(&Interaction, &TitlePresetButton), Changed<Interaction>>,
    title_terrains: Query<(&Interaction, &TitleTerrainButton), Changed<Interaction>>,
    title_actions: Query<(&Interaction, &TitleActionButton), Changed<Interaction>>,
    cmd_buttons: Query<(&Interaction, &CommandButtonItem), Changed<Interaction>>,
    preset_buttons: Query<(&Interaction, &PresetButtonItem), Changed<Interaction>>,
    terrain_buttons: Query<(&Interaction, &TerrainButtonItem), Changed<Interaction>>,
    replay_buttons: Query<(&Interaction, &ReplayActionButton), Changed<Interaction>>,
    mut scroll_q: Query<&mut ScrollPosition, With<CommandScrollContainer>>,
    cam_q: Query<&Transform, With<MainSceneCamera>>,
) {
    for (interaction, preset) in &title_presets {
        if *interaction == Interaction::Pressed {
            client.select_title_preset(preset.count);
            return;
        }
    }

    for (interaction, terrain) in &title_terrains {
        if *interaction == Interaction::Pressed {
            client.select_title_terrain(terrain.preset);
            return;
        }
    }

    for (interaction, action) in &title_actions {
        if *interaction == Interaction::Pressed {
            match *action {
                TitleActionButton::StartCombat => {
                    client.start_combat_from_title();
                    if let Ok(mut sp) = scroll_q.get_single_mut() {
                        sp.offset_y = 0.0;
                    }
                }
                TitleActionButton::ToggleLocale => {
                    let can_ko = ui_font.as_ref().map(|f| f.supports_korean).unwrap_or(false);
                    if can_ko {
                        client.locale = client.locale.toggle();
                    } else {
                        client.locale = UiLocale::En;
                    }
                }
                TitleActionButton::QuitGame => {
                    app_exit.send(AppExit::Success);
                }
            }
            return;
        }
    }

    if client.is_title_phase() {
        return;
    }
    for (interaction, preset) in &preset_buttons {
        if *interaction == Interaction::Pressed {
            client.restart_with_preset(preset.count);
            if let Ok(mut sp) = scroll_q.get_single_mut() {
                sp.offset_y = 0.0;
            }
            return;
        }
    }

    for (interaction, terrain) in &terrain_buttons {
        if *interaction == Interaction::Pressed {
            client.restart_with_terrain(terrain.preset);
            if let Ok(mut sp) = scroll_q.get_single_mut() {
                sp.offset_y = 0.0;
            }
            return;
        }
    }

    for (interaction, item) in &cmd_buttons {
        match *interaction {
            Interaction::Hovered => {
                let len = client.world.available_commands().len();
                if item.index < len {
                    client.selected_idx = item.index;
                }
            }
            Interaction::Pressed => {
                let cmds = client.world.available_commands();
                if item.index < cmds.len() {
                    client.selected_idx = item.index;
                    client.execute_selected_command();
                    if let Ok(mut sp) = scroll_q.get_single_mut() {
                        sp.offset_y = 0.0;
                    }
                    return;
                }
            }
            Interaction::None => {}
        }
    }

    for (interaction, action) in &replay_buttons {
        if *interaction == Interaction::Pressed {
            let total = client.world.replay.frames().len();
            match *action {
                ReplayActionButton::StepPrev => {
                    client.replay.step_prev(total);
                    client.snap_visuals = true;
                }
                ReplayActionButton::TogglePlay => {
                    client.replay.toggle_autoplay(total);
                }
                ReplayActionButton::StepNext => {
                    client.replay.step_next(total);
                    client.snap_visuals = true;
                }
                ReplayActionButton::SpeedDown => {
                    client.replay.decrease_speed();
                }
                ReplayActionButton::SpeedUp => {
                    client.replay.increase_speed();
                }
                ReplayActionButton::SetSegmentStart => {
                    client.replay.set_segment_start(total);
                }
                ReplayActionButton::SetSegmentEnd => {
                    client.replay.set_segment_end(total);
                }
                ReplayActionButton::ClearSegment => {
                    client.replay.clear_segment();
                }
                ReplayActionButton::ToggleLoop => {
                    client.replay.toggle_loop();
                }
                ReplayActionButton::ToggleCamera => {
                    let next_mode = client.replay.camera_mode.toggle();
                    if next_mode == ReplayCameraMode::Free {
                        if let Ok(cam_tf) = cam_q.get_single() {
                            client.replay.free_camera.set_from_transform(*cam_tf);
                        }
                    }
                    client.replay.camera_mode = next_mode;
                    client.snap_visuals = true;
                }
                ReplayActionButton::ResetFreeCamera => {
                    let focus = client
                        .active_replay_frame()
                        .map(|f| f.player_pos)
                        .unwrap_or(client.world.player.pos);
                    client.replay.free_camera.look_at_focus(focus);
                    client.replay.camera_mode = ReplayCameraMode::Free;
                    client.snap_visuals = true;
                }
                ReplayActionButton::Restart => {
                    client.restart_default_scenario();
                }
                ReplayActionButton::ReturnToTitle => {
                    client.return_to_title();
                }
                ReplayActionButton::QuitGame => {
                    app_exit.send(AppExit::Success);
                }
            }
        }
    }
}

/// Rebuilds the scrollable command button children when the available command set changes,
/// and updates selection/hover visual highlights on every frame.
pub fn sync_command_menu_buttons(
    mut commands: Commands,
    client: Res<ClientState>,
    ui_font: Res<UiFontHandle>,
    mut cache: ResMut<CommandMenuCache>,
    container_q: Query<Entity, With<CommandScrollContainer>>,
    mut button_q: Query<
        (&CommandButtonItem, &Interaction, &mut BackgroundColor, &mut BorderColor),
        With<Button>,
    >,
) {
    let Ok(container) = container_q.get_single() else {
        return;
    };

    let available = if client.is_replay_mode() {
        Vec::new()
    } else {
        client.world.available_commands()
    };

    let needs_rebuild = cache.commands != available
        || cache.locale != Some(client.locale)
        || cache.in_replay != Some(client.is_replay_mode());

    if needs_rebuild {
        cache.commands = available.clone();
        cache.locale = Some(client.locale);
        cache.in_replay = Some(client.is_replay_mode());

        commands.entity(container).despawn_descendants();
        commands.entity(container).with_children(|list| {
            if client.is_replay_mode() {
                let msg = match client.locale {
                    UiLocale::Ko => {
                        "전투 종료 — 우측 하단 3D 리플레이 컨트롤러\n(←/→ 스텝, Space 자동 재생, C 시점, R 재시작)"
                    }
                    UiLocale::En => {
                        "Combat Ended — Use 3D Replay Controls\n(<-/-> Step, Space Auto-Play, C Cam, R Restart)"
                    }
                };
                list.spawn((
                    Text::new(msg),
                    TextFont {
                        font: ui_font.font.clone(),
                        font_size: 13.0,
                        ..default()
                    },
                    TextColor(Color::srgb(0.68, 0.86, 0.98)),
                ));
            } else if available.is_empty() {
                let msg = match client.locale {
                    UiLocale::Ko => "현재 입력 가능한 명령 없음 — 실시간 진행 중...",
                    UiLocale::En => "No commands available — advancing in real time...",
                };
                list.spawn((
                    Text::new(msg),
                    TextFont {
                        font: ui_font.font.clone(),
                        font_size: 13.0,
                        ..default()
                    },
                    TextColor(Color::srgb(0.68, 0.86, 0.98)),
                ));
            } else {
                for (idx, cmd) in available.iter().enumerate() {
                    let shortcut = if idx < 9 {
                        format!("[{}] ", idx + 1)
                    } else {
                        "    ".to_string()
                    };
                    let label = format!(
                        "{shortcut}{}",
                        format_command_with_chance(&client.world, cmd, client.locale)
                    );
                    let is_escape = matches!(cmd, PlayerCommand::Escape);
                    let is_move_exit = matches!(cmd, PlayerCommand::MoveTowardExit { .. });
                    let is_disarm = matches!(cmd, PlayerCommand::Disarm { .. });
                    list.spawn((
                        Button,
                        CommandButtonItem { index: idx },
                        Node {
                            width: Val::Percent(100.0),
                            min_height: Val::Px(33.0),
                            padding: UiRect::axes(Val::Px(9.0), Val::Px(6.0)),
                            border: UiRect::all(Val::Px(1.5)),
                            align_items: AlignItems::Center,
                            ..default()
                        },
                        BackgroundColor(Color::srgba(0.10, 0.15, 0.22, 0.90)),
                        BorderColor(Color::srgba(0.24, 0.34, 0.46, 0.75)),
                        BorderRadius::all(Val::Px(5.0)),
                    ))
                    .with_children(|btn| {
                        btn.spawn((
                            Text::new(label),
                            TextFont {
                                font: ui_font.font.clone(),
                                font_size: 13.0,
                                ..default()
                            },
                            TextColor(if is_escape {
                                Color::srgb(0.45, 1.0, 0.68)
                            } else if is_move_exit {
                                Color::srgb(0.38, 0.96, 0.88)
                            } else if is_disarm {
                                Color::srgb(1.0, 0.78, 0.32)
                            } else {
                                Color::srgb(0.92, 0.95, 0.99)
                            }),
                        ));
                    });
                }
            }
        });
        return;
    }

    for (item, interaction, mut bg, mut border) in &mut button_q {
        let is_selected = item.index == client.selected_idx;
        match (*interaction, is_selected) {
            (Interaction::Pressed, _) => {
                *bg = BackgroundColor(Color::srgba(0.28, 0.56, 0.86, 0.98));
                *border = BorderColor(Color::srgb(0.85, 0.96, 1.0));
            }
            (_, true) => {
                *bg = BackgroundColor(Color::srgba(0.20, 0.38, 0.60, 0.96));
                *border = BorderColor(Color::srgb(0.98, 0.82, 0.24));
            }
            (Interaction::Hovered, false) => {
                *bg = BackgroundColor(Color::srgba(0.15, 0.24, 0.36, 0.94));
                *border = BorderColor(Color::srgba(0.48, 0.68, 0.90, 0.9));
            }
            (Interaction::None, false) => {
                *bg = BackgroundColor(Color::srgba(0.09, 0.13, 0.20, 0.88));
                *border = BorderColor(Color::srgba(0.22, 0.32, 0.44, 0.70));
            }
        }
    }
}

/// Synchronizes all HUD text labels, title overlay, preset buttons, warning badges, health/anomaly badges, and 3D replay panels.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn sync_hud_panels(
    client: Res<ClientState>,
    mut texts: Query<(&HudTextSlot, &mut Text, &mut TextColor)>,
    mut gameplay_panels: Query<
        &mut Visibility,
        (With<GameplayHudPanel>, Without<HudBoxSlot>),
    >,
    mut boxes: Query<
        (&HudBoxSlot, &mut BackgroundColor, &mut BorderColor, &mut Visibility),
        Without<GameplayHudPanel>,
    >,
    mut btn_styles: ParamSet<(
        Query<
            (&PresetButtonItem, &Interaction, &mut BackgroundColor, &mut BorderColor),
            (With<Button>, Without<HudBoxSlot>),
        >,
        Query<
            (&TitlePresetButton, &Interaction, &mut BackgroundColor, &mut BorderColor),
            (With<Button>, Without<HudBoxSlot>),
        >,
        Query<
            (&TerrainButtonItem, &Interaction, &mut BackgroundColor, &mut BorderColor),
            (With<Button>, Without<HudBoxSlot>),
        >,
        Query<
            (&TitleTerrainButton, &Interaction, &mut BackgroundColor, &mut BorderColor),
            (With<Button>, Without<HudBoxSlot>),
        >,
    )>,
) {
    let locale = client.locale;
    let snap = HudSnapshot::from_world(&client.world, locale);
    let in_title = client.is_title_phase();
    let in_replay = client.is_replay_mode();

    let desired_panel_vis = if in_title {
        Visibility::Hidden
    } else {
        Visibility::Visible
    };
    for mut panel_vis in &mut gameplay_panels {
        panel_vis.set_if_neq(desired_panel_vis);
    }

    for (preset, interaction, mut bg, mut border) in &mut btn_styles.p1() {
        let is_active = preset.count == client.enemy_count_preset;
        let (next_bg, next_border) = match (*interaction, is_active) {
            (Interaction::Pressed, _) => (
                BackgroundColor(Color::srgba(0.28, 0.56, 0.86, 0.98)),
                BorderColor(Color::srgb(0.85, 0.96, 1.0)),
            ),
            (_, true) => (
                BackgroundColor(Color::srgba(0.18, 0.42, 0.70, 0.98)),
                BorderColor(Color::srgb(0.98, 0.78, 0.24)),
            ),
            (Interaction::Hovered, false) => (
                BackgroundColor(Color::srgba(0.16, 0.24, 0.36, 0.95)),
                BorderColor(Color::srgb(0.54, 0.74, 0.94)),
            ),
            (Interaction::None, false) => (
                BackgroundColor(Color::srgba(0.11, 0.16, 0.24, 0.95)),
                BorderColor(Color::srgba(0.30, 0.42, 0.56, 0.85)),
            ),
        };
        bg.set_if_neq(next_bg);
        border.set_if_neq(next_border);
    }

    // Highlight active opponent-count preset button
    for (preset, interaction, mut bg, mut border) in &mut btn_styles.p0() {
        let is_active = preset.count == client.enemy_count_preset;
        let (next_bg, next_border) = match (*interaction, is_active) {
            (Interaction::Pressed, _) => (
                BackgroundColor(Color::srgba(0.28, 0.56, 0.86, 0.98)),
                BorderColor(Color::srgb(0.85, 0.96, 1.0)),
            ),
            (_, true) => (
                BackgroundColor(Color::srgba(0.20, 0.42, 0.68, 0.98)),
                BorderColor(Color::srgb(0.98, 0.82, 0.24)),
            ),
            (Interaction::Hovered, false) => (
                BackgroundColor(Color::srgba(0.15, 0.24, 0.36, 0.94)),
                BorderColor(Color::srgba(0.48, 0.68, 0.90, 0.9)),
            ),
            (Interaction::None, false) => (
                BackgroundColor(Color::srgba(0.09, 0.13, 0.20, 0.88)),
                BorderColor(Color::srgba(0.22, 0.32, 0.44, 0.70)),
            ),
        };
        bg.set_if_neq(next_bg);
        border.set_if_neq(next_border);
    }

    // Highlight active in-game terrain preset button
    for (terrain_btn, interaction, mut bg, mut border) in &mut btn_styles.p2() {
        let is_active = terrain_btn.preset == client.terrain_preset;
        let (next_bg, next_border) = match (*interaction, is_active) {
            (Interaction::Pressed, _) => (
                BackgroundColor(Color::srgba(0.22, 0.58, 0.46, 0.98)),
                BorderColor(Color::srgb(0.85, 1.0, 0.92)),
            ),
            (_, true) => (
                BackgroundColor(Color::srgba(0.14, 0.44, 0.36, 0.98)),
                BorderColor(Color::srgb(0.32, 0.94, 0.66)),
            ),
            (Interaction::Hovered, false) => (
                BackgroundColor(Color::srgba(0.14, 0.24, 0.32, 0.94)),
                BorderColor(Color::srgba(0.42, 0.72, 0.78, 0.90)),
            ),
            (Interaction::None, false) => (
                BackgroundColor(Color::srgba(0.09, 0.13, 0.20, 0.88)),
                BorderColor(Color::srgba(0.22, 0.32, 0.44, 0.70)),
            ),
        };
        bg.set_if_neq(next_bg);
        border.set_if_neq(next_border);
    }

    // Highlight active title terrain preset button
    for (terrain_btn, interaction, mut bg, mut border) in &mut btn_styles.p3() {
        let is_active = terrain_btn.preset == client.terrain_preset;
        let (next_bg, next_border) = match (*interaction, is_active) {
            (Interaction::Pressed, _) => (
                BackgroundColor(Color::srgba(0.22, 0.58, 0.46, 0.98)),
                BorderColor(Color::srgb(0.85, 1.0, 0.92)),
            ),
            (_, true) => (
                BackgroundColor(Color::srgba(0.14, 0.44, 0.36, 0.98)),
                BorderColor(Color::srgb(0.32, 0.94, 0.66)),
            ),
            (Interaction::Hovered, false) => (
                BackgroundColor(Color::srgba(0.16, 0.24, 0.36, 0.95)),
                BorderColor(Color::srgb(0.48, 0.78, 0.84)),
            ),
            (Interaction::None, false) => (
                BackgroundColor(Color::srgba(0.11, 0.16, 0.24, 0.95)),
                BorderColor(Color::srgba(0.30, 0.42, 0.56, 0.85)),
            ),
        };
        bg.set_if_neq(next_bg);
        border.set_if_neq(next_border);
    }

    // Update styled badge containers & edge indicators (only mutate on actual change)
    for (slot, mut bg_comp, mut border_comp, mut vis_comp) in &mut boxes {
        let mut next_bg = *bg_comp;
        let mut next_border = *border_comp;
        let mut next_vis = *vis_comp;
        let bg = &mut next_bg;
        let border = &mut next_border;
        let vis = &mut next_vis;
        match *slot {
            HudBoxSlot::EscapeBadge => {
                if snap.outcome == GameOutcome::VictoryEscape {
                    *bg = BackgroundColor(Color::srgba(0.12, 0.56, 0.32, 0.98));
                    *border = BorderColor(Color::srgb(0.55, 1.0, 0.72));
                } else if snap.escape_unlocked {
                    *bg = BackgroundColor(Color::srgba(0.10, 0.46, 0.26, 0.96));
                    *border = BorderColor(Color::srgb(0.32, 0.98, 0.62));
                } else {
                    *bg = BackgroundColor(Color::srgba(0.14, 0.17, 0.23, 0.88));
                    *border = BorderColor(Color::srgba(0.32, 0.38, 0.46, 0.80));
                }
            }
            HudBoxSlot::TerrainExitBox => {
                let (any_discovered, any_blocked, active_attrition) = if in_replay {
                    if let Some(frame) = client.active_replay_frame() {
                        let terrain_owned;
                        let terrain_ref = if frame.terrain_preset == client.world.terrain.preset {
                            &client.world.terrain
                        } else {
                            terrain_owned = TerrainMap::from_preset(frame.terrain_preset);
                            &terrain_owned
                        };
                        let disc = !frame.discovered_exit_ids.is_empty();
                        let blk = frame.discovered_exit_ids.iter().any(|&eid| {
                            terrain_ref
                                .exit_by_id(eid)
                                .and_then(|ex| find_replay_exit_blocking_enemy(frame, ex, terrain_ref))
                                .is_some()
                        });
                        (disc, blk, frame.attrition_level)
                    } else {
                        (false, false, 0)
                    }
                } else {
                    let disc = snap.exits.iter().any(|e| e.discovered);
                    let blk = snap
                        .exits
                        .iter()
                        .any(|e| e.discovered && e.blocker_enemy_id.is_some());
                    (disc, blk, snap.attrition_level)
                };

                if !in_replay && snap.outcome == GameOutcome::VictoryEscape {
                    *bg = BackgroundColor(Color::srgba(0.08, 0.36, 0.22, 0.95));
                    *border = BorderColor(Color::srgb(0.34, 0.98, 0.64));
                } else if any_blocked {
                    *bg = BackgroundColor(Color::srgba(0.36, 0.14, 0.08, 0.94));
                    *border = BorderColor(Color::srgb(1.0, 0.44, 0.20));
                } else if any_discovered {
                    *bg = BackgroundColor(Color::srgba(0.07, 0.26, 0.18, 0.94));
                    *border = BorderColor(Color::srgb(0.24, 0.92, 0.58));
                } else if active_attrition > 0 {
                    *bg = BackgroundColor(Color::srgba(0.30, 0.18, 0.06, 0.92));
                    *border = BorderColor(Color::srgb(0.98, 0.66, 0.20));
                } else {
                    *bg = BackgroundColor(Color::srgba(0.08, 0.12, 0.18, 0.90));
                    *border = BorderColor(Color::srgba(0.26, 0.44, 0.64, 0.80));
                }
            }
            HudBoxSlot::HealthBadge => {
                if snap.is_healthy {
                    *bg = BackgroundColor(Color::srgba(0.08, 0.38, 0.22, 0.95));
                    *border = BorderColor(Color::srgb(0.26, 0.92, 0.56));
                } else {
                    *bg = BackgroundColor(Color::srgba(0.56, 0.10, 0.12, 0.96));
                    *border = BorderColor(Color::srgb(1.0, 0.30, 0.30));
                }
            }
            HudBoxSlot::BlindLeft => {
                style_blind_sector_box(
                    snap.blind_spot.left_enemies,
                    snap.blind_spot.left_urgent_cue,
                    bg,
                    border,
                );
            }
            HudBoxSlot::BlindRear => {
                style_blind_sector_box(
                    snap.blind_spot.rear_enemies,
                    snap.blind_spot.rear_urgent_cue,
                    bg,
                    border,
                );
            }
            HudBoxSlot::BlindRight => {
                style_blind_sector_box(
                    snap.blind_spot.right_enemies,
                    snap.blind_spot.right_urgent_cue,
                    bg,
                    border,
                );
            }
            HudBoxSlot::TitlePanel => {
                *vis = if in_title {
                    Visibility::Visible
                } else {
                    Visibility::Hidden
                };
            }
            HudBoxSlot::ReplayPanel => {
                *vis = if !in_title && in_replay {
                    Visibility::Visible
                } else {
                    Visibility::Hidden
                };
            }
            HudBoxSlot::CommandPanel => {
                if in_replay {
                    *bg = BackgroundColor(Color::srgba(0.03, 0.05, 0.09, 0.86));
                    *border = BorderColor(Color::srgba(0.24, 0.38, 0.54, 0.75));
                } else if client.rts_paused {
                    *bg = BackgroundColor(Color::srgba(0.08, 0.06, 0.03, 0.90));
                    *border = BorderColor(Color::srgb(0.98, 0.78, 0.24));
                } else {
                    *bg = BackgroundColor(Color::srgba(0.03, 0.06, 0.07, 0.86));
                    *border = BorderColor(Color::srgba(0.24, 0.72, 0.50, 0.85));
                }
            }
            HudBoxSlot::Crosshair => {
                *vis = if !in_title && !in_replay && client.live_camera == LiveCameraMode::FirstPerson
                {
                    Visibility::Visible
                } else {
                    Visibility::Hidden
                };
            }
            HudBoxSlot::EdgeWarnLeft => {
                *vis = if !in_title && !in_replay && snap.blind_spot.has_left_warning() {
                    Visibility::Visible
                } else {
                    Visibility::Hidden
                };
            }
            HudBoxSlot::EdgeWarnRight => {
                *vis = if !in_title && !in_replay && snap.blind_spot.has_right_warning() {
                    Visibility::Visible
                } else {
                    Visibility::Hidden
                };
            }
            HudBoxSlot::EdgeWarnRear => {
                *vis = if !in_title && !in_replay && snap.blind_spot.has_rear_warning() {
                    Visibility::Visible
                } else {
                    Visibility::Hidden
                };
            }
        }
        bg_comp.set_if_neq(next_bg);
        border_comp.set_if_neq(next_border);
        vis_comp.set_if_neq(next_vis);
    }

    // Update all text slots (only trigger Bevy Changed<Text> / cosmic_text re-shaping when content changes)
    for (slot, mut text_comp, mut color_comp) in &mut texts {
        let mut next_text = Text::new(text_comp.0.clone());
        let mut next_color = *color_comp;
        let text = &mut next_text;
        let color = &mut next_color;
        match *slot {
            HudTextSlot::LeftTitle => {
                if in_replay {
                    **text = match locale {
                        UiLocale::Ko => "전투 종료 · 3D 리플레이 모드".to_string(),
                        UiLocale::En => "Post-Combat · 3D Replay Mode".to_string(),
                    };
                    *color = TextColor(Color::srgb(0.92, 0.96, 1.0));
                } else {
                    **text = client.format_interrupt_banner();
                    *color = TextColor(if client.rts_paused {
                        Color::srgb(0.98, 0.80, 0.28)
                    } else {
                        Color::srgb(0.36, 0.92, 0.60)
                    });
                }
            }
            HudTextSlot::PlayerStateSummary => {
                let cam_tag = if in_replay {
                    match (locale, client.replay.camera_mode) {
                        (UiLocale::Ko, ReplayCameraMode::ThirdPersonOrbit) => "3D 오빗 카메라",
                        (UiLocale::Ko, ReplayCameraMode::TopDown) => "3D 탑다운 카메라",
                        (UiLocale::Ko, ReplayCameraMode::Free) => "3D 자유 카메라",
                        (UiLocale::En, ReplayCameraMode::ThirdPersonOrbit) => "3D Orbit Cam",
                        (UiLocale::En, ReplayCameraMode::TopDown) => "3D Top-Down Cam",
                        (UiLocale::En, ReplayCameraMode::Free) => "3D Free Cam",
                    }
                } else {
                    match (locale, client.live_camera) {
                        (UiLocale::Ko, LiveCameraMode::FirstPerson) => "1인칭 FPV (±55°)",
                        (UiLocale::Ko, LiveCameraMode::ThirdPerson) => "3인칭 전술 뷰",
                        (UiLocale::En, LiveCameraMode::FirstPerson) => "1st-Person (±55°)",
                        (UiLocale::En, LiveCameraMode::ThirdPerson) => "3rd-Person View",
                    }
                };
                let target_tag = if in_replay {
                    if let Some(frame) = client.active_replay_frame() {
                        match frame.player_target_id {
                            Some(id) => {
                                if let Some(enemy) = frame.enemies.iter().find(|e| e.id == id) {
                                    format!(
                                        "#{id} ({})",
                                        format_enemy_profile(enemy.profile, locale)
                                    )
                                } else {
                                    format!("#{id}")
                                }
                            }
                            None => "-".to_string(),
                        }
                    } else {
                        "-".to_string()
                    }
                } else {
                    match client.world.player.target_id {
                        Some(id) => {
                            if let Some(enemy) = client.world.enemies.iter().find(|e| e.id == id) {
                                format!(
                                    "#{id} ({})",
                                    format_enemy_profile(enemy.profile, locale)
                                )
                            } else {
                                format!("#{id}")
                            }
                        }
                        None => "-".to_string(),
                    }
                };
                let p_state = format_player_state(&client.world.player.state, locale);
                let ps = client.world.player.stats;
                **text = match locale {
                    UiLocale::Ko => format!(
                        "상태: {p_state}  |  근력 {} 피지컬 {} 스태미나 {}\n타겟: {target_tag}  |  시점: {cam_tag}",
                        ps.strength, ps.physical, ps.stamina
                    ),
                    UiLocale::En => format!(
                        "State: {p_state}  |  STR {} PHY {} STM {}\nTarget: {target_tag}  |  Cam: {cam_tag}",
                        ps.strength, ps.physical, ps.stamina
                    ),
                };
            }
            HudTextSlot::PresetRowLabel => {
                **text = match locale {
                    UiLocale::Ko => "상대:".to_string(),
                    UiLocale::En => "Mode:".to_string(),
                };
            }
            HudTextSlot::TerrainRowLabel => {
                **text = match locale {
                    UiLocale::Ko => "지형:".to_string(),
                    UiLocale::En => "Map:".to_string(),
                };
            }
            HudTextSlot::TerrainBtnOpenLabel => {
                **text = format!(
                    "{} (F4)",
                    format_terrain_short(TerrainPreset::OpenField, locale)
                );
            }
            HudTextSlot::TerrainBtnRoomLabel => {
                **text = format!(
                    "{} (F5)",
                    format_terrain_short(TerrainPreset::RoomWithDoor, locale)
                );
            }
            HudTextSlot::TerrainBtnAlleyLabel => {
                **text = format!(
                    "{} (F6)",
                    format_terrain_short(TerrainPreset::AlleyDeadEnd, locale)
                );
            }
            HudTextSlot::VisibleThreatsBody => {
                let mut lines = Vec::new();
                lines.push(match locale {
                    UiLocale::Ko => format!(
                        "시야 내 위협 (IN_FOV ±55°): {}명",
                        snap.visible_enemies.len()
                    ),
                    UiLocale::En => {
                        format!("IN_FOV Threats (±55°): {}", snap.visible_enemies.len())
                    }
                });
                if snap.visible_enemies.is_empty() {
                    lines.push(match locale {
                        UiLocale::Ko => "  전방 시야 내 활성 적 없음 (사각 주의!)".to_string(),
                        UiLocale::En => "  No active enemy in front FOV".to_string(),
                    });
                } else {
                    for e in &snap.visible_enemies {
                        let mark = if e.is_target { "★" } else { "•" };
                        lines.push(format!(
                            "{mark} #{} {} [{}] | {:.2}m ({:+.0}°) | HP {} | {}",
                            e.id,
                            e.name,
                            format_enemy_profile(e.profile, locale),
                            e.distance_m,
                            e.bearing_deg,
                            e.hp,
                            format_enemy_state(&e.state, locale),
                        ));
                    }
                }
                **text = lines.join("\n");
            }
            HudTextSlot::FooterLegend => {
                **text = match locale {
                    UiLocale::Ko => {
                        "Space: 일시정지/재개 | ↑/↓·휠: 선택 | Enter·클릭·1-9: 실행 | F1-F3: 인원 | F4-F6: 지형 | C: 카메라 | R: 재시작 | Tab: 한/영"
                            .to_string()
                    }
                    UiLocale::En => {
                        "Space: Pause/Resume | Up/Down/Wheel: Select | Enter/Click/1-9: Run | F1-F3: 1v1-3 | F4-F6: Map | C: Cam | R: Reset | Tab: KO/EN"
                            .to_string()
                    }
                };
            }
            HudTextSlot::TopStatsLine => {
                let sec = snap.tick as f32 / 10.0;
                **text = match locale {
                    UiLocale::Ko => format!(
                        "TICK {:04} ({sec:.1}s)   |   HP {} / {}   |   시선 {:+.0}°",
                        snap.tick, snap.player_hp, snap.player_max_hp, snap.look_angle_deg
                    ),
                    UiLocale::En => format!(
                        "TICK {:04} ({sec:.1}s)   |   HP {} / {}   |   Yaw {:+.0}°",
                        snap.tick, snap.player_hp, snap.player_max_hp, snap.look_angle_deg
                    ),
                };
                *color = if snap.player_hp <= 30 {
                    TextColor(Color::srgb(1.0, 0.36, 0.36))
                } else if snap.player_hp <= 60 {
                    TextColor(Color::srgb(1.0, 0.82, 0.28))
                } else {
                    TextColor(Color::srgb(0.94, 0.98, 1.0))
                };
            }
            HudTextSlot::EscapeBadge => {
                **text = if snap.outcome == GameOutcome::VictoryEscape {
                    match locale {
                        UiLocale::Ko => "★ 출구 탈출 성공! (ESCAPED)".to_string(),
                        UiLocale::En => "★ ESCAPE VICTORY!".to_string(),
                    }
                } else if snap.escape_unlocked {
                    match locale {
                        UiLocale::Ko => "★ ESCAPE 해금 (탈출 가능!)".to_string(),
                        UiLocale::En => "★ ESCAPE UNLOCKED".to_string(),
                    }
                } else if snap.has_exits {
                    match locale {
                        UiLocale::Ko => "ESCAPE 대기 (출구 도달 필요)".to_string(),
                        UiLocale::En => "ESCAPE LOCKED (Reach Exit)".to_string(),
                    }
                } else {
                    match locale {
                        UiLocale::Ko => "ESCAPE 잠김 (교전 중)".to_string(),
                        UiLocale::En => "ESCAPE LOCKED".to_string(),
                    }
                };
            }
            HudTextSlot::TerrainExitSummary => {
                if in_replay {
                    if let Some(frame) = client.active_replay_frame() {
                        let terrain_owned;
                        let terrain_ref = if frame.terrain_preset == client.world.terrain.preset {
                            &client.world.terrain
                        } else {
                            terrain_owned = TerrainMap::from_preset(frame.terrain_preset);
                            &terrain_owned
                        };
                        let mut lines = Vec::new();
                        let t_name = format_terrain_preset(frame.terrain_preset, locale);
                        let t_obj = format_terrain_objective(frame.terrain_preset, locale);
                        lines.push(match locale {
                            UiLocale::Ko => format!("[리플레이] 지형: {t_name}  |  {t_obj}"),
                            UiLocale::En => format!("[Replay] Terrain: {t_name}  |  {t_obj}"),
                        });
                        if terrain_ref.has_exits() {
                            if frame.discovered_exit_ids.is_empty() {
                                lines.push(match locale {
                                    UiLocale::Ko => {
                                        "출구 미발견 — 시선을 돌려 출구를 찾으세요".to_string()
                                    }
                                    UiLocale::En => {
                                        "Exit undiscovered — Turn head to locate the exit"
                                            .to_string()
                                    }
                                });
                            } else {
                                for &eid in &frame.discovered_exit_ids {
                                    if let Some(ex) = terrain_ref.exit_by_id(eid) {
                                        let bearing = relative_bearing_deg(
                                            frame.player_pos,
                                            frame.look_angle_deg,
                                            ex.center,
                                        );
                                        let dir_txt = format_direction(
                                            relative_direction_from_bearing(bearing),
                                            locale,
                                        );
                                        let dist = ex.distance_to(frame.player_pos);
                                        let kind_txt = format_exit_kind(ex.kind, locale);
                                        let blocker = find_replay_exit_blocking_enemy(
                                            frame,
                                            ex,
                                            terrain_ref,
                                        );
                                        let status = match (locale, blocker) {
                                            (UiLocale::Ko, Some(id)) => format!("적 #{id} 차단 중"),
                                            (UiLocale::Ko, None) => "경로 열림".to_string(),
                                            (UiLocale::En, Some(id)) => {
                                                format!("Blocked by Enemy #{id}")
                                            }
                                            (UiLocale::En, None) => "Path Clear".to_string(),
                                        };
                                        lines.push(match locale {
                                            UiLocale::Ko => format!(
                                                "출구 발견 [{kind_txt}]: {dir_txt} ({bearing:+.0}°) · {dist:.1}m · {status}"
                                            ),
                                            UiLocale::En => format!(
                                                "Exit Found [{kind_txt}]: {dir_txt} ({bearing:+.0}°) · {dist:.1}m · {status}"
                                            ),
                                        });
                                    }
                                }
                            }
                        }
                        if let Some(att) = format_attrition_status(frame.attrition_level, locale) {
                            lines.push(att);
                        }
                        **text = lines.join("\n");
                    } else {
                        **text = format_terrain_exit_hud(&snap, locale);
                    }
                } else {
                    **text = format_terrain_exit_hud(&snap, locale);
                }
            }
            HudTextSlot::HealthBadge => {
                if snap.is_healthy {
                    **text = match locale {
                        UiLocale::Ko => format!(
                            "● 정상 (HEALTHY · {}건)",
                            snap.health_report.total_log_entries
                        ),
                        UiLocale::En => format!(
                            "● HEALTHY ({} logs)",
                            snap.health_report.total_log_entries
                        ),
                    };
                } else {
                    **text = match locale {
                        UiLocale::Ko => format!(
                            "▲ 이상 감지! (ANOMALY · {}건)",
                            snap.health_report.anomaly_count
                        ),
                        UiLocale::En => format!(
                            "▲ ANOMALY ({})",
                            snap.health_report.anomaly_count
                        ),
                    };
                }
            }
            HudTextSlot::AnomalyDetails => {
                if snap.is_healthy {
                    **text = String::new();
                } else {
                    let start = snap.health_report.anomalies.len().saturating_sub(2);
                    let msgs: Vec<String> = snap.health_report.anomalies[start..]
                        .iter()
                        .map(|a| format!("! {}", format_anomaly(a, locale)))
                        .collect();
                    **text = msgs.join("\n");
                }
            }
            HudTextSlot::BlindLeft => {
                **text = match locale {
                    UiLocale::Ko => format!("◀ 좌측 사각: {}", snap.blind_spot.left_enemies),
                    UiLocale::En => format!("◀ LEFT: {}", snap.blind_spot.left_enemies),
                };
            }
            HudTextSlot::BlindRear => {
                **text = match locale {
                    UiLocale::Ko => format!("▼ 후방 사각: {}", snap.blind_spot.rear_enemies),
                    UiLocale::En => format!("▼ REAR: {}", snap.blind_spot.rear_enemies),
                };
            }
            HudTextSlot::BlindRight => {
                **text = match locale {
                    UiLocale::Ko => format!("우측 사각: {} ▶", snap.blind_spot.right_enemies),
                    UiLocale::En => format!("RIGHT: {} ▶", snap.blind_spot.right_enemies),
                };
            }
            HudTextSlot::BlindCueLine => {
                if !snap.blind_spot.cue_descriptions.is_empty() {
                    **text = snap.blind_spot.cue_descriptions.join(" | ");
                    *color = TextColor(Color::srgb(1.0, 0.38, 0.32));
                } else if snap.blind_spot.total_out_of_fov() > 0 {
                    **text = match locale {
                        UiLocale::Ko => format!(
                            "OUT_OF_FOV 사각 주의: 시야 밖 적 {}명 기동 중",
                            snap.blind_spot.total_out_of_fov()
                        ),
                        UiLocale::En => format!(
                            "OUT_OF_FOV Alert: {} enemy(s) outside ±55° cone",
                            snap.blind_spot.total_out_of_fov()
                        ),
                    };
                    *color = TextColor(Color::srgb(1.0, 0.80, 0.28));
                } else {
                    **text = match locale {
                        UiLocale::Ko => "OUT_OF_FOV 사각 청각 레이더: 이상 없음".to_string(),
                        UiLocale::En => "OUT_OF_FOV Blind-Spot Audio: Clear".to_string(),
                    };
                    *color = TextColor(Color::srgb(0.56, 0.72, 0.64));
                }
            }
            HudTextSlot::RingLegend => {
                **text = match locale {
                    UiLocale::Ko => {
                        "거리 링: [보라 0.5m 잡기] [황색 1.0m 근접] [적색 1.5m 타격] [녹색 4.0m 도주]"
                            .to_string()
                    }
                    UiLocale::En => {
                        "Rings: [0.5m Grapple] [1.0m Close] [1.5m Strike] [4.0m Escape]"
                            .to_string()
                    }
                };
            }
            HudTextSlot::RecentLogsBody => {
                if snap.recent_logs.is_empty() {
                    **text = match locale {
                        UiLocale::Ko => "최근 전투 로그 없음".to_string(),
                        UiLocale::En => "No combat events yet".to_string(),
                    };
                } else {
                    **text = snap.recent_logs.join("\n");
                }
            }
            HudTextSlot::ReplayHeader => {
                let total = client.world.replay.frames().len();
                let cur = if total == 0 {
                    0
                } else {
                    client.replay.cursor.min(total - 1) + 1
                };
                let (eff_start, eff_end) = client.replay.effective_range(total);
                let speed = client.replay.playback_speed;
                let range_tag = if total == 0 {
                    String::new()
                } else if client.replay.has_custom_segment() {
                    match locale {
                        UiLocale::Ko => format!("구간 F{}~F{}", eff_start + 1, eff_end + 1),
                        UiLocale::En => format!("Range F{}..F{}", eff_start + 1, eff_end + 1),
                    }
                } else {
                    match locale {
                        UiLocale::Ko => "전체 구간".to_string(),
                        UiLocale::En => "Full Range".to_string(),
                    }
                };
                let loop_tag = if client.replay.loop_playback {
                    match locale {
                        UiLocale::Ko => " (반복)",
                        UiLocale::En => " (Loop)",
                    }
                } else {
                    ""
                };
                let play_tag = match (locale, client.replay.playing) {
                    (UiLocale::Ko, true) => "▶ 재생 중",
                    (UiLocale::Ko, false) => "⏸ 일시정지",
                    (UiLocale::En, true) => "▶ PLAYING",
                    (UiLocale::En, false) => "⏸ PAUSED",
                };
                **text = format!(
                    "{}   |   Frame {cur}/{total}   |   {speed:.2}x   |   {range_tag}{loop_tag}   |   {play_tag}",
                    format_outcome(client.world.outcome, locale)
                );
            }
            HudTextSlot::ReplayFrameBody => {
                let total = client.world.replay.frames().len();
                if let Some(frame) = client.active_replay_frame() {
                    let mut lines = Vec::new();
                    if total > 0 {
                        let bar_len: usize = 36;
                        let (eff_start, eff_end) = client.replay.effective_range(total);
                        let denom = total.saturating_sub(1).max(1);
                        let cur_slot = (client.replay.cursor.min(denom) * (bar_len - 1)) / denom;
                        let start_slot = (eff_start * (bar_len - 1)) / denom;
                        let end_slot = (eff_end * (bar_len - 1)) / denom;
                        let mut bar = String::with_capacity(bar_len + 2);
                        bar.push('[');
                        for i in 0..bar_len {
                            if i == cur_slot {
                                bar.push('●');
                            } else if client.replay.has_custom_segment()
                                && i >= start_slot
                                && i <= end_slot
                            {
                                bar.push('═');
                            } else {
                                bar.push('─');
                            }
                        }
                        bar.push(']');
                        lines.push(bar);
                    }
                    let cam_info = if client.replay.camera_mode == ReplayCameraMode::Free {
                        let p = client.replay.free_camera.position;
                        format!("  |  FreeCam=({:.1},{:.1},{:.1})", p.x, p.y, p.z)
                    } else {
                        String::new()
                    };
                    let terrain_owned;
                    let terrain_ref = if frame.terrain_preset == client.world.terrain.preset {
                        &client.world.terrain
                    } else {
                        terrain_owned = TerrainMap::from_preset(frame.terrain_preset);
                        &terrain_owned
                    };
                    let terrain_tag = format_terrain_preset(frame.terrain_preset, locale);
                    let exit_tag = if !terrain_ref.has_exits() {
                        match locale {
                            UiLocale::Ko => "출구: 없음".to_string(),
                            UiLocale::En => "Exits: N/A".to_string(),
                        }
                    } else if frame.discovered_exit_ids.is_empty() {
                        match locale {
                            UiLocale::Ko => "출구: 미발견".to_string(),
                            UiLocale::En => "Exits: Undiscovered".to_string(),
                        }
                    } else {
                        let ids = frame
                            .discovered_exit_ids
                            .iter()
                            .map(|id| format!("#{id}"))
                            .collect::<Vec<_>>()
                            .join(",");
                        match locale {
                            UiLocale::Ko => format!("출구: 발견({ids})"),
                            UiLocale::En => format!("Exits: Found({ids})"),
                        }
                    };
                    let attrition_tag = match locale {
                        UiLocale::Ko => format!("장기전 Lv.{}", frame.attrition_level),
                        UiLocale::En => format!("Attrition Lv.{}", frame.attrition_level),
                    };
                    lines.push(format!(
                        "[Tick {:04}] {terrain_tag} | {exit_tag} | {attrition_tag} | Player ({:.2}, {:.2})m yaw={:+.0}° state={}{cam_info}",
                        frame.tick,
                        frame.player_pos.x,
                        frame.player_pos.y,
                        frame.look_angle_deg,
                        frame.player_state_label
                    ));
                    let enemy_summary: Vec<String> = frame
                        .enemies
                        .iter()
                        .map(|e| {
                            format!(
                                "#{} [{}] ({:.1},{:.1})m HP:{} [{}]",
                                e.id,
                                format_enemy_profile(e.profile, locale),
                                e.pos.x,
                                e.pos.y,
                                e.hp,
                                e.state_label
                            )
                        })
                        .collect();
                    lines.push(enemy_summary.join("   |   "));
                    **text = lines.join("\n");
                } else {
                    **text = String::new();
                }
            }
            HudTextSlot::ReplayPrevBtnLabel => {
                **text = match locale {
                    UiLocale::Ko => "◀ 이전 (←)".to_string(),
                    UiLocale::En => "<- Prev".to_string(),
                };
            }
            HudTextSlot::ReplayPlayBtnLabel => {
                **text = match (locale, client.replay.playing) {
                    (UiLocale::Ko, true) => "⏸ 일시정지 (Space)".to_string(),
                    (UiLocale::Ko, false) => "▶ 재생 (Space)".to_string(),
                    (UiLocale::En, true) => "Pause (Space)".to_string(),
                    (UiLocale::En, false) => "Play (Space)".to_string(),
                };
            }
            HudTextSlot::ReplayNextBtnLabel => {
                **text = match locale {
                    UiLocale::Ko => "다음 (→) ▶".to_string(),
                    UiLocale::En => "Next ->".to_string(),
                };
            }
            HudTextSlot::ReplaySpeedDownBtnLabel => {
                **text = match locale {
                    UiLocale::Ko => format!("- 느리게 ({:.2}x)", client.replay.playback_speed),
                    UiLocale::En => format!("- Slower ({:.2}x)", client.replay.playback_speed),
                };
            }
            HudTextSlot::ReplaySpeedUpBtnLabel => {
                **text = match locale {
                    UiLocale::Ko => "+ 빠르게 (=)".to_string(),
                    UiLocale::En => "+ Faster (=)".to_string(),
                };
            }
            HudTextSlot::ReplaySetStartBtnLabel => {
                let tag = client
                    .replay
                    .segment_start
                    .map(|s| format!("F{}", s + 1))
                    .unwrap_or_else(|| "-".to_string());
                **text = match locale {
                    UiLocale::Ko => format!("시작 A:{tag} ([)"),
                    UiLocale::En => format!("Start A:{tag} ([)"),
                };
            }
            HudTextSlot::ReplaySetEndBtnLabel => {
                let tag = client
                    .replay
                    .segment_end
                    .map(|e| format!("F{}", e + 1))
                    .unwrap_or_else(|| "-".to_string());
                **text = match locale {
                    UiLocale::Ko => format!("종료 B:{tag} (])"),
                    UiLocale::En => format!("End B:{tag} (])"),
                };
            }
            HudTextSlot::ReplayClearRangeBtnLabel => {
                **text = match locale {
                    UiLocale::Ko => "구간 해제 (\\)".to_string(),
                    UiLocale::En => "Clear (\\)".to_string(),
                };
            }
            HudTextSlot::ReplayLoopBtnLabel => {
                **text = match (locale, client.replay.loop_playback) {
                    (UiLocale::Ko, true) => "반복: ON (B)".to_string(),
                    (UiLocale::Ko, false) => "반복: OFF (B)".to_string(),
                    (UiLocale::En, true) => "Loop: ON (B)".to_string(),
                    (UiLocale::En, false) => "Loop: OFF (B)".to_string(),
                };
            }
            HudTextSlot::ReplayCamBtnLabel => {
                **text = match (locale, client.replay.camera_mode) {
                    (UiLocale::Ko, ReplayCameraMode::ThirdPersonOrbit) => "시점: 오빗 (C)".to_string(),
                    (UiLocale::Ko, ReplayCameraMode::TopDown) => "시점: 탑다운 (C)".to_string(),
                    (UiLocale::Ko, ReplayCameraMode::Free) => "시점: 자유 (C)".to_string(),
                    (UiLocale::En, ReplayCameraMode::ThirdPersonOrbit) => "Cam: Orbit (C)".to_string(),
                    (UiLocale::En, ReplayCameraMode::TopDown) => "Cam: TopDown (C)".to_string(),
                    (UiLocale::En, ReplayCameraMode::Free) => "Cam: Free (C)".to_string(),
                };
            }
            HudTextSlot::ReplayResetCamBtnLabel => {
                **text = match locale {
                    UiLocale::Ko => "카메라 리셋 (V)".to_string(),
                    UiLocale::En => "Reset Cam (V)".to_string(),
                };
            }
            HudTextSlot::ReplayRestartBtnLabel => {
                **text = match locale {
                    UiLocale::Ko => "재대결 (R)".to_string(),
                    UiLocale::En => "Rematch (R)".to_string(),
                };
            }
            HudTextSlot::ReplayTitleBtnLabel => {
                **text = match locale {
                    UiLocale::Ko => "타이틀 (T)".to_string(),
                    UiLocale::En => "Title (T)".to_string(),
                };
            }
            HudTextSlot::ReplayQuitBtnLabel => {
                **text = match locale {
                    UiLocale::Ko => "종료 (Q)".to_string(),
                    UiLocale::En => "Quit (Q)".to_string(),
                };
            }
            HudTextSlot::ReplayControlsHint => {
                **text = match locale {
                    UiLocale::Ko => {
                        "자유 카메라: WASD 이동 · E/F 상하 · Shift 가속 · 우클릭 드래그 회전 · 중클릭 패닝 · 휠 줌  |  속도: - / =  |  구간: [ / ] / \\"
                            .to_string()
                    }
                    UiLocale::En => {
                        "Free Cam: WASD Move · E/F Up/Down · Shift Boost · Right-Drag Look · Mid-Drag Pan · Wheel Zoom  |  Speed: - / =  |  Range: [ / ] / \\"
                            .to_string()
                    }
                };
            }
            HudTextSlot::TitleSubtitle => {
                **text = match locale {
                    UiLocale::Ko => "1:N 전술 크라브마가 수싸움 시뮬레이션".to_string(),
                    UiLocale::En => "1:N Tactical Krav Maga Mind-Game Sim".to_string(),
                };
            }
            HudTextSlot::TitlePresetHint => {
                **text = match locale {
                    UiLocale::Ko => format!(
                        "상대 인원 선택 (현재: 1v{})",
                        client.enemy_count_preset
                    ),
                    UiLocale::En => format!(
                        "Select Opponents (Current: 1v{})",
                        client.enemy_count_preset
                    ),
                };
            }
            HudTextSlot::TitleTerrainHint => {
                let current_name = format_terrain_preset(client.terrain_preset, locale);
                **text = match locale {
                    UiLocale::Ko => format!("전투 지형 선택 (현재: {current_name})"),
                    UiLocale::En => format!("Select Terrain (Current: {current_name})"),
                };
            }
            HudTextSlot::TitleTerrainOpenLabel => {
                **text = format!(
                    "4. {}",
                    format_terrain_preset(TerrainPreset::OpenField, locale)
                );
            }
            HudTextSlot::TitleTerrainRoomLabel => {
                **text = format!(
                    "5. {}",
                    format_terrain_preset(TerrainPreset::RoomWithDoor, locale)
                );
            }
            HudTextSlot::TitleTerrainAlleyLabel => {
                **text = format!(
                    "6. {}",
                    format_terrain_preset(TerrainPreset::AlleyDeadEnd, locale)
                );
            }
            HudTextSlot::TitleTerrainObjective => {
                **text = format_terrain_objective(client.terrain_preset, locale).to_string();
            }
            HudTextSlot::TitleStartBtnLabel => {
                **text = match locale {
                    UiLocale::Ko => "전투 시작 (Enter)".to_string(),
                    UiLocale::En => "Start Combat (Enter)".to_string(),
                };
            }
            HudTextSlot::TitleLocaleBtnLabel => {
                **text = match locale {
                    UiLocale::Ko => "언어: 한국어 (Tab)".to_string(),
                    UiLocale::En => "Lang: English (Tab)".to_string(),
                };
            }
            HudTextSlot::TitleQuitBtnLabel => {
                **text = match locale {
                    UiLocale::Ko => "종료 (Esc)".to_string(),
                    UiLocale::En => "Quit (Esc)".to_string(),
                };
            }
            HudTextSlot::TitleControlsHint => {
                **text = match locale {
                    UiLocale::Ko => {
                        "1~3 / ←→: 인원  |  4~6 / ↑↓ / T: 지형  |  전투 중 F4-F6: 지형 전환  |  C: 시점"
                            .to_string()
                    }
                    UiLocale::En => {
                        "1-3 / ←→: Opponents  |  4-6 / ↑↓ / T: Terrain  |  In-game F4-F6: Map  |  C: Cam"
                            .to_string()
                    }
                };
            }
        }
        if text_comp.0 != next_text.0 {
            text_comp.0 = next_text.0;
        }
        if color_comp.0 != next_color.0 {
            color_comp.0 = next_color.0;
        }
    }
}

fn style_blind_sector_box(
    enemy_count: usize,
    urgent_cue: bool,
    bg: &mut BackgroundColor,
    border: &mut BorderColor,
) {
    if urgent_cue {
        *bg = BackgroundColor(Color::srgba(0.62, 0.10, 0.12, 0.96));
        *border = BorderColor(Color::srgb(1.0, 0.30, 0.28));
    } else if enemy_count > 0 {
        *bg = BackgroundColor(Color::srgba(0.46, 0.30, 0.06, 0.94));
        *border = BorderColor(Color::srgb(1.0, 0.76, 0.18));
    } else {
        *bg = BackgroundColor(Color::srgba(0.10, 0.14, 0.19, 0.86));
        *border = BorderColor(Color::srgba(0.26, 0.34, 0.44, 0.72));
    }
}

/// Floating screen-space badge rendered above each enemy's 3D rig (`#1`, `#2`, ...).
#[derive(Component, Debug, Clone, Copy)]
pub struct EnemyOverheadTag {
    pub enemy_id: EntityId,
}

/// Child text entity inside [`EnemyOverheadTag`].
#[derive(Component, Debug, Clone, Copy)]
pub struct EnemyOverheadTagText {
    pub enemy_id: EntityId,
}

/// Computes the 3D world-space anchor directly above an enemy's head (lowered when downed).
pub fn enemy_overhead_anchor_world(enemy_world_pos: Vec3, torso_pitch_rad: f32) -> Vec3 {
    let height_offset = if torso_pitch_rad > 1.2 { 0.55 } else { 1.98 };
    enemy_world_pos + Vec3::Y * height_offset
}

/// Projects each enemy's 3D overhead anchor onto screen space and updates its `#N` badge.
#[allow(clippy::too_many_arguments)]
pub fn sync_enemy_overhead_tags(
    mut commands: Commands,
    client: Res<ClientState>,
    ui_font: Option<Res<UiFontHandle>>,
    camera_q: Query<(&Camera, &GlobalTransform), With<MainSceneCamera>>,
    enemy_q: Query<(&EnemyVisualRoot, &GlobalTransform)>,
    mut tag_q: Query<(
        Entity,
        &EnemyOverheadTag,
        &mut Node,
        &mut Visibility,
        &mut BackgroundColor,
        &mut BorderColor,
    )>,
    mut tag_text_q: Query<(&EnemyOverheadTagText, &mut Text, &mut TextColor)>,
) {
    let font = ui_font
        .as_ref()
        .map(|f| f.font.clone())
        .unwrap_or_default();

    let mut active_enemies: HashMap<EntityId, (&EnemyVisualRoot, Vec3)> = HashMap::new();
    for (root, gtf) in &enemy_q {
        active_enemies.insert(root.enemy_id, (root, gtf.translation()));
    }

    let mut existing_ids: HashSet<EntityId> = HashSet::new();
    for (entity, tag, _, _, _, _) in &tag_q {
        if !active_enemies.contains_key(&tag.enemy_id) {
            commands.entity(entity).despawn_recursive();
        } else {
            existing_ids.insert(tag.enemy_id);
        }
    }

    for (&enemy_id, _) in &active_enemies {
        if !existing_ids.contains(&enemy_id) {
            commands
                .spawn((
                    EnemyOverheadTag { enemy_id },
                    Node {
                        position_type: PositionType::Absolute,
                        left: Val::Px(0.0),
                        top: Val::Px(0.0),
                        padding: UiRect::axes(Val::Px(8.0), Val::Px(2.0)),
                        border: UiRect::all(Val::Px(1.5)),
                        justify_content: JustifyContent::Center,
                        align_items: AlignItems::Center,
                        ..default()
                    },
                    BackgroundColor(Color::srgba(0.07, 0.10, 0.15, 0.88)),
                    BorderColor(Color::srgba(0.65, 0.76, 0.90, 0.90)),
                    BorderRadius::all(Val::Px(5.0)),
                    ZIndex(-1),
                    Visibility::Hidden,
                ))
                .with_children(|parent| {
                    parent.spawn((
                        EnemyOverheadTagText { enemy_id },
                        Text::new(format!("#{enemy_id}")),
                        TextFont {
                            font: font.clone(),
                            font_size: 12.5,
                            ..default()
                        },
                        TextColor(Color::srgb(0.96, 0.97, 0.99)),
                    ));
                });
        }
    }

    let Ok((camera, cam_gtf)) = camera_q.get_single() else {
        return;
    };

    let target_id = if client.is_replay_mode() {
        None
    } else {
        client.world.player.target_id
    };

    let viewport_size = camera.logical_viewport_size();
    let hide_all = client.is_title_phase();

    for (_, tag, mut node, mut vis, mut bg, mut border) in &mut tag_q {
        if hide_all {
            *vis = Visibility::Hidden;
            continue;
        }
        let Some((root, world_pos)) = active_enemies.get(&tag.enemy_id) else {
            *vis = Visibility::Hidden;
            continue;
        };

        let anchor = enemy_overhead_anchor_world(*world_pos, root.current_pose.torso_pitch_rad);
        let Ok(vp) = camera.world_to_viewport(cam_gtf, anchor) else {
            *vis = Visibility::Hidden;
            continue;
        };

        let in_bounds = match viewport_size {
            Some(sz) => vp.x >= 0.0 && vp.x <= sz.x && vp.y >= 0.0 && vp.y <= sz.y,
            None => vp.x >= 0.0 && vp.y >= 0.0,
        };
        if !in_bounds {
            *vis = Visibility::Hidden;
            continue;
        }

        let is_target = target_id == Some(tag.enemy_id);
        let is_downed = root.current_pose.torso_pitch_rad > 1.2;
        let half_w = if !root.profile.is_default_baseline() {
            76.0
        } else if is_target {
            28.0
        } else {
            20.0
        };

        node.left = Val::Px(vp.x - half_w);
        node.top = Val::Px(vp.y - 26.0);
        *vis = Visibility::Visible;

        if is_downed {
            *bg = BackgroundColor(Color::srgba(0.10, 0.12, 0.16, 0.72));
            *border = BorderColor(Color::srgba(0.42, 0.48, 0.56, 0.70));
        } else if is_target {
            *bg = BackgroundColor(Color::srgba(0.28, 0.20, 0.05, 0.94));
            *border = BorderColor(Color::srgb(0.98, 0.78, 0.24));
        } else {
            *bg = BackgroundColor(Color::srgba(0.07, 0.10, 0.15, 0.88));
            *border = BorderColor(Color::srgba(
                root.current_srgb[0].max(0.45),
                root.current_srgb[1].max(0.45),
                root.current_srgb[2].max(0.45),
                0.92,
            ));
        }
    }

    for (tag_text, mut text, mut text_color) in &mut tag_text_q {
        let is_target = target_id == Some(tag_text.enemy_id);
        let (is_downed, profile) = active_enemies
            .get(&tag_text.enemy_id)
            .map(|(r, _)| (r.current_pose.torso_pitch_rad > 1.2, r.profile))
            .unwrap_or_default();

        let desired_label =
            format_enemy_overhead_tag(tag_text.enemy_id, profile, is_target, client.locale);
        if text.0 != desired_label {
            text.0 = desired_label;
        }
        let desired_color = if is_downed {
            TextColor(Color::srgb(0.62, 0.66, 0.72))
        } else if is_target {
            TextColor(Color::srgb(1.0, 0.88, 0.40))
        } else {
            TextColor(Color::srgb(0.96, 0.97, 0.99))
        };
        if text_color.0 != desired_color.0 {
            text_color.0 = desired_color.0;
        }
    }
}
