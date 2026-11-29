//! First-person view (`IN_FOV` threats + `OUT_OF_FOV` blind-spot audio radar),
//! timeline bar, and branching action menu rendering.

use game_core::fov::{audio_sector, classify_fov, relative_bearing_deg, AudioSector, FovVisibility};
use game_core::timeline::PlayerCommand;
use game_core::SimulationWorld;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::widgets::{Block, Borders, List, ListItem, ListState, Paragraph, Wrap};
use ratatui::Frame;

use crate::i18n::I18n;

pub fn render_fpv(
    frame: &mut Frame,
    world: &SimulationWorld,
    commands: &[PlayerCommand],
    selected_idx: usize,
    i18n: &I18n,
) {
    let s = i18n.s();
    let root_chunks = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage(38), // Left: Tall scrollable Action Menu
            Constraint::Percentage(62), // Right: 1st-Person FOV + Timeline Bar
        ])
        .split(frame.area());

    let right_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(8),    // 1st-Person FOV + Blind-spot Radar
            Constraint::Length(5), // Timeline Bar
        ])
        .split(root_chunks[1]);

    // Left: Scrollable Action Menu
    let items: Vec<ListItem> = commands
        .iter()
        .enumerate()
        .map(|(idx, cmd)| {
            let prefix = if idx == selected_idx { "> " } else { "  " };
            let style = if idx == selected_idx {
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default()
            };
            ListItem::new(format!("{prefix}{}", i18n.fmt_command(cmd))).style(style)
        })
        .collect();

    let menu_title = if commands.is_empty() {
        s.menu_title.clone()
    } else {
        format!("{} [{}/{}] ", s.menu_title.trim_end(), selected_idx + 1, commands.len())
    };

    let menu = List::new(items)
        .block(Block::default().borders(Borders::ALL).title(menu_title))
        .highlight_symbol("");

    let mut list_state = ListState::default();
    if !commands.is_empty() {
        list_state.select(Some(selected_idx.min(commands.len() - 1)));
    }
    frame.render_stateful_widget(menu, root_chunks[0], &mut list_state);

    // Right Top: First-person FOV & blind-spot audio radar
    let fpv_lines = build_fpv_summary(world, i18n);
    let fpv_widget = Paragraph::new(fpv_lines)
        .wrap(Wrap { trim: false })
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title(s.fpv_title.as_str()),
        );
    frame.render_widget(fpv_widget, right_chunks[0]);

    // Right Bottom: Timeline bar
    let escape_tag = if world.is_escape_unlocked() {
        s.escape_unlocked.as_str()
    } else {
        ""
    };
    let timeline_text = s
        .timeline_bar
        .replace("{tick}", &world.tick.to_string())
        .replace("{sec}", &format!("{:.1}", world.tick as f32 / 10.0))
        .replace("{hp}", &world.player.hp.to_string())
        .replace("{max_hp}", &world.player.max_hp.to_string())
        .replace("{look}", &format!("{:.0}", world.player.look_angle_deg))
        .replace("{state}", &i18n.fmt_player_state(&world.player.state))
        .replace("{escape}", escape_tag);
    let timeline_widget = Paragraph::new(timeline_text)
        .wrap(Wrap { trim: false })
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title(s.timeline_title.as_str()),
        );
    frame.render_widget(timeline_widget, right_chunks[1]);
}

fn build_fpv_summary(world: &SimulationWorld, i18n: &I18n) -> String {
    let s = i18n.s();
    let mut lines = Vec::new();
    let mut left_cues = 0;
    let mut right_cues = 0;
    let mut rear_cues = 0;

    lines.push(s.in_fov_header.clone());
    for enemy in &world.enemies {
        if !enemy.is_active() {
            continue;
        }
        match classify_fov(world.player.pos, world.player.look_angle_deg, enemy.pos) {
            FovVisibility::InFov => {
                let dist = world.player.pos.distance(enemy.pos);
                let bearing =
                    relative_bearing_deg(world.player.pos, world.player.look_angle_deg, enemy.pos);
                let target_mark = if world.player.target_id == Some(enemy.id) {
                    "*"
                } else {
                    " "
                };
                lines.push(format!(
                    " {target_mark}#{} {} ({}) | {}: {:.1}m | {}: {:+.0}° | {}: {} | {}",
                    enemy.id,
                    enemy.name,
                    i18n.fmt_role(enemy.role),
                    s.dist_label,
                    dist,
                    s.bearing_label,
                    bearing,
                    s.hp_label,
                    enemy.hp,
                    i18n.fmt_enemy_state(&enemy.state)
                ));
            }
            FovVisibility::OutOfFov => {
                match audio_sector(world.player.pos, world.player.look_angle_deg, enemy.pos) {
                    AudioSector::Left => left_cues += 1,
                    AudioSector::Right => right_cues += 1,
                    AudioSector::Rear => rear_cues += 1,
                }
            }
        }
    }

    lines.push(String::new());
    lines.push(
        s.blind_radar_line
            .replace("{left}", &left_cues.to_string())
            .replace("{rear}", &rear_cues.to_string())
            .replace("{right}", &right_cues.to_string()),
    );

    if !world.pending_cues.is_empty() {
        lines.push(format!("{} {:?}", s.recent_cues_prefix, world.pending_cues));
    }

    lines.join("\n")
}
