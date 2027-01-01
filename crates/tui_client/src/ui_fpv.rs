//! First-person view (`IN_FOV` threats + `OUT_OF_FOV` blind-spot audio radar),
//! recent combat event & anomaly monitor panel, timeline bar, and branching action menu rendering.

use game_core::fov::{audio_sector, relative_bearing_deg, AudioSector, FovVisibility};
use game_core::log::{CombatEvent, CombatLogEntry};
use game_core::timeline::PlayerCommand;
use game_core::SimulationWorld;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::Line;
use ratatui::widgets::{Block, Borders, List, ListItem, ListState, Paragraph, Wrap};
use ratatui::Frame;

use crate::i18n::I18n;

/// Maximum number of distinct anomaly descriptions pinned beneath the alert banner.
const MAX_PINNED_ANOMALIES: usize = 2;

/// Maximum number of recent combat event lines rendered in the log panel.
const MAX_RECENT_LOG_LINES: usize = 10;

pub fn render_fpv(
    frame: &mut Frame,
    world: &SimulationWorld,
    commands: &[PlayerCommand],
    selected_idx: usize,
    i18n: &I18n,
    log_path: &str,
) {
    let s = i18n.s();
    let root_chunks = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage(38), // Left: Tall scrollable Action Menu
            Constraint::Percentage(62), // Right: 1st-Person FOV + Event/Anomaly Log + Timeline Bar
        ])
        .split(frame.area());

    let right_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage(42), // 1st-Person FOV + Blind-spot Radar
            Constraint::Min(9),         // Recent Combat Events & Anomaly Monitor
            Constraint::Length(5),      // Timeline Bar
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
        format!(
            "{} [{}/{}] ",
            s.menu_title.trim_end(),
            selected_idx + 1,
            commands.len()
        )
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

    // Right Middle: Recent combat event log & anomaly alert panel
    render_log_panel(frame, right_chunks[1], world, i18n, log_path);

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
    frame.render_widget(timeline_widget, right_chunks[2]);
}

/// Renders the Recent Combat Events & Anomaly Monitor box into `area`.
pub fn render_log_panel(
    frame: &mut Frame,
    area: Rect,
    world: &SimulationWorld,
    i18n: &I18n,
    log_path: &str,
) {
    let s = i18n.s();
    let report = world.health_report();
    let inner_rows = usize::from(area.height.saturating_sub(2));

    let mut lines: Vec<Line<'static>> = Vec::new();

    if report.is_healthy {
        let status_text = s
            .health_status_healthy
            .replace("{count}", &report.total_log_entries.to_string());
        lines.push(Line::styled(
            status_text,
            Style::default()
                .fg(Color::Green)
                .add_modifier(Modifier::BOLD),
        ));
    } else {
        let status_text = s
            .health_status_anomaly
            .replace("{count}", &report.anomaly_count.to_string());
        lines.push(Line::styled(
            status_text,
            Style::default()
                .fg(Color::Red)
                .add_modifier(Modifier::BOLD),
        ));
    }

    let path_text = s.log_file_path_line.replace("{path}", log_path);
    lines.push(Line::styled(path_text, Style::default().fg(Color::Cyan)));

    if !report.is_healthy {
        let start = report.anomalies.len().saturating_sub(MAX_PINNED_ANOMALIES);
        for kind in &report.anomalies[start..] {
            let alert_text = s
                .anomaly_alert_prefix
                .replace("{desc}", &i18n.fmt_anomaly(kind));
            lines.push(Line::styled(
                alert_text,
                Style::default()
                    .fg(Color::LightRed)
                    .add_modifier(Modifier::BOLD),
            ));
        }
    }

    let max_events = inner_rows
        .saturating_sub(lines.len())
        .clamp(1, MAX_RECENT_LOG_LINES);
    let recent_entries = select_recent_entries(world, max_events);

    if recent_entries.is_empty() {
        lines.push(Line::raw(s.log_empty.clone()));
    } else {
        for entry in recent_entries {
            let text = i18n.fmt_combat_log(entry);
            let style = if entry.is_anomaly() {
                Style::default().fg(Color::Red).add_modifier(Modifier::BOLD)
            } else if matches!(
                entry.event,
                CombatEvent::PlayerStrikeResolved { .. }
                    | CombatEvent::PlayerKravStrikeResolved { .. }
                    | CombatEvent::PlayerGrappleResolved { .. }
                    | CombatEvent::PlayerDisarmResolved { .. }
                    | CombatEvent::EnemyAttackResolved { .. }
                    | CombatEvent::ExitDiscovered { .. }
                    | CombatEvent::ExitBlocked { .. }
                    | CombatEvent::OutcomeChanged { .. }
            ) {
                Style::default().fg(Color::Yellow)
            } else {
                Style::default()
            };
            lines.push(Line::styled(text, style));
        }
    }

    let border_style = if report.is_healthy {
        Style::default()
    } else {
        Style::default().fg(Color::Red)
    };

    let log_widget = Paragraph::new(lines).block(
        Block::default()
            .borders(Borders::ALL)
            .border_style(border_style)
            .title(s.log_panel_title.as_str()),
    );
    frame.render_widget(log_widget, area);
}

/// Selects up to `limit` chronological recent combat events, preferring domain events
/// and anomalies over routine per-tick `TickStepped` records when available.
pub fn select_recent_entries(world: &SimulationWorld, limit: usize) -> Vec<&CombatLogEntry> {
    if limit == 0 || world.combat_logs.is_empty() {
        return Vec::new();
    }

    let notable: Vec<&CombatLogEntry> = world
        .combat_logs
        .iter()
        .filter(|e| !matches!(e.event, CombatEvent::TickStepped { .. }) || e.is_anomaly())
        .collect();

    let source: Vec<&CombatLogEntry> = if notable.is_empty() {
        world.combat_logs.iter().collect()
    } else {
        notable
    };

    let start = source.len().saturating_sub(limit);
    source[start..].to_vec()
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
        match world.enemy_visibility(enemy) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::i18n::Locale;
    use game_core::state::Vec2;
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    fn render_screen_text(
        world: &SimulationWorld,
        locale: Locale,
        log_path: &str,
    ) -> String {
        let i18n = I18n::load(locale);
        let commands = world.available_commands();
        let backend = TestBackend::new(130, 32);
        let mut terminal = Terminal::new(backend).expect("TestBackend terminal");
        terminal
            .draw(|frame| {
                render_fpv(frame, world, &commands, 0, &i18n, log_path);
            })
            .expect("render_fpv must succeed");

        let buf = terminal.backend().buffer();
        let mut out = String::new();
        for y in 0..buf.area.height {
            let mut x = 0;
            while x < buf.area.width {
                let sym = buf[(x, y)].symbol();
                out.push_str(sym);
                // CJK wide glyphs occupy 2 terminal cells; skip the trailing continuation cell.
                let advance = if sym.chars().any(|c| c > '\u{2E7F}') {
                    2
                } else {
                    1
                };
                x += advance;
            }
            out.push('\n');
        }
        out
    }

    #[test]
    fn fpv_renders_recent_logs_and_healthy_status_in_ko_and_en() {
        let mut world = SimulationWorld::default_1v3_scenario();
        world.apply_command(PlayerCommand::SelectTarget { target_id: 1 });
        world.run_until_decision(15);

        let ko_screen = render_screen_text(&world, Locale::Ko, "logs/combat_1001.jsonl");
        assert!(ko_screen.contains("최근 전투 이벤트 & 이상 감지"));
        assert!(ko_screen.contains("정상 (HEALTHY)"));
        assert!(ko_screen.contains("logs/combat_1001.jsonl"));
        assert!(ko_screen.contains("명령:"));

        let en_screen = render_screen_text(&world, Locale::En, "logs/combat_1001.jsonl");
        assert!(en_screen.contains("Recent Combat Events & Anomaly Monitor"));
        assert!(en_screen.contains("[Status: HEALTHY]"));
        assert!(en_screen.contains("logs/combat_1001.jsonl"));
        assert!(en_screen.contains("Command:"));
    }

    #[test]
    fn fpv_renders_anomaly_warning_in_ko_and_en() {
        let mut world = SimulationWorld::default_1v3_scenario();
        world.enemies[0].pos = Vec2::new(0.05, 0.0);
        world.audit_anomalies();

        let ko_screen = render_screen_text(&world, Locale::Ko, "logs/combat_anomaly.jsonl");
        assert!(ko_screen.contains("이상 징후 감지"));
        assert!(ko_screen.contains("최소 교전 거리 위반"));
        assert!(ko_screen.contains("logs/combat_anomaly.jsonl"));

        let en_screen = render_screen_text(&world, Locale::En, "logs/combat_anomaly.jsonl");
        assert!(en_screen.contains("ANOMALY DETECTED"));
        assert!(en_screen.contains("Min combat distance violation"));
        assert!(en_screen.contains("logs/combat_anomaly.jsonl"));
    }
}
