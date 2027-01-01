//! Post-combat top-down replay viewer rendering frames from `ReplayBuffer`
//! alongside the session health verdict and recent combat event log.

use game_core::replay::ReplayFrame;
use game_core::state::Vec2;
use game_core::terrain::{ObstacleKind, TerrainMap};
use game_core::SimulationWorld;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::widgets::{Block, Borders, Paragraph};
use ratatui::Frame;

use crate::i18n::I18n;
use crate::ui_fpv::render_log_panel;

/// Renders a compact ASCII top-down tactical map of `terrain` (walls `#`, furniture `F`,
/// pillars `O`, exits `E`/`?`, player `@`, and frame enemies `1..9`/`x`).
pub fn render_topdown_ascii_map(terrain: &TerrainMap, frame: &ReplayFrame) -> Vec<String> {
    let cols: usize = 27;
    let rows: usize = 9;
    let min_x = terrain.bounds_min.x;
    let max_x = terrain.bounds_max.x;
    let min_y = terrain.bounds_min.y;
    let max_y = terrain.bounds_max.y;
    let span_x = (max_x - min_x).max(0.5);
    let span_y = (max_y - min_y).max(0.5);

    let to_cell = |pos: Vec2| -> (usize, usize) {
        let u = ((pos.x - min_x) / span_x).clamp(0.0, 1.0);
        let v = ((max_y - pos.y) / span_y).clamp(0.0, 1.0);
        let cx = (u * (cols.saturating_sub(1) as f32)).round() as usize;
        let cy = (v * (rows.saturating_sub(1) as f32)).round() as usize;
        (cx.min(cols - 1), cy.min(rows - 1))
    };

    let mut grid = vec![vec!['.'; cols]; rows];

    // Rasterize static terrain obstacles
    for r in 0..rows {
        let wy = max_y - ((r as f32 + 0.5) / (rows as f32)) * span_y;
        for c in 0..cols {
            let wx = min_x + ((c as f32 + 0.5) / (cols as f32)) * span_x;
            let p = Vec2::new(wx, wy);
            for obs in &terrain.obstacles {
                if obs.contains(p) {
                    grid[r][c] = match obs.kind {
                        ObstacleKind::Wall => '#',
                        ObstacleKind::Furniture => 'F',
                        ObstacleKind::Pillar => 'O',
                    };
                    break;
                }
            }
        }
    }

    // Mark exits (discovered -> 'E', undiscovered -> '?')
    for exit in &terrain.exits {
        let ch = if frame.discovered_exit_ids.contains(&exit.id) {
            'E'
        } else {
            '?'
        };
        let (cx, cy) = to_cell(exit.center);
        grid[cy][cx] = ch;
    }

    // Mark enemies & player
    for e in &frame.enemies {
        let (cx, cy) = to_cell(e.pos);
        let ch = if e.hp <= 0 {
            'x'
        } else {
            char::from_digit(e.id.min(9), 10).unwrap_or('E')
        };
        grid[cy][cx] = ch;
    }
    let (px, py) = to_cell(frame.player_pos);
    grid[py][px] = '@';

    grid.into_iter()
        .map(|row| row.into_iter().collect::<String>())
        .collect()
}

pub fn render_replay(
    frame: &mut Frame,
    world: &SimulationWorld,
    cursor: usize,
    i18n: &I18n,
    log_path: &str,
) {
    let s = i18n.s();
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(8),
            Constraint::Length(9),
        ])
        .split(frame.area());

    let total = world.replay.frames().len();
    let header_text = s
        .replay_header
        .replace("{outcome}", i18n.fmt_outcome(world.outcome))
        .replace("{cur}", &(cursor + 1).to_string())
        .replace("{total}", &total.to_string());
    let header = Paragraph::new(header_text).block(
        Block::default()
            .borders(Borders::ALL)
            .title(s.replay_title.as_str()),
    );
    frame.render_widget(header, chunks[0]);

    let body_text = if let Some(f) = world.replay.frames().get(cursor) {
        let terrain_owned;
        let terrain_ref = if f.terrain_preset == world.terrain.preset {
            &world.terrain
        } else {
            terrain_owned = TerrainMap::from_preset(f.terrain_preset);
            &terrain_owned
        };
        let exits_str = if !terrain_ref.has_exits() {
            "-".to_string()
        } else if f.discovered_exit_ids.is_empty() {
            "0".to_string()
        } else {
            f.discovered_exit_ids
                .iter()
                .map(|id| format!("#{id}"))
                .collect::<Vec<_>>()
                .join(",")
        };
        let mut lines = vec![
            s.replay_terrain_line
                .replace("{terrain}", i18n.fmt_terrain(f.terrain_preset))
                .replace("{exits}", &exits_str)
                .replace("{attrition}", &f.attrition_level.to_string()),
            s.replay_player_line
                .replace("{tick}", &f.tick.to_string())
                .replace("{x}", &format!("{:.2}", f.player_pos.x))
                .replace("{y}", &format!("{:.2}", f.player_pos.y))
                .replace("{look}", &format!("{:.0}", f.look_angle_deg))
                .replace("{state}", &f.player_state_label),
        ];
        for e in &f.enemies {
            lines.push(
                s.replay_enemy_line
                    .replace("{id}", &e.id.to_string())
                    .replace("{role}", i18n.fmt_role(e.role))
                    .replace("{x}", &format!("{:.2}", e.pos.x))
                    .replace("{y}", &format!("{:.2}", e.pos.y))
                    .replace("{hp}", &e.hp.to_string())
                    .replace("{state}", &e.state_label),
            );
        }
        lines.push(s.replay_map_legend.clone());
        lines.extend(render_topdown_ascii_map(terrain_ref, f));
        lines.join("\n")
    } else {
        s.replay_empty.clone()
    };

    let body = Paragraph::new(body_text).block(
        Block::default()
            .borders(Borders::ALL)
            .title(s.replay_body_title.as_str()),
    );
    frame.render_widget(body, chunks[1]);

    render_log_panel(frame, chunks[2], world, i18n, log_path);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::i18n::Locale;
    use game_core::combat::GameOutcome;
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    #[test]
    fn replay_screen_renders_log_panel_and_saved_path_in_ko_and_en() {
        let mut world = SimulationWorld::default_1v3_scenario();
        world.outcome = GameOutcome::VictoryEscape;

        for (locale, expected) in [
            (Locale::Ko, "자동 저장 파일: logs/combat_replay.jsonl"),
            (Locale::En, "Session Log File: logs/combat_replay.jsonl"),
        ] {
            let i18n = I18n::load(locale);
            let backend = TestBackend::new(120, 28);
            let mut terminal = Terminal::new(backend).expect("TestBackend");
            terminal
                .draw(|frame| {
                    render_replay(frame, &world, 0, &i18n, "logs/combat_replay.jsonl");
                })
                .expect("render_replay");

            let buf = terminal.backend().buffer();
            let mut screen = String::new();
            for y in 0..buf.area.height {
                let mut x = 0;
                while x < buf.area.width {
                    let sym = buf[(x, y)].symbol();
                    screen.push_str(sym);
                    x += if sym.chars().any(|c| c > '\u{2E7F}') { 2 } else { 1 };
                }
                screen.push('\n');
            }
            assert!(screen.contains(expected));
        }
    }

    #[test]
    fn replay_renders_terrain_metadata_and_topdown_ascii_map_with_obstacles_and_exits() {
        use game_core::terrain::TerrainPreset;

        let mut alley =
            SimulationWorld::preset_scenario_with_terrain(2, TerrainPreset::AlleyDeadEnd);
        alley.attrition_level = 2;
        alley.player.look_angle_deg = 0.0;
        alley.update_exit_discovery();
        alley.tick += 1;
        let tick = alley.tick;
        let player = alley.player.clone();
        let enemies = alley.enemies.clone();
        let terrain = alley.terrain.clone();
        let attrition = alley.attrition_level;
        alley
            .replay
            .record_with_terrain(tick, &player, &enemies, &terrain, attrition);
        alley.outcome = GameOutcome::VictoryEscape;

        // Frame 0 (undiscovered) shows '?' exit; Frame 1 (discovered) shows 'E' exit, '#', 'F', 'O', '@'
        let map0 = render_topdown_ascii_map(&alley.terrain, &alley.replay.frames()[0]).join("\n");
        let map1 = render_topdown_ascii_map(&alley.terrain, &alley.replay.frames()[1]).join("\n");
        assert!(map0.contains('#') && map0.contains('O') && map0.contains('F') && map0.contains('@'));
        assert!(map0.contains('?') && !map0.contains('E'));
        assert!(map1.contains('E') && map1.contains('#') && map1.contains('O'));

        for (locale, expected_terrain, expected_attrition) in [
            (Locale::Ko, "막다른 골목 길", "Lv.2/4"),
            (Locale::En, "Dead-End Alley", "Lv.2/4"),
        ] {
            let i18n = I18n::load(locale);
            let backend = TestBackend::new(120, 32);
            let mut terminal = Terminal::new(backend).expect("TestBackend");
            terminal
                .draw(|frame| {
                    render_replay(frame, &alley, 1, &i18n, "logs/alley_replay.jsonl");
                })
                .expect("render_replay");
            let buf = terminal.backend().buffer();
            let mut screen = String::new();
            for y in 0..buf.area.height {
                let mut x = 0;
                while x < buf.area.width {
                    let sym = buf[(x, y)].symbol();
                    screen.push_str(sym);
                    x += if sym.chars().any(|c| c > '\u{2E7F}') { 2 } else { 1 };
                }
                screen.push('\n');
            }
            assert!(screen.contains(expected_terrain), "missing terrain in {locale:?}");
            assert!(screen.contains(expected_attrition), "missing attrition in {locale:?}");
            assert!(screen.contains("#1"), "missing discovered exit #1 in {locale:?}");
        }
    }
}
