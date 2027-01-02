//! Post-combat top-down replay viewer rendering frames from `ReplayBuffer`
//! alongside the session health verdict and recent combat event log.

use game_core::combat::EXIT_PATH_BLOCK_RADIUS_M;
use game_core::fov::relative_bearing_deg;
use game_core::replay::ReplayFrame;
use game_core::state::{Direction as SimDirection, EntityId, Vec2};
use game_core::terrain::{ExitZone, ObstacleKind, TerrainMap};
use game_core::SimulationWorld;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::widgets::{Block, Borders, Paragraph, Wrap};
use ratatui::Frame;

use crate::i18n::I18n;
use crate::ui_fpv::render_log_panel;

fn replay_bearing_to_direction(bearing_deg: f32) -> SimDirection {
    if bearing_deg.abs() <= 45.0 {
        SimDirection::Front
    } else if bearing_deg > 45.0 && bearing_deg <= 135.0 {
        SimDirection::Left
    } else if bearing_deg < -45.0 && bearing_deg >= -135.0 {
        SimDirection::Right
    } else {
        SimDirection::Back
    }
}

fn replay_exit_escape_direction(exit: &ExitZone, terrain: &TerrainMap) -> Option<Vec2> {
    let min = exit.min();
    let max = exit.max();
    const EDGE_EPS: f32 = 0.05;
    let mut dir = Vec2::ZERO;
    if min.x <= terrain.bounds_min.x + EDGE_EPS {
        dir.x -= 1.0;
    }
    if max.x >= terrain.bounds_max.x - EDGE_EPS {
        dir.x += 1.0;
    }
    if min.y <= terrain.bounds_min.y + EDGE_EPS {
        dir.y -= 1.0;
    }
    if max.y >= terrain.bounds_max.y - EDGE_EPS {
        dir.y += 1.0;
    }
    if dir.length() > 1e-4 {
        Some(dir.normalize_or_x())
    } else {
        None
    }
}

fn find_replay_exit_blocker(
    frame: &ReplayFrame,
    exit: &ExitZone,
    terrain: &TerrainMap,
) -> Option<EntityId> {
    let player_pos = frame.player_pos;
    let entry_point = exit.closest_point(player_pos);
    let inside_exit = exit.contains(player_pos);
    let escape_dir = replay_exit_escape_direction(exit, terrain);
    let seg = entry_point - player_pos;
    let len_sq = seg.x * seg.x + seg.y * seg.y;

    frame
        .enemies
        .iter()
        .filter(|enemy| {
            if enemy.hp <= 0
                || matches!(enemy.state_label.as_str(), "NEUTRALIZED" | "KNOCKDOWN")
                || enemy.state_label.starts_with("STAGGER")
            {
                return false;
            }
            if inside_exit {
                if enemy.pos.distance(player_pos) > EXIT_PATH_BLOCK_RADIUS_M
                    || !terrain.has_line_of_sight(player_pos, enemy.pos)
                {
                    return false;
                }
                if let Some(dir) = escape_dir {
                    let rel = enemy.pos - player_pos;
                    return rel.x * dir.x + rel.y * dir.y >= -0.10;
                }
                return true;
            }
            if len_sq > 1e-6 {
                let rel = enemy.pos - player_pos;
                let dot = rel.x * seg.x + rel.y * seg.y;
                if dot <= 0.0 {
                    return false;
                }
                let t_raw = dot / len_sq;
                let t = t_raw.clamp(0.0, 1.0);
                let closest = player_pos + seg * t;
                let blocks_corridor = t_raw > 0.05
                    && enemy.pos.distance(closest) <= EXIT_PATH_BLOCK_RADIUS_M
                    && terrain.has_line_of_sight(enemy.pos, closest);
                let blocks_entry = enemy.pos.distance(entry_point) <= EXIT_PATH_BLOCK_RADIUS_M
                    && terrain.has_line_of_sight(enemy.pos, entry_point);
                return blocks_corridor || blocks_entry;
            }
            enemy.pos.distance(entry_point) <= EXIT_PATH_BLOCK_RADIUS_M
                && terrain.has_line_of_sight(enemy.pos, entry_point)
        })
        .min_by(|a, b| {
            player_pos
                .distance(a.pos)
                .total_cmp(&player_pos.distance(b.pos))
                .then_with(|| a.id.cmp(&b.id))
        })
        .map(|e| e.id)
}

/// Renders a compact ASCII top-down tactical map of `terrain` (walls `#`, furniture `F`,
/// pillars `O`, exits `E`/`?`, player `@`, and frame enemies `1..9`/`x`).
///
/// Uses cell-AABB vs obstacle-AABB overlap (with Wall > Pillar > Furniture priority) so thin
/// perimeter walls such as `RoomWithDoor`'s 0.25m North/South walls are always rendered cleanly.
pub fn render_topdown_ascii_map(terrain: &TerrainMap, frame: &ReplayFrame) -> Vec<String> {
    let cols: usize = 27;
    let rows: usize = 9;
    let min_x = terrain.bounds_min.x;
    let max_x = terrain.bounds_max.x;
    let min_y = terrain.bounds_min.y;
    let max_y = terrain.bounds_max.y;
    let span_x = (max_x - min_x).max(0.5);
    let span_y = (max_y - min_y).max(0.5);
    const CELL_EPS: f32 = 1e-4;

    let to_cell = |pos: Vec2| -> (usize, usize) {
        let u = ((pos.x - min_x) / span_x).clamp(0.0, 1.0);
        let v = ((max_y - pos.y) / span_y).clamp(0.0, 1.0);
        let cx = (u * (cols.saturating_sub(1) as f32)).round() as usize;
        let cy = (v * (rows.saturating_sub(1) as f32)).round() as usize;
        (cx.min(cols - 1), cy.min(rows - 1))
    };

    let mut grid = vec![vec!['.'; cols]; rows];

    // Rasterize static terrain obstacles by cell-AABB overlap (Wall > Pillar > Furniture)
    for r in 0..rows {
        let cell_max_y = max_y - ((r as f32) / (rows as f32)) * span_y - CELL_EPS;
        let cell_min_y = max_y - (((r + 1) as f32) / (rows as f32)) * span_y + CELL_EPS;
        for c in 0..cols {
            let cell_min_x = min_x + ((c as f32) / (cols as f32)) * span_x + CELL_EPS;
            let cell_max_x = min_x + (((c + 1) as f32) / (cols as f32)) * span_x - CELL_EPS;
            let mut best_prio: u8 = 0;
            let mut best_ch = '.';
            for obs in &terrain.obstacles {
                let overlaps = obs.max.x >= cell_min_x
                    && obs.min.x <= cell_max_x
                    && obs.max.y >= cell_min_y
                    && obs.min.y <= cell_max_y;
                if overlaps {
                    let (prio, ch) = match obs.kind {
                        ObstacleKind::Wall => (3, '#'),
                        ObstacleKind::Pillar => (2, 'O'),
                        ObstacleKind::Furniture => (1, 'F'),
                    };
                    if prio > best_prio {
                        best_prio = prio;
                        best_ch = ch;
                    }
                }
            }
            grid[r][c] = best_ch;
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
            Constraint::Min(11),
            Constraint::Length(8),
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

    if let Some(f) = world.replay.frames().get(cursor) {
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
        let mut info_lines = vec![
            s.replay_terrain_line
                .replace("{terrain}", i18n.fmt_terrain(f.terrain_preset))
                .replace("{exits}", &exits_str)
                .replace("{attrition}", &f.attrition_level.to_string()),
        ];
        if terrain_ref.has_exits() {
            if f.discovered_exit_ids.is_empty() {
                info_lines.push(s.exit_undiscovered.clone());
            } else {
                for &eid in &f.discovered_exit_ids {
                    if let Some(ex) = terrain_ref.exit_by_id(eid) {
                        let bearing =
                            relative_bearing_deg(f.player_pos, f.look_angle_deg, ex.center);
                        let dir_str = i18n.fmt_direction(replay_bearing_to_direction(bearing));
                        let dist = ex.distance_to(f.player_pos);
                        let kind_str = i18n.fmt_exit_kind(ex.kind);
                        let blocker = find_replay_exit_blocker(f, ex, terrain_ref);
                        let exit_line = if let Some(blocker_id) = blocker {
                            s.exit_discovered_blocked
                                .replace("{id}", &ex.id.to_string())
                                .replace("{kind}", kind_str)
                                .replace("{dir}", dir_str)
                                .replace("{bearing}", &format!("{bearing:+.0}"))
                                .replace("{dist}", &format!("{dist:.1}"))
                                .replace("{blocker}", &blocker_id.to_string())
                        } else {
                            s.exit_discovered_clear
                                .replace("{id}", &ex.id.to_string())
                                .replace("{kind}", kind_str)
                                .replace("{dir}", dir_str)
                                .replace("{bearing}", &format!("{bearing:+.0}"))
                                .replace("{dist}", &format!("{dist:.1}"))
                        };
                        info_lines.push(exit_line);
                    }
                }
            }
        }
        info_lines.push(
            s.replay_player_line
                .replace("{tick}", &f.tick.to_string())
                .replace("{x}", &format!("{:.2}", f.player_pos.x))
                .replace("{y}", &format!("{:.2}", f.player_pos.y))
                .replace("{look}", &format!("{:.0}", f.look_angle_deg))
                .replace("{state}", &f.player_state_label),
        );
        for e in &f.enemies {
            info_lines.push(
                s.replay_enemy_line
                    .replace("{id}", &e.id.to_string())
                    .replace("{role}", i18n.fmt_role(e.role))
                    .replace("{x}", &format!("{:.2}", e.pos.x))
                    .replace("{y}", &format!("{:.2}", e.pos.y))
                    .replace("{hp}", &e.hp.to_string())
                    .replace("{state}", &e.state_label),
            );
        }
        info_lines.push(s.replay_map_legend.clone());

        let map_lines = render_topdown_ascii_map(terrain_ref, f).join("\n");
        let body_chunks = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Min(34), Constraint::Length(31)])
            .split(chunks[1]);

        let info_widget = Paragraph::new(info_lines.join("\n"))
            .wrap(Wrap { trim: false })
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(s.replay_body_title.as_str()),
            );
        frame.render_widget(info_widget, body_chunks[0]);

        let map_widget = Paragraph::new(map_lines).block(
            Block::default()
                .borders(Borders::ALL)
                .title(format!(" {} ", i18n.fmt_terrain(f.terrain_preset))),
        );
        frame.render_widget(map_widget, body_chunks[1]);
    } else {
        let body = Paragraph::new(s.replay_empty.clone()).block(
            Block::default()
                .borders(Borders::ALL)
                .title(s.replay_body_title.as_str()),
        );
        frame.render_widget(body, chunks[1]);
    }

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

    #[test]
    fn room_with_door_topdown_map_renders_north_south_walls_west_doorway_and_fits_24_rows() {
        use game_core::terrain::TerrainPreset;

        let mut room = SimulationWorld::preset_scenario_with_terrain(3, TerrainPreset::RoomWithDoor);
        room.player.look_angle_deg = 180.0;
        room.update_exit_discovery();
        room.tick += 1;
        let tick = room.tick;
        let player = room.player.clone();
        let enemies = room.enemies.clone();
        let terrain = room.terrain.clone();
        let attrition = room.attrition_level;
        room.replay
            .record_with_terrain(tick, &player, &enemies, &terrain, attrition);
        room.outcome = GameOutcome::VictoryEscape;

        let rows = render_topdown_ascii_map(&room.terrain, &room.replay.frames()[1]);
        assert_eq!(rows.len(), 9);

        // Top (row 0 = North Wall) and bottom (row 8 = South Wall) must be solid '#'
        assert!(
            rows[0].chars().all(|c| c == '#'),
            "RoomWithDoor North Wall row 0 must be solid '#', got: {}",
            rows[0]
        );
        assert!(
            rows[8].chars().all(|c| c == '#'),
            "RoomWithDoor South Wall row 8 must be solid '#', got: {}",
            rows[8]
        );
        // East wall (rightmost column) must be solid '#'
        assert!(
            rows.iter().all(|r| r.ends_with('#')),
            "RoomWithDoor East Wall must be solid '#'"
        );
        // West wall has solid '#' segments on north/south flanking rows and open doorway 'E' at center row 4
        assert!(rows[1].starts_with('#') && rows[7].starts_with('#'));
        assert!(
            rows[4].contains('E') && !rows[4].starts_with('#'),
            "RoomWithDoor West doorway row 4 must show open exit 'E' without sealing wall '#', got: {}",
            rows[4]
        );
        assert!(rows.join("\n").contains('F'), "RoomWithDoor furniture must appear as 'F'");

        // Standard 80x24 terminal must render both 1v3 info AND the bottom South Wall without clipping
        let i18n = I18n::load(Locale::Ko);
        let backend = TestBackend::new(80, 24);
        let mut terminal = Terminal::new(backend).expect("TestBackend 80x24");
        terminal
            .draw(|frame| {
                render_replay(frame, &room, 1, &i18n, "logs/room_24.jsonl");
            })
            .expect("render_replay 80x24");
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
        assert!(screen.contains("###########################"), "Full 27-col wall row must fit in 80x24");
        assert!(screen.contains("출구 발견"), "Replay info must include discovered exit status");
    }
}
