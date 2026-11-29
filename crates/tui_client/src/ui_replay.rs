//! Post-combat top-down replay viewer rendering frames from `ReplayBuffer`
//! alongside the session health verdict and recent combat event log.

use game_core::SimulationWorld;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::widgets::{Block, Borders, Paragraph};
use ratatui::Frame;

use crate::i18n::I18n;
use crate::ui_fpv::render_log_panel;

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
        let mut lines = vec![s
            .replay_player_line
            .replace("{tick}", &f.tick.to_string())
            .replace("{x}", &format!("{:.2}", f.player_pos.x))
            .replace("{y}", &format!("{:.2}", f.player_pos.y))
            .replace("{look}", &format!("{:.0}", f.look_angle_deg))
            .replace("{state}", &f.player_state_label)];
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
}
