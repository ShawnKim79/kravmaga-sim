//! Post-combat top-down replay viewer rendering frames from `ReplayBuffer`.

use game_core::SimulationWorld;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::widgets::{Block, Borders, Paragraph};
use ratatui::Frame;

use crate::i18n::I18n;

pub fn render_replay(frame: &mut Frame, world: &SimulationWorld, cursor: usize, i18n: &I18n) {
    let s = i18n.s();
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(10)])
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
}
