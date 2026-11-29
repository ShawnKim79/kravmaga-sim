//! Post-combat top-down replay viewer rendering frames from `ReplayBuffer`.

use game_core::SimulationWorld;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::widgets::{Block, Borders, Paragraph};
use ratatui::Frame;

pub fn render_replay(frame: &mut Frame, world: &SimulationWorld, cursor: usize) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(10)])
        .split(frame.area());

    let total = world.replay.frames().len();
    let header_text = format!(
        "전투 종료: {:?} | 리플레이 프레임 {}/{} (←/→ 이동, r 재시작, q 종료)",
        world.outcome,
        cursor + 1,
        total
    );
    let header = Paragraph::new(header_text)
        .block(Block::default().borders(Borders::ALL).title(" 결과 및 리플레이 "));
    frame.render_widget(header, chunks[0]);

    let body_text = if let Some(f) = world.replay.frames().get(cursor) {
        let mut lines = vec![format!(
            "Tick {} | Player pos=({:.2}, {:.2}) look={:.0}° state={}",
            f.tick, f.player_pos.x, f.player_pos.y, f.look_angle_deg, f.player_state_label
        )];
        for e in &f.enemies {
            lines.push(format!(
                "  Enemy #{} ({:?}) pos=({:.2}, {:.2}) HP={} state={}",
                e.id, e.role, e.pos.x, e.pos.y, e.hp, e.state_label
            ));
        }
        lines.join("\n")
    } else {
        "리플레이 프레임이 없습니다.".to_string()
    };

    let body = Paragraph::new(body_text).block(
        Block::default()
            .borders(Borders::ALL)
            .title(" 탑다운 리플레이 스냅샷 "),
    );
    frame.render_widget(body, chunks[1]);
}
