//! First-person view (`IN_FOV` threats + `OUT_OF_FOV` blind-spot audio radar),
//! timeline bar, and branching action menu rendering.

use game_core::fov::{audio_sector, classify_fov, relative_bearing_deg, AudioSector, FovVisibility};
use game_core::state::{Enemy, EnemyState};
use game_core::timeline::PlayerCommand;
use game_core::SimulationWorld;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::widgets::{Block, Borders, List, ListItem, Paragraph};
use ratatui::Frame;

pub fn render_fpv(
    frame: &mut Frame,
    world: &SimulationWorld,
    commands: &[PlayerCommand],
    selected_idx: usize,
) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(10),   // 1. 1st-Person FOV + Blind-spot Radar
            Constraint::Length(4), // 2. Timeline Bar
            Constraint::Length(10), // 3. Action Menu
        ])
        .split(frame.area());

    // 1. First-person FOV & blind-spot audio radar
    let fpv_lines = build_fpv_summary(world);
    let fpv_widget = Paragraph::new(fpv_lines).block(
        Block::default()
            .borders(Borders::ALL)
            .title(" 1인칭 시야뷰 (±55° FOV) & 사각 청각 레이더 "),
    );
    frame.render_widget(fpv_widget, chunks[0]);

    // 2. Timeline bar
    let escape_tag = if world.is_escape_unlocked() {
        " [ESCAPE UNLOCKED!]"
    } else {
        ""
    };
    let timeline_text = format!(
        "Tick: {} ({:.1}s) | HP: {}/{} | Look: {:.0}° | State: {:?}{}",
        world.tick,
        world.tick as f32 / 10.0,
        world.player.hp,
        world.player.max_hp,
        world.player.look_angle_deg,
        world.player.state,
        escape_tag
    );
    let timeline_widget = Paragraph::new(timeline_text).block(
        Block::default()
            .borders(Borders::ALL)
            .title(" 타임라인 바 "),
    );
    frame.render_widget(timeline_widget, chunks[1]);

    // 3. Branching action menu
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
            ListItem::new(format!("{prefix}{cmd:?}")).style(style)
        })
        .collect();

    let menu = List::new(items).block(
        Block::default()
            .borders(Borders::ALL)
            .title(" 선택지 메뉴 (↑/↓ 이동, Enter 실행, q 종료) "),
    );
    frame.render_widget(menu, chunks[2]);
}

fn build_fpv_summary(world: &SimulationWorld) -> String {
    let mut lines = Vec::new();
    let mut left_cues = 0;
    let mut right_cues = 0;
    let mut rear_cues = 0;

    lines.push("[IN_FOV 적 상태]".to_string());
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
                    " {target_mark}#{} {} ({:?}) | dist: {:.1}m | bearing: {:+.0}° | HP: {} | {}",
                    enemy.id,
                    enemy.name,
                    enemy.role,
                    dist,
                    bearing,
                    enemy.hp,
                    format_enemy_gauge(enemy)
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
    lines.push(format!(
        "[OUT_OF_FOV 청각 레이더]  좌측(L): {}  |  후방(REAR): {}  |  우측(R): {}",
        left_cues, rear_cues, right_cues
    ));

    if !world.pending_cues.is_empty() {
        lines.push(format!("[최근 사각 단서] {:?}", world.pending_cues));
    }

    lines.join("\n")
}

fn format_enemy_gauge(enemy: &Enemy) -> String {
    match enemy.state {
        EnemyState::Stalk => "STALK".to_string(),
        EnemyState::Advance { remaining_ticks } => format!("ADVANCE ({remaining_ticks}t)"),
        EnemyState::Telegraph { remaining_ticks } => format!("!TELEGRAPH ({remaining_ticks}t)!"),
        EnemyState::Strike { remaining_ticks } => format!("!!STRIKE ({remaining_ticks}t)!!"),
        EnemyState::Recover { remaining_ticks } => format!("RECOVER ({remaining_ticks}t)"),
        EnemyState::Stagger { remaining_ticks } => format!("STAGGER ({remaining_ticks}t)"),
        EnemyState::Blocked => "BLOCKED (Body Block)".to_string(),
        EnemyState::Neutralized => "NEUTRALIZED".to_string(),
    }
}
