//! Console TUI prototype entry point (`ratatui` + `crossterm`).

mod ui_fpv;
mod ui_replay;

use std::io;
use std::time::Duration;

use crossterm::event::{self, Event, KeyCode, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use game_core::combat::GameOutcome;
use game_core::SimulationWorld;
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;

fn main() -> io::Result<()> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let res = run_app(&mut terminal);

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;

    res
}

fn run_app(terminal: &mut Terminal<CrosstermBackend<io::Stdout>>) -> io::Result<()> {
    let mut world = SimulationWorld::default_1v3_scenario();
    let mut selected_idx: usize = 0;
    let mut replay_cursor: usize = 0;

    loop {
        let commands = world.available_commands();
        if selected_idx >= commands.len() && !commands.is_empty() {
            selected_idx = commands.len() - 1;
        }

        terminal.draw(|frame| {
            if world.outcome == GameOutcome::Ongoing {
                ui_fpv::render_fpv(frame, &world, &commands, selected_idx);
            } else {
                ui_replay::render_replay(frame, &world, replay_cursor);
            }
        })?;

        if event::poll(Duration::from_millis(100))? {
            if let Event::Key(key) = event::read()? {
                if key.kind != KeyEventKind::Press {
                    continue;
                }

                if key.code == KeyCode::Char('q') {
                    break;
                }

                if world.outcome == GameOutcome::Ongoing {
                    match key.code {
                        KeyCode::Up | KeyCode::Char('k') => {
                            selected_idx = selected_idx.saturating_sub(1);
                        }
                        KeyCode::Down | KeyCode::Char('j') => {
                            if !commands.is_empty() {
                                selected_idx = (selected_idx + 1).min(commands.len() - 1);
                            }
                        }
                        KeyCode::Enter | KeyCode::Char(' ') => {
                            if let Some(cmd) = commands.get(selected_idx).cloned() {
                                world.apply_command(cmd);
                                world.run_until_decision(40);
                                selected_idx = 0;
                            }
                        }
                        _ => {}
                    }
                } else {
                    let total = world.replay.frames().len();
                    match key.code {
                        KeyCode::Left | KeyCode::Char('h') => {
                            replay_cursor = replay_cursor.saturating_sub(1);
                        }
                        KeyCode::Right | KeyCode::Char('l') => {
                            if total > 0 {
                                replay_cursor = (replay_cursor + 1).min(total - 1);
                            }
                        }
                        KeyCode::Char('r') => {
                            world = SimulationWorld::default_1v3_scenario();
                            selected_idx = 0;
                            replay_cursor = 0;
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    Ok(())
}
