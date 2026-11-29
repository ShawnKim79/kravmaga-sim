//! Console TUI prototype entry point (`ratatui` + `crossterm`).

mod i18n;
mod logger;
mod ui_fpv;
mod ui_replay;

use std::env;
use std::io;
use std::time::Duration;

use crossterm::event::{self, Event, KeyCode, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use game_core::combat::GameOutcome;
use game_core::SimulationWorld;
use i18n::{I18n, Locale};
use logger::SessionLogger;
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;

fn main() -> io::Result<()> {
    let initial_locale = parse_cli_locale().unwrap_or(Locale::Ko);
    let mut i18n = I18n::load(initial_locale);

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let res = run_app(&mut terminal, &mut i18n);

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;

    res
}

fn parse_cli_locale() -> Option<Locale> {
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--lang" {
            if let Some(val) = args.next() {
                return Locale::from_arg(&val);
            }
        } else if let Some(val) = arg.strip_prefix("--lang=") {
            return Locale::from_arg(val);
        }
    }
    None
}

fn run_app(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    i18n: &mut I18n,
) -> io::Result<()> {
    let mut world = SimulationWorld::default_1v3_scenario();
    let mut logger = SessionLogger::default_logs_dir()?;
    logger.sync_world(&world)?;
    let mut selected_idx: usize = 0;
    let mut replay_cursor: usize = 0;

    loop {
        let commands = world.available_commands();
        if selected_idx >= commands.len() && !commands.is_empty() {
            selected_idx = commands.len() - 1;
        }
        let log_path = logger.display_path();

        terminal.draw(|frame| {
            if world.outcome == GameOutcome::Ongoing {
                ui_fpv::render_fpv(frame, &world, &commands, selected_idx, i18n, &log_path);
            } else {
                ui_replay::render_replay(frame, &world, replay_cursor, i18n, &log_path);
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

                if matches!(key.code, KeyCode::Char('L') | KeyCode::Tab) {
                    i18n.toggle();
                    continue;
                }

                if world.outcome == GameOutcome::Ongoing {
                    match key.code {
                        KeyCode::Char('l') => {
                            i18n.toggle();
                        }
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
                                logger.sync_world(&world)?;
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
                            logger.finalize(&world)?;
                            world = SimulationWorld::default_1v3_scenario();
                            logger = SessionLogger::default_logs_dir()?;
                            logger.sync_world(&world)?;
                            selected_idx = 0;
                            replay_cursor = 0;
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    logger.finalize(&world)?;
    Ok(())
}
