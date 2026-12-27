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
use game_core::timeline::{DecisionPoint, PlayerCommand, TICKS_PER_SECOND};
use game_core::SimulationWorld;
use i18n::{I18n, Locale};
use logger::SessionLogger;
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;

/// Continuous real-time Active-Pause state wrapper for the console TUI loop.
struct TuiSession {
    world: SimulationWorld,
    selected_idx: usize,
    replay_cursor: usize,
    rts_paused: bool,
    last_decision: Option<DecisionPoint>,
}

impl TuiSession {
    fn new(world: SimulationWorld) -> Self {
        let ongoing = world.outcome == GameOutcome::Ongoing;
        Self {
            world,
            selected_idx: 0,
            replay_cursor: 0,
            rts_paused: !ongoing,
            last_decision: None,
        }
    }

    fn reset(&mut self) {
        self.world = SimulationWorld::default_1v3_scenario();
        self.selected_idx = 0;
        self.replay_cursor = 0;
        self.rts_paused = false;
        self.last_decision = None;
    }

    fn toggle_pause(&mut self) {
        if self.world.outcome != GameOutcome::Ongoing {
            return;
        }
        self.rts_paused = !self.rts_paused;
        self.last_decision = None;
    }

    /// Advances a single real-time tick when unpaused, auto-pausing on any `DecisionPoint`.
    fn tick_realtime(&mut self) -> bool {
        if self.world.outcome != GameOutcome::Ongoing || self.rts_paused {
            return false;
        }
        let res = self.world.step_tick();
        if res.outcome != GameOutcome::Ongoing {
            self.rts_paused = true;
            self.last_decision = None;
        } else if let Some(dp) = res.paused_at {
            self.rts_paused = true;
            self.last_decision = Some(dp);
            self.selected_idx = 0;
        }
        true
    }

    /// Executes the currently selected command and advances until a Decision Point or continues
    /// in real-time if `run_until_decision()` returns `paused_at: None`.
    fn execute_selected_command(&mut self) -> bool {
        if self.world.outcome != GameOutcome::Ongoing {
            return false;
        }
        let commands = self.world.available_commands();
        let Some(cmd) = commands.get(self.selected_idx).cloned() else {
            return false;
        };
        let is_instant_select = matches!(cmd, PlayerCommand::SelectTarget { .. });
        self.world.apply_command(cmd);
        if is_instant_select {
            self.selected_idx = 0;
            return true;
        }

        let res = self.world.run_until_decision(40);
        if res.outcome != GameOutcome::Ongoing {
            self.rts_paused = true;
            self.last_decision = None;
        } else if let Some(dp) = res.paused_at {
            self.rts_paused = true;
            self.last_decision = Some(dp);
        } else {
            // No melee-range interrupt within the batch window: keep flowing in real-time.
            self.rts_paused = false;
            self.last_decision = None;
        }
        self.selected_idx = 0;
        true
    }
}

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
    let mut session = TuiSession::new(SimulationWorld::default_1v3_scenario());
    let mut logger = SessionLogger::default_logs_dir()?;
    logger.sync_world(&session.world)?;
    let tick_poll = Duration::from_millis(1000 / TICKS_PER_SECOND);

    loop {
        let commands = session.world.available_commands();
        if session.selected_idx >= commands.len() && !commands.is_empty() {
            session.selected_idx = commands.len() - 1;
        }
        let log_path = logger.display_path();

        terminal.draw(|frame| {
            if session.world.outcome == GameOutcome::Ongoing {
                ui_fpv::render_fpv(
                    frame,
                    &session.world,
                    &commands,
                    session.selected_idx,
                    i18n,
                    &log_path,
                );
            } else {
                ui_replay::render_replay(
                    frame,
                    &session.world,
                    session.replay_cursor,
                    i18n,
                    &log_path,
                );
            }
        })?;

        if event::poll(tick_poll)? {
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

                if session.world.outcome == GameOutcome::Ongoing {
                    match key.code {
                        KeyCode::Char('l') => {
                            i18n.toggle();
                        }
                        KeyCode::Up | KeyCode::Char('k') => {
                            session.selected_idx = session.selected_idx.saturating_sub(1);
                        }
                        KeyCode::Down | KeyCode::Char('j') => {
                            if !commands.is_empty() {
                                session.selected_idx =
                                    (session.selected_idx + 1).min(commands.len() - 1);
                            }
                        }
                        KeyCode::Char(' ') => {
                            session.toggle_pause();
                        }
                        KeyCode::Enter => {
                            if session.execute_selected_command() {
                                logger.sync_world(&session.world)?;
                            }
                        }
                        _ => {}
                    }
                } else {
                    let total = session.world.replay.frames().len();
                    match key.code {
                        KeyCode::Left | KeyCode::Char('h') => {
                            session.replay_cursor = session.replay_cursor.saturating_sub(1);
                        }
                        KeyCode::Right | KeyCode::Char('l') => {
                            if total > 0 {
                                session.replay_cursor = (session.replay_cursor + 1).min(total - 1);
                            }
                        }
                        KeyCode::Char('r') => {
                            logger.finalize(&session.world)?;
                            session.reset();
                            logger = SessionLogger::default_logs_dir()?;
                            logger.sync_world(&session.world)?;
                        }
                        _ => {}
                    }
                }
            }
        } else if session.tick_realtime() {
            logger.sync_world(&session.world)?;
        }
    }

    logger.finalize(&session.world)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use game_core::combat::MELEE_RANGE_M;
    use game_core::state::{Enemy, EnemyRole, Player, Vec2};

    #[test]
    fn tui_session_flows_realtime_and_pauses_on_melee_entry() {
        let mut session = TuiSession::new(SimulationWorld::default_1v3_scenario());
        assert!(!session.rts_paused);

        let mut ticks = 0;
        while !session.rts_paused && ticks < 30 {
            assert!(session.tick_realtime());
            ticks += 1;
        }
        assert!(session.rts_paused, "TUI session must auto-pause on melee-range entry");
        assert!(
            matches!(
                session.last_decision,
                Some(DecisionPoint::InFovThreatStarted { enemy_id: 1 })
            ),
            "Expected InFovThreatStarted for Engager #1, got {:?}",
            session.last_decision
        );
        let e1_dist = session.world.player.pos.distance(session.world.enemies[0].pos);
        assert!(e1_dist <= MELEE_RANGE_M);
    }

    #[test]
    fn tui_session_handles_run_until_decision_none_by_continuing_realtime() {
        let player = Player::new(Vec2::ZERO, 0.0, 100);
        // Circler at 3.0m stays outside MELEE_RANGE_M (1.5m) and inside ESCAPE_DISTANCE_M (4.0m) -> paused_at: None
        let enemy = Enemy::new(1, "MidCircler", Vec2::new(3.0, 0.0), 80, EnemyRole::Circler);
        let mut session = TuiSession::new(SimulationWorld::new(player, vec![enemy]));
        session.rts_paused = true;
        let turn_idx = session
            .world
            .available_commands()
            .iter()
            .position(|c| matches!(c, PlayerCommand::TurnHead { .. }))
            .expect("TurnHead command must be available");
        session.selected_idx = turn_idx;

        assert!(session.execute_selected_command());
        assert_eq!(session.world.outcome, GameOutcome::Ongoing);
        assert!(
            !session.rts_paused && session.last_decision.is_none(),
            "When run_until_decision returns paused_at: None, TUI must remain in real-time flow"
        );
        assert!(session.tick_realtime());
    }
}
