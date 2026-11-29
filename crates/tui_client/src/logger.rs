//! Session file logger (`logs/combat_<unix_ms>.jsonl`) for `tui_client`.
//!
//! Automatically creates the `logs/` directory on startup, streams newly emitted
//! [`CombatLogEntry`] records and detected [`AnomalyKind`] alerts after every
//! command/tick batch with immediate `flush()`, and appends [`ReplayBuffer`] frames
//! plus the aggregated [`CombatHealthReport`] when combat ends or the session closes.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use game_core::combat::GameOutcome;
use game_core::{AnomalyKind, SimulationWorld};
use serde_json::json;

/// Default directory where session JSONL logs are persisted.
pub const DEFAULT_LOG_DIR: &str = "logs";

/// File-level verdict tag when zero simulation invariant violations exist.
pub const HEALTH_STATUS_HEALTHY: &str = "HEALTHY";

/// File-level verdict tag when one or more simulation anomalies were detected.
pub const HEALTH_STATUS_ANOMALY: &str = "ANOMALY_DETECTED";

/// Maps a boolean health flag to its canonical file status label.
pub fn health_status_label(is_healthy: bool) -> &'static str {
    if is_healthy {
        HEALTH_STATUS_HEALTHY
    } else {
        HEALTH_STATUS_ANOMALY
    }
}

/// Incremental JSONL writer for a single combat session.
pub struct SessionLogger<W: Write = BufWriter<File>> {
    writer: W,
    log_path: PathBuf,
    session_id: String,
    header_written: bool,
    written_log_count: usize,
    written_anomaly_seqs: Vec<u64>,
    logged_live_anomalies: Vec<AnomalyKind>,
    finalized: bool,
}

impl SessionLogger<BufWriter<File>> {
    /// Creates `logs/` if needed and opens a fresh `logs/combat_<unix_ms>.jsonl` file.
    pub fn default_logs_dir() -> io::Result<Self> {
        Self::in_dir(DEFAULT_LOG_DIR)
    }

    /// Creates `dir` if needed and opens a unique `combat_<unix_ms>.jsonl` session file inside it.
    pub fn in_dir(dir: impl AsRef<Path>) -> io::Result<Self> {
        let dir = dir.as_ref();
        fs::create_dir_all(dir)?;

        let unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();

        let (file, log_path, session_id) = open_unique_session_file(dir, unix_ms)?;
        Ok(Self::from_parts(BufWriter::new(file), log_path, session_id))
    }
}

impl<W: Write> SessionLogger<W> {
    fn from_parts(writer: W, log_path: PathBuf, session_id: String) -> Self {
        Self {
            writer,
            log_path,
            session_id,
            header_written: false,
            written_log_count: 0,
            written_anomaly_seqs: Vec::new(),
            logged_live_anomalies: Vec::new(),
            finalized: false,
        }
    }

    /// Creates a `SessionLogger` backed by an arbitrary `Write` sink (e.g. an in-memory buffer).
    #[cfg(test)]
    pub fn with_writer(
        writer: W,
        log_path: impl Into<PathBuf>,
        session_id: impl Into<String>,
    ) -> Self {
        Self::from_parts(writer, log_path.into(), session_id.into())
    }

    /// Consumes the logger and returns the underlying writer for inspection in tests.
    #[cfg(test)]
    pub fn into_inner(self) -> W {
        self.writer
    }

    /// Returns the filesystem path of the active session log file.
    #[cfg(test)]
    pub fn path(&self) -> &Path {
        &self.log_path
    }

    /// Returns a normalized forward-slash path string suitable for UI display and JSON records.
    pub fn display_path(&self) -> String {
        self.log_path.to_string_lossy().replace('\\', "/")
    }

    /// Appends any newly emitted `CombatLogEntry` records and anomaly alerts from `world`,
    /// writes a tick health verdict snapshot, and immediately flushes the underlying stream.
    ///
    /// When `world.outcome != GameOutcome::Ongoing`, this also writes the full replay frames
    /// and final [`game_core::CombatHealthReport`] once.
    pub fn sync_world(&mut self, world: &SimulationWorld) -> io::Result<()> {
        let report = world.health_report();
        let world_status = health_status_label(report.is_healthy);
        let mut wrote_any = false;

        if !self.header_written {
            let start_line = json!({
                "record_type": "session_start",
                "session_id": self.session_id,
                "log_path": self.display_path(),
                "tick": world.tick,
                "health_status": world_status,
            });
            writeln!(self.writer, "{start_line}")?;
            self.header_written = true;
            wrote_any = true;
        }

        if self.written_log_count < world.combat_logs.len() {
            for entry in &world.combat_logs[self.written_log_count..] {
                let entry_status = health_status_label(!entry.is_anomaly());
                let raw = entry.to_json_line();
                if let Some(rest) = raw.strip_prefix('{') {
                    writeln!(
                        self.writer,
                        "{{\"record_type\":\"combat_log\",\"health_status\":\"{entry_status}\",{rest}"
                    )?;
                } else {
                    let fallback = json!({
                        "record_type": "combat_log",
                        "health_status": entry_status,
                        "raw": raw,
                    });
                    writeln!(self.writer, "{fallback}")?;
                }
                wrote_any = true;
            }
            self.written_log_count = world.combat_logs.len();
        }

        // Explicitly append newly observed structured anomaly entries from `world.anomalies()`.
        for anomaly_entry in world.anomalies() {
            if !self.written_anomaly_seqs.contains(&anomaly_entry.seq) {
                if let Some(ref kind) = anomaly_entry.anomaly {
                    let alert = json!({
                        "record_type": "anomaly_alert",
                        "health_status": HEALTH_STATUS_ANOMALY,
                        "seq": anomaly_entry.seq,
                        "tick": anomaly_entry.tick,
                        "anomaly_code": kind.code(),
                        "description": kind.description(),
                    });
                    writeln!(self.writer, "{alert}")?;
                    wrote_any = true;
                }
                self.written_anomaly_seqs.push(anomaly_entry.seq);
            }
        }

        // Also capture any live invariant violation detected by `health_report()` even if
        // `audit_anomalies()` was not invoked after direct state mutation.
        let logged_kinds: Vec<&AnomalyKind> = world
            .anomalies()
            .into_iter()
            .filter_map(|e| e.anomaly.as_ref())
            .collect();
        for kind in &report.anomalies {
            if !logged_kinds.contains(&kind) && !self.logged_live_anomalies.contains(kind) {
                let alert = json!({
                    "record_type": "anomaly_alert",
                    "health_status": HEALTH_STATUS_ANOMALY,
                    "seq": null,
                    "tick": world.tick,
                    "anomaly_code": kind.code(),
                    "description": kind.description(),
                });
                writeln!(self.writer, "{alert}")?;
                self.logged_live_anomalies.push(kind.clone());
                wrote_any = true;
            }
        }

        if wrote_any {
            let status_snapshot = json!({
                "record_type": "health_status",
                "tick": report.tick,
                "outcome": format!("{:?}", report.outcome),
                "health_status": world_status,
                "is_healthy": report.is_healthy,
                "anomaly_count": report.anomaly_count,
                "total_log_entries": report.total_log_entries,
                "min_observed_distance_m": report.min_observed_distance_m.filter(|d| d.is_finite()),
            });
            writeln!(self.writer, "{status_snapshot}")?;
        }

        if world.outcome != GameOutcome::Ongoing && !self.finalized {
            self.write_final_summary(world)?;
        } else if wrote_any {
            self.writer.flush()?;
        }

        Ok(())
    }

    /// Flushes any pending combat logs and writes the session's `ReplayBuffer` JSONL frames
    /// and final `CombatHealthReport` summary if not yet finalized.
    pub fn finalize(&mut self, world: &SimulationWorld) -> io::Result<()> {
        self.sync_world(world)?;
        if !self.finalized {
            self.write_final_summary(world)?;
        }
        Ok(())
    }

    fn write_final_summary(&mut self, world: &SimulationWorld) -> io::Result<()> {
        for line in world.replay.to_json_lines().lines() {
            if serde_json::from_str::<serde_json::Value>(line).is_ok() {
                if let Some(rest) = line.strip_prefix('{') {
                    writeln!(self.writer, "{{\"record_type\":\"replay_frame\",{rest}")?;
                    continue;
                }
            }
            let safe_line = json!({
                "record_type": "replay_frame",
                "raw": line,
            });
            writeln!(self.writer, "{safe_line}")?;
        }

        let report = world.health_report();
        let status = health_status_label(report.is_healthy);
        let summary_escaped = serde_json::to_string(&report.summary())
            .unwrap_or_else(|_| format!("\"{}\"", status));
        let raw_report = report.to_json();
        if let Some(rest) = raw_report.strip_prefix('{') {
            writeln!(
                self.writer,
                "{{\"record_type\":\"health_report\",\"health_status\":\"{status}\",\"summary\":{summary_escaped},{rest}"
            )?;
        } else {
            let fallback = json!({
                "record_type": "health_report",
                "health_status": status,
                "summary": report.summary(),
            });
            writeln!(self.writer, "{fallback}")?;
        }

        self.finalized = true;
        self.writer.flush()
    }
}

fn open_unique_session_file(
    dir: &Path,
    unix_ms: u128,
) -> io::Result<(File, PathBuf, String)> {
    for suffix in 0u32..10_000 {
        let session_id = if suffix == 0 {
            format!("combat_{unix_ms}")
        } else {
            format!("combat_{unix_ms}_{suffix}")
        };
        let path = dir.join(format!("{session_id}.jsonl"));
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => return Ok((file, path, session_id)),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "unable to allocate unique combat session log filename",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use game_core::state::{Direction, Enemy, EnemyRole, Player, Vec2};
    use game_core::timeline::PlayerCommand;

    #[test]
    fn buffer_logger_records_incremental_ticks_replay_and_healthy_status() {
        let mut world = SimulationWorld::default_1v3_scenario();
        let mut logger = SessionLogger::with_writer(
            Vec::<u8>::new(),
            "logs/combat_test_healthy.jsonl",
            "combat_test_healthy",
        );

        logger.sync_world(&world).expect("initial sync must succeed");

        world.apply_command(PlayerCommand::SelectTarget { target_id: 1 });
        world.run_until_decision(20);
        logger.sync_world(&world).expect("command sync must succeed");

        world.apply_command(PlayerCommand::TurnHead {
            dir: Direction::Left,
        });
        world.run_until_decision(20);
        logger.finalize(&world).expect("finalize must succeed");

        let output = String::from_utf8(logger.into_inner()).expect("valid utf8 jsonl");
        let lines: Vec<serde_json::Value> = output
            .lines()
            .map(|l| serde_json::from_str(l).expect("every JSONL line must be valid JSON"))
            .collect();

        assert!(lines.iter().any(|v| v["record_type"] == "session_start"));
        assert!(lines.iter().any(|v| {
            v["record_type"] == "combat_log"
                && v["category"] == "COMMAND"
                && v["health_status"] == HEALTH_STATUS_HEALTHY
        }));
        assert!(lines
            .iter()
            .any(|v| v["record_type"] == "combat_log" && v["category"] == "TICK"));
        assert!(lines.iter().any(|v| v["record_type"] == "replay_frame"));
        assert!(!lines.iter().any(|v| v["record_type"] == "anomaly_alert"));

        let health_report = lines
            .iter()
            .find(|v| v["record_type"] == "health_report")
            .expect("must contain final health_report");
        assert_eq!(health_report["health_status"], HEALTH_STATUS_HEALTHY);
        assert_eq!(health_report["is_healthy"], true);
        assert_eq!(health_report["anomaly_count"], 0);
    }

    #[test]
    fn temp_dir_logger_creates_directory_flushes_anomalies_and_auto_finalizes_on_victory() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let temp_root = std::env::temp_dir().join(format!("krav_maga_sim_logger_test_{unique}"));
        let nested_logs = temp_root.join("logs");

        let mut player = Player::new(Vec2::ZERO, 0.0, 100);
        player.target_id = Some(1);
        let enemy = Enemy::new(1, "Target", Vec2::new(0.45, 0.0), 15, EnemyRole::Engager);
        let mut world = SimulationWorld::new(player, vec![enemy]);

        let mut logger =
            SessionLogger::in_dir(&nested_logs).expect("must auto-create nested logs dir");
        assert!(nested_logs.is_dir());
        let log_path = logger.path().to_path_buf();
        assert!(log_path.is_file());

        logger.sync_world(&world).expect("initial sync");

        // Inject a distance violation anomaly (< 0.35m) and audit so `world.anomalies()` captures it.
        world.enemies[0].pos = Vec2::new(0.10, 0.0);
        world.audit_anomalies();
        logger.sync_world(&world).expect("anomaly sync");

        // Verify immediate flush to disk BEFORE combat ends or logger drops.
        let mid_disk = fs::read_to_string(&log_path).expect("read mid-session log file");
        assert!(mid_disk.contains("\"health_status\":\"ANOMALY_DETECTED\""));
        assert!(mid_disk.contains("\"MIN_DISTANCE_VIOLATION\""));

        // Restore valid clinch range (<= 0.5m) and grapple (15 dmg, bypasses guard) -> VictoryAllNeutralized.
        world.enemies[0].pos = Vec2::new(0.45, 0.0);
        world.apply_command(PlayerCommand::Grapple { target_id: 1 });
        while world.outcome == GameOutcome::Ongoing {
            let res = world.run_until_decision(20);
            if res.outcome == GameOutcome::Ongoing {
                world.apply_command(PlayerCommand::Continue);
            }
        }
        logger
            .sync_world(&world)
            .expect("victory sync must auto-finalize replay and health report");
        // Calling finalize again on exit must be idempotent (no duplicate health_report).
        logger
            .finalize(&world)
            .expect("idempotent finalize after victory");

        // Rapid second session in the same directory must allocate a distinct filename.
        let second_logger =
            SessionLogger::in_dir(&nested_logs).expect("second session file in same dir");
        assert_ne!(log_path, second_logger.path());
        drop(second_logger);

        let final_disk = fs::read_to_string(&log_path).expect("read finalized log file");
        let parsed: Vec<serde_json::Value> = final_disk
            .lines()
            .map(|l| serde_json::from_str(l).expect("valid JSON line"))
            .collect();

        assert!(parsed.iter().any(|v| {
            v["record_type"] == "anomaly_alert"
                && v["health_status"] == HEALTH_STATUS_ANOMALY
                && v["anomaly_code"] == "MIN_DISTANCE_VIOLATION"
        }));
        assert!(parsed.iter().any(|v| v["record_type"] == "replay_frame"));

        let reports: Vec<&serde_json::Value> = parsed
            .iter()
            .filter(|v| v["record_type"] == "health_report")
            .collect();
        assert_eq!(reports.len(), 1, "health_report must be written once");
        assert_eq!(reports[0]["health_status"], HEALTH_STATUS_ANOMALY);
        assert_eq!(reports[0]["is_healthy"], false);
        assert_eq!(reports[0]["outcome"], "VictoryAllNeutralized");

        let _ = fs::remove_dir_all(&temp_root);
    }

    #[test]
    fn live_unlogged_anomaly_and_nan_replay_still_produce_valid_jsonl() {
        let mut world = SimulationWorld::default_1v3_scenario();
        // Mutate state directly without calling `audit_anomalies()` and corrupt replay frame with NaN.
        world.player.hp = -5;
        world.player.pos = Vec2::new(f32::NAN, 0.0);
        world
            .replay
            .record(world.tick + 1, &world.player, &world.enemies);

        let mut logger =
            SessionLogger::with_writer(Vec::<u8>::new(), "logs/nan_test.jsonl", "nan_test");
        logger
            .finalize(&world)
            .expect("finalize with live anomaly and NaN replay");

        let raw = String::from_utf8(logger.into_inner()).expect("utf8");
        let parsed: Vec<serde_json::Value> = raw
            .lines()
            .map(|l| serde_json::from_str(l).expect("every line must remain valid JSON"))
            .collect();

        assert!(parsed.iter().any(|v| {
            v["record_type"] == "anomaly_alert"
                && v["health_status"] == HEALTH_STATUS_ANOMALY
                && v["anomaly_code"] == "INVALID_HP_RANGE"
        }));
        assert!(parsed.iter().any(|v| {
            v["record_type"] == "anomaly_alert"
                && v["health_status"] == HEALTH_STATUS_ANOMALY
                && v["anomaly_code"] == "NON_FINITE_SPATIAL_STATE"
        }));
        let report = parsed
            .iter()
            .find(|v| v["record_type"] == "health_report")
            .expect("health_report present");
        assert_eq!(report["health_status"], HEALTH_STATUS_ANOMALY);
    }
}
