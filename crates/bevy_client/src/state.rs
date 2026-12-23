//! Client state resources: `SimulationWorld` wrapper, camera modes, HUD data snapshots,
//! localization toggle, and post-combat 3D `ReplayController`.

use std::time::Duration;

use bevy::prelude::*;
use game_core::combat::{GameOutcome, MELEE_RANGE_M};
use game_core::fov::{audio_sector, classify_fov, relative_bearing_deg, AudioSector, BlindSpotCue, FovVisibility};
use game_core::log::{AnomalyKind, CombatEvent, CombatHealthReport};
use game_core::replay::{ReplayBuffer, ReplayFrame};
use game_core::state::{
    Direction, EnemyRole, EnemyState, EntityId, Player, PlayerState, StrikeTechnique, StrikeZone,
    Vec2 as SimVec2,
};
use game_core::timeline::{DecisionPoint, PlayerCommand, TICKS_PER_SECOND};
use game_core::SimulationWorld;

/// Active camera perspective during live combat (`C` toggles 1st <-> 3rd person).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LiveCameraMode {
    FirstPerson,
    #[default]
    ThirdPerson,
}

impl LiveCameraMode {
    pub fn toggle(self) -> Self {
        match self {
            Self::FirstPerson => Self::ThirdPerson,
            Self::ThirdPerson => Self::FirstPerson,
        }
    }
}

/// Active camera perspective during post-combat 3D replay (`C` toggles Orbit <-> TopDown).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReplayCameraMode {
    #[default]
    ThirdPersonOrbit,
    TopDown,
}

impl ReplayCameraMode {
    pub fn toggle(self) -> Self {
        match self {
            Self::ThirdPersonOrbit => Self::TopDown,
            Self::TopDown => Self::ThirdPersonOrbit,
        }
    }
}

/// UI display language (`Ko` when Korean glyph font is available, toggleable via `Tab` / `L`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UiLocale {
    #[default]
    Ko,
    En,
}

impl UiLocale {
    pub fn toggle(self) -> Self {
        match self {
            Self::Ko => Self::En,
            Self::En => Self::Ko,
        }
    }
}

/// Playback controller for post-combat 3D replay (`GameOutcome != Ongoing`).
#[derive(Debug, Clone)]
pub struct ReplayController {
    pub cursor: usize,
    pub playing: bool,
    pub step_timer: Timer,
    pub camera_mode: ReplayCameraMode,
    pub orbit_angle_rad: f32,
}

impl Default for ReplayController {
    fn default() -> Self {
        Self {
            cursor: 0,
            playing: false,
            step_timer: Timer::new(
                Duration::from_millis(1000 / TICKS_PER_SECOND),
                TimerMode::Repeating,
            ),
            camera_mode: ReplayCameraMode::ThirdPersonOrbit,
            orbit_angle_rad: 0.65,
        }
    }
}

impl ReplayController {
    pub fn reset(&mut self) {
        self.cursor = 0;
        self.playing = false;
        self.step_timer.reset();
    }

    pub fn clamp_to_len(&mut self, total_frames: usize) {
        if total_frames == 0 {
            self.cursor = 0;
            self.playing = false;
        } else if self.cursor >= total_frames {
            self.cursor = total_frames - 1;
        }
    }

    pub fn step_prev(&mut self, total_frames: usize) {
        self.playing = false;
        self.clamp_to_len(total_frames);
        self.cursor = self.cursor.saturating_sub(1);
    }

    pub fn step_next(&mut self, total_frames: usize) {
        self.playing = false;
        if total_frames > 0 {
            self.cursor = (self.cursor + 1).min(total_frames - 1);
        }
    }

    pub fn toggle_autoplay(&mut self, total_frames: usize) {
        if total_frames == 0 {
            self.playing = false;
            return;
        }
        if !self.playing && self.cursor + 1 >= total_frames {
            // Restart from frame 0 when pressing Space at the end of replay.
            self.cursor = 0;
        }
        self.playing = !self.playing;
        self.step_timer.reset();
    }

    pub fn advance_by_delta(&mut self, delta: Duration, total_frames: usize) {
        if total_frames == 0 {
            self.playing = false;
            self.cursor = 0;
            return;
        }
        if self.playing {
            self.step_timer.tick(delta);
            let steps = self.step_timer.times_finished_this_tick() as usize;
            if steps > 0 {
                let next = self.cursor + steps;
                if next >= total_frames - 1 {
                    self.cursor = total_frames - 1;
                    self.playing = false;
                } else {
                    self.cursor = next;
                }
            }
        }
    }
}

/// High-level application lifecycle phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AppPhase {
    #[default]
    Title,
    Playing,
}

/// Primary Bevy resource driving the 3D simulation scene, HUD, and post-combat replay.
#[derive(Resource)]
pub struct ClientState {
    pub phase: AppPhase,
    pub world: SimulationWorld,
    pub enemy_count_preset: usize,
    pub selected_idx: usize,
    pub live_camera: LiveCameraMode,
    pub locale: UiLocale,
    pub replay: ReplayController,
    /// RTS Active-Pause state: `false` = live ticks flowing, `true` = interrupted for player decision.
    pub rts_paused: bool,
    pub rts_tick_accum_s: f32,
    pub last_interrupt: Option<DecisionPoint>,
    /// When `true`, visual transforms & poses snap immediately without smoothing lag (e.g. on reset/step).
    pub snap_visuals: bool,
    was_replay_mode: bool,
}

impl Default for ClientState {
    fn default() -> Self {
        let mut state = Self::from_world(SimulationWorld::default_1v3_scenario());
        state.phase = AppPhase::Title;
        state
    }
}

impl ClientState {
    pub fn from_world(world: SimulationWorld) -> Self {
        let is_replay = world.outcome != GameOutcome::Ongoing;
        let enemy_count_preset = world.enemies.len().clamp(1, 3);
        Self {
            phase: AppPhase::Playing,
            world,
            enemy_count_preset,
            selected_idx: 0,
            live_camera: LiveCameraMode::ThirdPerson,
            locale: UiLocale::Ko,
            replay: ReplayController::default(),
            rts_paused: false,
            rts_tick_accum_s: 0.0,
            last_interrupt: None,
            snap_visuals: true,
            was_replay_mode: is_replay,
        }
    }

    pub fn is_title_phase(&self) -> bool {
        self.phase == AppPhase::Title
    }

    pub fn is_replay_mode(&self) -> bool {
        self.phase == AppPhase::Playing && self.world.outcome != GameOutcome::Ongoing
    }

    pub fn select_title_preset(&mut self, count: usize) {
        let clamped = count.clamp(1, 3);
        self.enemy_count_preset = clamped;
        self.world = SimulationWorld::preset_scenario(clamped);
        self.selected_idx = 0;
        self.replay.reset();
        self.snap_visuals = true;
        self.was_replay_mode = false;
    }

    pub fn start_combat_from_title(&mut self) {
        self.world = SimulationWorld::preset_scenario(self.enemy_count_preset);
        self.phase = AppPhase::Playing;
        self.selected_idx = 0;
        self.replay.reset();
        self.rts_paused = false;
        self.rts_tick_accum_s = 0.0;
        self.last_interrupt = None;
        self.snap_visuals = true;
        self.was_replay_mode = false;
    }

    pub fn return_to_title(&mut self) {
        self.phase = AppPhase::Title;
        self.world = SimulationWorld::preset_scenario(self.enemy_count_preset);
        self.selected_idx = 0;
        self.replay.reset();
        self.rts_paused = false;
        self.rts_tick_accum_s = 0.0;
        self.last_interrupt = None;
        self.snap_visuals = true;
        self.was_replay_mode = false;
    }

    pub fn restart_with_preset(&mut self, count: usize) {
        let clamped = count.clamp(1, 3);
        self.enemy_count_preset = clamped;
        self.phase = AppPhase::Playing;
        self.world = SimulationWorld::preset_scenario(clamped);
        self.selected_idx = 0;
        self.replay.reset();
        self.rts_paused = false;
        self.rts_tick_accum_s = 0.0;
        self.last_interrupt = None;
        self.snap_visuals = true;
        self.was_replay_mode = false;
    }

    pub fn restart_default_scenario(&mut self) {
        self.restart_with_preset(self.enemy_count_preset);
    }

    /// Executes `cmd` against `SimulationWorld` and resumes RTS flow until the next interrupt.
    pub fn execute_command(&mut self, cmd: PlayerCommand) {
        if self.is_replay_mode() {
            return;
        }
        let is_instant_select = matches!(cmd, PlayerCommand::SelectTarget { .. });
        self.world.apply_command(cmd);
        if !is_instant_select {
            self.rts_paused = false;
            self.last_interrupt = None;
            self.rts_tick_accum_s = 0.0;
        }
        self.selected_idx = 0;
        self.sync_mode_transition();
    }

    /// Advances RTS simulation ticks when unpaused and triggers Active-Pause interrupts on key combat moments.
    pub fn step_rts_frame(&mut self, dt_secs: f32) {
        if self.phase != AppPhase::Playing || self.is_replay_mode() || self.rts_paused {
            return;
        }
        const RTS_TICK_INTERVAL_S: f32 = 0.14;
        self.rts_tick_accum_s += dt_secs.min(0.25);

        while self.rts_tick_accum_s >= RTS_TICK_INTERVAL_S {
            self.rts_tick_accum_s -= RTS_TICK_INTERVAL_S;

            let had_enemy_in_melee = self
                .world
                .enemies
                .iter()
                .any(|e| e.is_active() && self.world.player.pos.distance(e.pos) <= MELEE_RANGE_M);

            let res = self.world.step_tick();

            if res.outcome != GameOutcome::Ongoing {
                self.rts_paused = true;
                self.last_interrupt = None;
                break;
            }

            let now_enemy_in_melee = self
                .world
                .enemies
                .iter()
                .any(|e| e.is_active() && self.world.player.pos.distance(e.pos) <= MELEE_RANGE_M);
            let entered_melee_unengaged = !had_enemy_in_melee
                && now_enemy_in_melee
                && matches!(
                    self.world.player.state,
                    PlayerState::Observe | PlayerState::TargetSelect
                );

            if let Some(dp) = res.paused_at {
                self.rts_paused = true;
                self.last_interrupt = Some(dp);
                self.selected_idx = 0;
                break;
            } else if entered_melee_unengaged {
                let nearest_id = self
                    .world
                    .enemies
                    .iter()
                    .filter(|e| e.is_active())
                    .min_by(|a, b| {
                        self.world
                            .player
                            .pos
                            .distance(a.pos)
                            .total_cmp(&self.world.player.pos.distance(b.pos))
                    })
                    .map(|e| e.id)
                    .unwrap_or(1);
                self.rts_paused = true;
                self.last_interrupt = Some(DecisionPoint::InFovThreatStarted {
                    enemy_id: nearest_id,
                });
                self.selected_idx = 0;
                break;
            }
        }
        self.sync_mode_transition();
    }

    pub fn format_interrupt_banner(&self) -> String {
        if !self.rts_paused {
            return match self.locale {
                UiLocale::Ko => "▶ RTS 실시간 진행 중 (Space: 수동 일시정지)".to_string(),
                UiLocale::En => "▶ RTS Live (Space: Manual Pause)".to_string(),
            };
        }
        match (&self.last_interrupt, self.locale) {
            (Some(DecisionPoint::InFovThreatStarted { enemy_id }), UiLocale::Ko) => {
                format!("⚡ 인터럽트: #{enemy_id} 적 근접/공격 예고 — 대응 선택!")
            }
            (Some(DecisionPoint::InFovThreatStarted { enemy_id }), UiLocale::En) => {
                format!("⚡ INTERRUPT: #{enemy_id} Threat in range / Telegraphing!")
            }
            (Some(DecisionPoint::BlindSpotAudioCue { enemy_id }), UiLocale::Ko) => {
                format!("⚡ 인터럽트: 사각지대 #{enemy_id} 위협 감지 — 시선/이탈 선택!")
            }
            (Some(DecisionPoint::BlindSpotAudioCue { enemy_id }), UiLocale::En) => {
                format!("⚡ INTERRUPT: Blind-Spot #{enemy_id} Threat Detected!")
            }
            (Some(DecisionPoint::PlayerActionComplete), UiLocale::Ko) => {
                "⏸ 인터럽트: 동작 완료 — 다음 행동 선택 (Space: 재개)".to_string()
            }
            (Some(DecisionPoint::PlayerActionComplete), UiLocale::En) => {
                "⏸ INTERRUPT: Action Complete — Choose Next (Space: Resume)".to_string()
            }
            (Some(DecisionPoint::ThirdPartyIntercept { intruder_id }), UiLocale::Ko) => {
                format!("⚡ 인터럽트: #{intruder_id} 제3자 난입 — 방어/이탈 선택!")
            }
            (Some(DecisionPoint::ThirdPartyIntercept { intruder_id }), UiLocale::En) => {
                format!("⚡ INTERRUPT: #{intruder_id} Third-Party Intercept!")
            }
            (None, UiLocale::Ko) => "⏸ 수동 일시정지 — 행동 선택 또는 Space 재개".to_string(),
            (None, UiLocale::En) => "⏸ Paused — Select Command or Space to Resume".to_string(),
        }
    }

    pub fn execute_selected_command(&mut self) {
        let cmds = self.world.available_commands();
        if cmds.is_empty() {
            return;
        }
        let idx = self.selected_idx.min(cmds.len() - 1);
        let cmd = cmds[idx].clone();
        self.execute_command(cmd);
    }

    pub fn sync_mode_transition(&mut self) {
        let now_replay = self.is_replay_mode();
        if now_replay && !self.was_replay_mode {
            self.replay.cursor = 0;
            self.replay.playing = true;
            self.replay.step_timer.reset();
            self.snap_visuals = true;
        }
        self.was_replay_mode = now_replay;

        let cmds_len = self.world.available_commands().len();
        if cmds_len > 0 && self.selected_idx >= cmds_len {
            self.selected_idx = cmds_len - 1;
        }
        self.replay.clamp_to_len(self.world.replay.frames().len());
    }

    pub fn active_replay_frame(&self) -> Option<&ReplayFrame> {
        replay_frame_at(&self.world.replay, self.replay.cursor)
    }

    /// Fractional sub-tick progress (`0.0..=1.0`) between `replay.cursor` and `replay.cursor + 1`
    /// during smooth replay auto-play (`0.0` when paused / manual frame-stepping).
    pub fn replay_sub_tick_alpha(&self) -> f32 {
        if !self.is_replay_mode() || !self.replay.playing {
            return 0.0;
        }
        let total = self.world.replay.frames().len();
        if total == 0 || self.replay.cursor + 1 >= total {
            0.0
        } else {
            self.replay.step_timer.fraction().clamp(0.0, 1.0)
        }
    }

    /// Normalized `[0.0, 1.0]` action progress across a contiguous multi-tick player state run in replay.
    pub fn replay_player_action_phase(&self) -> Option<f32> {
        let frames = self.world.replay.frames();
        if frames.is_empty() {
            return None;
        }
        let idx = self.replay.cursor.min(frames.len() - 1);
        let label = frames[idx].player_pose_label.as_str();
        if matches!(label, "OBSERVE" | "TARGET_SELECT") {
            return None;
        }
        let mut start = idx;
        while start > 0 && frames[start - 1].player_pose_label == label {
            start -= 1;
        }
        let mut end = idx;
        while end + 1 < frames.len() && frames[end + 1].player_pose_label == label {
            end += 1;
        }
        let span = (end - start + 1) as f32;
        let alpha = self.replay_sub_tick_alpha();
        Some((((idx - start) as f32 + alpha) / span).clamp(0.0, 1.0))
    }

    /// Normalized `[0.0, 1.0]` action progress across a contiguous multi-tick enemy state run in replay.
    pub fn replay_enemy_action_phase(&self, enemy_id: EntityId) -> Option<f32> {
        let frames = self.world.replay.frames();
        if frames.is_empty() {
            return None;
        }
        let idx = self.replay.cursor.min(frames.len() - 1);
        let state_at = |f_idx: usize| -> Option<&str> {
            frames[f_idx]
                .enemies
                .iter()
                .find(|e| e.id == enemy_id)
                .map(|e| {
                    if e.hp <= 0 {
                        "NEUTRALIZED"
                    } else {
                        e.state_label.as_str()
                    }
                })
        };
        let label = state_at(idx)?;
        if matches!(label, "STALK" | "BLOCKED" | "NEUTRALIZED") {
            return None;
        }
        let mut start = idx;
        while start > 0 && state_at(start - 1) == Some(label) {
            start -= 1;
        }
        let mut end = idx;
        while end + 1 < frames.len() && state_at(end + 1) == Some(label) {
            end += 1;
        }
        let span = (end - start + 1) as f32;
        let alpha = self.replay_sub_tick_alpha();
        Some((((idx - start) as f32 + alpha) / span).clamp(0.0, 1.0))
    }

    /// Normalized `[0.0, 1.0]` action progress for the live player state during RTS playback.
    pub fn live_player_action_phase(&self) -> Option<f32> {
        use game_core::combat::GRAPPLE_WINDUP_TICKS;
        use game_core::state::{DefenseState, EngagingState, OffenseState};

        let sub = if self.rts_paused {
            0.0
        } else {
            (self.rts_tick_accum_s / 0.14).clamp(0.0, 1.0)
        };
        let (rem, total) = match &self.world.player.state {
            PlayerState::TurnHead {
                remaining_ticks, ..
            } => (*remaining_ticks, 3),
            PlayerState::Engaging(EngagingState::Approach {
                remaining_ticks, ..
            }) => (*remaining_ticks, 4),
            PlayerState::Engaging(EngagingState::Offense(OffenseState::Strike {
                zone,
                remaining_ticks,
                ..
            })) => (*remaining_ticks, zone.spec().windup_ticks),
            PlayerState::Engaging(EngagingState::Offense(OffenseState::KravStrike {
                technique,
                remaining_ticks,
                ..
            })) => (*remaining_ticks, technique.spec().windup_ticks),
            PlayerState::Engaging(EngagingState::Offense(OffenseState::Feint {
                remaining_ticks,
                ..
            })) => (*remaining_ticks, 3),
            PlayerState::Engaging(EngagingState::Offense(OffenseState::Grapple {
                remaining_ticks,
                ..
            })) => (*remaining_ticks, GRAPPLE_WINDUP_TICKS),
            PlayerState::Engaging(EngagingState::Defense(DefenseState::GuardCounter {
                remaining_ticks,
                ..
            })) => (*remaining_ticks, 6),
            PlayerState::Engaging(EngagingState::Defense(DefenseState::ParrySlip {
                remaining_ticks,
                ..
            })) => (*remaining_ticks, 4),
            PlayerState::Recovery { remaining_ticks } => {
                (*remaining_ticks, (*remaining_ticks).max(5))
            }
            PlayerState::Stagger {
                remaining_ticks, ..
            } => (*remaining_ticks, (*remaining_ticks).max(8)),
            _ => return None,
        };
        let total_f = (total.max(1)) as f32;
        let elapsed = (total.saturating_sub(rem) as f32) + sub;
        Some((elapsed / total_f).clamp(0.0, 1.0))
    }

    /// Normalized `[0.0, 1.0]` action progress for a live enemy state during RTS playback.
    pub fn live_enemy_action_phase(&self, state: &EnemyState) -> Option<f32> {
        let sub = if self.rts_paused {
            0.0
        } else {
            (self.rts_tick_accum_s / 0.14).clamp(0.0, 1.0)
        };
        let (rem, total) = match state {
            EnemyState::Advance { remaining_ticks } => (*remaining_ticks, 4),
            EnemyState::Guard { remaining_ticks } => (*remaining_ticks, (*remaining_ticks).max(4)),
            EnemyState::Telegraph { remaining_ticks } => (*remaining_ticks, 5),
            EnemyState::Strike { remaining_ticks } => (*remaining_ticks, (*remaining_ticks).max(2)),
            EnemyState::Grapple { remaining_ticks } => (*remaining_ticks, 4),
            EnemyState::Recover { remaining_ticks } => {
                (*remaining_ticks, (*remaining_ticks).max(6))
            }
            EnemyState::Stagger {
                remaining_ticks, ..
            } => (*remaining_ticks, (*remaining_ticks).max(16)),
            _ => return None,
        };
        let total_f = (total.max(1)) as f32;
        let elapsed = (total.saturating_sub(rem) as f32) + sub;
        Some((elapsed / total_f).clamp(0.0, 1.0))
    }

    pub fn player(&self) -> &Player {
        &self.world.player
    }
}

/// Safely fetches the clamped [`ReplayFrame`] at `cursor` from a [`ReplayBuffer`].
pub fn replay_frame_at(buffer: &ReplayBuffer, cursor: usize) -> Option<&ReplayFrame> {
    let frames = buffer.frames();
    if frames.is_empty() {
        None
    } else {
        frames.get(cursor.min(frames.len() - 1))
    }
}

/// Aggregated blind-spot (`OUT_OF_FOV`) sector warning counts and cue flags.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BlindSpotSummary {
    pub left_enemies: usize,
    pub right_enemies: usize,
    pub rear_enemies: usize,
    pub left_urgent_cue: bool,
    pub right_urgent_cue: bool,
    pub rear_urgent_cue: bool,
    pub cue_descriptions: Vec<String>,
}

impl BlindSpotSummary {
    pub fn total_out_of_fov(&self) -> usize {
        self.left_enemies + self.right_enemies + self.rear_enemies
    }

    pub fn has_left_warning(&self) -> bool {
        self.left_enemies > 0 || self.left_urgent_cue
    }

    pub fn has_right_warning(&self) -> bool {
        self.right_enemies > 0 || self.right_urgent_cue
    }

    pub fn has_rear_warning(&self) -> bool {
        self.rear_enemies > 0 || self.rear_urgent_cue
    }
}

/// Visible (`IN_FOV`) enemy summary row for HUD display.
#[derive(Debug, Clone, PartialEq)]
pub struct VisibleEnemySummary {
    pub id: EntityId,
    pub name: String,
    pub role: EnemyRole,
    pub distance_m: f32,
    pub bearing_deg: f32,
    pub hp: i32,
    pub max_hp: i32,
    pub state: EnemyState,
    pub is_target: bool,
}

/// Pure, deterministic HUD state snapshot derived from [`SimulationWorld`] (unit-testable without UI).
#[derive(Debug, Clone)]
pub struct HudSnapshot {
    pub tick: u64,
    pub player_hp: i32,
    pub player_max_hp: i32,
    pub player_pos: SimVec2,
    pub look_angle_deg: f32,
    pub escape_unlocked: bool,
    pub is_healthy: bool,
    pub health_report: CombatHealthReport,
    pub blind_spot: BlindSpotSummary,
    pub visible_enemies: Vec<VisibleEnemySummary>,
    pub recent_logs: Vec<String>,
}

impl HudSnapshot {
    pub fn from_world(world: &SimulationWorld, locale: UiLocale) -> Self {
        let mut blind = BlindSpotSummary::default();
        let mut visible = Vec::new();

        for enemy in &world.enemies {
            if !enemy.is_active() {
                continue;
            }
            match classify_fov(world.player.pos, world.player.look_angle_deg, enemy.pos) {
                FovVisibility::InFov => {
                    visible.push(VisibleEnemySummary {
                        id: enemy.id,
                        name: enemy.name.clone(),
                        role: enemy.role,
                        distance_m: world.player.pos.distance(enemy.pos),
                        bearing_deg: relative_bearing_deg(
                            world.player.pos,
                            world.player.look_angle_deg,
                            enemy.pos,
                        ),
                        hp: enemy.hp,
                        max_hp: enemy.max_hp,
                        state: enemy.state.clone(),
                        is_target: world.player.target_id == Some(enemy.id),
                    });
                }
                FovVisibility::OutOfFov => {
                    match audio_sector(world.player.pos, world.player.look_angle_deg, enemy.pos) {
                        AudioSector::Left => blind.left_enemies += 1,
                        AudioSector::Right => blind.right_enemies += 1,
                        AudioSector::Rear => blind.rear_enemies += 1,
                    }
                }
            }
        }

        for cue in &world.pending_cues {
            let sector = match cue {
                BlindSpotCue::Footstep { sector, .. }
                | BlindSpotCue::TelegraphAudio { sector, .. }
                | BlindSpotCue::InterceptWarning { sector, .. } => *sector,
            };
            match sector {
                AudioSector::Left => blind.left_urgent_cue = true,
                AudioSector::Right => blind.right_urgent_cue = true,
                AudioSector::Rear => blind.rear_urgent_cue = true,
            }
            blind.cue_descriptions.push(format_blind_cue(cue, locale));
        }

        let is_healthy = world.is_healthy();
        let health_report = world.health_report();

        let notable: Vec<_> = world
            .combat_logs
            .iter()
            .filter(|e| !matches!(e.event, CombatEvent::TickStepped { .. }) || e.is_anomaly())
            .collect();
        let start = notable.len().saturating_sub(5);
        let recent_logs = notable[start..].iter().map(|e| e.summary()).collect();

        Self {
            tick: world.tick,
            player_hp: world.player.hp,
            player_max_hp: world.player.max_hp,
            player_pos: world.player.pos,
            look_angle_deg: world.player.look_angle_deg,
            escape_unlocked: world.is_escape_unlocked(),
            is_healthy,
            health_report,
            blind_spot: blind,
            visible_enemies: visible,
            recent_logs,
        }
    }
}

pub fn format_direction(dir: Direction, locale: UiLocale) -> &'static str {
    match (locale, dir) {
        (UiLocale::Ko, Direction::Left) => "좌측",
        (UiLocale::Ko, Direction::Right) => "우측",
        (UiLocale::Ko, Direction::Back) => "후방",
        (UiLocale::Ko, Direction::Front) => "전방",
        (UiLocale::En, Direction::Left) => "Left",
        (UiLocale::En, Direction::Right) => "Right",
        (UiLocale::En, Direction::Back) => "Back",
        (UiLocale::En, Direction::Front) => "Front",
    }
}

pub fn format_zone(zone: StrikeZone, locale: UiLocale) -> &'static str {
    match (locale, zone) {
        (UiLocale::Ko, StrikeZone::High) => "상단(안면)",
        (UiLocale::Ko, StrikeZone::Mid) => "중단(명치)",
        (UiLocale::Ko, StrikeZone::Low) => "하단(급소)",
        (UiLocale::En, StrikeZone::High) => "HIGH",
        (UiLocale::En, StrikeZone::Mid) => "MID",
        (UiLocale::En, StrikeZone::Low) => "LOW",
    }
}

pub fn format_technique(tech: StrikeTechnique, locale: UiLocale) -> &'static str {
    match (locale, tech) {
        (UiLocale::Ko, StrikeTechnique::PalmHeel) => "장저 (Palm Heel)",
        (UiLocale::Ko, StrikeTechnique::PushKick) => "밀어차기 (Push Kick)",
        (UiLocale::Ko, StrikeTechnique::GroinKick) => "급소차기 (Groin Kick)",
        (UiLocale::Ko, StrikeTechnique::Elbow) => "팔꿈치 (Elbow)",
        (UiLocale::En, StrikeTechnique::PalmHeel) => "PALM HEEL",
        (UiLocale::En, StrikeTechnique::PushKick) => "PUSH KICK",
        (UiLocale::En, StrikeTechnique::GroinKick) => "GROIN KICK",
        (UiLocale::En, StrikeTechnique::Elbow) => "ELBOW",
    }
}

/// Formats a command with live probability (`[78%]`) when applicable.
pub fn format_command_with_chance(
    world: &SimulationWorld,
    cmd: &PlayerCommand,
    locale: UiLocale,
) -> String {
    let base = format_command(cmd, locale);
    if let Some(pct) = world.command_success_chance_pct(cmd) {
        match locale {
            UiLocale::Ko => format!("{base}  [{pct}%]"),
            UiLocale::En => format!("{base}  [{pct}%]"),
        }
    } else {
        base
    }
}

pub fn format_command(cmd: &PlayerCommand, locale: UiLocale) -> String {
    match (locale, cmd) {
        (UiLocale::Ko, PlayerCommand::Continue) => "행동 진행 (Continue)".to_string(),
        (UiLocale::Ko, PlayerCommand::Wait { ticks }) => format!("전방 주시 대기 ({ticks}t)"),
        (UiLocale::Ko, PlayerCommand::TurnHead { dir }) => {
            format!("시선 회전: {}", format_direction(*dir, locale))
        }
        (UiLocale::Ko, PlayerCommand::SelectTarget { target_id }) => {
            format!("주 타겟 지정: 적 #{target_id}")
        }
        (UiLocale::Ko, PlayerCommand::Approach { target_id }) => {
            format!("거리 좁히기 (접근): 적 #{target_id}")
        }
        (UiLocale::Ko, PlayerCommand::Strike { target_id, zone }) => {
            format!("타격 [{}] -> 적 #{target_id}", format_zone(*zone, locale))
        }
        (
            UiLocale::Ko,
            PlayerCommand::KravStrike {
                target_id,
                technique,
            },
        ) => format!(
            "{} ({:.1}m) -> 적 #{target_id}",
            format_technique(*technique, locale),
            technique.range_m()
        ),
        (UiLocale::Ko, PlayerCommand::Feint { target_id }) => {
            format!("페이크 (가드 유도) -> 적 #{target_id}")
        }
        (UiLocale::Ko, PlayerCommand::Grapple { target_id }) => {
            format!("근접 클린치/잡기 (<=0.5m) -> 적 #{target_id}")
        }
        (UiLocale::Ko, PlayerCommand::GuardCounter) => "정면 가드 & 반격 대기".to_string(),
        (UiLocale::Ko, PlayerCommand::ParrySlip { dir }) => {
            format!("패리 슬립 (흘리기): {}", format_direction(*dir, locale))
        }
        (UiLocale::Ko, PlayerCommand::SwitchToDefend { intruder_id }) => {
            format!("긴급 방어 전환 -> 난입 적 #{intruder_id}")
        }
        (UiLocale::Ko, PlayerCommand::CommitOriginal) => "원래 타겟 행동 강행".to_string(),
        (UiLocale::Ko, PlayerCommand::Disengage) => "후방 스텝 이탈 (1.0m)".to_string(),
        (UiLocale::Ko, PlayerCommand::Escape) => "★ 전투 이탈 탈출 (ESCAPE 승리)".to_string(),

        (UiLocale::En, PlayerCommand::Continue) => "Continue Action".to_string(),
        (UiLocale::En, PlayerCommand::Wait { ticks }) => format!("Wait / Scan ({ticks}t)"),
        (UiLocale::En, PlayerCommand::TurnHead { dir }) => {
            format!("Turn Head: {}", format_direction(*dir, locale))
        }
        (UiLocale::En, PlayerCommand::SelectTarget { target_id }) => {
            format!("Select Target: Enemy #{target_id}")
        }
        (UiLocale::En, PlayerCommand::Approach { target_id }) => {
            format!("Approach: Enemy #{target_id}")
        }
        (UiLocale::En, PlayerCommand::Strike { target_id, zone }) => {
            format!("Strike [{}] -> Enemy #{target_id}", format_zone(*zone, locale))
        }
        (
            UiLocale::En,
            PlayerCommand::KravStrike {
                target_id,
                technique,
            },
        ) => format!(
            "{} ({:.1}m) -> Enemy #{target_id}",
            format_technique(*technique, locale),
            technique.range_m()
        ),
        (UiLocale::En, PlayerCommand::Feint { target_id }) => {
            format!("Feint (Break Guard) -> Enemy #{target_id}")
        }
        (UiLocale::En, PlayerCommand::Grapple { target_id }) => {
            format!("Grapple / Clinch (<=0.5m) -> Enemy #{target_id}")
        }
        (UiLocale::En, PlayerCommand::GuardCounter) => "Guard & Counter".to_string(),
        (UiLocale::En, PlayerCommand::ParrySlip { dir }) => {
            format!("Parry & Slip: {}", format_direction(*dir, locale))
        }
        (UiLocale::En, PlayerCommand::SwitchToDefend { intruder_id }) => {
            format!("Switch to Defend -> Intruder #{intruder_id}")
        }
        (UiLocale::En, PlayerCommand::CommitOriginal) => "Commit Original Action".to_string(),
        (UiLocale::En, PlayerCommand::Disengage) => "Disengage Backstep (1.0m)".to_string(),
        (UiLocale::En, PlayerCommand::Escape) => "★ ESCAPE (Tactical Victory)".to_string(),
    }
}

pub fn format_player_state(state: &PlayerState, locale: UiLocale) -> String {
    let code = game_core::log::player_state_label(state);
    match (locale, code) {
        (UiLocale::Ko, "OBSERVE") => "관찰/대기 (OBSERVE)".to_string(),
        (UiLocale::Ko, "TURN_HEAD") => "시선 회전 중 (TURN_HEAD)".to_string(),
        (UiLocale::Ko, "TARGET_SELECT") => "타겟 지정 (TARGET_SELECT)".to_string(),
        (UiLocale::Ko, "APPROACH") => "접근 중 (APPROACH)".to_string(),
        (UiLocale::Ko, "STRIKE") => "타격 발동 (STRIKE)".to_string(),
        (UiLocale::Ko, "STRIKE_PALM_HEEL") => "장저 타격 (PALM HEEL)".to_string(),
        (UiLocale::Ko, "STRIKE_PUSH_KICK") => "밀어차기 (PUSH KICK)".to_string(),
        (UiLocale::Ko, "STRIKE_GROIN_KICK") => "급소차기 (GROIN KICK)".to_string(),
        (UiLocale::Ko, "STRIKE_ELBOW") => "팔꿈치 타격 (ELBOW)".to_string(),
        (UiLocale::Ko, "FEINT") => "페이크 (FEINT)".to_string(),
        (UiLocale::Ko, "GRAPPLE") => "잡기/클린치 (GRAPPLE)".to_string(),
        (UiLocale::Ko, "GUARD_COUNTER") => "정면 가드 (GUARD)".to_string(),
        (UiLocale::Ko, "PARRY_SLIP") => "흘리기 이동 (PARRY_SLIP)".to_string(),
        (UiLocale::Ko, "INTERCEPT_REACT") => "난입 대응! (INTERCEPT)".to_string(),
        (UiLocale::Ko, "RECOVERY") => "후딜레이 (RECOVERY)".to_string(),
        (UiLocale::Ko, "STAGGER" | "STAGGER_SNAP_BACK") => "피격 경직-안면! (STAGGER)".to_string(),
        (UiLocale::Ko, "STAGGER_DOUBLE_OVER") => "피격 경직-복부! (STAGGER)".to_string(),
        (UiLocale::Ko, "STAGGER_GROIN_CLUTCH") => "피격 경직-급소! (STAGGER)".to_string(),
        (UiLocale::Ko, "STAGGER_KNOCKBACK") => "피격 밀림! (KNOCKBACK)".to_string(),
        (UiLocale::Ko, "STAGGER_GUARD_FLINCH") => "가드 흔들림! (FLINCH)".to_string(),
        (_, other) => other.to_string(),
    }
}

pub fn format_enemy_state(state: &EnemyState, locale: UiLocale) -> String {
    match (locale, state) {
        (UiLocale::Ko, EnemyState::Stalk) => "탐색(STALK)".to_string(),
        (UiLocale::Ko, EnemyState::Advance { remaining_ticks }) => {
            format!("접근({remaining_ticks}t)")
        }
        (UiLocale::Ko, EnemyState::Guard { remaining_ticks }) => {
            format!("가드({remaining_ticks}t)")
        }
        (UiLocale::Ko, EnemyState::Telegraph { remaining_ticks }) => {
            format!("예비동작!({remaining_ticks}t)")
        }
        (UiLocale::Ko, EnemyState::Strike { remaining_ticks }) => {
            format!("타격!({remaining_ticks}t)")
        }
        (UiLocale::Ko, EnemyState::Grapple { remaining_ticks }) => {
            format!("잡기!({remaining_ticks}t)")
        }
        (UiLocale::Ko, EnemyState::Recover { remaining_ticks }) => {
            format!("후딜({remaining_ticks}t)")
        }
        (
            UiLocale::Ko,
            EnemyState::Stagger {
                remaining_ticks,
                reaction,
            },
        ) => {
            let tag = match reaction {
                game_core::state::HitReactionKind::SnapBack => "경직-안면",
                game_core::state::HitReactionKind::DoubleOver => "경직-복부",
                game_core::state::HitReactionKind::GroinClutch => "경직-급소",
                game_core::state::HitReactionKind::Knockback => "밀림",
                game_core::state::HitReactionKind::GuardFlinch => "가드흔들림",
            };
            format!("{tag}({remaining_ticks}t)")
        }
        (UiLocale::Ko, EnemyState::Blocked) => "가림(BLOCKED)".to_string(),
        (UiLocale::Ko, EnemyState::Neutralized) => "제압됨(DOWN)".to_string(),

        (UiLocale::En, EnemyState::Stalk) => "STALK".to_string(),
        (UiLocale::En, EnemyState::Advance { remaining_ticks }) => {
            format!("ADVANCE({remaining_ticks}t)")
        }
        (UiLocale::En, EnemyState::Guard { remaining_ticks }) => {
            format!("GUARD({remaining_ticks}t)")
        }
        (UiLocale::En, EnemyState::Telegraph { remaining_ticks }) => {
            format!("TELEGRAPH!({remaining_ticks}t)")
        }
        (UiLocale::En, EnemyState::Strike { remaining_ticks }) => {
            format!("STRIKE!({remaining_ticks}t)")
        }
        (UiLocale::En, EnemyState::Grapple { remaining_ticks }) => {
            format!("GRAPPLE!({remaining_ticks}t)")
        }
        (UiLocale::En, EnemyState::Recover { remaining_ticks }) => {
            format!("RECOVER({remaining_ticks}t)")
        }
        (
            UiLocale::En,
            EnemyState::Stagger {
                remaining_ticks,
                reaction,
            },
        ) => {
            let tag = match reaction {
                game_core::state::HitReactionKind::SnapBack => "STAGGER-HEAD",
                game_core::state::HitReactionKind::DoubleOver => "STAGGER-BODY",
                game_core::state::HitReactionKind::GroinClutch => "STAGGER-LOW",
                game_core::state::HitReactionKind::Knockback => "KNOCKBACK",
                game_core::state::HitReactionKind::GuardFlinch => "GUARD-FLINCH",
            };
            format!("{tag}({remaining_ticks}t)")
        }
        (UiLocale::En, EnemyState::Blocked) => "BLOCKED".to_string(),
        (UiLocale::En, EnemyState::Neutralized) => "NEUTRALIZED".to_string(),
    }
}

pub fn format_outcome(outcome: GameOutcome, locale: UiLocale) -> &'static str {
    match (locale, outcome) {
        (UiLocale::Ko, GameOutcome::Ongoing) => "교전 진행 중",
        (UiLocale::Ko, GameOutcome::VictoryAllNeutralized) => "승리: 전원 제압 (ALL NEUTRALIZED)",
        (UiLocale::Ko, GameOutcome::VictoryEscape) => "승리: 전술 탈출 성공 (ESCAPED)",
        (UiLocale::Ko, GameOutcome::DefeatPlayerSubdued) => "패배: 플레이어 제압됨 (SUBDUED)",
        (UiLocale::En, GameOutcome::Ongoing) => "ONGOING",
        (UiLocale::En, GameOutcome::VictoryAllNeutralized) => "VICTORY: ALL NEUTRALIZED",
        (UiLocale::En, GameOutcome::VictoryEscape) => "VICTORY: TACTICAL ESCAPE",
        (UiLocale::En, GameOutcome::DefeatPlayerSubdued) => "DEFEAT: PLAYER SUBDUED",
    }
}

pub fn format_anomaly(kind: &AnomalyKind, locale: UiLocale) -> String {
    match locale {
        UiLocale::Ko => match kind {
            AnomalyKind::MinDistanceViolation {
                enemy_id,
                distance_m,
                min_allowed_m,
            } => format!("최소 거리 위반: 적#{enemy_id} {distance_m:.2}m < {min_allowed_m:.2}m"),
            AnomalyKind::EmptyCommandsWhileOngoing => "진행 중 선택지 없음".to_string(),
            _ => kind.description(),
        },
        UiLocale::En => kind.description(),
    }
}

fn format_blind_cue(cue: &BlindSpotCue, locale: UiLocale) -> String {
    let sec_str = |s: AudioSector| match (locale, s) {
        (UiLocale::Ko, AudioSector::Left) => "좌측",
        (UiLocale::Ko, AudioSector::Right) => "우측",
        (UiLocale::Ko, AudioSector::Rear) => "후방",
        (UiLocale::En, AudioSector::Left) => "LEFT",
        (UiLocale::En, AudioSector::Right) => "RIGHT",
        (UiLocale::En, AudioSector::Rear) => "REAR",
    };
    match (locale, cue) {
        (
            UiLocale::Ko,
            BlindSpotCue::Footstep {
                enemy_id,
                sector,
                approaching_fast: true,
            },
        ) => format!("[{}] 적#{enemy_id} 급접근 발소리!", sec_str(*sector)),
        (
            UiLocale::Ko,
            BlindSpotCue::Footstep {
                enemy_id, sector, ..
            },
        ) => format!("[{}] 적#{enemy_id} 이동 발소리", sec_str(*sector)),
        (UiLocale::Ko, BlindSpotCue::TelegraphAudio { enemy_id, sector }) => {
            format!("[{}] 적#{enemy_id} 공격 기합 경고!", sec_str(*sector))
        }
        (UiLocale::Ko, BlindSpotCue::InterceptWarning { enemy_id, sector }) => {
            format!("[{}] 적#{enemy_id} 난입 경고!", sec_str(*sector))
        }
        (
            UiLocale::En,
            BlindSpotCue::Footstep {
                enemy_id,
                sector,
                approaching_fast,
            },
        ) => {
            if *approaching_fast {
                format!("[{}] Enemy #{enemy_id} fast footsteps!", sec_str(*sector))
            } else {
                format!("[{}] Enemy #{enemy_id} footsteps", sec_str(*sector))
            }
        }
        (UiLocale::En, BlindSpotCue::TelegraphAudio { enemy_id, sector }) => {
            format!("[{}] Enemy #{enemy_id} telegraph windup!", sec_str(*sector))
        }
        (UiLocale::En, BlindSpotCue::InterceptWarning { enemy_id, sector }) => {
            format!("[{}] Enemy #{enemy_id} intercept!", sec_str(*sector))
        }
    }
}
