//! Client state resources: `SimulationWorld` wrapper, camera modes, HUD data snapshots,
//! localization toggle, and post-combat 3D `ReplayController`.

use std::time::Duration;

use bevy::prelude::*;
use game_core::combat::{find_exit_blocking_enemy, GameOutcome, EXIT_PATH_BLOCK_RADIUS_M};
use game_core::fov::{audio_sector, relative_bearing_deg, AudioSector, BlindSpotCue, FovVisibility};
use game_core::log::{AnomalyKind, CombatEvent, CombatHealthReport};
use game_core::replay::{ReplayBuffer, ReplayFrame};
use game_core::state::{
    CombatStyle, Direction, EnemyProfile, EnemyRole, EnemyState, EnemyWeapon, EntityId, Player,
    PlayerState, SkillTier, StrikeTechnique, StrikeZone, Vec2 as SimVec2,
};
use game_core::terrain::{ExitKind, ExitZone, TerrainMap, TerrainPreset};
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

/// Active camera perspective during post-combat 3D replay (`C` cycles Orbit -> TopDown -> Free).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReplayCameraMode {
    #[default]
    ThirdPersonOrbit,
    TopDown,
    Free,
}

impl ReplayCameraMode {
    pub fn toggle(self) -> Self {
        match self {
            Self::ThirdPersonOrbit => Self::TopDown,
            Self::TopDown => Self::Free,
            Self::Free => Self::ThirdPersonOrbit,
        }
    }
}

/// Supported replay playback speed multipliers (slow-motion `0.1x` up to `2.0x`).
pub const REPLAY_SPEED_PRESETS: [f32; 6] = [0.1, 0.25, 0.5, 0.75, 1.0, 2.0];

/// User-controlled free 3D camera state during post-combat replay.
#[derive(Debug, Clone, Copy)]
pub struct ReplayFreeCamera {
    pub position: Vec3,
    pub yaw_rad: f32,
    pub pitch_rad: f32,
    pub initialized: bool,
}

impl Default for ReplayFreeCamera {
    fn default() -> Self {
        Self {
            position: Vec3::new(4.2, 3.2, 4.2),
            yaw_rad: 0.78,
            pitch_rad: -0.45,
            initialized: false,
        }
    }
}

impl ReplayFreeCamera {
    pub fn set_from_transform(&mut self, tf: Transform) {
        let (yaw, pitch) = crate::coords::extract_yaw_pitch_from_transform(&tf);
        self.position = Self::clamp_position(tf.translation);
        self.yaw_rad = yaw;
        self.pitch_rad = pitch;
        self.initialized = true;
    }

    pub fn look_at_focus(&mut self, focus_pos: SimVec2) {
        let center = crate::coords::sim_to_world_3d(focus_pos, 0.9);
        let cam_pos = center + Vec3::new(3.6, 2.3, 3.6);
        let tf = Transform::from_translation(cam_pos).looking_at(center, Vec3::Y);
        self.set_from_transform(tf);
    }

    pub fn move_local(&mut self, forward: f32, right: f32, up: f32) {
        let yaw_rot = Quat::from_rotation_y(self.yaw_rad);
        let fwd_vec = yaw_rot * Vec3::NEG_Z;
        let right_vec = yaw_rot * Vec3::X;
        let delta = fwd_vec * forward + right_vec * right + Vec3::Y * up;
        self.position = Self::clamp_position(self.position + delta);
        self.initialized = true;
    }

    pub fn dolly(&mut self, amount: f32) {
        let tf = crate::coords::replay_free_camera_transform(
            self.position,
            self.yaw_rad,
            self.pitch_rad,
        );
        let view_fwd = tf.rotation * Vec3::NEG_Z;
        self.position = Self::clamp_position(self.position + view_fwd * amount);
        self.initialized = true;
    }

    pub fn rotate(&mut self, delta_yaw: f32, delta_pitch: f32) {
        self.yaw_rad = (self.yaw_rad + delta_yaw).rem_euclid(std::f32::consts::TAU);
        self.pitch_rad = (self.pitch_rad + delta_pitch).clamp(-1.45, 1.45);
        self.initialized = true;
    }

    #[inline]
    fn clamp_position(pos: Vec3) -> Vec3 {
        Vec3::new(
            pos.x.clamp(-22.0, 22.0),
            pos.y.clamp(0.25, 24.0),
            pos.z.clamp(-22.0, 22.0),
        )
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
    pub free_camera: ReplayFreeCamera,
    pub playback_speed: f32,
    pub segment_start: Option<usize>,
    pub segment_end: Option<usize>,
    pub loop_playback: bool,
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
            free_camera: ReplayFreeCamera::default(),
            playback_speed: 1.0,
            segment_start: None,
            segment_end: None,
            loop_playback: false,
        }
    }
}

impl ReplayController {
    pub fn reset(&mut self) {
        self.cursor = 0;
        self.playing = false;
        self.step_timer.reset();
        self.playback_speed = 1.0;
        self.segment_start = None;
        self.segment_end = None;
        self.loop_playback = false;
        self.free_camera = ReplayFreeCamera::default();
    }

    pub fn effective_range(&self, total_frames: usize) -> (usize, usize) {
        if total_frames == 0 {
            return (0, 0);
        }
        let last = total_frames - 1;
        let start = self.segment_start.unwrap_or(0).min(last);
        let end = self.segment_end.unwrap_or(last).min(last).max(start);
        (start, end)
    }

    pub fn has_custom_segment(&self) -> bool {
        self.segment_start.is_some() || self.segment_end.is_some()
    }

    pub fn set_segment_start(&mut self, total_frames: usize) {
        if total_frames == 0 {
            return;
        }
        let cur = self.cursor.min(total_frames - 1);
        self.segment_start = Some(cur);
        if let Some(end) = self.segment_end {
            if end < cur {
                self.segment_end = Some(cur);
            }
        }
        self.loop_playback = true;
    }

    pub fn set_segment_end(&mut self, total_frames: usize) {
        if total_frames == 0 {
            return;
        }
        let cur = self.cursor.min(total_frames - 1);
        self.segment_end = Some(cur);
        if let Some(start) = self.segment_start {
            if start > cur {
                self.segment_start = Some(cur);
            }
        }
        self.loop_playback = true;
    }

    pub fn clear_segment(&mut self) {
        self.segment_start = None;
        self.segment_end = None;
        self.loop_playback = false;
    }

    pub fn toggle_loop(&mut self) {
        self.loop_playback = !self.loop_playback;
    }

    pub fn set_speed(&mut self, speed: f32) {
        self.playback_speed = speed.clamp(REPLAY_SPEED_PRESETS[0], REPLAY_SPEED_PRESETS[REPLAY_SPEED_PRESETS.len() - 1]);
    }

    pub fn decrease_speed(&mut self) {
        if let Some(&prev) = REPLAY_SPEED_PRESETS
            .iter()
            .rev()
            .find(|&&s| s < self.playback_speed - 1e-4)
        {
            self.playback_speed = prev;
        } else {
            self.playback_speed = REPLAY_SPEED_PRESETS[0];
        }
    }

    pub fn increase_speed(&mut self) {
        if let Some(&next) = REPLAY_SPEED_PRESETS
            .iter()
            .find(|&&s| s > self.playback_speed + 1e-4)
        {
            self.playback_speed = next;
        } else {
            self.playback_speed = REPLAY_SPEED_PRESETS[REPLAY_SPEED_PRESETS.len() - 1];
        }
    }

    pub fn cycle_speed(&mut self) {
        if let Some(&next) = REPLAY_SPEED_PRESETS
            .iter()
            .find(|&&s| s > self.playback_speed + 1e-4)
        {
            self.playback_speed = next;
        } else {
            self.playback_speed = REPLAY_SPEED_PRESETS[0];
        }
    }

    pub fn clamp_to_len(&mut self, total_frames: usize) {
        if total_frames == 0 {
            self.cursor = 0;
            self.playing = false;
            self.segment_start = None;
            self.segment_end = None;
        } else {
            let last = total_frames - 1;
            if self.cursor > last {
                self.cursor = last;
            }
            if let Some(ref mut start) = self.segment_start {
                *start = (*start).min(last);
            }
            if let Some(ref mut end) = self.segment_end {
                *end = (*end).min(last);
            }
            if let (Some(start), Some(end)) = (self.segment_start, self.segment_end) {
                if end < start {
                    self.segment_end = Some(start);
                }
            }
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
        let (start, end) = self.effective_range(total_frames);
        if !self.playing && (self.cursor < start || self.cursor >= end) {
            // Restart from effective range start when pressing Space at/outside the end.
            self.cursor = start;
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
            let (start, end) = self.effective_range(total_frames);
            if self.cursor < start || self.cursor > end {
                self.cursor = start;
            }
            let scaled = delta.mul_f32(self.playback_speed.clamp(0.05, 4.0));
            self.step_timer.tick(scaled);
            let steps = self.step_timer.times_finished_this_tick() as usize;
            if steps > 0 {
                if start == end {
                    self.cursor = start;
                    if !self.loop_playback {
                        self.playing = false;
                    }
                } else {
                    let next = self.cursor + steps;
                    if next > end {
                        if self.loop_playback {
                            let span = end - start + 1;
                            self.cursor = start + ((next - start) % span);
                        } else {
                            self.cursor = end;
                            self.playing = false;
                        }
                    } else if next == end && !self.loop_playback {
                        self.cursor = end;
                        self.playing = false;
                    } else {
                        self.cursor = next;
                    }
                }
            }
        }
    }
}

/// Fixed real-time simulation tick cadence in seconds (`~7.14` sim ticks/sec visual pace).
pub const RTS_TICK_INTERVAL_S: f32 = 0.14;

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
    pub terrain_preset: TerrainPreset,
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
        let terrain_preset = world.terrain.preset;
        Self {
            phase: AppPhase::Playing,
            world,
            enemy_count_preset,
            terrain_preset,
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
        self.world = SimulationWorld::preset_scenario_with_terrain(clamped, self.terrain_preset);
        self.selected_idx = 0;
        self.replay.reset();
        self.snap_visuals = true;
        self.was_replay_mode = false;
    }

    pub fn select_title_terrain(&mut self, preset: TerrainPreset) {
        self.terrain_preset = preset;
        self.world =
            SimulationWorld::preset_scenario_with_terrain(self.enemy_count_preset, preset);
        self.selected_idx = 0;
        self.replay.reset();
        self.snap_visuals = true;
        self.was_replay_mode = false;
    }

    pub fn cycle_terrain_preset(&mut self) {
        let next = next_terrain_preset(self.terrain_preset);
        if self.is_title_phase() {
            self.select_title_terrain(next);
        } else {
            self.restart_with_terrain(next);
        }
    }

    pub fn cycle_terrain_preset_prev(&mut self) {
        let prev = prev_terrain_preset(self.terrain_preset);
        if self.is_title_phase() {
            self.select_title_terrain(prev);
        } else {
            self.restart_with_terrain(prev);
        }
    }

    pub fn start_combat_from_title(&mut self) {
        self.world = SimulationWorld::preset_scenario_with_terrain(
            self.enemy_count_preset,
            self.terrain_preset,
        );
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
        self.world = SimulationWorld::preset_scenario_with_terrain(
            self.enemy_count_preset,
            self.terrain_preset,
        );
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
        self.world = SimulationWorld::preset_scenario_with_terrain(clamped, self.terrain_preset);
        self.selected_idx = 0;
        self.replay.reset();
        self.rts_paused = false;
        self.rts_tick_accum_s = 0.0;
        self.last_interrupt = None;
        self.snap_visuals = true;
        self.was_replay_mode = false;
    }

    pub fn restart_with_terrain(&mut self, preset: TerrainPreset) {
        self.terrain_preset = preset;
        self.phase = AppPhase::Playing;
        self.world =
            SimulationWorld::preset_scenario_with_terrain(self.enemy_count_preset, preset);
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

    /// Executes `cmd` against `SimulationWorld` and resumes continuous real-time flow until the next interrupt.
    pub fn execute_command(&mut self, cmd: PlayerCommand) {
        if self.is_replay_mode() {
            return;
        }
        let is_instant_select = matches!(cmd, PlayerCommand::SelectTarget { .. });
        self.world.apply_command(cmd);
        if self.world.outcome != GameOutcome::Ongoing {
            self.rts_paused = true;
            self.last_interrupt = None;
            self.rts_tick_accum_s = 0.0;
        } else if !is_instant_select {
            self.rts_paused = false;
            self.last_interrupt = None;
            self.rts_tick_accum_s = 0.0;
        }
        self.selected_idx = 0;
        self.sync_mode_transition();
    }

    /// Toggles manual pause/resume during live combat (`Space` key).
    pub fn toggle_manual_pause(&mut self) {
        if self.phase != AppPhase::Playing || self.is_replay_mode() {
            return;
        }
        self.rts_paused = !self.rts_paused;
        self.last_interrupt = None;
        self.rts_tick_accum_s = 0.0;
    }

    /// Advances continuous real-time simulation ticks when unpaused and triggers
    /// Active-Pause interrupts strictly from `game_core`'s `DecisionPoint` contract.
    pub fn step_rts_frame(&mut self, dt_secs: f32) {
        if self.phase != AppPhase::Playing || self.is_replay_mode() || self.rts_paused {
            return;
        }
        self.rts_tick_accum_s += dt_secs.min(0.25);

        while self.rts_tick_accum_s >= RTS_TICK_INTERVAL_S {
            self.rts_tick_accum_s -= RTS_TICK_INTERVAL_S;

            let res = self.world.step_tick();

            if res.outcome != GameOutcome::Ongoing {
                self.rts_paused = true;
                self.last_interrupt = None;
                self.rts_tick_accum_s = 0.0;
                break;
            }

            if let Some(dp) = res.paused_at {
                self.rts_paused = true;
                self.last_interrupt = Some(dp);
                self.selected_idx = 0;
                self.rts_tick_accum_s = 0.0;
                break;
            }
        }
        self.sync_mode_transition();
    }

    pub fn format_interrupt_banner(&self) -> String {
        if !self.rts_paused {
            return match self.locale {
                UiLocale::Ko => {
                    "▶ 실시간 진행 중 · 공격 반경(1.5m) 진입 시 자동 정지 (Space: 일시정지)"
                        .to_string()
                }
                UiLocale::En => {
                    "▶ LIVE · Auto-pause on melee range (1.5m) / threat (Space: Pause)".to_string()
                }
            };
        }
        match (&self.last_interrupt, self.locale) {
            (Some(DecisionPoint::InFovThreatStarted { enemy_id }), UiLocale::Ko) => {
                format!("⚡ 자동 정지: 적 #{enemy_id} 공격 반경 진입/위협 — 대응 선택!")
            }
            (Some(DecisionPoint::InFovThreatStarted { enemy_id }), UiLocale::En) => {
                format!("⚡ AUTO-PAUSE: Enemy #{enemy_id} entered melee range / threat!")
            }
            (Some(DecisionPoint::BlindSpotAudioCue { enemy_id }), UiLocale::Ko) => {
                format!("⚡ 자동 정지: 사각지대 적 #{enemy_id} 위협 경보 — 시선/이탈 선택!")
            }
            (Some(DecisionPoint::BlindSpotAudioCue { enemy_id }), UiLocale::En) => {
                format!("⚡ AUTO-PAUSE: Blind-spot alert from Enemy #{enemy_id} — Turn / Disengage!")
            }
            (Some(DecisionPoint::PlayerActionComplete), UiLocale::Ko) => {
                "⏸ 자동 정지: 동작 완료 — 다음 행동 선택 (Space: 재개)".to_string()
            }
            (Some(DecisionPoint::PlayerActionComplete), UiLocale::En) => {
                "⏸ AUTO-PAUSE: Action complete — Choose next (Space: Resume)".to_string()
            }
            (Some(DecisionPoint::ThirdPartyIntercept { intruder_id }), UiLocale::Ko) => {
                format!("⚡ 자동 정지: 적 #{intruder_id} 제3자 난입 — 방어/이탈 선택!")
            }
            (Some(DecisionPoint::ThirdPartyIntercept { intruder_id }), UiLocale::En) => {
                format!("⚡ AUTO-PAUSE: Enemy #{intruder_id} third-party intercept!")
            }
            (None, UiLocale::Ko) => "⏸ 수동 일시정지 — 명령 선택 또는 Space 재개".to_string(),
            (None, UiLocale::En) => "⏸ MANUAL PAUSE — Select command or Space to resume".to_string(),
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
        if total == 0 {
            return 0.0;
        }
        let (_start, end) = self.replay.effective_range(total);
        if self.replay.cursor >= end {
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
        use game_core::combat::{DISARM_WINDUP_TICKS, GRAPPLE_WINDUP_TICKS};
        use game_core::state::{DefenseState, EngagingState, OffenseState};

        let sub = if self.rts_paused {
            0.0
        } else {
            (self.rts_tick_accum_s / RTS_TICK_INTERVAL_S).clamp(0.0, 1.0)
        };
        let (rem, total) = match &self.world.player.state {
            PlayerState::TurnHead {
                remaining_ticks, ..
            } => (*remaining_ticks, 3),
            PlayerState::MoveTowardExit {
                remaining_ticks, ..
            } => (*remaining_ticks, 4),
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
            PlayerState::Engaging(EngagingState::Offense(OffenseState::Disarm {
                remaining_ticks,
                ..
            })) => (*remaining_ticks, DISARM_WINDUP_TICKS),
            PlayerState::Engaging(EngagingState::Defense(DefenseState::GuardCounter {
                remaining_ticks,
                ..
            })) => (*remaining_ticks, 6),
            PlayerState::Engaging(EngagingState::Defense(DefenseState::ParrySlip {
                remaining_ticks,
                ..
            })) => (*remaining_ticks, 7),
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
        self.live_enemy_action_phase_with_profile(state, EnemyProfile::default(), false)
    }

    /// Profile- and range-aware normalized `[0.0, 1.0]` action progress for a live [`game_core::state::Enemy`],
    /// using [`EnemyProfile::telegraph_ticks`], [`EnemyProfile::guard_duration_ticks`], and
    /// [`EnemyProfile::recover_ticks`] so longer/shorter profiled durations animate without stalling.
    pub fn live_enemy_action_phase_for_enemy(
        &self,
        enemy: &game_core::state::Enemy,
    ) -> Option<f32> {
        let close_range = self.world.player.pos.distance(enemy.pos)
            <= game_core::combat::CLOSE_COMBAT_RANGE_M;
        self.live_enemy_action_phase_with_profile(&enemy.state, enemy.profile, close_range)
    }

    fn live_enemy_action_phase_with_profile(
        &self,
        state: &EnemyState,
        profile: EnemyProfile,
        close_range: bool,
    ) -> Option<f32> {
        let sub = if self.rts_paused {
            0.0
        } else {
            (self.rts_tick_accum_s / RTS_TICK_INTERVAL_S).clamp(0.0, 1.0)
        };
        let (rem, total) = match state {
            EnemyState::Advance { remaining_ticks } => (*remaining_ticks, 4),
            EnemyState::Guard { remaining_ticks } => (
                *remaining_ticks,
                profile.guard_duration_ticks().max(*remaining_ticks),
            ),
            EnemyState::Telegraph { remaining_ticks } => (
                *remaining_ticks,
                profile.telegraph_ticks(close_range).max(*remaining_ticks),
            ),
            EnemyState::Strike { remaining_ticks } => (*remaining_ticks, (*remaining_ticks).max(3)),
            EnemyState::Grapple { remaining_ticks } => (*remaining_ticks, 4),
            EnemyState::Recover { remaining_ticks } => (
                *remaining_ticks,
                profile.recover_ticks().max(*remaining_ticks),
            ),
            EnemyState::Stagger {
                remaining_ticks, ..
            } => (*remaining_ticks, (*remaining_ticks).max(24)),
            EnemyState::Knockdown { remaining_ticks } => (
                *remaining_ticks,
                (*remaining_ticks).max(game_core::combat::KNOCKDOWN_DURATION_TICKS),
            ),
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
    pub profile: EnemyProfile,
    pub distance_m: f32,
    pub bearing_deg: f32,
    pub hp: i32,
    pub max_hp: i32,
    pub state: EnemyState,
    pub is_target: bool,
}

/// Spatial exit status summary for HUD display.
#[derive(Debug, Clone, PartialEq)]
pub struct ExitHudSummary {
    pub id: u32,
    pub label: String,
    pub kind: ExitKind,
    pub discovered: bool,
    pub distance_m: f32,
    pub bearing_deg: f32,
    pub direction: Direction,
    pub blocker_enemy_id: Option<EntityId>,
}

/// Pure, deterministic HUD state snapshot derived from [`SimulationWorld`] (unit-testable without UI).
#[derive(Debug, Clone)]
pub struct HudSnapshot {
    pub tick: u64,
    pub player_hp: i32,
    pub player_max_hp: i32,
    pub player_pos: SimVec2,
    pub look_angle_deg: f32,
    pub terrain_preset: TerrainPreset,
    pub has_exits: bool,
    pub exits: Vec<ExitHudSummary>,
    pub attrition_level: u8,
    pub outcome: GameOutcome,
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
            match world.enemy_visibility(enemy) {
                FovVisibility::InFov => {
                    visible.push(VisibleEnemySummary {
                        id: enemy.id,
                        name: enemy.name.clone(),
                        role: enemy.role,
                        profile: enemy.profile,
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

        let exits = world
            .terrain
            .exits
            .iter()
            .map(|exit| {
                let bearing_deg =
                    relative_bearing_deg(world.player.pos, world.player.look_angle_deg, exit.center);
                let blocker_enemy_id = if exit.discovered {
                    find_exit_blocking_enemy(world.player.pos, &world.enemies, exit, &world.terrain)
                } else {
                    None
                };
                ExitHudSummary {
                    id: exit.id,
                    label: exit.label.clone(),
                    kind: exit.kind,
                    discovered: exit.discovered,
                    distance_m: exit.distance_to(world.player.pos),
                    bearing_deg,
                    direction: relative_direction_from_bearing(bearing_deg),
                    blocker_enemy_id,
                }
            })
            .collect();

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
            terrain_preset: world.terrain.preset,
            has_exits: world.terrain.has_exits(),
            exits,
            attrition_level: world.attrition_level,
            outcome: world.outcome,
            escape_unlocked: world.is_escape_unlocked(),
            is_healthy,
            health_report,
            blind_spot: blind,
            visible_enemies: visible,
            recent_logs,
        }
    }
}

/// Cycles terrain presets in canonical order: `OpenField -> RoomWithDoor -> AlleyDeadEnd -> OpenField`.
pub const fn next_terrain_preset(preset: TerrainPreset) -> TerrainPreset {
    match preset {
        TerrainPreset::OpenField => TerrainPreset::RoomWithDoor,
        TerrainPreset::RoomWithDoor => TerrainPreset::AlleyDeadEnd,
        TerrainPreset::AlleyDeadEnd => TerrainPreset::OpenField,
    }
}

/// Cycles terrain presets in reverse order: `OpenField -> AlleyDeadEnd -> RoomWithDoor -> OpenField`.
pub const fn prev_terrain_preset(preset: TerrainPreset) -> TerrainPreset {
    match preset {
        TerrainPreset::OpenField => TerrainPreset::AlleyDeadEnd,
        TerrainPreset::RoomWithDoor => TerrainPreset::OpenField,
        TerrainPreset::AlleyDeadEnd => TerrainPreset::RoomWithDoor,
    }
}

/// Converts a signed relative bearing in `[-180, 180]` degrees into a cardinal [`Direction`].
pub fn relative_direction_from_bearing(bearing_deg: f32) -> Direction {
    if bearing_deg.abs() <= 45.0 {
        Direction::Front
    } else if bearing_deg > 45.0 && bearing_deg <= 135.0 {
        Direction::Left
    } else if bearing_deg < -45.0 && bearing_deg >= -135.0 {
        Direction::Right
    } else {
        Direction::Back
    }
}

/// Outward escape direction for an [`ExitZone`] touching a terrain boundary edge, matching
/// `game_core::combat::find_exit_blocking_enemy`.
fn exit_escape_direction(exit: &ExitZone, terrain: &TerrainMap) -> Option<SimVec2> {
    let min = exit.min();
    let max = exit.max();
    const EDGE_EPS: f32 = 0.05;
    let mut dir = SimVec2::ZERO;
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

/// Checks whether an active, upright enemy in a [`ReplayFrame`] blocks the player's corridor
/// to `exit` on `terrain` (used to sync 3D exit warning highlights and replay HUD), mirroring
/// `game_core::combat::find_exit_blocking_enemy` including trailing-pursuer exclusion inside
/// boundary exits (`forward_proj >= -0.10`).
pub fn find_replay_exit_blocking_enemy(
    frame: &ReplayFrame,
    exit: &ExitZone,
    terrain: &TerrainMap,
) -> Option<EntityId> {
    let player_pos = frame.player_pos;
    let entry_point = exit.closest_point(player_pos);
    let inside_exit = exit.contains(player_pos);
    let escape_dir = exit_escape_direction(exit, terrain);
    let seg = entry_point - player_pos;
    let len_sq = seg.x * seg.x + seg.y * seg.y;

    frame
        .enemies
        .iter()
        .filter(|enemy| {
            if enemy.hp <= 0 {
                return false;
            }
            if matches!(
                enemy.state_label.as_str(),
                "NEUTRALIZED" | "KNOCKDOWN"
            ) || enemy.state_label.starts_with("STAGGER")
            {
                return false;
            }
            if inside_exit {
                if enemy.pos.distance(player_pos) > EXIT_PATH_BLOCK_RADIUS_M {
                    return false;
                }
                if !terrain.has_line_of_sight(player_pos, enemy.pos) {
                    return false;
                }
                if let Some(dir) = escape_dir {
                    let rel = enemy.pos - player_pos;
                    let forward_proj = rel.x * dir.x + rel.y * dir.y;
                    return forward_proj >= -0.10;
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

pub fn format_terrain_preset(preset: TerrainPreset, locale: UiLocale) -> &'static str {
    match (locale, preset) {
        (UiLocale::Ko, TerrainPreset::OpenField) => "개활지",
        (UiLocale::Ko, TerrainPreset::RoomWithDoor) => "문이 있는 방",
        (UiLocale::Ko, TerrainPreset::AlleyDeadEnd) => "막다른 골목 길",
        (UiLocale::En, TerrainPreset::OpenField) => "Open Field",
        (UiLocale::En, TerrainPreset::RoomWithDoor) => "Room with Door",
        (UiLocale::En, TerrainPreset::AlleyDeadEnd) => "Dead-End Alley",
    }
}

pub fn format_terrain_short(preset: TerrainPreset, locale: UiLocale) -> &'static str {
    match (locale, preset) {
        (UiLocale::Ko, TerrainPreset::OpenField) => "개활지",
        (UiLocale::Ko, TerrainPreset::RoomWithDoor) => "방/문",
        (UiLocale::Ko, TerrainPreset::AlleyDeadEnd) => "골목길",
        (UiLocale::En, TerrainPreset::OpenField) => "Open",
        (UiLocale::En, TerrainPreset::RoomWithDoor) => "Room",
        (UiLocale::En, TerrainPreset::AlleyDeadEnd) => "Alley",
    }
}

pub fn format_terrain_objective(preset: TerrainPreset, locale: UiLocale) -> &'static str {
    match (locale, preset) {
        (UiLocale::Ko, TerrainPreset::OpenField) => {
            "목표: 전원 제압 또는 동시 무력화·4.0m 이탈 (ESCAPE)"
        }
        (UiLocale::Ko, TerrainPreset::RoomWithDoor) => {
            "목표: 출구 문 탐색 → 경로 확보 후 문으로 탈출 (또는 전원 제압)"
        }
        (UiLocale::Ko, TerrainPreset::AlleyDeadEnd) => {
            "목표: 골목 출구 탐색 → 좁은 통로 돌파 후 길 끝 탈출 (또는 전원 제압)"
        }
        (UiLocale::En, TerrainPreset::OpenField) => {
            "Goal: Neutralize all or open 4.0m / simultaneous ESCAPE window"
        }
        (UiLocale::En, TerrainPreset::RoomWithDoor) => {
            "Goal: Locate Exit Door -> clear blockers & escape through door"
        }
        (UiLocale::En, TerrainPreset::AlleyDeadEnd) => {
            "Goal: Locate Alley Street Exit -> break through & escape"
        }
    }
}

pub fn format_exit_kind(kind: ExitKind, locale: UiLocale) -> &'static str {
    match (locale, kind) {
        (UiLocale::Ko, ExitKind::Door) => "출구 문",
        (UiLocale::Ko, ExitKind::StreetEnd) => "골목 끝 출구",
        (UiLocale::En, ExitKind::Door) => "Exit Door",
        (UiLocale::En, ExitKind::StreetEnd) => "Alley Exit",
    }
}

/// Formats the live HUD terrain & exit guidance panel text without leaking undiscovered exit bearings.
pub fn format_terrain_exit_hud(snap: &HudSnapshot, locale: UiLocale) -> String {
    let mut lines = Vec::new();
    let terrain_name = format_terrain_preset(snap.terrain_preset, locale);
    let objective = format_terrain_objective(snap.terrain_preset, locale);
    match locale {
        UiLocale::Ko => lines.push(format!("지형: {terrain_name}  |  {objective}")),
        UiLocale::En => lines.push(format!("Terrain: {terrain_name}  |  {objective}")),
    }

    if snap.outcome == GameOutcome::VictoryEscape {
        lines.push(match locale {
            UiLocale::Ko => "★ 출구 탈출 성공! 안전한 이탈 경로를 확보했습니다.".to_string(),
            UiLocale::En => "★ ESCAPE VICTORY! Safely exited the hazard zone.".to_string(),
        });
    } else if snap.has_exits {
        let discovered: Vec<&ExitHudSummary> = snap.exits.iter().filter(|e| e.discovered).collect();
        if discovered.is_empty() {
            // Never reveal direction, angle, or distance before the exit is visually spotted.
            lines.push(match locale {
                UiLocale::Ko => "출구 미발견 — 시선을 돌려 출구를 찾으세요".to_string(),
                UiLocale::En => "Exit undiscovered — Turn head to locate the exit".to_string(),
            });
        } else {
            for exit in discovered {
                let dir_text = format_direction(exit.direction, locale);
                let kind_text = format_exit_kind(exit.kind, locale);
                let path_status = match (locale, exit.blocker_enemy_id) {
                    (UiLocale::Ko, Some(id)) => format!("적 #{id} 차단 중"),
                    (UiLocale::Ko, None) => "경로 열림".to_string(),
                    (UiLocale::En, Some(id)) => format!("Blocked by Enemy #{id}"),
                    (UiLocale::En, None) => "Path Clear".to_string(),
                };
                let cmd_hint = match (locale, exit.blocker_enemy_id) {
                    (UiLocale::Ko, Some(_)) => "적 제압/경직 후 출구 이동",
                    (UiLocale::Ko, None) => "명령: 출구 이동 (MoveTowardExit)",
                    (UiLocale::En, Some(_)) => "Stagger/clear blocker to exit",
                    (UiLocale::En, None) => "Cmd: MoveTowardExit",
                };
                lines.push(match locale {
                    UiLocale::Ko => format!(
                        "출구 발견 [{kind_text}]: {dir_text} ({:+.0}°) · {:.1}m · {path_status} | {cmd_hint}",
                        exit.bearing_deg, exit.distance_m
                    ),
                    UiLocale::En => format!(
                        "Exit Found [{kind_text}]: {dir_text} ({:+.0}°) · {:.1}m · {path_status} | {cmd_hint}",
                        exit.bearing_deg, exit.distance_m
                    ),
                });
            }
        }
    }

    if let Some(attrition) = format_attrition_status(snap.attrition_level, locale) {
        lines.push(attrition);
    }

    lines.join("\n")
}

/// Formats protracted-fight attrition pressure (`level > 0`), returning `None` when `0`.
pub fn format_attrition_status(attrition_level: u8, locale: UiLocale) -> Option<String> {
    if attrition_level == 0 {
        return None;
    }
    Some(match locale {
        UiLocale::Ko => format!(
            "▲ 장기전 압박 Lv.{attrition_level}/4 — 스태미나·방어 부담 증가, 신속한 이탈 권장"
        ),
        UiLocale::En => format!(
            "▲ Protracted Attrition Lv.{attrition_level}/4 — Rising fatigue/pressure, escape advised"
        ),
    })
}

pub fn format_combat_style(style: CombatStyle, locale: UiLocale) -> &'static str {
    match (locale, style) {
        (UiLocale::Ko, CombatStyle::Thug) => "불량배",
        (UiLocale::Ko, CombatStyle::Boxer) => "복서",
        (UiLocale::Ko, CombatStyle::Kickboxer) => "킥복서",
        (UiLocale::Ko, CombatStyle::Grappler) => "그래플러",
        (UiLocale::Ko, CombatStyle::Mixed) => "종합격투",
        (UiLocale::En, CombatStyle::Thug) => "Thug",
        (UiLocale::En, CombatStyle::Boxer) => "Boxer",
        (UiLocale::En, CombatStyle::Kickboxer) => "Kickboxer",
        (UiLocale::En, CombatStyle::Grappler) => "Grappler",
        (UiLocale::En, CombatStyle::Mixed) => "Mixed",
    }
}

pub fn format_skill_tier(skill: SkillTier, locale: UiLocale) -> &'static str {
    match (locale, skill) {
        (UiLocale::Ko, SkillTier::Untrained) => "미숙련",
        (UiLocale::Ko, SkillTier::Novice) => "초급",
        (UiLocale::Ko, SkillTier::Trained) => "숙련",
        (UiLocale::Ko, SkillTier::Veteran) => "베테랑",
        (UiLocale::En, SkillTier::Untrained) => "Untrained",
        (UiLocale::En, SkillTier::Novice) => "Novice",
        (UiLocale::En, SkillTier::Trained) => "Trained",
        (UiLocale::En, SkillTier::Veteran) => "Veteran",
    }
}

pub fn format_enemy_weapon(weapon: EnemyWeapon, locale: UiLocale) -> &'static str {
    match (locale, weapon) {
        (UiLocale::Ko, EnemyWeapon::Unarmed) => "맨손",
        (UiLocale::Ko, EnemyWeapon::Blunt) => "둔기",
        (UiLocale::Ko, EnemyWeapon::Bladed) => "나이프",
        (UiLocale::Ko, EnemyWeapon::Firearm) => "권총",
        (UiLocale::En, EnemyWeapon::Unarmed) => "Unarmed",
        (UiLocale::En, EnemyWeapon::Blunt) => "Blunt",
        (UiLocale::En, EnemyWeapon::Bladed) => "Knife",
        (UiLocale::En, EnemyWeapon::Firearm) => "Gun",
    }
}

/// Formats an enemy's full combat profile (`style · skill · weapon`) in Korean or English.
pub fn format_enemy_profile(profile: EnemyProfile, locale: UiLocale) -> String {
    format!(
        "{}·{}·{}",
        format_combat_style(profile.style, locale),
        format_skill_tier(profile.skill, locale),
        format_enemy_weapon(profile.weapon, locale),
    )
}

/// Formats an enemy's 3D overhead tag. Preserves concise `#N` / `★ #N` labels for the
/// baseline (`Thug` / `Novice` / `Unarmed`) profile while showing style, skill, and weapon
/// status for profiled or armed enemies.
pub fn format_enemy_overhead_tag(
    enemy_id: EntityId,
    profile: EnemyProfile,
    is_target: bool,
    locale: UiLocale,
) -> String {
    let prefix = if is_target {
        format!("★ #{enemy_id}")
    } else {
        format!("#{enemy_id}")
    };
    if profile.is_default_baseline() {
        prefix
    } else {
        format!(
            "{prefix} {}·{} [{}]",
            format_combat_style(profile.style, locale),
            format_skill_tier(profile.skill, locale),
            format_enemy_weapon(profile.weapon, locale),
        )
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
        (UiLocale::Ko, StrikeTechnique::HammerFist) => "해머펀치·뒤통수 (Hammer Fist)",
        (UiLocale::En, StrikeTechnique::PalmHeel) => "PALM HEEL",
        (UiLocale::En, StrikeTechnique::PushKick) => "PUSH KICK",
        (UiLocale::En, StrikeTechnique::GroinKick) => "GROIN KICK",
        (UiLocale::En, StrikeTechnique::Elbow) => "ELBOW",
        (UiLocale::En, StrikeTechnique::HammerFist) => "HAMMER FIST (Nape)",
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
        (UiLocale::Ko, PlayerCommand::CloseIn { target_id }) => {
            format!("밀착 진입 (팔꿈치·잡기 거리) -> 적 #{target_id}")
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
        (UiLocale::Ko, PlayerCommand::Disarm { target_id }) => {
            format!("무장 해제 (Disarm) -> 적 #{target_id}")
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
        (UiLocale::Ko, PlayerCommand::MoveTowardExit { exit_id }) => {
            format!("출구 이동 (Exit #{exit_id})")
        }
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
        (UiLocale::En, PlayerCommand::CloseIn { target_id }) => {
            format!("Close In (Elbow/Grapple) -> Enemy #{target_id}")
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
        (UiLocale::En, PlayerCommand::Disarm { target_id }) => {
            format!("Disarm Weapon -> Enemy #{target_id}")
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
        (UiLocale::En, PlayerCommand::MoveTowardExit { exit_id }) => {
            format!("Move Toward Exit #{exit_id}")
        }
        (UiLocale::En, PlayerCommand::Escape) => "★ ESCAPE (Tactical Victory)".to_string(),
    }
}

pub fn format_player_state(state: &PlayerState, locale: UiLocale) -> String {
    let code = game_core::log::player_state_label(state);
    match (locale, code) {
        (UiLocale::Ko, "OBSERVE") => "관찰/대기 (OBSERVE)".to_string(),
        (UiLocale::Ko, "TURN_HEAD") => "시선 회전 중 (TURN_HEAD)".to_string(),
        (UiLocale::Ko, "TARGET_SELECT") => "타겟 지정 (TARGET_SELECT)".to_string(),
        (UiLocale::Ko, "MOVE_TOWARD_EXIT") => "출구 이동 중 (MOVE_TOWARD_EXIT)".to_string(),
        (UiLocale::Ko, "APPROACH") => "접근 중 (APPROACH)".to_string(),
        (UiLocale::Ko, "STRIKE") => "타격 발동 (STRIKE)".to_string(),
        (UiLocale::Ko, "STRIKE_PALM_HEEL") => "장저 타격 (PALM HEEL)".to_string(),
        (UiLocale::Ko, "STRIKE_PUSH_KICK") => "밀어차기 (PUSH KICK)".to_string(),
        (UiLocale::Ko, "STRIKE_GROIN_KICK") => "급소차기 (GROIN KICK)".to_string(),
        (UiLocale::Ko, "STRIKE_ELBOW") => "팔꿈치 타격 (ELBOW)".to_string(),
        (UiLocale::Ko, "FEINT") => "페이크 (FEINT)".to_string(),
        (UiLocale::Ko, "GRAPPLE") => "잡기/클린치 (GRAPPLE)".to_string(),
        (UiLocale::Ko, "DISARM") => "무장 해제 (DISARM)".to_string(),
        (UiLocale::Ko, "GUARD_COUNTER") => "정면 가드 (GUARD)".to_string(),
        (UiLocale::Ko, "PARRY_SLIP") => "흘리기 이동 (PARRY_SLIP)".to_string(),
        (UiLocale::Ko, "INTERCEPT_REACT") => "난입 대응! (INTERCEPT)".to_string(),
        (UiLocale::Ko, "RECOVERY") => "후딜레이 (RECOVERY)".to_string(),
        (UiLocale::Ko, "STAGGER" | "STAGGER_SNAP_BACK") => "피격 경직-안면! (STAGGER)".to_string(),
        (UiLocale::Ko, "STAGGER_DOUBLE_OVER") => "피격 경직-복부! (STAGGER)".to_string(),
        (UiLocale::Ko, "STAGGER_GROIN_CLUTCH") => "피격 경직-급소! (STAGGER)".to_string(),
        (UiLocale::Ko, "STAGGER_KNOCKBACK") => "피격 밀림! (KNOCKBACK)".to_string(),
        (UiLocale::Ko, "STAGGER_GUARD_FLINCH") => "가드 흔들림! (FLINCH)".to_string(),
        (UiLocale::Ko, "KNOCKDOWN") => "다운/쓰러짐! (KNOCKDOWN)".to_string(),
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
        (UiLocale::Ko, EnemyState::Knockdown { remaining_ticks }) => {
            format!("다운!({remaining_ticks}t)")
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
        (UiLocale::En, EnemyState::Knockdown { remaining_ticks }) => {
            format!("KNOCKDOWN({remaining_ticks}t)")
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

#[cfg(test)]
mod tests {
    use super::*;
    use game_core::state::{CombatStyle, EnemyProfile, EnemyWeapon, SkillTier};

    #[test]
    fn formats_disarm_command_and_tracks_live_disarm_action_phase() {
        let profile = EnemyProfile::new(CombatStyle::Thug, SkillTier::Novice, EnemyWeapon::Firearm);
        let world = SimulationWorld::profiled_duel(profile, 1.2);
        let mut client = ClientState::from_world(world);

        let disarm_cmd = PlayerCommand::Disarm { target_id: 1 };
        assert!(client.world.available_commands().contains(&disarm_cmd));

        let ko = format_command_with_chance(&client.world, &disarm_cmd, UiLocale::Ko);
        let en = format_command_with_chance(&client.world, &disarm_cmd, UiLocale::En);
        assert!(ko.contains("무장 해제") && ko.contains('%'));
        assert!(en.contains("Disarm Weapon") && en.contains('%'));

        client.world.apply_command(disarm_cmd);
        assert!(format_player_state(&client.world.player.state, UiLocale::Ko).contains("DISARM"));
        assert!(client.live_player_action_phase().is_some());
    }

    #[test]
    fn formats_move_toward_exit_and_tracks_live_action_phase() {
        let mut world = SimulationWorld::preset_scenario_with_terrain(
            1,
            game_core::TerrainPreset::RoomWithDoor,
        );
        world.player.look_angle_deg = 180.0;
        world.update_exit_discovery();
        let mut client = ClientState::from_world(world);

        let move_cmd = PlayerCommand::MoveTowardExit { exit_id: 1 };
        assert!(client.world.available_commands().contains(&move_cmd));
        assert!(format_command(&move_cmd, UiLocale::Ko).contains("출구 이동"));
        assert!(format_command(&move_cmd, UiLocale::En).contains("Move Toward Exit"));

        client.world.apply_command(move_cmd);
        assert!(
            format_player_state(&client.world.player.state, UiLocale::Ko)
                .contains("MOVE_TOWARD_EXIT")
        );
        assert!(client.live_player_action_phase().is_some());
    }
}
