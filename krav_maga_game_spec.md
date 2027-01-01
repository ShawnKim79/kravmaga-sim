# 프로젝트 사양서: 1인칭 크라브마가 수싸움 격투 게임 (프로토타입)

> **목적:** 반사신경과 빠른 조작을 배제하고, **타임라인 수싸움 · 시야 사각 예측 · 1:N 포지셔닝**으로 즐기는 1인칭 크라브마가 격투 시뮬레이션의 Rust 콘솔 프로토타입 구현 사양서.

---

## 1. 기술 스택 및 아키텍처 (Rust)

- **핵심 설계 원칙:** 시뮬레이션 코어(`game_core`)와 입출력/렌더링(`tui_client`)을 크레이트로 완전 분리하여, 추후 3D 엔진 이식 시 코어 로직을 그대로 재사용한다.
- **Phase 1 (콘솔 프로토타입):**
  - 언어: **Rust** (Workspace 구성: `crates/game_core`, `crates/tui_client`)
  - TUI: `ratatui` + `crossterm` (또는 순수 CLI)
  - 콘솔 화면 구성:
    1. **1인칭 시야뷰:** FOV 내 적 위치·상태·타이밍 게이지 + 사각(`OUT_OF_FOV`) 청각 경고 레이더(좌/우/후방)
    2. **타임라인 바:** 현재 틱(`tick`), 플레이어 및 가시 적의 행동 진행도
    3. **선택지 메뉴:** 현재 상태에 따른 분기 액션 목록
- **Phase 2 (3D 확장 엔진 추천):**
  - **Bevy (추천):** Rust 네이티브 ECS 엔진. 1인칭 카메라, 3D 공간 음향(사각 단서), 리플레이 재생기 구현에 최적이며 `game_core` 직접 연동 가능 *(대안: Godot 4 + `gdext`)*

---

## 2. 핵심 컨셉 및 승패 조건 (크라브마가 시뮬레이션)

- **핵심 재미:** 전멸이 아닌 **생존과 전투 이탈(탈출)**을 목표로 하는 1:N 전술 수싸움.
- **기술 코스트:** **없음.** 모든 행동은 자원 소모 없이 순수 **소요 시간(프레임/틱 타이밍)**만 가진다.
- **승리 조건 (2가지 중 1개 달성 시 즉시 승리):**
  1. `ALL_NEUTRALIZED`: 모든 적이 전투 불능(제압/다운) 상태가 됨.
  2. `ESCAPE_WINDOW`: 활성 상태인 모든 적이 동시에 **$T_{escape}$ 이상 행동 불능(경직/시야 차단/거리 이탈)** 상태가 되면 **`ESCAPE` 선택지 해금 → 실행 시 승리**.
- **패배 조건:**
  - `PLAYER_SUBDUED`: 플레이어 HP 고갈 또는 다수 포위/연속 `STAGGER` 상태에서 적에게 제압당함.

---

## 3. 플레이어 상태 머신 (HFSM)

- **`OBSERVE` (대기 / 관찰 — 기본 허브)**
  - 연속 실시간 진행: 공격 가능 반경(`MELEE_RANGE_M = 1.5m`) 밖에 적이 있을 때는 별도 `WAIT` 턴 넘기기 없이 틱이 연속으로 흐르며, 적이 공격 가능 반경에 진입하거나 위협을 시작할 때 자동 일시정지된다.
  - `TURN_HEAD(dir)`: 좌/우/후방 시선 회전으로 사각 확인 *(회전 중 전방 방어 공백 발생)*
- **`TARGET_SELECT` (타겟 지정 / 전환)**
  - 시야 내(`IN_FOV`) 적 중 주 타겟(`target_id`) 지정 및 전환
- **`ENGAGING` (상위 교전 그룹)**
  - **`APPROACH(target_id)`**: 지정 타겟에게 거리 좁히기 *(이동 중 측·후면 사각 각도 변동)*
  - **`OFFENSE` (공격 분기)**:
    - `STRIKE(zone)`: 상·중·하단/급소 타격 선택
    - `FEINT`: 짧은 페이크로 적의 방어 자세 유도 후 즉시 재분기
  - **`DEFENSE` (방어 / 흘리기)**:
    - `GUARD_COUNTER`: 정면 공격 방어 후 즉시 반격(`OFFENSE` 전이). *사각 공격에는 무방비*
    - `PARRY_SLIP(dir)`: 공격을 흘리며 측/후방으로 포지션 이동 + 시선/타겟 재조정 *(적을 일직선으로 겹치게 유도)*
  - **`INTERCEPT_REACT` (난입 인터럽트)**:
    - `APPROACH` 또는 `DEFENSE` 도중 제3의 적(`Enemy_B`)이 공격권에 침입하면 타임라인 강제 정지 후 전이:
      - `SWITCH_TO_DEFEND(Enemy_B)`: 기존 행동 취소 및 긴급 방어 전환 *(짧은 자세 전환 딜레이 발생)*
      - `COMMIT_ORIGINAL`: 난입을 무시하고 원래 타겟 행동 강행 *(동시 피격 위험)*
      - `DISENGAGE`: 스텝 이탈 후 `OBSERVE` 복귀
- **`RECOVERY / STAGGER` (후딜레이 / 경직)**
  - 공격·방어 후딜레이 또는 피격 경직 구간 (방어·회피 불가) → 종료 시 `OBSERVE` 복귀

---

## 4. 시야(FOV) & 사각(Blind Spot) 단서 시스템

- **시야각 기준:** 플레이어 정면 기준 `±55°` (총 `110°`)를 `IN_FOV`, 그 외를 `OUT_OF_FOV`로 판정.
- **`IN_FOV` (시야 내):** 적의 정확한 위치, 현재 FSM 상태, **남은 액션 타임라인 게이지**를 UI에 명확히 표시.
- **`OUT_OF_FOV` (사각):** 적의 정확한 상태·게이지를 숨기고 아래 **예측 단서**만 제공:
  - *기억 잔상:* 시야에서 벗어나기 직전의 마지막 위치와 이동 방향 벡터
  - *청각 단서:* 방향(좌/우/후방)별 발소리(접근 속도), 공격 직전 기합/호흡음(`TELEGRAPH` 경고), 난입(`INTERCEPT`) 긴급 경고음

---

## 5. 적 AI & 1:N 포지셔닝 규칙

- **AI 역할 슬롯 (동시 억까 방지 & 전략 유도):**
  - `ENGAGER` (최대 1명): 플레이어 정면에서 교전·공격 담당
  - `FLANKER` (최대 1명): 플레이어의 `OUT_OF_FOV` 방향으로 우회하여 `INTERCEPT` 시도 *(이동 시 청각 단서 발생)*
  - `CIRCLER` (나머지): 중거리에서 선회 대기 *(빈틈 발생 시 `FLANKER`/`ENGAGER` 승격)*
- **적 FSM:** `STALK/CIRCLE` → `ADVANCE` → `TELEGRAPH` *(사각 시 청각 단서 방출)* → `STRIKE` → `RECOVER` / `STAGGER` / `NEUTRALIZED`
- **Body Block (일직선 가림) 룰:**
  - 플레이어 기준 적 A의 시선/경로 뒤에 적 B가 일정 각도 이내로 겹치면, B는 충돌/오사 방지로 인해 공격 및 난입 불가 상태(`BLOCKED`)가 됨.

---

## 6. 타임라인 & 리플레이 시스템

- **Continuous Real-Time Active-Pause Tick Loop:** 1틱 단위로 시뮬레이션이 연속 실시간 진행되며(예: `10 ticks = 1.0초`), 공격 가능 반경(`MELEE_RANGE_M = 1.5m`) 밖의 원거리 이동(`ADVANCE`/`STALK`/`FLANKER`)이나 비근접 액션 완료에서는 끊기지 않고 계속 진행한다.
- **Decision Point (자동 일시정지 트리거):**
  1. 적이 공격 가능 반경(`MELEE_RANGE_M = 1.5m`) 안으로 새로 진입하거나, 플레이어가 액션을 마치고 `OBSERVE`로 복귀했을 때 활성 적이 이미 `MELEE_RANGE_M` 안에 있는 경우 (`IN_FOV`이면 `InFovThreatStarted`, `OUT_OF_FOV`이면 `BlindSpotAudioCue`)
  2. 근접 범위(`<= MELEE_RANGE_M`) 내 적이 공격 예고(`TELEGRAPH` 또는 `GRAPPLE`)를 시작
  3. `OUT_OF_FOV` 사각지대에서 근접 위협/청각 경보(`BlindSpotAudioCue`) 포착
  4. 제3자의 `INTERCEPT` 발생 (`ThirdPartyIntercept`)
- **Replay Buffer:** 매 틱마다 `(tick, player_pos, look_angle, player_state, enemies_snapshot[])`를 벡터에 기록. 전투 종료(승/패) 후 콘솔 탑다운 뷰(Phase 1) 또는 3인칭 시네마틱(Phase 2)으로 연속 재생.

---

## 7. 프로토타입용 임시 전투 판정 규칙 (Temporary Resolution Rules)

> 추후 정교한 물리·확률 계산식으로 대체하기 전, 콘솔 프로토타입 검증용으로 사용하는 **결정론적(Deterministic) 상성·타이밍 규칙**이다. (기준: `10 ticks = 1.0초`)

### 7.1 유효 사거리 및 각도 판정
- **근접 사거리:** 플레이어와 적의 거리 `d <= 1.5m`일 때 `STRIKE` 유효.
- **방어 가능 각도:** 플레이어 `GUARD_COUNTER`는 플레이어 시선 기준 정면 `IN_FOV(±55°)` 내 공격에만 유효. **사각(`OUT_OF_FOV`) 공격은 가드 불가(즉시 피격)**.

### 7.2 상태 상성 매트릭스 (임시)
- **플레이어 `STRIKE` vs 적 `RECOVER` / `STAGGER`:**
  - **확정 명중** (적 추가 경직 + HP 피해)
- **플레이어 `STRIKE` vs 적 `TELEGRAPH` (공격 예비 동작):**
  - **카운터 명중** (적 공격 중단 + 경직 시간 **1.5배** 부여)
- **플레이어 `STRIKE` vs 적 `STALK` / `ADVANCE` (방어 태세):**
  - 기본 **가드됨** (플레이어 짧은 후딜 `6 ticks`).
  - 단, 직전 행동이 **`FEINT`였을 경우 가드 무시 확정 명중**.
- **플레이어 `GUARD_COUNTER` vs 적 `STRIKE` (정면):**
  - **방어 성공** → 즉시 `OFFENSE` 반격 창 개방 (반격 시 카운터 보너스)
- **플레이어 `PARRY_SLIP(dir)` vs 적 `STRIKE`:**
  - **흘려내기 성공** → 피격 무효 + 플레이어 지정 방향(`dir`)으로 `1.2m` 스텝 이동 + 적은 빈손 후딜(`STAGGER 12 ticks`) 진입.
  - 이동 결과 다른 적이 일직선 뒤에 배치되면 즉시 `Body Block` 적용.

### 7.3 크라브마가 부위별 임시 스펙 (선딜 / 후딜 / 적 경직)
- **상단 (`HIGH` - 안면/목):**
  - 발동 `7 ticks` / 후딜 `6 ticks` / 명중 시 피해 `30`, 적 경직 **`22 ticks`**
- **중단 (`MID` - 명치/복부):**
  - 발동 `5 ticks` / 후딜 `5 ticks` / 명중 시 피해 `20`, 적 경직 **`16 ticks`**
- **하단 (`LOW` - 사타구니/무릎, 크라브마가 특화 급소):**
  - 발동 `4 ticks` / 후딜 `6 ticks` / 명중 시 피해 `25`, 적 경직 **`28 ticks`** *(정면 가드 중인 적에게도 50% 경직 관통)*

### 7.4 도주 승리(`ESCAPE_WINDOW`) 판정 기준
- **`T_escape = 20 ticks` (2.0초):**
  - 전투 중 모든 활성 적(`HP > 0`) 각각이 아래 3가지 조건 중 하나를 **동시에** 만족할 때 `ESCAPE` 선택지 활성화:
    1. `STAGGER` 잔여 시간 `>= 20 ticks`
    2. `Body Block` 상태
    3. 플레이어와 거리 `>= 4.0m` (이탈 거리 확보)
- **제압 기준:** 적 `HP <= 0` 시 `NEUTRALIZED` (영구 무력화). 플레이어 `HP <= 0` 또는 `STAGGER` 중 `OUT_OF_FOV` 피격 누적 시 `PLAYER_SUBDUED` (패배).

### 7.5 적 피격 반응(`HitReactionKind`) 분기 스펙
타격 성공 시 적의 `STAGGER`는 단일 모션이 아니라 **타격 부위·기술 특성·가드 여부**에 따라 반응 상태를 분기한다. (`game_core` 상태 전파 → `bevy_client` 전용 VF1 포즈 및 리플레이 동기화)
- **`SnapBack` (`HIGH` 안면/목 명중):** 고개·상체가 뒤로 젖혀지며 전방 가드 공백 노출.
- **`DoubleOver` (`MID` 명치/복부 명중):** 상체를 앞으로 숙이며 복부를 감싸는 자세 (단기 `HIGH` 후속타 취약).
- **`GroinClutch` / `KneeBuckle` (`LOW` 사타구니/무릎 명중):** 무릎이 굽혀지고 무게중심이 급격히 낮아짐 (장기 경직 + 가드 관통).
- **`Knockback` (푸시 킥/밀치기 명중):** 적 위치가 후방으로 밀려남(`+0.6m ~ +1.0m`), 뒤쪽 적과 겹치면 `Body Block` 유발 및 `ESCAPE` 거리 확보에 기여.
- **`GuardFlinch` (정면 가드 중 피격/50% 관통):** 짧은 가드 자세 밀림 후 즉시 재교전.
- **카운터(`TELEGRAPH` 중 피격) 보너스:** 위 기본 반응에 경직 시간 `1.5배` 적용.

### 7.6 적 속성 모델 (`EnemyProfile`) 및 무장·무장 해제 (`Disarm`) 규칙
적 캐릭터는 전투 배경(`CombatStyle`), 수련 정도(`SkillTier`), 무장 상태(`EnemyWeapon`)로 구성된 `EnemyProfile`을 가지며, 기본값은 기존 호환성을 유지하는 `(Thug, Novice, Unarmed)`이다.
- **전투 배경 (`CombatStyle`):**
  - `Thug`: 기본 기준선 (비수련 불량배).
  - `Boxer`: 상단(`High`/`PalmHeel`) 회피·가드 보정 높고 선딜이 짧으나, 하단(`Low`/`GroinKick`/`PushKick`) 및 클린치(`Grapple`)에 상대적 취약.
  - `Kickboxer`: 중·하단 킥(`Low`/`GroinKick`/`PushKick`) 대응·가드 관통 억제 우수.
  - `Grappler`: 클린치·그랩(`Grapple`) 저항·피해 경감 강하나 스탠드업 타격에 상대적 노출.
  - `Mixed`: 타격·그랩 전 영역 균형 방어.
- **수련 정도 (`SkillTier`):** `Untrained` / `Novice` / `Trained` / `Veteran`
  - 숙련도가 높을수록 `FighterStats`(근력·피지컬·최대 스태미나)가 상승하고, `TELEGRAPH` 선딜과 `RECOVER` 후딜이 단축되며, 적 방어 반응 보정(`defense_reaction_bonus_pct`, 플레이어 타격 명중률 감소) 및 카운터 압박 보정(`counter_threat_bonus_pct`, 플레이어 방어·회피 성공률 감소)이 강화된다.
- **방어/회피 확률 실판정 일치 (`GUARD_COUNTER` / `PARRY_SLIP`):**
  - `GUARD_COUNTER`와 `PARRY_SLIP`은 현재 가장 급박한 공격/선딜 위협 적(`Strike` > `Telegraph`/`Grapple` 순, 없으면 주 타겟 폴백)을 기준으로 `guard_success_chance_pct` / `defense_success_chance_pct`를 계산해 HUD/TUI에 표시하며, 실제 공격 해결(`timeline.rs`)에서도 동일한 확률로 성공/실패를 판정한다.
  - 방어/회피 판정 실패 시 피격(`HitPlayer`) 및 플레이어 `STAGGER`가 적용된다. `Firearm` 공격·사각(`OUT_OF_FOV`) 공격·적 `Grapple`에 대한 `GUARD_COUNTER`는 표시 확률 `0%`이며 실제로도 방어할 수 없다.
- **무장 상태 (`EnemyWeapon`) 및 위협/무장 해제 (`Disarm`):**
  - `Unarmed`: 유효 사거리 `1.6m` (위협 진입 `1.5m`), 기본 피해 `18`, 정면 가드 성공 시 피해 `0`.
  - `Blunt` (둔기): 유효 사거리 `2.1m` (위협 진입 `1.95m`), 기본 피해 `28`, 강한 피격 경직(`8 ticks`), 정면 가드 성공 시 관통 피해(`8`), 무장 해제 사거리 `1.35m`.
  - `Bladed` (흉기): 유효 사거리 `1.75m` (위협 진입 `1.65m`), 치명 피해 `34`, 정면 가드 성공 시 관통 피해(`14`), 무장 해제 사거리 `1.35m`.
  - `Firearm` (총기): 원거리 조준 위협 사거리 `5.0m` / 사격 사거리 `5.5m`, 치명 피해 `45`, 맨손 `GUARD_COUNTER` 방어 불가(`guardable = false`, `guard_chip_damage = 0`, 가드 가능한 다른 위협이 없을 때 `available_commands`에서 제외 및 표시 확률 `0%`), 사거리 내 조준 시 자동 일시정지 및 `ESCAPE` 거리 조건 확장(`>= 6.0m`), 원거리 `PARRY_SLIP` 성공 시 사선 회피 스텝. 근접(`<= 1.45m`) 진입 시 `PlayerCommand::Disarm` 선택 가능.
  - **`Disarm` 판정:** 확률 롤 완료 후 스태미나(`12`)를 차감해 표시 확률과 실제 스태미나 임계(`stamina < 30`) 판정이 일치한다. 성공 시 `enemy.profile.weapon`을 `EnemyWeapon::Unarmed`로 전환하고 경직 부여 및 `CombatEvent::PlayerDisarmResolved`·`EnemySnapshot.profile`에 기록한다. 실패(저항) 시 무장별 치명 위험에 따른 반격 피해(`chip_damage`)가 적용되며, 비활성(`Neutralized`) 대상이나 선딜 도중 사거리 이탈 시 `OutOfRange`로 안전하게 종료된다.

### 7.7 지형·출구 모델 (`TerrainMap`) 및 공간 탈출·장기전 규칙 (Issue `#2`)
- **지형 프리셋 (`TerrainPreset`):** `OpenField` (기본값, ±6.5m 개활지 — 기존 동작 100% 하위 호환), `RoomWithDoor` (4면 외벽·개방 문구간·실내 가구·`ExitKind::Door`), `AlleyDeadEnd` (양쪽 벽·막다른 벽·기둥/엄폐물·`ExitKind::StreetEnd`).
- **장애물·출구 속성:** `ObstacleRect`는 `ObstacleKind` (`Wall` ~2.8m / `Pillar` ~2.4m / `Furniture` ~0.85~1.2m), `blocks_movement`, `blocks_los`를 제공하며, 순수 `std` 선분-AABB 교차(`has_line_of_sight`)와 원형-AABB 스윕 충돌(`move_with_terrain_collision`, `enforce_min_separation_in_terrain`)로 이동·접근·흘리기·반동·노크백 벽 트립(`COLLISION_TRIP_THRESHOLD_FACTOR`)을 통일 처리한다.
- **출구 360° 시야 스캔 발견:** `update_exit_discovery()`는 출구가 `IN_FOV`(±55°)에 들어오고 `blocks_los` 장애물에 가려지지 않았을 때 `ExitZone.discovered = true`로 전환하고 `CombatEvent::ExitDiscovered`를 기록한다. 미발견 출구에는 `PlayerCommand::MoveTowardExit`를 사용할 수 없다.
- **시야·총기 사선 및 적 몸체 경로 차단:** `blocks_los` 장애물은 플레이어의 적 시야/타겟팅 및 `Firearm` 사격 사선(LOF)을 차단한다(엄폐 뒤 사격은 `EnemyAttackOutcome::BlockedByCover`로 무효화되며 총기 적은 사선 확보를 위해 측면 이동). 출구 경로 위에 활동 중이고 `Knockdown`/`Neutralized` 또는 `stagger_remaining() >= 10`이 아닌 적이 있으면 `CombatEvent::ExitBlocked`로 차단되며, `PushKick`/`ParrySlip`/`GroinKick`·경직·무력화로 경로를 열어야 통과할 수 있다.
- **지형별 승리 조건 및 장기전 부담 (`attrition_level`):** `OpenField`는 기존 `can_escape()`(4m/전원 경직)를 유지하고, 출구가 있는 지형(`RoomWithDoor`/`AlleyDeadEnd`)은 추상 4m 탈출을 비활성화해 발견된 출구 도달(`VictoryEscape`) 또는 전원 무력화(`VictoryAllNeutralized`)로 승리한다. 초반 `30틱` 이후 누적되는 `attrition_level`(0~4)은 플레이어 스태미나 회복 저하·추가 소모 및 주변 `Flanker`/`Circler` 포위·공격 템포 강화를 유발해 장기 소모전보다 출구 확보 탈출을 유도한다.

---

## 8. 권장 Rust 프로젝트 디렉토리 구조

```text
krav-sim/
├── Cargo.toml                  # workspace 설정
└── crates/
    ├── game_core/              # 순수 시뮬레이션 로직 (렌더링 의존성 0)
    │   ├── src/
    │   │   ├── lib.rs
    │   │   ├── state.rs        # Player HFSM, Enemy FSM, 상태 전이
    │   │   ├── timeline.rs     # Active-Pause 틱 루프 & Decision Point
    │   │   ├── fov.rs          # 시야각(±55°), 사각 단서, Body Block 판정
    │   │   ├── combat.rs       # 임시 전투 판정, 부위별 수치, 승패 조건
    │   │   └── replay.rs       # ReplayBuffer 기록 및 직렬화
    └── tui_client/             # 콘솔 프로토타입 UI (ratatui / crossterm)
        └── src/
            ├── main.rs
            ├── ui_fpv.rs       # 1인칭 시야 & 사각 청각 레이더 렌더링
            └── ui_replay.rs    # 전투 종료 후 탑다운 리플레이 재생기
```
