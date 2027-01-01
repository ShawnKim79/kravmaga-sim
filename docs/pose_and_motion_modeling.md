# 크라브마가 자세·동작 모델링 레퍼런스 (Pose & Motion Modeling)

> `KravMagaSim` Milestone 1(Issue `#3`: 거리별 타격·방어 모션 & 피격 반응 분기) 구현을 위한 크라브마가 생체역학 요약, `EnemyPoseSpec` 예시, 외부 모캡/포즈 추출 파이프라인 정리 문서입니다.

---

## 1. 리그 규약 및 보간 원칙 (`crates/bevy_client/src/model.rs`)

- **좌표 및 회전 규약:**
  - 로컬 전방(상대 방향): `-Z`, 상향: `+Y`
  - 회전 순서: `EulerRot::YXZ` (`[pitch_x, yaw_y, roll_z]`, 라디안)
  - `torso_pitch_rad < 0.0`: 전방 숙임 / `> 0.0`: 후방 젖힘
  - `elbow_pitch_rad` ∈ `[-0.05, 2.50]`: 전완 전방/상방 굴곡 (`>= 0.0`)
  - `knee_pitch_rad` ∈ `[-2.50, 0.05]`: 정강이 후방 굴곡 (`<= 0.0`)
- **자동 검증 제약:** `validate_pose_biomechanics()` (관절 ROM) 및 `validate_rig_global_transforms()` (발 접지 `lowest_foot_y ∈ [-0.05, 0.22]m`, 주먹-몸통/머리 자가 관통 금지) 통과 필수.
- **단계별 키프레임 보간(Phase Keyframing):**
  - 단순 2포즈 `lerp` 대신 타격/발차기는 **3단계 키프레임**(`0.0~0.3` Chamber/Telegraph → `0.3~0.6` Extension/Impact → `0.6~1.0` Recover)으로 보간해 발 지면 관통과 팔-몸통 클리핑을 방지합니다.

---

## 2. 거리별 크라브마가 자세·기술 생체역학

### 2.1 기본 자세 (Stances)
- **Passive / Semi-Passive Stance:** 비공격적 대화 제스처(양손 흉부 높이 개방, 손바닥 전방), 체중 50:50. 360° 방어 및 팜 힐로 즉각 전환 가능.
- **General Ready (Outlet) Stance:** 앞발 20~30° 내회전(사타구니 보호), 체중 60:40 전방, 턱 당김(`head_pitch < 0`), 팔꿈치 늑골 앞 고정.

### 2.2 거리별 타격 (`Strike`)
- **중·근거리 (`1.0~1.5m`):**
  - **Jab / Cross:** 최소 예비 동작으로 직선 펀치, 뒷발 회전과 골반·어깨 스냅(`torso_yaw` + `waist_yaw`) 동반.
  - **Palm Heel Strike:** 주먹 대신 장근(손바닥 하단)으로 직선 타격. 손목 신전 상태에서 체중 전방 이동.
  - **Groin Kick:** 최소 챔버로 하단 직선 타격 → 골반 전방 스러스트(`lunge_offset_z < 0`) 후 즉시 회수.
  - **Push Kick (Teep) / Oblique Kick:** 힙 굴곡 후 발바닥/정강이로 상대 골반·무릎 밀어냄 (`Knockback` 유발).
  - **Low Roundhouse Kick:** 축발 외회전 + 골반 내회전으로 대퇴부/종아리 외측 타격.
- **근접 (`0.5~1.0m`):**
  - **Hook / Uppercut:** 팔꿈치 ~90° 고정 후 몸통 회전(훅) 또는 무릎·골반 상향 추진(어퍼컷).
  - **Hammer Fist (전방/하향/측후방):** 주먹 바닥면(소지구)으로 타격, 어깨 내전·전완 신전 위주.
  - **Knife-Hand / Throat Strike:** 손날/호구(엄지-검지 사이)로 목·경동맥 부위 수평/대각 타격.
  - **Horizontal / Diagonal Elbow:** 팔꿈치 강하게 굴곡(`elbow_pitch ≈ 2.1~2.3 rad`) 후 어깨·몸통 회전으로 수평/대각선 타격.
- **초근접 / 클린치 (`<= 0.5m`):**
  - **Knee Strike (Regular / Groin):** 양손 클린치 전방 뻗기 + 골반 전방 밀기 + 차는 다리 힙 굴곡/무릎 완전 굴곡(`knee_pitch ≈ -2.0 rad`).
  - **Vertical Elbow / Headbutt / Shoulder Strike:** 흉추·경추 급격한 전방 굴곡(`torso_pitch`, `head_pitch`) 또는 어깨 전방 돌진.

### 2.3 방어 (`Defense`) 및 사각 대응
- **360° Outside Defense:** 팔꿈치 ~90° 유지한 채 전완 뼈로 외부 궤적(훅, 오버핸드, 나이프 스윙)을 90° 각도로 차단 + **동시에 반대 손 직선 반격**.
- **Inside Defense:** 손바닥을 세워 전방 대각선으로 직선 공격을 안쪽에서 빗겨내며 몸통 측면 이탈(`PARRY_SLIP`).
- **측면·후방 사각 대응:** 시선 회전(`head_yaw`) 동반 후방/측면 해머 피스트, 후방 엘보우, 사이드/백 킥.

### 2.4 적 피격 반응 (`HitReactionKind`)
- **`SnapBack` (`HIGH` 안면/목 명중):** 경추·상체 후방 젖힘(`torso_pitch > 0`, `head_pitch > 0`), 전방 가드 공백 노출.
- **`DoubleOver` (`MID` 명치/복부 명중):** 상체 전방 숙임(`torso_pitch < 0`), 양팔 복부 감쌈.
- **`GroinClutch` (`LOW` 사타구니 명중):** `hip_offset_y` 급하강, 양무릎 굴곡, 양손 하단 모음(장기 경직).
- **`Knockback` (푸시 킥/밀치기):** 후방 틸트 + 뒷발 버팀 자세 + 위치 후방 이동(`+0.6m ~ +1.0m`), 연쇄 `Body Block` 유발.
- **`GuardFlinch` (정면 가드 중 피격):** 가드 자세 유지한 채 상체 짧은 후방 밀림.

### 2.5 적 전투 스타일·수련도·무장 포즈 분기 (`EnemyProfile`)
`pose_and_style_for_enemy_profile_state()` / `pose_and_style_for_profile_state_label()`은 `EnemyProfile { style, skill, weapon }`을 소비해 라이브와 3D 리플레이(`EnemySnapshot.profile`)에서 동일한 포즈와 무기 모델을 동기화하며, 상태별 고유 색상은 유지합니다.

- **전투 스타일 (`CombatStyle`):**
  - `Thug`: 느슨하고 넓은 거리 싸움 가드, 큰 와이드 헤이메이커 예비동작/타격
  - `Boxer`: 측면 블레이드 스탠스, 턱을 깊게 당긴 피카부 하이 가드, 짧은 직선 크로스
  - `Kickboxer`: 높은 롱가드, 앞무릎을 들어 올리는 무에타이 정강이 체크(`GUARD`) 및 하이/미들 킥(`STRIKE`)
  - `Grappler`: 깊은 저중심 레슬링/유도 크라우치, 오픈핸드(`OpenPalm`) 클린치/태클 진입 자세
  - `Mixed`: 거리 제어용 전진 리드핸드와 턱 밀착 리어핸드를 결합한 MMA 하이브리드 가드 및 스텝 엘보우
- **수련도 (`SkillTier`):** `Untrained` → `Novice` → `Trained` → `Veteran` 순으로 턱 당김, 하체 안정성, 가드 밀착도 및 `TELEGRAPH` 예비동작 간결화가 단계적으로 보정됩니다.
- **무장 (`EnemyWeapon`) & 3D 무기 모델 (`EnemyWeaponVisual`):**
  - 오른손 `EnemyElbowJoint` 계층에 절차적 플랫 셰이딩 메쉬(`duplicate_vertices()` + `compute_flat_normals()`)를 부착하며, 무장 해제(`EnemyWeapon::Unarmed`) 시 즉시 숨겨집니다.
  - `Blunt` (배트/파이프): 어깨 위 백스윙(`TELEGRAPH`) → 대각/수평 강타 휘두르기(`STRIKE`)
  - `Bladed` (컴뱃 나이프): 전진 나이프 가드·허리/갈비뼈 챔버(`TELEGRAPH`) → 전방 찌르기/사선 베기(`STRIKE`)
  - `Firearm` (권총): 양손 조준 사격 자세(`GUARD`/`TELEGRAPH`, 주먹 간격 `>= 0.08m` 유지) → 상향 총구 반동(`STRIKE`)

---

## 3. `EnemyPoseSpec` 구현 예시

```rust
use crate::model::EnemyPoseSpec;

/// 1) General Ready Stance (앞발 왼발 기준, 체중 60:40, 사타구니 보호)
pub fn pose_ready_stance() -> EnemyPoseSpec {
    EnemyPoseSpec {
        hip_offset_y: -0.05,
        lunge_offset_z: 0.0,
        torso_pitch_rad: -0.10,
        torso_yaw_rad: -0.35,
        torso_roll_rad: 0.0,
        waist_euler: [-0.08, 0.15, 0.0],
        head_euler: [-0.15, 0.20, 0.0],
        left_arm_euler: [0.85, 0.25, -0.15],
        right_arm_euler: [0.75, -0.20, 0.15],
        left_elbow_pitch_rad: 1.75,
        right_elbow_pitch_rad: 2.05,
        left_hip_euler: [0.35, -0.30, -0.12],
        right_hip_euler: [-0.30, 0.15, 0.15],
        left_knee_pitch_rad: -0.35,
        right_knee_pitch_rad: -0.25,
    }
}

/// 2) Groin Kick - Impact 단계 (최소 챔버 직선 급소 타격)
pub fn pose_groin_kick_impact() -> EnemyPoseSpec {
    EnemyPoseSpec {
        hip_offset_y: -0.06,
        lunge_offset_z: -0.18,
        torso_pitch_rad: 0.14,
        torso_yaw_rad: -0.20,
        torso_roll_rad: -0.08,
        waist_euler: [0.05, 0.10, 0.0],
        head_euler: [-0.18, 0.10, 0.0],
        left_arm_euler: [0.90, 0.20, -0.15],
        right_arm_euler: [0.80, -0.15, 0.20],
        left_elbow_pitch_rad: 1.85,
        right_elbow_pitch_rad: 2.00,
        left_hip_euler: [0.18, 0.0, -0.05],
        right_hip_euler: [1.35, 0.05, 0.05],
        left_knee_pitch_rad: -0.22,
        right_knee_pitch_rad: -0.15,
    }
}

/// 3) 360° Outside Defense + 동시 반격 (왼팔 외측 차단 + 오른팔 직선 반격)
pub fn pose_360_defense_counter() -> EnemyPoseSpec {
    EnemyPoseSpec {
        hip_offset_y: -0.07,
        lunge_offset_z: -0.15,
        torso_pitch_rad: -0.12,
        torso_yaw_rad: 0.25,
        torso_roll_rad: 0.05,
        waist_euler: [-0.05, 0.25, 0.0],
        head_euler: [-0.15, -0.35, 0.0],
        left_arm_euler: [1.65, 0.45, -0.75],
        right_arm_euler: [1.55, -0.10, 0.0],
        left_elbow_pitch_rad: 1.57,
        right_elbow_pitch_rad: 0.10,
        left_hip_euler: [0.40, 0.0, -0.12],
        right_hip_euler: [-0.35, 0.0, 0.12],
        left_knee_pitch_rad: -0.42,
        right_knee_pitch_rad: -0.25,
    }
}

/// 4) 피격 반응: GroinClutch (사타구니 피격 장기 경직)
pub fn pose_hit_groin_clutch() -> EnemyPoseSpec {
    EnemyPoseSpec {
        hip_offset_y: -0.26,
        lunge_offset_z: 0.08,
        torso_pitch_rad: -0.48,
        torso_yaw_rad: 0.05,
        torso_roll_rad: 0.0,
        waist_euler: [-0.35, 0.0, 0.0],
        head_euler: [0.25, 0.0, 0.0],
        left_arm_euler: [0.95, -0.35, 0.25],
        right_arm_euler: [0.95, 0.35, -0.25],
        left_elbow_pitch_rad: 1.15,
        right_elbow_pitch_rad: 1.15,
        left_hip_euler: [0.65, 0.0, -0.05],
        right_hip_euler: [0.65, 0.0, 0.05],
        left_knee_pitch_rad: -1.05,
        right_knee_pitch_rad: -1.05,
    }
}
```

---

## 4. 외부 모션 데이터셋 및 추출 파이프라인

- **기성 무료 모션 라이브러리:**
  - **Mixamo (`mixamo.com`):** Jab, Cross, Hook, Uppercut, Front/Roundhouse/Side Kick, Hit Reaction 등 FBX 제공. Blender에서 본 회전값 추출해 `EnemyPoseSpec` 키프레임으로 변환 가능.
  - **CMU MoCap Database (`mocap.cs.cmu.edu`):** Subject `#135`(Martial Arts Walks), `#144`(Punching) 등 무료 BVH/ASF-AMC 제공.
  - **AMASS / AnimationGPT CombatMotion:** SMPL-X 기반 전투 모션 데이터셋(비영리 연구용), 격투 콤보 레퍼런스 확인에 활용.
- **영상 기반 포즈 추출 파이프라인:**
  - **GVHMR (`github.com/zju3dv/GVHMR`) + Mixamo LLM Mocap:** 고정 카메라 크라브마가 시연 영상에서 SMPL-X 3D 관절 회전값을 추출해 오일러 각도 시퀀스로 변환.
  - **Plask Motion / DeepMotion / Cascadeur:** 웹 기반 단일 영상 모캡(FBX/GLB) 및 물리 기반 전투 포징 툴(Cascadeur 무료 티어는 무게중심·발 접지 자동 보정에 유용).
