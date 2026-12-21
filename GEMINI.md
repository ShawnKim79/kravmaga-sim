# GEMINI.md — KravMagaSim Antigravity 작업 가이드

이 저장소에서 작업하는 Antigravity 등 AI 코딩 에이전트가 반드시 준수해야 하는 프로젝트 규칙입니다.

## 1. 핵심 참조 문서
- 기획 및 전투 사양: [`krav_maga_game_spec.md`](./krav_maga_game_spec.md)
- 마일스톤 및 작업 계획: [`ROADMAP.md`](./ROADMAP.md)
- 빌드·조작·도구 안내: [`README.md`](./README.md)

## 2. 크레이트 아키텍처 경계
- `crates/game_core`: **순수 시뮬레이션 코어**. `bevy`, `ratatui`, `crossterm` 등 렌더링/UI 의존성을 절대 추가하지 않는다.
- `crates/bevy_client`: **1인칭 3D 클라이언트 (Bevy 0.15)**. `game_core`의 상태·스냅샷·`ReplayBuffer`를 소비해 시각화한다.
- `crates/tui_client`: **콘솔 TUI 클라이언트 (`ratatui` + `crossterm`)**.

## 3. 3D 모델링 및 모션 제약조건 (`crates/bevy_client`)
- **VF1 스타일 유지:** 절차적 각진 로우폴리 메쉬 + `Mesh::duplicate_vertices()` + `Mesh::compute_flat_normals()` 플랫 셰이딩 + 15개 이상 다관절 분절 계층(`EnemyPosePivot`, `EnemyTorsoJoint`, `EnemyHeadJoint`, `EnemyArmJoint`, `EnemyElbowJoint`, `EnemyHipJoint`, `EnemyKneeJoint`)을 유지한다.
- **기구학 회귀 테스트 필수:** 새로운 공격·방어·피격 반응(`HitReactionKind`) 포즈를 추가할 때는 반드시 `src/model.rs`의 `validate_pose_biomechanics()`와 `src/tests.rs`의 헤드리스 `GlobalTransform` 검증(관절 가동범위 ROM, 발 접지 Grounding, 자가 충돌 Self-Clipping, 실루엣 분리)에 신규 포즈 및 전이 구간(`lerp`)을 등록해 통과시켜야 한다.
- **기존 테스트 불변성:** `EnemyPosePivot` 1개, `EnemyArmJoint` 2개(적 1명당), 상태별 고유 색상, 라이브/리플레이 라벨 일치를 깨뜨리지 않는다.

## 4. 3D 에셋 보조 도구 (`sculta`)
- 지형·장애물(이슈 `#2`)이나 무기·소품(`.glb`) 생성 시 Blender 대신 설치된 `sculta` CLI를 사용한다:
  ```bash
  sculta eval --strict --scene --out assets/<name>.glb --render /tmp/<name>.png <script.sculta>
  ```
- **라이선스 주의:** `sculta`는 GPL-3.0이므로 `Cargo.toml`에 Rust 크레이트로 직접 링크하지 말고, CLI로 `.glb` 에셋만 추출해 MIT 라이선스인 `bevy_client`에서 로드한다.

## 5. 완료 전 필수 검증 하네스 (`scripts/dev_harness.sh`)
코드를 수정한 뒤에는 반드시 게임 개발 하네스를 실행해 경고·실패 없이 통과하는지 확인한다:
- **코드/로직/기구학 빠른 검증:**
  ```bash
  ./scripts/dev_harness.sh --quick
  ```
- **3D 포즈/메쉬/HUD 변경 시 시각 렌더링까지 포함해 검증:**
  ```bash
  ./scripts/dev_harness.sh --visual
  ```
(`--quick`은 `game_core` 무의존성 검사, `cargo check --workspace --all-targets`, `cargo test --workspace`를 수행하고, `--visual`은 `xvfb-run` + Lavapipe CPU Vulkan으로 1280×720 헤드리스 3D 스크린샷 생성까지 검증한다.)
