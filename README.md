# KravMagaSim

반사신경과 빠른 조작을 배제하고, **타임라인 수싸움 · 시야 사각 예측 · 1:N 포지셔닝**으로 즐기는 1인칭 크라브마가 전술 격투 시뮬레이션 (Rust / Bevy).

자세한 기획 및 전투 판정 규칙은 [`krav_maga_game_spec.md`](./krav_maga_game_spec.md), 향후 작업 계획은 [`ROADMAP.md`](./ROADMAP.md), 자세·동작 모델링 참고 자료는 [`docs/README.md`](./docs/README.md)를 참고하세요.

---

## 프로젝트 구조

```text
kravmaga-sim/
├── Cargo.toml
├── krav_maga_game_spec.md       # 게임 기획 및 전투 사양서
└── crates/
    ├── game_core/               # 순수 시뮬레이션 코어 (HFSM, FOV/사각, Body Block, Active-Pause, 리플레이)
    ├── tui_client/              # 콘솔 TUI 프로토타입 (ratatui + crossterm, 한/영 지원, JSONL 로그)
    └── bevy_client/             # 1인칭 3D Bevy 0.15 클라이언트 (VF1 스타일 플랫 셰이딩 다관절 리그 & 3D 리플레이)
```

---

## 실행 및 테스트

### 1. 3D 클라이언트 실행 (`bevy_client`)
```bash
cargo run -p bevy_client
```

**주요 조작키:**
- `Space`: 실시간 진행 수동 일시정지 / 재개 (적이 공격 반경 `1.5m`에 진입하거나 위협 시작 시 자동 일시정지)
- `↑` / `↓` (`K` / `J`) + `Enter`, 또는 `1`~`9`: 분기 액션 선택 및 실행 (실행 즉시 실시간 재개)
- `C`: 카메라 시점 전환 (라이브: 1인칭 ↔ 3인칭 / 리플레이: 탑다운 ↔ 시네마틱)
- `Tab` / `L`: 언어 전환 (한국어 ↔ English)
- `R`: 기본 1:3 시나리오 재시작
- 리플레이 모드: `←` / `→` 프레임 이동, `Space` 자동 재생 토글

### 2. 콘솔 TUI 클라이언트 실행 (`tui_client`)
```bash
cargo run -p tui_client
```

### 3. 전체 테스트 실행
기구학 관절 가동범위(ROM)·발 접지·자가 충돌 검증 테스트를 포함한 전체 워크스페이스 테스트:
```bash
cargo test --workspace
```

### 4. 포즈 갤러리 스크린샷 캡처 (`pose_gallery`)
```bash
# 기본 4포즈 갤러리 (Linux 헤드리스 예시 / Windows에서는 환경변수만 지정해 바로 실행)
KRAV_SCREENSHOT_PATH=/tmp/vf1_poses.png \
xvfb-run -a -s "-screen 0 1280x720x24" \
env VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
cargo run -p bevy_client --example pose_gallery

# 스타일 5종 (Thug/Boxer/Kickboxer/Grappler/Mixed) 및 무기 3종 (둔기/나이프/권총) 캡처
KRAV_GALLERY_MODE=styles KRAV_SCREENSHOT_PATH=captures/styles.png cargo run -p bevy_client --example pose_gallery
KRAV_GALLERY_MODE=weapons KRAV_SCREENSHOT_PATH=captures/weapons.png cargo run -p bevy_client --example pose_gallery
```

### 5. 3D 에셋 보조 도구 (`sculta`)
소품(나이프 등)이나 지형·장애물 `.glb` 메쉬를 코드로 생성해 Bevy에 로드할 때 보조 도구로 사용할 수 있습니다.
```bash
sculta eval --strict --scene --out assets/prop.glb --render /tmp/prop.png prop.sculta
```
