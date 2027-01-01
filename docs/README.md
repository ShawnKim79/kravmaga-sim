# KravMagaSim 참고 자료 (`docs/`)

이 디렉토리는 `KravMagaSim`의 전술 전투·3D 모션·에셋 구현에 필요한 참고 자료와 모델링 가이드를 모아둔 공간입니다.

---

## 문서 목록

- **[`pose_and_motion_modeling.md`](./pose_and_motion_modeling.md)** — 크라브마가 자세·동작 모델링 레퍼런스
  - **대상 작업:** [`ROADMAP.md`](../ROADMAP.md) Milestone 1 (Issue `#3`: 거리별 타격·방어 모션 & 피격 반응 분기)
  - **연동 코드:** `crates/bevy_client/src/model.rs` (`EnemyPoseSpec`, `validate_pose_biomechanics`, `validate_rig_global_transforms`)
  - **주요 내용:**
    1. VF1 다관절 리그의 좌표계(`-Z` 전방, `+Y` 상향), `EulerRot::YXZ` 회전 규약 및 3단계 키프레임 보간 원칙
    2. 거리별(`<= 0.5m`, `0.5~1.0m`, `1.0~1.5m`) 크라브마가 타격·방어·사각 대응·피격 반응(`HitReactionKind`) 생체역학 요약
    3. ROM 검증을 통과하는 `EnemyPoseSpec` Rust 구현 예시 4종 (`Ready Stance`, `Groin Kick`, `360° Defense + Counter`, `GroinClutch`)
    4. 외부 모캡 데이터셋(Mixamo, CMU MoCap, AMASS) 및 영상 기반 3D 포즈 추출 파이프라인(GVHMR, Cascadeur 등) 레퍼런스

---

## 활용 방법

1. 새로운 기술 모션이나 피격 포즈를 `crates/bevy_client/src/model.rs`에 추가할 때 [`pose_and_motion_modeling.md`](./pose_and_motion_modeling.md)의 생체역학 기준과 `EnemyPoseSpec` 규격을 참고합니다.
2. 포즈를 추가한 뒤 아래 명령으로 관절 가동범위(ROM)·발 접지·자가 충돌 검증 및 포즈 갤러리 렌더링을 확인합니다.
   ```bash
   cargo test --workspace

   # 기본 4포즈 갤러리 (Linux 헤드리스 예시 / Windows에서는 환경변수만 지정해 직접 실행)
   KRAV_SCREENSHOT_PATH=/tmp/vf1_poses.png \
   xvfb-run -a -s "-screen 0 1280x720x24" \
   env VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
   cargo run -p bevy_client --example pose_gallery

   # 스타일 5종 / 무기 3종 쇼케이스 (KRAV_GALLERY_MODE=styles|weapons, 선택: KRAV_GALLERY_STATE=guard|strike|stalk)
   KRAV_GALLERY_MODE=styles KRAV_SCREENSHOT_PATH=captures/styles.png cargo run -p bevy_client --example pose_gallery
   KRAV_GALLERY_MODE=weapons KRAV_SCREENSHOT_PATH=captures/weapons.png cargo run -p bevy_client --example pose_gallery
   ```
