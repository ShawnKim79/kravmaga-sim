#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export PATH="$HOME/.cargo/bin:$PATH"

MODE="quick"
SCREENSHOT_OUT="${KRAV_SCREENSHOT_PATH:-/tmp/kravmaga_harness_poses.png}"

for arg in "$@"; do
  case "$arg" in
    --quick) MODE="quick" ;;
    --visual) MODE="visual" ;;
    --all) MODE="all" ;;
    -h|--help)
      cat <<'EOF'
Usage: ./scripts/dev_harness.sh [--quick | --visual | --all]

Modes:
  --quick   Compile all targets, check game_core boundary, and run full workspace tests (default)
  --visual  Run --quick plus headless 3D Vulkan (Lavapipe + Xvfb) screenshot verification
  --all     Same as --visual (full verification gate before commit)
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

echo "[1/3] Checking game_core rendering-dependency isolation..."
if grep -E '^(bevy|ratatui|crossterm)\b' crates/game_core/Cargo.toml >/dev/null 2>&1; then
  echo "FAIL: crates/game_core/Cargo.toml must not depend on rendering/UI crates." >&2
  exit 1
fi
echo "OK: game_core isolation verified."

echo "[2/3] Running cargo check --workspace --all-targets..."
cargo check --workspace --all-targets

echo "[3/3] Running cargo test --workspace (combat, i18n, ROM, FK grounding/clipping)..."
cargo test --workspace

if [[ "$MODE" == "visual" || "$MODE" == "all" ]]; then
  echo "[visual] Rendering headless 3D pose gallery via Xvfb + Lavapipe..."
  rm -f "$SCREENSHOT_OUT"
  KRAV_SCREENSHOT_PATH="$SCREENSHOT_OUT" \
  xvfb-run -a -s "-screen 0 1280x720x24" \
  env VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
  cargo run -p bevy_client --example pose_gallery

  if [[ ! -s "$SCREENSHOT_OUT" ]]; then
    echo "FAIL: screenshot not generated at $SCREENSHOT_OUT" >&2
    exit 1
  fi
  SIZE_BYTES=$(wc -c < "$SCREENSHOT_OUT")
  if (( SIZE_BYTES < 10240 )); then
    echo "FAIL: screenshot too small ($SIZE_BYTES bytes) at $SCREENSHOT_OUT" >&2
    exit 1
  fi
  echo "OK: visual screenshot verified ($SIZE_BYTES bytes) -> $SCREENSHOT_OUT"
fi

echo "HARNESS_PASS (mode=$MODE)"
