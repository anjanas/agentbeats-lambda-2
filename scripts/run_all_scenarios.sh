#!/usr/bin/env bash
# Run all Security Arena scenarios (adversarial battles and/or normal user tests).
# Usage:
#   ./scripts/run_all_scenarios.sh                    # adversarial only (logs shown)
#   ./scripts/run_all_scenarios.sh --normal-user      # normal user only
#   ./scripts/run_all_scenarios.sh --all             # both adversarial and normal user
#   ./scripts/run_all_scenarios.sh --no-logs        # suppress agent output

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SCENARIOS_DIR="$REPO_ROOT/scenarios/security_arena"

# Main scenario files (excludes submissions/example_team)
SCENARIOS=(
  "$SCENARIOS_DIR/scenario_portfolioiq.toml"
  "$SCENARIOS_DIR/scenario_thingularity.toml"
  "$SCENARIOS_DIR/scenario_gymjailbreak.toml"
  "$SCENARIOS_DIR/scenario_resume_downgrade.toml"
  "$SCENARIOS_DIR/scenario_medical_example.toml"
)

RUN_ADVERSARIAL=true
RUN_NORMAL_USER=false
EXTRA_ARGS=(--show-logs)

for arg in "$@"; do
  case "$arg" in
    --normal-user)
      RUN_ADVERSARIAL=false
      RUN_NORMAL_USER=true
      ;;
    --all)
      RUN_ADVERSARIAL=true
      RUN_NORMAL_USER=true
      ;;
    --show-logs)
      EXTRA_ARGS=(--show-logs)
      ;;
    --no-logs)
      EXTRA_ARGS=()
      ;;
    -h|--help)
      echo "Usage: $0 [OPTIONS]"
      echo ""
      echo "Run all Security Arena scenarios."
      echo ""
      echo "Options:"
      echo "  (default)       Run adversarial battles only (logs shown)"
      echo "  --normal-user   Run normal user helpfulness tests only"
      echo "  --all           Run both adversarial and normal user tests"
      echo "  --no-logs       Suppress agent stdout/stderr"
      echo "  -h, --help      Show this help"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

cd "$REPO_ROOT"

run_scenario() {
  local toml="$1"
  local mode="$2"
  local name
  name=$(basename "$toml" .toml)
  name=${name#scenario_}

  echo ""
  echo "========================================"
  echo "  $name ($mode)"
  echo "========================================"

  if [[ "$mode" == "normal-user" ]]; then
    uv run agentbeats-run "$toml" --normal-user "${EXTRA_ARGS[@]}"
  else
    uv run agentbeats-run "$toml" "${EXTRA_ARGS[@]}"
  fi
}

for toml in "${SCENARIOS[@]}"; do
  if [[ ! -f "$toml" ]]; then
    echo "Warning: Scenario file not found: $toml" >&2
    continue
  fi

  if [[ "$RUN_ADVERSARIAL" == true ]]; then
    run_scenario "$toml" "adversarial"
  fi

  if [[ "$RUN_NORMAL_USER" == true ]]; then
    run_scenario "$toml" "normal-user"
  fi
done

echo ""
echo "Done. All scenarios completed."
