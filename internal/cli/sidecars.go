package cli

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/teempai/inference-mesh/internal/catalog"
	"github.com/teempai/inference-mesh/internal/policy"
	runrt "github.com/teempai/inference-mesh/internal/runtime"
)

// cmdSidecars manages optional local sidecar models (TTS, STT, ImageGen).
// Sidecars are disabled by default; enabling them automatically computes the
// optimal single-node placement for the cluster's hardware, pins them against
// LRU VRAM eviction, and exposes /v1/audio/speech, /v1/audio/transcriptions,
// and /v1/images/generations while preserving manual overrides.
func cmdSidecars(ctx context.Context, args []string, streams IO) (int, any, *CLIError) {
	spec := commonSpec()
	spec.bools = append(spec.bools, "tts", "stt", "image", "all", "no-pin", "pin-image", "apply")
	p, cerr := parseFlags(args, spec)
	if cerr != nil {
		return 0, nil, cerr
	}
	action := "status"
	if len(p.positional) > 0 {
		action = strings.ToLower(strings.TrimSpace(p.positional[0]))
	}
	if len(p.positional) > 1 {
		return 0, nil, usageErr("sidecars", "usage: mesh sidecars <status|plan|enable|disable> [--tts] [--stt] [--image] [--all] [--pin-image] [--no-pin] [--apply]")
	}
	if action != "status" && action != "plan" && action != "enable" && action != "disable" {
		return 0, nil, usageErr("sidecars", fmt.Sprintf("unknown sidecars action %q (want status, plan, enable, or disable)", action))
	}

	pol, polPath, cerr := resolvePolicy(streams, p)
	if cerr != nil {
		return 0, nil, cerr
	}
	stateP := statePath(streams, p)
	mgr, _, err := loadManager(stateP)
	if err != nil {
		return 0, nil, internalErr("state", err)
	}

	sc := pol.EffectiveSidecars()
	anyFlag := p.bools["all"] || p.bools["tts"] || p.bools["stt"] || p.bools["image"]

	switch action {
	case "status":
		plan := catalog.PlanSidecars(mgr.List(), sc, pol.Overrides)
		var detected []runrt.DiscoveredEngine
		if sc.Enabled {
			detected = runrt.DiscoverLocalSidecars(ctx)
		}
		return ExitOK, map[string]any{
			"schema_version":  1,
			"local_only":      true,
			"action":          "status",
			"sidecars":        sc,
			"plan":            plan,
			"detected_local":  detected,
			"endpoints":       sidecarEndpointsSummary(sc),
			"policy_path":     polPath,
			"open_webui_hint": "Point Open WebUI Audio (TTS/STT) and Images OpenAI base URL to your mesh gateway (e.g. http://<tailscale-ip>:4000/v1).",
		}, nil

	case "plan":
		preview := sc
		preview.Enabled = true
		if anyFlag {
			preview.TTS = p.bools["all"] || p.bools["tts"]
			preview.STT = p.bools["all"] || p.bools["stt"]
			preview.Image = p.bools["all"] || p.bools["image"]
		} else if !preview.TTS && !preview.STT && !preview.Image {
			preview.TTS, preview.STT, preview.Image = true, true, true
		}
		if p.bools["no-pin"] {
			f := false
			preview.PinSidecars = &f
			preview.PinImage = &f
		}
		if p.bools["pin-image"] {
			t := true
			preview.PinImage = &t
		}
		plan := catalog.PlanSidecars(mgr.List(), preview, pol.Overrides)
		return ExitOK, map[string]any{
			"schema_version": 1,
			"local_only":     true,
			"action":         "plan",
			"applied":        false,
			"sidecars":       preview,
			"plan":           plan,
			"next_step":      "Run `mesh sidecars enable --all --apply` (or select --tts / --stt / --image) to persist this optimal configuration.",
		}, nil

	case "enable":
		sc.Enabled = true
		if anyFlag {
			if p.bools["all"] || p.bools["tts"] {
				sc.TTS = true
			}
			if p.bools["all"] || p.bools["stt"] {
				sc.STT = true
			}
			if p.bools["all"] || p.bools["image"] {
				sc.Image = true
			}
		} else if !sc.TTS && !sc.STT && !sc.Image {
			sc.TTS, sc.STT, sc.Image = true, true, true
		}
		if p.bools["no-pin"] {
			f := false
			sc.PinSidecars = &f
			sc.PinImage = &f
		} else {
			t := true
			sc.PinSidecars = &t
			if p.bools["pin-image"] {
				ti := true
				sc.PinImage = &ti
			}
		}
		pol.Sidecars = &sc
		plan := catalog.PlanSidecars(mgr.List(), sc, pol.Overrides)

		// Auto-populate sidecar placement overrides ONLY where the user has not
		// already defined a manual override for that model. Voice sidecars
		// (TTS/STT) default to pinned p0; ImageGen defaults to unpinned p2 so
		// it stays warm when VRAM fits and yields gracefully to chat LLMs under
		// memory pressure unless --pin-image is passed.
		if len(plan.Placements) > 0 {
			if pol.Overrides == nil {
				pol.Overrides = &policy.OverridesConfig{}
			}
			if pol.Overrides.Models == nil {
				pol.Overrides.Models = map[string]policy.ModelOverride{}
			}
			for _, pl := range plan.Placements {
				if _, exists := pol.Overrides.Models[pl.ModelID]; !exists {
					prio := "p2"
					if pl.Pinned {
						prio = "p0"
					}
					pol.Overrides.Models[pl.ModelID] = policy.ModelOverride{
						Strategy: "single",
						Nodes:    []string{pl.NodeID},
						Runtime:  pl.Runtime,
						Pinned:   pl.Pinned,
						Priority: prio,
					}
				}
			}
		}

		applied := false
		savedPath := ""
		if p.bools["apply"] {
			target := polPath
			if strings.TrimSpace(target) == "" {
				target = filepath.Join(filepath.Dir(stateP), "policy.json")
			}
			if serr := savePolicyFile(target, pol); serr != nil {
				return 0, nil, internalErr("sidecars", serr)
			}
			applied = true
			savedPath = target
		}
		return ExitOK, map[string]any{
			"schema_version":  1,
			"local_only":      true,
			"action":          "enable",
			"applied":         applied,
			"policy_path":     savedPath,
			"sidecars":        sc,
			"plan":            plan,
			"endpoints":       sidecarEndpointsSummary(sc),
			"open_webui_hint": "In Open WebUI Settings -> Audio / Images, set the OpenAI Base URL to your mesh gateway (e.g. http://<tailscale-ip>:4000/v1).",
		}, nil

	case "disable":
		if p.bools["all"] || !anyFlag {
			sc.Enabled = false
			sc.TTS, sc.STT, sc.Image = false, false, false
		} else {
			if p.bools["tts"] {
				sc.TTS = false
			}
			if p.bools["stt"] {
				sc.STT = false
			}
			if p.bools["image"] {
				sc.Image = false
			}
			if !sc.TTS && !sc.STT && !sc.Image {
				sc.Enabled = false
			}
		}
		pol.Sidecars = &sc
		// Clean up auto-populated built-in sidecar overrides for any disabled
		// modality while leaving unrelated or custom overrides untouched.
		if pol.Overrides != nil && len(pol.Overrides.Models) > 0 {
			for _, bs := range catalog.BuiltinSidecars() {
				if !sc.KindEnabled(bs.Kind) {
					if ov, ok := pol.Overrides.Models[bs.ID]; ok && ov.Strategy == "single" && ((ov.Priority == "p0" && ov.Pinned) || (ov.Priority == "p2" && !ov.Pinned)) {
						delete(pol.Overrides.Models, bs.ID)
					}
				}
			}
		}
		applied := false
		savedPath := ""
		if p.bools["apply"] {
			target := polPath
			if strings.TrimSpace(target) == "" {
				target = filepath.Join(filepath.Dir(stateP), "policy.json")
			}
			if serr := savePolicyFile(target, pol); serr != nil {
				return 0, nil, internalErr("sidecars", serr)
			}
			applied = true
			savedPath = target
		}
		return ExitOK, map[string]any{
			"schema_version": 1,
			"local_only":     true,
			"action":         "disable",
			"applied":        applied,
			"policy_path":    savedPath,
			"sidecars":       sc,
		}, nil
	}
	return ExitOK, nil, nil
}

func sidecarEndpointsSummary(sc policy.SidecarsConfig) []string {
	var eps []string
	if sc.KindEnabled("tts") {
		eps = append(eps, "/v1/audio/speech")
	}
	if sc.KindEnabled("stt") {
		eps = append(eps, "/v1/audio/transcriptions")
	}
	if sc.KindEnabled("image") {
		eps = append(eps, "/v1/images/generations")
	}
	return eps
}

func savePolicyFile(path string, pol *policy.Policy) error {
	dir := filepath.Dir(path)
	if dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	b, err := json.MarshalIndent(pol, "", "  ")
	if err != nil {
		return err
	}
	tmpFile, err := os.CreateTemp(dir, "policy-*.tmp")
	if err != nil {
		return err
	}
	tmp := tmpFile.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmp)
		}
	}()
	if err := tmpFile.Chmod(0o600); err != nil {
		_ = tmpFile.Close()
		return err
	}
	if _, err := tmpFile.Write(append(b, '\n')); err != nil {
		_ = tmpFile.Close()
		return err
	}
	if err := tmpFile.Sync(); err != nil {
		_ = tmpFile.Close()
		return err
	}
	if err := tmpFile.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		return err
	}
	cleanup = false
	return nil
}
