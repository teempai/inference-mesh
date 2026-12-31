package catalog

import (
	"fmt"
	"sort"
	"strings"

	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/policy"
)

// SidecarKind identifies an optional small modality sidecar workload.
const (
	SidecarTTS   = "tts"
	SidecarSTT   = "stt"
	SidecarImage = "image"
)

// SidecarSpec describes a curated local sidecar model (TTS, STT, or ImageGen)
// that runs as an independent single-node service behind OpenAI-compatible
// /v1/audio/* or /v1/images/generations routes.
type SidecarSpec struct {
	ID              string   `json:"id"`
	Kind            string   `json:"kind"` // tts, stt, image
	Endpoint        string   `json:"endpoint"`
	RequiredMemGB   float64  `json:"required_memory_gb"`
	DiskGB          float64  `json:"disk_gb"`
	RequiresGPU     bool     `json:"requires_gpu"`
	PreferredEngine string   `json:"preferred_engine"`
	Runtimes        []string `json:"runtimes"`
	DefaultPort     int      `json:"default_port"`
	QualityRank     int      `json:"quality_rank"` // higher is preferred when hardware fits
	Description     string   `json:"description"`
}

// BuiltinSidecars returns curated local-only sidecar models for TTS, STT, and
// ImageGen.
func BuiltinSidecars() []SidecarSpec {
	return []SidecarSpec{
		{
			ID: "kokoro-82m", Kind: SidecarTTS, Endpoint: "/v1/audio/speech",
			RequiredMemGB: 0.6, DiskGB: 0.4, RequiresGPU: false,
			PreferredEngine: "kokoro-fastapi", Runtimes: []string{"kokoro-fastapi", "speaches", "mlx-audio"},
			DefaultPort: 8880, QualityRank: 80,
			Description: "Ultra-fast local text-to-speech (real-time on CPU, GPU, or Apple Silicon).",
		},
		{
			ID: "orpheus-3b-tts", Kind: SidecarTTS, Endpoint: "/v1/audio/speech",
			RequiredMemGB: 2.6, DiskGB: 2.2, RequiresGPU: true,
			PreferredEngine: "speaches", Runtimes: []string{"speaches", "mlx-audio", "llama-server"},
			DefaultPort: 8881, QualityRank: 90,
			Description: "Expressive 3B local text-to-speech for GPU or unified-memory nodes.",
		},
		{
			ID: "whisper-large-v3-turbo", Kind: SidecarSTT, Endpoint: "/v1/audio/transcriptions",
			RequiredMemGB: 1.8, DiskGB: 1.6, RequiresGPU: true,
			PreferredEngine: "speaches", Runtimes: []string{"speaches", "mlx-audio", "whisper-server"},
			DefaultPort: 8001, QualityRank: 95,
			Description: "Fast, high-accuracy local speech-to-text for GPU or unified-memory nodes.",
		},
		{
			ID: "whisper-small", Kind: SidecarSTT, Endpoint: "/v1/audio/transcriptions",
			RequiredMemGB: 0.6, DiskGB: 0.5, RequiresGPU: false,
			PreferredEngine: "whisper-server", Runtimes: []string{"whisper-server", "speaches", "mlx-audio"},
			DefaultPort: 8001, QualityRank: 75,
			Description: "Lightweight local speech-to-text fallback that runs smoothly on CPU hubs.",
		},
		{
			ID: "flux-schnell-4bit", Kind: SidecarImage, Endpoint: "/v1/images/generations",
			RequiredMemGB: 9.0, DiskGB: 7.5, RequiresGPU: true,
			PreferredEngine: "flux-server", Runtimes: []string{"flux-server", "mflux", "comfy-openai"},
			DefaultPort: 7860, QualityRank: 95,
			Description: "Fast 4-step local Flux image generation for >=12 GB VRAM/unified nodes.",
		},
		{
			ID: "sdxl-turbo", Kind: SidecarImage, Endpoint: "/v1/images/generations",
			RequiredMemGB: 6.5, DiskGB: 6.0, RequiresGPU: true,
			PreferredEngine: "sd-server", Runtimes: []string{"sd-server", "comfy-openai"},
			DefaultPort: 7860, QualityRank: 80,
			Description: "Lightweight local SDXL Turbo image generation for 8-12 GB VRAM nodes.",
		},
	}
}

// LookupSidecar finds a built-in sidecar model specification by ID.
func LookupSidecar(modelID string) (SidecarSpec, bool) {
	id := strings.TrimSpace(modelID)
	for _, s := range BuiltinSidecars() {
		if strings.EqualFold(s.ID, id) {
			return s, true
		}
	}
	return SidecarSpec{}, false
}

// SidecarPlacement records the automatically computed (or manually overridden)
// single-node placement for one enabled sidecar modality.
type SidecarPlacement struct {
	Kind        string   `json:"kind"`
	ModelID     string   `json:"model_id"`
	Endpoint    string   `json:"endpoint"`
	NodeID      string   `json:"node_id"`
	Runtime     string   `json:"runtime"`
	DefaultPort int      `json:"default_port"`
	Strategy    string   `json:"strategy"` // always "single"
	Pinned      bool     `json:"pinned"`
	MemoryGB    float64  `json:"required_memory_gb"`
	DiskGB      float64  `json:"disk_gb"`
	Reason      string   `json:"reason"`
	Overridden  bool     `json:"overridden,omitempty"`
	Warnings    []string `json:"warnings,omitempty"`
}

// SidecarPlan is the full automatic configuration generated when a user opts
// into sidecars (TTS, STT, and/or ImageGen).
type SidecarPlan struct {
	Enabled    bool               `json:"enabled"`
	Placements []SidecarPlacement `json:"placements"`
	Skipped    map[string]string  `json:"skipped,omitempty"`
}

// PlanSidecars computes an optimal single-node placement for each enabled
// sidecar modality across the online approved fleet:
//   - Sidecars are never sharded (always strategy="single").
//   - TTS & STT prefer a non-primary AC hub/secondary node when available so
//     the primary LLM island keeps maximum headroom, falling back cleanly to
//     the best single node.
//   - ImageGen prefers the highest-bandwidth discrete GPU or unified-memory
//     node with sufficient free VRAM (>=12 GB for Flux, >=8 GB for SDXL Turbo).
//   - Explicit manual model/node overrides always take precedence.
func PlanSidecars(nodes []node.Node, cfg policy.SidecarsConfig, overrides *policy.OverridesConfig) SidecarPlan {
	plan := SidecarPlan{
		Enabled:    cfg.Enabled,
		Placements: []SidecarPlacement{},
		Skipped:    map[string]string{},
	}
	if !cfg.Enabled {
		return plan
	}

	eligible := make([]node.Node, 0, len(nodes))
	for _, n := range nodes {
		if n.State != node.StateApproved {
			continue
		}
		if strings.EqualFold(strings.TrimSpace(n.Role), "sidecar") || strings.HasPrefix(n.ID, "local-sidecar-") {
			continue
		}
		if overrides != nil {
			if no, ok := overrides.Nodes[n.ID]; ok && no.Disabled {
				continue
			}
		}
		eligible = append(eligible, n)
	}
	sort.Slice(eligible, func(i, j int) bool { return eligible[i].ID < eligible[j].ID })

	if len(eligible) == 0 {
		for _, k := range []string{SidecarTTS, SidecarSTT, SidecarImage} {
			if cfg.KindEnabled(k) {
				plan.Skipped[k] = "no approved online nodes available"
			}
		}
		return plan
	}

	// Identify the largest LLM island so tiny CPU/low-VRAM sidecars (TTS/STT)
	// can prefer a secondary AC node when multiple nodes exist.
	largestMemID := eligible[0].ID
	largestMem := eligible[0].UsableMemoryGB()
	for _, n := range eligible[1:] {
		if m := n.UsableMemoryGB(); m > largestMem {
			largestMem = m
			largestMemID = n.ID
		}
	}

	// Track cumulative memory reserved by sidecars per node during planning.
	reservedMem := map[string]float64{}
	specs := BuiltinSidecars()

	planKind := func(kind string) {
		if !cfg.KindEnabled(kind) {
			return
		}
		cands := make([]SidecarSpec, 0, 2)
		for _, s := range specs {
			if s.Kind == kind {
				cands = append(cands, s)
			}
		}
		// Prefer Kokoro for ultra-fast TTS unless overridden, otherwise highest quality that fits.
		sort.Slice(cands, func(i, j int) bool {
			if kind == SidecarTTS {
				if cands[i].ID == "kokoro-82m" {
					return true
				}
				if cands[j].ID == "kokoro-82m" {
					return false
				}
			}
			return cands[i].QualityRank > cands[j].QualityRank
		})

		// Check explicit manual model override first (honoring disabled overrides
		// and validating GPU/memory feasibility).
		if overrides != nil {
			for _, spec := range cands {
				mo, ok := overrides.Models[spec.ID]
				if !ok || strings.EqualFold(mo.Strategy, "disabled") {
					continue
				}
				if len(mo.Nodes) > 0 {
					for _, n := range eligible {
						if n.ID == mo.Nodes[0] {
							if spec.RequiresGPU && !hasGPUOrUnified(n) {
								continue
							}
							freeMem := usableFreeMemForSidecar(n, spec) - reservedMem[n.ID]
							if freeMem < spec.RequiredMemGB {
								continue
							}
							rt := spec.PreferredEngine
							if mo.Runtime != "" {
								rt = mo.Runtime
							}
							defaultPinned := cfg.PinSidecarsEnabled()
							if kind == SidecarImage {
								defaultPinned = cfg.PinImageEnabled()
							}
							plan.Placements = append(plan.Placements, SidecarPlacement{
								Kind: kind, ModelID: spec.ID, Endpoint: spec.Endpoint,
								NodeID: n.ID, Runtime: rt, DefaultPort: spec.DefaultPort,
								Strategy: "single", Pinned: mo.Pinned || defaultPinned,
								MemoryGB: spec.RequiredMemGB, DiskGB: spec.DiskGB,
								Reason: "placed via manual policy override", Overridden: true,
							})
							reservedMem[n.ID] += spec.RequiredMemGB
							return
						}
					}
				}
			}
		}

		for _, spec := range cands {
			if overrides != nil {
				if mo, ok := overrides.Models[spec.ID]; ok && strings.EqualFold(strings.TrimSpace(mo.Strategy), "disabled") {
					continue
				}
			}
			bestIdx := -1
			bestScore := -1e9
			for i, n := range eligible {
				totalAvail := usableFreeMemForSidecar(n, spec)
				freeMem := totalAvail - reservedMem[n.ID]
				if cfg.MaxVRAMFraction > 0 && cfg.MaxVRAMFraction < 1.0 {
					capMem := totalMemForSidecar(n, spec) * cfg.MaxVRAMFraction
					if reservedMem[n.ID]+spec.RequiredMemGB > capMem+0.01 {
						continue
					}
				}
				minRequired := spec.RequiredMemGB
				if kind == SidecarImage && spec.ID == "flux-schnell-4bit" {
					minRequired = 12.0 // keep headroom for VAE + text encoders
				} else if kind == SidecarImage {
					minRequired = 8.0
				}
				if freeMem < minRequired {
					continue
				}
				if spec.RequiresGPU && !hasGPUOrUnified(n) {
					continue
				}
				score := scoreSidecarNode(n, spec, largestMemID, len(eligible) > 1)
				if score > bestScore {
					bestScore = score
					bestIdx = i
				}
			}
			if bestIdx >= 0 {
				chosen := eligible[bestIdx]
				rt := pickSidecarRuntime(chosen, spec)
				reason := fmt.Sprintf("auto-selected %s on %s (%.1f GB free, %s)", spec.ID, chosen.ID, usableFreeMemForSidecar(chosen, spec), chosen.Role)
				if (kind == SidecarTTS || kind == SidecarSTT) && len(eligible) > 1 && chosen.ID != largestMemID {
					reason += "; preserves primary LLM node headroom"
				}
				pinned := cfg.PinSidecarsEnabled()
				if kind == SidecarImage {
					pinned = cfg.PinImageEnabled()
				}
				plan.Placements = append(plan.Placements, SidecarPlacement{
					Kind: kind, ModelID: spec.ID, Endpoint: spec.Endpoint,
					NodeID: chosen.ID, Runtime: rt, DefaultPort: spec.DefaultPort,
					Strategy: "single", Pinned: pinned,
					MemoryGB: spec.RequiredMemGB, DiskGB: spec.DiskGB,
					Reason: reason,
				})
				reservedMem[chosen.ID] += spec.RequiredMemGB
				return
			}
		}
		plan.Skipped[kind] = fmt.Sprintf("no online node meets memory/GPU requirements for %s sidecar", kind)
	}

	// Plan ImageGen first so it claims the best GPU, then TTS/STT fit cleanly around it.
	planKind(SidecarImage)
	planKind(SidecarSTT)
	planKind(SidecarTTS)

	if len(plan.Skipped) == 0 {
		plan.Skipped = nil
	}
	return plan
}

func hasGPUOrUnified(n node.Node) bool {
	return n.Hardware.VRAMTotalGB > 0 || n.Hardware.UnifiedMemory
}

func totalMemForSidecar(n node.Node, spec SidecarSpec) float64 {
	if spec.RequiresGPU {
		if n.Hardware.VRAMTotalGB > 0 {
			return n.Hardware.VRAMTotalGB
		}
		if n.Hardware.UnifiedMemory && n.Hardware.RAMTotalGB > 0 {
			return n.Hardware.RAMTotalGB
		}
		return usableFreeMemForSidecar(n, spec)
	}
	if n.Hardware.VRAMTotalGB > 0 {
		return n.Hardware.VRAMTotalGB
	}
	if n.Hardware.RAMTotalGB > 0 {
		return n.Hardware.RAMTotalGB
	}
	return n.UsableMemoryGB()
}

func usableFreeMemForSidecar(n node.Node, spec SidecarSpec) float64 {
	if spec.RequiresGPU {
		if n.Hardware.VRAMFreeGB > 0 {
			return n.Hardware.VRAMFreeGB
		}
		if n.Hardware.UnifiedMemory && n.Hardware.RAMFreeGB > 0 {
			return n.Hardware.RAMFreeGB
		}
		return n.Hardware.VRAMTotalGB
	}
	if n.Hardware.VRAMFreeGB > 0 {
		return n.Hardware.VRAMFreeGB
	}
	if n.Hardware.RAMFreeGB > 0 {
		return n.Hardware.RAMFreeGB
	}
	return n.UsableMemoryGB()
}

func scoreSidecarNode(n node.Node, spec SidecarSpec, largestMemID string, multiNode bool) float64 {
	score := 0.0
	if !n.Hardware.OnBattery && !n.Hardware.LidClosed {
		score += 50.0 // strongly prefer AC-powered always-on nodes
	}
	if spec.Kind == SidecarImage {
		// Image generation loves high-bandwidth discrete GPUs (and offloading
		// diffusion off a giant primary LLM island keeps 400B+ RAM free).
		score += n.Hardware.MemoryBandwidthGBs * 0.2
		if n.Hardware.VRAMTotalGB > 0 && !n.Hardware.UnifiedMemory {
			score += 80.0 // prefer discrete GPU (e.g. 24 GB+ VRAM) for diffusion
		}
		if multiNode && n.ID != largestMemID {
			score += 40.0
		}
		memBonus := usableFreeMemForSidecar(n, spec)
		if memBonus > 48.0 {
			memBonus = 48.0
		}
		score += memBonus * 0.5
		return score
	}
	// Tiny TTS/STT sidecars: prefer offloading off the largest primary LLM island when another AC node exists.
	if multiNode && n.ID != largestMemID {
		score += 60.0
	}
	if hasGPUOrUnified(n) {
		score += 20.0
	}
	memBonus := usableFreeMemForSidecar(n, spec)
	if memBonus > 32.0 {
		memBonus = 32.0
	}
	score += memBonus * 0.2
	return score
}

func pickSidecarRuntime(n node.Node, spec SidecarSpec) string {
	// Prefer Apple Silicon MLX runtime on darwin/arm64 when available.
	if strings.EqualFold(n.Hardware.OS, "darwin") && strings.EqualFold(n.Hardware.Arch, "arm64") {
		for _, rt := range spec.Runtimes {
			if strings.HasPrefix(rt, "mlx") || rt == "mflux" {
				return rt
			}
		}
	}
	for _, installed := range n.Runtimes {
		for _, rt := range spec.Runtimes {
			if strings.EqualFold(installed, rt) {
				return rt
			}
		}
	}
	return spec.PreferredEngine
}
