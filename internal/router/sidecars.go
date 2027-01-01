package router

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"mime"
	"mime/multipart"
	"net"
	"net/http"
	"sort"
	"strings"
	"time"

	"github.com/teempai/inference-mesh/internal/policy"
)

const maxSidecarBodyBytes int64 = 32 << 20 // 32 MiB for audio uploads / generated PNG responses

func newSidecarHTTPClient() *http.Client {
	return &http.Client{
		Timeout: 120 * time.Second,
		Transport: &http.Transport{
			Proxy:               nil,
			DialContext:         policy.LocalOnlyDialContext(&net.Dialer{Timeout: 5 * time.Second}),
			MaxIdleConns:        16,
			MaxIdleConnsPerHost: 4,
			IdleConnTimeout:     60 * time.Second,
		},
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}
}

func sidecarKindForEndpoint(endpoint string) string {
	switch endpoint {
	case "/v1/audio/speech":
		return "tts"
	case "/v1/audio/transcriptions":
		return "stt"
	case "/v1/images/generations":
		return "image"
	default:
		return ""
	}
}

func sidecarRuntimesForKind(kind string) map[string]bool {
	switch kind {
	case "tts":
		return map[string]bool{"kokoro-fastapi": true, "speaches": true, "mlx-audio": true, "tts": true}
	case "stt":
		return map[string]bool{"speaches": true, "whisper-server": true, "mlx-audio": true, "stt": true}
	case "image":
		return map[string]bool{"flux-server": true, "sd-server": true, "mflux": true, "comfy-openai": true, "image": true}
	default:
		return nil
	}
}

// handleSidecar proxies OpenAI-compatible TTS (/v1/audio/speech), STT
// (/v1/audio/transcriptions), and ImageGen (/v1/images/generations) requests
// to an approved local-only sidecar backend when enabled in policy.sidecars.
func (s *Server) handleSidecar(w http.ResponseWriter, r *http.Request, laneName, endpoint string) {
	start := time.Now()
	if r.Method != http.MethodPost {
		WriteError(w, http.StatusMethodNotAllowed, ErrorPayload{
			Code: "method_not_allowed", Message: endpoint + " requires POST", Component: "router-sidecar",
			Remediation: []string{"retry with -X POST " + endpoint},
		})
		return
	}
	if !s.doAuth(w, r, false) {
		return
	}
	pol := s.Policy()
	if _, ok := pol.Lanes[laneName]; !ok {
		WriteError(w, http.StatusNotFound, ErrorPayload{
			Code: "unknown_lane", Message: fmt.Sprintf("lane %q is not defined", laneName), Component: "router-sidecar",
			Remediation: []string{"curl $MESH_URL/v1/introspect"},
		})
		return
	}
	kind := sidecarKindForEndpoint(endpoint)
	scCfg := pol.EffectiveSidecars()
	if !scCfg.KindEnabled(kind) {
		s.metrics.bumpError("sidecar_disabled")
		WriteError(w, http.StatusServiceUnavailable, ErrorPayload{
			Code:      "sidecar_disabled",
			Message:   fmt.Sprintf("sidecar modality %q (%s) is disabled in policy.sidecars", kind, endpoint),
			Component: "router-sidecar",
			Remediation: []string{
				fmt.Sprintf("mesh sidecars enable --%s --apply", kind),
				"mesh sidecars enable --all --apply",
				"mesh sidecars status --json",
			},
			Details: map[string]any{"sidecar": kind, "endpoint": endpoint, "enabled": scCfg.Enabled},
		})
		return
	}

	ct := strings.TrimSpace(r.Header.Get("Content-Type"))
	if kind == "stt" {
		if ct != "" && !strings.HasPrefix(strings.ToLower(ct), "multipart/form-data") && !strings.HasPrefix(strings.ToLower(ct), "application/octet-stream") {
			WriteError(w, http.StatusUnsupportedMediaType, ErrorPayload{
				Code: "unsupported_media_type", Message: endpoint + " requires multipart/form-data audio upload", Component: "router-sidecar",
				Remediation: []string{"send -F file=@clip.wav -F model=whisper-large-v3-turbo"},
			})
			return
		}
	} else {
		if ct != "" && !strings.HasPrefix(strings.ToLower(ct), "application/json") {
			WriteError(w, http.StatusUnsupportedMediaType, ErrorPayload{
				Code: "unsupported_media_type", Message: endpoint + " requires Content-Type: application/json", Component: "router-sidecar",
				Remediation: []string{"send -H 'Content-Type: application/json'"},
			})
			return
		}
	}

	raw, err := io.ReadAll(io.LimitReader(r.Body, maxSidecarBodyBytes+1))
	if err != nil {
		WriteError(w, http.StatusBadRequest, ErrorPayload{Code: "invalid_body", Message: err.Error(), Component: "router-sidecar"})
		return
	}
	if int64(len(raw)) > maxSidecarBodyBytes {
		WriteError(w, http.StatusRequestEntityTooLarge, ErrorPayload{
			Code: "body_too_large", Message: fmt.Sprintf("sidecar payload exceeds %d bytes", maxSidecarBodyBytes), Component: "router-sidecar",
		})
		return
	}

	reqModel := ""
	if kind == "stt" && len(raw) > 0 && strings.HasPrefix(strings.ToLower(ct), "multipart/form-data") {
		_, params, perr := mime.ParseMediaType(ct)
		if perr != nil || params["boundary"] == "" {
			WriteError(w, http.StatusBadRequest, ErrorPayload{
				Code: "invalid_multipart", Message: "invalid multipart/form-data header", Component: "router-sidecar",
			})
			return
		}
		mr := multipart.NewReader(bytes.NewReader(raw), params["boundary"])
		seenModel := false
		for {
			part, nerr := mr.NextPart()
			if nerr == io.EOF {
				break
			}
			if nerr != nil {
				WriteError(w, http.StatusBadRequest, ErrorPayload{
					Code: "invalid_multipart", Message: "malformed multipart/form-data body: " + nerr.Error(), Component: "router-sidecar",
				})
				return
			}
			if part.FormName() == "model" {
				mb, _ := io.ReadAll(io.LimitReader(part, 256))
				_ = part.Close()
				val := strings.TrimSpace(string(mb))
				if seenModel && val != reqModel {
					WriteError(w, http.StatusBadRequest, ErrorPayload{
						Code: "invalid_multipart", Message: "conflicting duplicate model fields in multipart upload", Component: "router-sidecar",
					})
					return
				}
				reqModel = val
				seenModel = true
				continue
			}
			_, _ = io.Copy(io.Discard, part)
			_ = part.Close()
		}
	} else if kind != "stt" && len(raw) > 0 {
		var body map[string]any
		if err := json.Unmarshal(raw, &body); err != nil {
			WriteError(w, http.StatusBadRequest, ErrorPayload{
				Code: "invalid_json", Message: "request body must be valid JSON: " + err.Error(), Component: "router-sidecar",
			})
			return
		}
		if m, ok := body["model"].(string); ok {
			reqModel = strings.TrimSpace(m)
		}
	}

	if reqModel != "" {
		if ov, ok := pol.ModelOverrideFor(reqModel); ok && strings.EqualFold(strings.TrimSpace(ov.Strategy), "disabled") {
			WriteError(w, http.StatusForbidden, ErrorPayload{
				Code: "model_disabled", Message: fmt.Sprintf("sidecar model %q is disabled by policy override", reqModel), Component: "router-sidecar",
				Remediation: []string{"mesh override list --json"},
			})
			return
		}
	}

	var requireTags []string
	if cp, ok := pol.Capabilities[kind]; ok {
		requireTags = cp.RequireTags
	}
	coldTarget := reqModel
	if coldTarget == "" {
		coldTarget = "sidecar:" + kind
	}
	snap := s.provider.Snapshot()
	candidates := selectSidecarCandidates(snap.Nodes, kind, reqModel, pol, requireTags)
	coldAttempted := false
	if len(candidates) == 0 && s.coldStart != nil && pol.EffectiveAutomation().AutoLaunchEngines {
		coldAttempted = true
		if res, cerr := s.ensureColdStart(r.Context(), coldTarget); cerr != nil {
			status, payload := coldStartErrorPayload(coldTarget, cerr, res, map[string]any{"sidecar": kind, "endpoint": endpoint})
			s.metrics.bumpError(payload.Code)
			WriteError(w, status, payload)
			return
		}
		snap = s.provider.Snapshot()
		candidates = selectSidecarCandidates(snap.Nodes, kind, reqModel, pol, requireTags)
	}
	if len(candidates) == 0 {
		s.metrics.bumpError("no_capacity")
		WriteError(w, http.StatusServiceUnavailable, ErrorPayload{
			Code:      "sidecar_unavailable",
			Message:   fmt.Sprintf("no approved local %s sidecar node is online for %s", kind, endpoint),
			Component: "router-sidecar",
			Remediation: []string{
				"mesh sidecars plan --json",
				fmt.Sprintf("mesh join --id local-%s --address http://127.0.0.1:8880 --runtimes %s --tags local,approved,%s", kind, defaultSidecarHintRuntime(kind), kind),
			},
			Details: map[string]any{"sidecar": kind, "model": reqModel, "endpoint": endpoint},
		})
		return
	}

	client := s.sidecarClient
	if client == nil {
		client = newSidecarHTTPClient()
	}

	var lastErr error
	for attempt := 0; attempt < 2; attempt++ {
		dialFailed := false
		for _, n := range candidates {
			if err := policy.ValidateEndpoint(n.URL); err != nil {
				lastErr = err
				continue
			}
			target := strings.TrimRight(n.URL, "/") + endpoint
			upReq, err := http.NewRequestWithContext(r.Context(), http.MethodPost, target, bytes.NewReader(raw))
			if err != nil {
				lastErr = err
				continue
			}
			if ct != "" {
				upReq.Header.Set("Content-Type", ct)
			} else if kind != "stt" {
				upReq.Header.Set("Content-Type", "application/json")
			}
			if acc := r.Header.Get("Accept"); acc != "" {
				upReq.Header.Set("Accept", acc)
			}
			resp, err := client.Do(upReq)
			if err != nil {
				lastErr = err
				dialFailed = true
				s.breaker.RecordFailure(n.ID)
				continue
			}
			if resp.StatusCode >= 500 {
				_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
				_ = resp.Body.Close()
				lastErr = fmt.Errorf("upstream %s returned HTTP %d", n.ID, resp.StatusCode)
				s.breaker.RecordFailure(n.ID)
				continue
			}
			if resp.ContentLength > maxSidecarBodyBytes {
				_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
				_ = resp.Body.Close()
				WriteError(w, http.StatusBadGateway, ErrorPayload{
					Code: "sidecar_response_too_large", Message: fmt.Sprintf("sidecar response (%d bytes) exceeds %d byte limit", resp.ContentLength, maxSidecarBodyBytes), Component: "router-sidecar",
				})
				return
			}
			respBody, rerr := io.ReadAll(io.LimitReader(resp.Body, maxSidecarBodyBytes+1))
			_ = resp.Body.Close()
			if rerr != nil {
				lastErr = rerr
				s.breaker.RecordFailure(n.ID)
				continue
			}
			if int64(len(respBody)) > maxSidecarBodyBytes {
				WriteError(w, http.StatusBadGateway, ErrorPayload{
					Code: "sidecar_response_too_large", Message: fmt.Sprintf("sidecar response exceeds %d byte limit", maxSidecarBodyBytes), Component: "router-sidecar",
				})
				return
			}
			s.breaker.RecordSuccess(n.ID)
			if rct := resp.Header.Get("Content-Type"); rct != "" {
				w.Header().Set("Content-Type", rct)
			}
			w.Header().Set("X-Mesh-Node", n.ID)
			w.Header().Set("X-Mesh-Sidecar", kind)
			w.Header().Set("X-Mesh-Local-Only", "true")
			w.WriteHeader(resp.StatusCode)
			_, _ = w.Write(respBody)
			s.metrics.record(RequestRecord{
				At: time.Now().UTC(), Lane: laneName, Capability: kind, Node: n.ID,
				Status: resp.StatusCode, LatencyMs: time.Since(start).Milliseconds(),
			})
			return
		}
		// If a previously registered sidecar yielded/exited (connection failure)
		// and managed cold-start is enabled, reload it once on demand and retry.
		if dialFailed && !coldAttempted && s.coldStart != nil && pol.EffectiveAutomation().AutoLaunchEngines {
			coldAttempted = true
			if res, cerr := s.ensureColdStart(r.Context(), coldTarget); cerr != nil {
				status, payload := coldStartErrorPayload(coldTarget, cerr, res, map[string]any{"sidecar": kind, "endpoint": endpoint})
				s.metrics.bumpError(payload.Code)
				WriteError(w, status, payload)
				return
			}
			snap = s.provider.Snapshot()
			candidates = selectSidecarCandidates(snap.Nodes, kind, reqModel, pol, requireTags)
			if len(candidates) > 0 {
				continue
			}
		}
		break
	}

	s.metrics.bumpError("upstream_failed")
	msg := "sidecar upstream unavailable"
	if lastErr != nil {
		msg = lastErr.Error()
	}
	WriteError(w, http.StatusBadGateway, ErrorPayload{
		Code: "sidecar_upstream_failed", Message: msg, Component: "router-sidecar",
		Remediation: []string{"verify the local sidecar service is running", "mesh sidecars status --json"},
	})
}

func defaultSidecarHintRuntime(kind string) string {
	switch kind {
	case "tts":
		return "kokoro-fastapi"
	case "stt":
		return "speaches"
	case "image":
		return "flux-server"
	default:
		return kind
	}
}

func selectSidecarCandidates(nodes []NodeView, kind, reqModel string, pol *Policy, requireTags []string) []NodeView {
	rts := sidecarRuntimesForKind(kind)
	type scored struct {
		n     NodeView
		score int
	}
	var out []scored
	for _, n := range nodes {
		if n.Quarantined || !n.Healthy || strings.TrimSpace(n.URL) == "" {
			continue
		}
		if strings.ToLower(n.State) != "approved" && n.State != "" {
			continue
		}
		if pol != nil && pol.Overrides != nil {
			if no, ok := pol.Overrides.Nodes[n.ID]; ok && no.Disabled {
				continue
			}
		}
		if len(requireTags) > 0 && !ContainsTags(n.Tags, requireTags) {
			continue
		}
		sc := 0
		if rts[strings.ToLower(strings.TrimSpace(n.Runtime))] {
			sc += 50
		}
		for _, tag := range n.Tags {
			lt := strings.ToLower(strings.TrimSpace(tag))
			if lt == kind || lt == "sidecar:"+kind || lt == "audio" && (kind == "tts" || kind == "stt") {
				sc += 40
			}
		}
		for _, capName := range n.Capabilities {
			if strings.EqualFold(capName, kind) {
				sc += 30
			}
		}
		if reqModel != "" {
			if len(n.Models) > 0 {
				matched := false
				for _, m := range n.Models {
					if strings.EqualFold(m, reqModel) {
						matched = true
						break
					}
				}
				if !matched {
					continue
				}
				sc += 60
			}
		}
		if sc > 0 {
			out = append(out, scored{n: n, score: sc})
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].score != out[j].score {
			return out[i].score > out[j].score
		}
		return out[i].n.BandwidthGBs > out[j].n.BandwidthGBs
	})
	res := make([]NodeView, 0, len(out))
	for _, s := range out {
		res = append(res, s.n)
	}
	return res
}
