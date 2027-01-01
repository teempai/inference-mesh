package router

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strconv"
	"strings"
	"time"
)

// selectAutoModel picks the best model for the "auto" alias:
//  1. First already-loaded runnable model (zero cold-start latency)
//  2. Else first already-downloaded runnable model (no download wait)
//  3. Else smallest fast starter model (<= 8 GB) so an empty cluster becomes
//     usable quickly on first chat
//  4. Fallback to the smallest runnable model.
func selectAutoModel(runnable []RunnableModel) string {
	if len(runnable) == 0 {
		return ""
	}
	for _, m := range runnable {
		if m.Loaded {
			return m.ID
		}
	}
	for _, m := range runnable {
		if m.Downloaded {
			return m.ID
		}
	}
	bestFastIdx := -1
	smallestIdx := 0
	for i, m := range runnable {
		if m.RequiredMemoryGB > 0 && (runnable[smallestIdx].RequiredMemoryGB <= 0 || m.RequiredMemoryGB < runnable[smallestIdx].RequiredMemoryGB) {
			smallestIdx = i
		}
		if m.RequiredMemoryGB > 0 && m.RequiredMemoryGB <= 8.0 {
			if bestFastIdx < 0 || m.RequiredMemoryGB < runnable[bestFastIdx].RequiredMemoryGB {
				bestFastIdx = i
			}
		}
	}
	if bestFastIdx >= 0 {
		return runnable[bestFastIdx].ID
	}
	return runnable[smallestIdx].ID
}

func (s *Server) handleInference(w http.ResponseWriter, r *http.Request, laneName, endpoint string) {
	start := time.Now()
	if r.Method != http.MethodPost {
		WriteError(w, http.StatusMethodNotAllowed, ErrorPayload{
			Code: "method_not_allowed", Message: endpoint + " requires POST", Component: "router",
			Remediation: []string{"retry with -X POST " + endpoint},
		})
		return
	}
	if !s.doAuth(w, r, false) {
		return
	}
	if ct := strings.ToLower(strings.TrimSpace(r.Header.Get("Content-Type"))); ct != "" && !strings.HasPrefix(ct, "application/json") {
		WriteError(w, http.StatusUnsupportedMediaType, ErrorPayload{
			Code: "unsupported_media_type", Message: "inference requests require Content-Type: application/json", Component: "router",
			Remediation: []string{"send -H 'Content-Type: application/json'"},
		})
		return
	}
	p := s.Policy()
	lane, ok := p.Lanes[laneName]
	if !ok {
		WriteError(w, http.StatusNotFound, ErrorPayload{
			Code: "unknown_lane", Message: fmt.Sprintf("lane %q is not defined", laneName), Component: "router-qos",
			Remediation: []string{"mesh inspect --json", "curl $MESH_URL/v1/introspect"},
			Details:     map[string]any{"lane": laneName},
		})
		return
	}

	maxBody := p.MaxBodyBytes
	if maxBody <= 0 {
		maxBody = 8 << 20
	}
	raw, err := io.ReadAll(io.LimitReader(r.Body, maxBody+1))
	if err != nil {
		WriteError(w, http.StatusBadRequest, ErrorPayload{Code: "invalid_body", Message: err.Error(), Component: "router", Remediation: []string{"check request body"}})
		return
	}
	if int64(len(raw)) > maxBody {
		WriteError(w, http.StatusRequestEntityTooLarge, ErrorPayload{Code: "body_too_large", Message: fmt.Sprintf("request body exceeds %d bytes", maxBody), Component: "router", Remediation: []string{"reduce prompt size"}})
		return
	}
	var body map[string]any
	if err := json.Unmarshal(raw, &body); err != nil || body == nil {
		msg := "request body must be a JSON object"
		if err != nil {
			msg += ": " + err.Error()
		}
		WriteError(w, http.StatusBadRequest, ErrorPayload{Code: "invalid_json", Message: msg, Component: "router", Remediation: []string{"send valid OpenAI-compatible JSON"}})
		return
	}

	capability := strings.TrimSpace(r.Header.Get(p.Header("Capability")))
	if capability == "" {
		capability = strings.TrimSpace(r.Header.Get("X-Mesh-Capability"))
	}
	if capability == "" {
		capability = lane.DefaultCapability
	}
	if capability == "" {
		capability = "auto"
	}
	if !containsString(lane.AllowedCapabilities, capability) {
		WriteError(w, http.StatusBadRequest, ErrorPayload{
			Code:        "capability_not_allowed",
			Message:     fmt.Sprintf("capability %q is not allowed on lane %q", capability, laneName),
			Component:   "router-policy",
			Remediation: []string{"mesh inspect --json", "use one of: " + strings.Join(lane.AllowedCapabilities, ", ")},
			Details:     map[string]any{"lane": laneName, "capability": capability, "allowed": lane.AllowedCapabilities},
		})
		return
	}
	capPolicy, capDefined := p.Capabilities[capability]
	if !capDefined && capability != "auto" {
		WriteError(w, http.StatusBadRequest, ErrorPayload{
			Code: "unknown_capability", Message: fmt.Sprintf("capability %q is not defined in policy", capability), Component: "router-policy",
			Remediation: []string{"mesh inspect --json", "add capability to policy.capabilities"},
		})
		return
	}
	requireTags := capPolicy.RequireTags

	// Enforce per-capability params (e.g. temperature=0 on fast lane).
	if len(capPolicy.EnforcedParams) > 0 {
		for k, v := range capPolicy.EnforcedParams {
			body[k] = v
		}
		raw, err = json.Marshal(body)
		if err != nil {
			WriteError(w, http.StatusBadRequest, ErrorPayload{Code: "invalid_json", Message: err.Error(), Component: "router"})
			return
		}
	}

	// Deadline resolution.
	deadlineMs, err := resolveDeadline(p, lane, r.Header.Get(p.Header("Deadline-Ms")))
	if err != nil {
		WriteError(w, http.StatusBadRequest, ErrorPayload{
			Code: "invalid_deadline", Message: err.Error(), Component: "router-qos",
			Remediation: []string{"send " + p.Header("Deadline-Ms") + " as a positive integer"},
		})
		return
	}

	snap := s.provider.Snapshot()
	model := ""
	explicitRawModel := false
	if v, ok := body["model"].(string); ok {
		model = strings.TrimSpace(v)
	}
	// Friendly capability aliases (auto/fast/reasoning/code/...) resolve to
	// raw runnable model IDs while raw IDs continue to pass through unchanged.
	// For "auto", prefer an already-loaded model (0s latency), then a
	// downloaded model, then a fast starter model (<=8 GB) so a brand-new
	// empty cluster becomes usable quickly.
	if model != "" {
		if model == "auto" && len(snap.Runnable) > 0 {
			chosen := selectAutoModel(snap.Runnable)
			body["model"] = chosen
			model = chosen
			if updated, merr := json.Marshal(body); merr == nil {
				raw = updated
			}
		} else if resolved := resolveModelAlias(snap.Runnable, model); resolved != "" && resolved != model {
			body["model"] = resolved
			model = resolved
			if updated, merr := json.Marshal(body); merr == nil {
				raw = updated
			}
		} else if model != "auto" {
			explicitRawModel = true
		}
	}

	// On-demand cold-start: if the resolved model is runnable on cluster
	// hardware (catalog runnable:true) but not loaded yet, optionally load it
	// (singleflighted per model) before candidate selection. Fail closed with
	// actionable remediation when policy or budgets forbid the load.
	if s.maybeColdStartAutoLoad(w, r, &snap, model, laneName, endpoint, start) {
		return
	}

	// Live local tiered cascade (opt-in via policy/capability; never cascades
	// pinned P0 realtime lanes or explicitly pinned raw model IDs unless forced).
	originalCap := capability
	cascadeCap, cascadeDecision := evaluateLocalCascade(p, laneName, lane, capability, capPolicy, model, explicitRawModel, snap, body, endpoint, r.Header.Get("X-Mesh-Cascade"))
	if cascadeDecision.UseCascade && cascadeDecision.Escalated && cascadeCap != capability {
		capability = cascadeCap
		if nextCP, ok := p.Capabilities[capability]; ok {
			capPolicy = nextCP
			requireTags = nextCP.RequireTags
		}
	}
	prefixKey := strings.TrimSpace(r.Header.Get(p.Header("Prefix-Key")))
	if len(prefixKey) > 128 {
		prefixKey = HashPromptPrefix(prefixKey)
	}
	if prefixKey == "" {
		prefixKey = HashPromptPrefix(extractPromptText(body, endpoint))
	}
	supersedeKey := ""
	if lane.SupersedeEnabled {
		supersedeKey = strings.TrimSpace(r.Header.Get(p.Header("Supersede-Key")))
		if supersedeKey == "" {
			supersedeKey = strings.TrimSpace(r.Header.Get("X-Supersede-Key"))
		}
		if len(supersedeKey) > 128 {
			supersedeKey = HashPromptPrefix(supersedeKey)
		}
	}

	candidates, reasons := selectCandidates(p, snap, capability, model, requireTags)
	if s.inFlight != nil && len(candidates) > 0 {
		filtered := make([]NodeView, 0, len(candidates))
		for _, n := range candidates {
			if s.inFlight.IsDraining(n.ID) {
				reasons = append(reasons, n.ID+": draining")
				continue
			}
			filtered = append(filtered, n)
		}
		candidates = filtered
	}
	if len(candidates) == 0 {
		s.metrics.bumpError("no_capacity")
		s.metrics.record(RequestRecord{At: time.Now().UTC(), Lane: laneName, Capability: capability, Status: http.StatusServiceUnavailable, QueueMs: 0, LatencyMs: time.Since(start).Milliseconds()})
		apiErr := ErrorPayload{
			Code:        "no_eligible_capacity",
			Message:     fmt.Sprintf("no approved local node can satisfy capability %q on lane %q", capability, laneName),
			Component:   "router-routing",
			Remediation: remediationForNoCapacity(capability, requireTags),
			Details: map[string]any{
				"capability":             capability,
				"model":                  model,
				"lane":                   laneName,
				"require_tags":           requireTags,
				"reasons":                reasons,
				"local_only":             true,
				"cloud_overflow_blocked": true,
			},
		}
		WriteError(w, http.StatusServiceUnavailable, apiErr)
		return
	}

	timeout := time.Duration(deadlineMs) * time.Millisecond
	ctx, cancel := context.WithTimeout(r.Context(), timeout)
	defer cancel()

	queueStart := time.Now()
	lease, err := s.scheduler.Acquire(ctx, lane.Priority, laneName, supersedeKey)
	queueMs := time.Since(queueStart).Milliseconds()
	if err != nil {
		status := http.StatusServiceUnavailable
		code := "queue_canceled"
		comp := "router-qos"
		msg := "request was canceled while queued"
		if errors.Is(err, context.DeadlineExceeded) || errors.Is(ctx.Err(), context.DeadlineExceeded) {
			status = http.StatusGatewayTimeout
			code = "deadline_exceeded"
			comp = "router-qos"
			msg = fmt.Sprintf("request deadline of %dms exceeded while queued", deadlineMs)
			s.metrics.bumpError("deadline")
		}
		s.metrics.record(RequestRecord{At: time.Now().UTC(), Lane: laneName, Capability: capability, Status: status, QueueMs: queueMs, LatencyMs: time.Since(start).Milliseconds()})
		WriteError(w, status, ErrorPayload{
			Code: code, Message: msg, Component: comp,
			Remediation: []string{"retry with a larger " + p.Header("Deadline-Ms"), "mesh status --json", "mesh drain <node> --reason maintenance"},
			Details:     map[string]any{"lane": laneName, "deadline_ms": deadlineMs, "local_only": true},
		})
		return
	}
	defer lease.Release()
	reqCtx := lease.Ctx()

	// Lifecycle hooks protect the model from eviction for the full request
	// lifetime (including errors and streaming) and feed LRU recency.
	lifecycleModel := model
	if lifecycleModel == "auto" {
		lifecycleModel = ""
	}
	s.beginRequestHooks(lifecycleModel)
	defer s.endRequestHooks(lifecycleModel)

	// Prefix-cache-aware candidate ordering.
	affinityNode := ""
	if prefixKey != "" {
		if id, ok := s.prefix.Lookup(prefixKey); ok {
			affinityNode = id
			for i, n := range candidates {
				if n.ID == id {
					if i != 0 {
						copy(candidates[1:i+1], candidates[0:i])
						candidates[0] = n
					}
					break
				}
			}
		}
	}

	var (
		resp              UpstreamResponse
		servedNode        NodeView
		lastErr           error
		upstreamStatus    int
		gotResponse       bool
		specDecStatus     string
		specDecAcceptance float64
	)
	headers := SafeRequestHeaders(r.Header, p.HeaderPrefix)
	headers.Set("X-Mesh-Capability", capability)
	headers.Set("X-Mesh-Lane", laneName)

	// Live cross-node speculative decoding on non-streaming completion paths
	// when a SpecDec backend and compatible local draft+target pair are active.
	streamReq, _ := body["stream"].(bool)
	if !streamReq && endpoint != "/v1/embeddings" && s.specdec != nil && len(candidates) > 0 {
		targetNode := candidates[0]
		if draftNode, draftModel, ok := selectDraftPair(p, snap, targetNode, model, r.Header.Get("X-Mesh-SpecDec")); ok {
			draining := s.inFlight != nil && (s.inFlight.IsDraining(targetNode.ID) || s.inFlight.IsDraining(draftNode.ID))
			if !draining && s.breaker.Allow(targetNode.ID) {
				draftAllowed := draftNode.ID == targetNode.ID || s.breaker.Allow(draftNode.ID)
				if !draftAllowed {
					s.breaker.ReleaseProbe(targetNode.ID)
				} else {
					if s.inFlight != nil {
						s.inFlight.Begin(lifecycleModel, targetNode.ID)
						if draftNode.ID != targetNode.ID {
							s.inFlight.Begin(draftModel, draftNode.ID)
						}
					}
					maxTok := 16
					if mt, ok := body["max_tokens"].(float64); ok && mt > 0 {
						maxTok = int(mt)
					}
					sdOut, sdErr := s.specdec.Run(reqCtx, SpecDecRequest{
						DraftNode:   draftNode,
						TargetNode:  targetNode,
						DraftModel:  draftModel,
						TargetModel: model,
						Prompt:      extractPromptText(body, endpoint),
						MaxTokens:   maxTok,
						Body:        body,
					})
					if s.inFlight != nil {
						s.inFlight.End(lifecycleModel, targetNode.ID)
						if draftNode.ID != targetNode.ID {
							s.inFlight.End(draftModel, draftNode.ID)
						}
					}
					if sdErr == nil && sdOut.Used {
						s.breaker.RecordSuccess(targetNode.ID)
						if draftNode.ID != targetNode.ID {
							s.breaker.RecordSuccess(draftNode.ID)
						}
						s.markModelUsed(lifecycleModel)
						s.markModelUsed(draftModel)
						resp = buildSpecDecHTTPResponse(endpoint, model, sdOut)
						servedNode = targetNode
						gotResponse = true
						specDecStatus = "active"
						specDecAcceptance = sdOut.AcceptanceRate
					} else if sdErr == nil && sdOut.Bypassed {
						s.breaker.ReleaseProbe(targetNode.ID)
						if draftNode.ID != targetNode.ID {
							s.breaker.ReleaseProbe(draftNode.ID)
						}
						specDecStatus = "bypassed"
					} else if sdErr != nil {
						if reqCtx.Err() != nil {
							s.breaker.ReleaseProbe(targetNode.ID)
							if draftNode.ID != targetNode.ID {
								s.breaker.ReleaseProbe(draftNode.ID)
							}
						} else {
							s.breaker.RecordFailure(targetNode.ID)
							if draftNode.ID != targetNode.ID {
								s.breaker.RecordFailure(draftNode.ID)
							}
						}
						specDecStatus = "fallback"
					} else {
						s.breaker.ReleaseProbe(targetNode.ID)
						if draftNode.ID != targetNode.ID {
							s.breaker.ReleaseProbe(draftNode.ID)
						}
					}
				}
			}
		}
	}

	streamUpstream, canLiveStream := s.upstream.(StreamingUpstream)
	attempts := 0
	var finishAttempt func()
	defer func() {
		if finishAttempt != nil {
			finishAttempt()
			finishAttempt = nil
		}
	}()
	endFailedAttempt := func() {
		if finishAttempt != nil {
			finishAttempt()
			finishAttempt = nil
		}
	}
	for _, node := range candidates {
		if gotResponse {
			break
		}
		if attempts >= maxPreFirstTokenAttempts {
			break
		}
		if reqCtx.Err() != nil {
			break
		}
		if s.inFlight != nil && s.inFlight.IsDraining(node.ID) {
			reasons = append(reasons, node.ID+": draining")
			continue
		}
		if !s.breaker.Allow(node.ID) {
			reasons = append(reasons, node.ID+": circuit_open")
			continue
		}
		attempts++
		if s.inFlight != nil {
			nodeID := node.ID
			s.inFlight.Begin(lifecycleModel, nodeID)
			finishAttempt = func() { s.inFlight.End(lifecycleModel, nodeID) }
		}
		if streamReq && canLiveStream {
			sResp, uErr := streamUpstream.DoStream(reqCtx, node, endpoint, raw, headers)
			if uErr != nil {
				lastErr = uErr
				endFailedAttempt()
				if reqCtx.Err() != nil || lease.CancelReason() != "" {
					s.breaker.ReleaseProbe(node.ID)
					break
				}
				if shouldRetryBeforeFirstToken(false, 0, uErr) {
					s.breaker.RecordFailure(node.ID)
					continue
				}
				s.breaker.RecordFailure(node.ID)
				continue
			}
			upstreamStatus = sResp.StatusCode
			if isRetryablePreFirstTokenStatus(sResp.StatusCode) {
				_ = sResp.Body.Close()
				lastErr = fmt.Errorf("upstream node %s returned HTTP %d", node.ID, sResp.StatusCode)
				s.breaker.RecordFailure(node.ID)
				endFailedAttempt()
				continue
			}
			if sResp.StatusCode < 400 && isStreaming(sResp.Header) {
				streamed, emittedAny, firstErr, sTokens, sCached, hasCached := s.pipeLiveSSE(w, sResp, node, laneName, originalCap, capability, cascadeDecision, endpoint, model, raw, queueMs)
				_ = sResp.Body.Close()
				if !streamed {
					if emittedAny || !retryBeforeFirstToken(emittedAny, sResp.StatusCode, firstErr) {
						// Bytes already reached the client (or retry is
						// unsafe): never retry or double-write mid-stream.
						if reqCtx.Err() != nil || lease.CancelReason() != "" {
							s.breaker.ReleaseProbe(node.ID)
						} else {
							s.breaker.RecordFailure(node.ID)
						}
						s.metrics.record(RequestRecord{
							At: time.Now().UTC(), Lane: laneName, Capability: capability, Node: node.ID,
							Status: sResp.StatusCode, QueueMs: queueMs,
							LatencyMs: time.Since(start).Milliseconds(),
						})
						return
					}
					lastErr = fmt.Errorf("upstream node %s failed before first token: %w", node.ID, firstErr)
					endFailedAttempt()
					if reqCtx.Err() != nil || lease.CancelReason() != "" {
						s.breaker.ReleaseProbe(node.ID)
						break
					}
					s.breaker.RecordFailure(node.ID)
					continue
				}
				s.breaker.RecordSuccess(node.ID)
				s.markModelUsed(lifecycleModel)
				prefixHit := false
				if prefixKey != "" {
					if hasCached {
						prefixHit, _ = s.prefix.RecordFeedback(prefixKey, node.ID, sCached, sTokens)
					} else {
						s.prefix.Record(prefixKey, node.ID)
					}
				}
				s.metrics.record(RequestRecord{
					At: time.Now().UTC(), Lane: laneName, Capability: capability, Node: node.ID,
					Status: sResp.StatusCode, PrefixHit: prefixHit, QueueMs: queueMs,
					LatencyMs: time.Since(start).Milliseconds(), Tokens: sTokens, Cached: sCached,
				})
				return
			}
			// Non-SSE response (e.g. 4xx error or JSON fallback): read bounded body.
			const maxNonSSEBytes = 32 << 20
			bdata, rerr := io.ReadAll(io.LimitReader(sResp.Body, maxNonSSEBytes+1))
			_ = sResp.Body.Close()
			if rerr != nil {
				lastErr = rerr
				endFailedAttempt()
				if reqCtx.Err() != nil || lease.CancelReason() != "" {
					s.breaker.ReleaseProbe(node.ID)
					break
				}
				s.breaker.RecordFailure(node.ID)
				continue
			}
			if len(bdata) > maxNonSSEBytes {
				lastErr = fmt.Errorf("upstream node %s returned response exceeding %d bytes", node.ID, maxNonSSEBytes)
				endFailedAttempt()
				s.breaker.RecordFailure(node.ID)
				WriteError(w, http.StatusBadGateway, ErrorPayload{
					Code: "upstream_response_too_large", Message: lastErr.Error(), Component: "router-upstream",
				})
				return
			}
			uResp := UpstreamResponse{StatusCode: sResp.StatusCode, Body: bdata, Header: sResp.Header}
			if ferr := validatePreTokenBody(uResp, endpoint); ferr != nil {
				lastErr = fmt.Errorf("upstream node %s failed before first token: %w", node.ID, ferr)
				endFailedAttempt()
				s.breaker.RecordFailure(node.ID)
				if reqCtx.Err() != nil {
					break
				}
				continue
			}
			s.breaker.RecordSuccess(node.ID)
			s.markModelUsed(lifecycleModel)
			resp = uResp
			servedNode = node
			gotResponse = true
			break
		}
		uResp, uErr := s.upstream.Do(reqCtx, node, endpoint, raw, headers)
		if uErr != nil {
			lastErr = uErr
			endFailedAttempt()
			if reqCtx.Err() != nil || lease.CancelReason() != "" {
				s.breaker.ReleaseProbe(node.ID)
				break
			}
			if retryBeforeFirstToken(false, 0, uErr) {
				s.breaker.RecordFailure(node.ID)
				continue
			}
			s.breaker.RecordFailure(node.ID)
			continue
		}
		upstreamStatus = uResp.StatusCode
		if retryBeforeFirstToken(false, uResp.StatusCode, nil) {
			lastErr = fmt.Errorf("upstream node %s returned HTTP %d", node.ID, uResp.StatusCode)
			upstreamStatus = uResp.StatusCode
			s.breaker.RecordFailure(node.ID)
			endFailedAttempt()
			continue
		}
		if ferr := validatePreTokenBody(uResp, endpoint); ferr != nil {
			// Worker failed before producing the first token: transparently
			// retry on the next healthy local node.
			lastErr = fmt.Errorf("upstream node %s failed before first token: %w", node.ID, ferr)
			endFailedAttempt()
			s.breaker.RecordFailure(node.ID)
			if reqCtx.Err() != nil {
				break
			}
			continue
		}
		s.breaker.RecordSuccess(node.ID)
		s.markModelUsed(lifecycleModel)
		resp = uResp
		servedNode = node
		gotResponse = true
		break
	}

	if !gotResponse {
		// Determine the most precise structured failure.
		if errors.Is(ctx.Err(), context.DeadlineExceeded) || errors.Is(reqCtx.Err(), context.DeadlineExceeded) {
			s.metrics.bumpError("deadline")
			s.metrics.record(RequestRecord{At: time.Now().UTC(), Lane: laneName, Capability: capability, Status: http.StatusGatewayTimeout, QueueMs: queueMs, LatencyMs: time.Since(start).Milliseconds()})
			WriteError(w, http.StatusGatewayTimeout, ErrorPayload{
				Code: "deadline_exceeded", Message: fmt.Sprintf("request deadline of %dms exceeded", deadlineMs), Component: "router-qos",
				Remediation: []string{"retry with a larger " + p.Header("Deadline-Ms"), "mesh status --json", "mesh catalog --runnable --json"},
				Details:     map[string]any{"lane": laneName, "deadline_ms": deadlineMs, "local_only": true, "retryable": true},
				Retryable:   true,
			})
			return
		}
		switch lease.CancelReason() {
		case "superseded":
			s.metrics.bumpError("superseded")
			s.metrics.record(RequestRecord{At: time.Now().UTC(), Lane: laneName, Capability: capability, Status: http.StatusConflict, QueueMs: queueMs, LatencyMs: time.Since(start).Milliseconds()})
			WriteError(w, http.StatusConflict, ErrorPayload{
				Code: "superseded", Message: "request was superseded by a newer request with the same supersede key", Component: "router-qos",
				Remediation: []string{"send only the latest request per " + p.Header("Supersede-Key")},
				Details:     map[string]any{"lane": laneName, "supersede_key": supersedeKey},
			})
			return
		case "preempted":
			s.metrics.bumpError("preempted")
			s.metrics.record(RequestRecord{At: time.Now().UTC(), Lane: laneName, Capability: capability, Status: http.StatusServiceUnavailable, QueueMs: queueMs, LatencyMs: time.Since(start).Milliseconds()})
			WriteError(w, http.StatusServiceUnavailable, ErrorPayload{
				Code: "preempted", Message: "request was preempted by a P0 realtime request", Component: "router-qos",
				Remediation: []string{"retry with lower priority lane or later", "mesh status --json"},
				Details:     map[string]any{"lane": laneName, "retryable": true},
				Retryable:   true,
			})
			return
		}
		status := http.StatusServiceUnavailable
		code := "upstream_unavailable"
		msg := "no local upstream node could serve the request"
		if lastErr != nil {
			msg = lastErr.Error()
		}
		s.metrics.bumpError("upstream")
		s.metrics.record(RequestRecord{At: time.Now().UTC(), Lane: laneName, Capability: capability, Status: status, QueueMs: queueMs, LatencyMs: time.Since(start).Milliseconds()})
		WriteError(w, status, ErrorPayload{
			Code: code, Message: msg, Component: "router-upstream",
			Remediation: []string{"mesh nodes --json", "mesh doctor --json", "mesh drain <node> --reason unhealthy"},
			Details: map[string]any{
				"lane": laneName, "capability": capability, "reasons": reasons,
				"upstream_status": upstreamStatus, "local_only": true, "cloud_overflow_blocked": true,
			},
			Retryable: true,
		})
		return
	}

	// Prefix cache feedback: consume cached_tokens to detect evictions.
	prefixHit := false
	recTokens, recCached := 0, 0
	if !isStreaming(resp.Header) {
		promptTokens, cachedTokens, hasCached := extractUsage(resp.Body)
		recTokens = promptTokens
		recCached = cachedTokens
		if prefixKey != "" {
			if hasCached {
				hit, _ := s.prefix.RecordFeedback(prefixKey, servedNode.ID, cachedTokens, promptTokens)
				prefixHit = hit
			} else {
				if id, ok := s.prefix.Lookup(prefixKey); ok && id == servedNode.ID {
					prefixHit = false
				}
				s.prefix.Record(prefixKey, servedNode.ID)
			}
			_ = affinityNode
		}
	}

	s.metrics.record(RequestRecord{
		At: time.Now().UTC(), Lane: laneName, Capability: capability, Node: servedNode.ID,
		Status: resp.StatusCode, PrefixHit: prefixHit, QueueMs: queueMs,
		LatencyMs: time.Since(start).Milliseconds(), Tokens: recTokens, Cached: recCached,
	})

	for k, vals := range resp.Header {
		lk := strings.ToLower(k)
		if lk == "content-type" || lk == "cache-control" || lk == "x-request-id" {
			for _, v := range vals {
				w.Header().Add(k, v)
			}
		}
	}
	if w.Header().Get("Content-Type") == "" {
		w.Header().Set("Content-Type", "application/json")
	}
	w.Header().Set("X-Mesh-Node", servedNode.ID)
	w.Header().Set("X-Mesh-Lane", laneName)
	w.Header().Set("X-Mesh-Local-Only", "true")
	w.Header().Set("X-Mesh-Prefix-Hit", strconv.FormatBool(prefixHit))
	w.Header().Set("X-Mesh-Queue-Ms", strconv.FormatInt(queueMs, 10))
	if cascadeDecision.UseCascade && cascadeDecision.Escalated {
		w.Header().Set("X-Mesh-Cascade", "escalated")
		w.Header().Set("X-Mesh-Cascade-From", originalCap)
		w.Header().Set("X-Mesh-Cascade-Reason", cascadeDecision.Reason)
	}
	if specDecStatus != "" {
		w.Header().Set("X-Mesh-SpecDec", specDecStatus)
		if specDecStatus == "active" {
			w.Header().Set("X-Mesh-SpecDec-Acceptance", fmt.Sprintf("%.2f", specDecAcceptance))
		}
	}
	if prefixKey != "" {
		promptTokens, cachedTokens, hasCached := extractUsage(resp.Body)
		if hasCached {
			w.Header().Set("X-Mesh-Cached-Tokens", strconv.Itoa(cachedTokens))
			_ = promptTokens
		}
	}
	if isStreaming(resp.Header) {
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Connection", "keep-alive")
		w.Header().Set("X-Accel-Buffering", "no")
		normalized := normalizeSSE(resp.Body, endpoint, model, raw)
		w.WriteHeader(resp.StatusCode)
		writeSSEChunks(w, normalized)
		return
	}
	w.WriteHeader(resp.StatusCode)
	_, _ = w.Write(resp.Body)
}

// pipeLiveSSE streams SSE chunks token-by-token from an open upstream response.
// It inspects chunks until the first valid token/usage arrives so pre-TTFT
// failures can still transparently retry on another healthy local node; once
// the first valid event is seen, every subsequent chunk is flushed immediately.
func (s *Server) pipeLiveSSE(w http.ResponseWriter, sResp *UpstreamStreamResponse, node NodeView, laneName, originalCap, capability string, cascadeDecision cascadeDecisionView, endpoint, model string, requestRaw []byte, queueMs int64) (streamed bool, emittedAny bool, firstErr error, promptTokens int, cachedTokens int, hasCached bool) {
	reader := bufio.NewReaderSize(sResp.Body, 64*1024)
	flusher, _ := w.(http.Flusher)

	readNextData := func() (string, bool, error) {
		for {
			line, err := reader.ReadString('\n')
			trimmed := strings.TrimSpace(line)
			if strings.HasPrefix(trimmed, "data:") {
				payload := strings.TrimSpace(strings.TrimPrefix(trimmed, "data:"))
				if payload != "" {
					return payload, true, nil
				}
			}
			if err != nil {
				if errors.Is(err, io.EOF) {
					return "", false, nil
				}
				return "", false, err
			}
		}
	}

	// Wait for the first valid data chunk before committing response headers.
	var firstPayload string
	var firstObj map[string]any
	for {
		payload, ok, err := readNextData()
		if err != nil {
			return false, false, err, 0, 0, false
		}
		if !ok {
			return false, false, fmt.Errorf("stream ended before first token"), 0, 0, false
		}
		if payload == "[DONE]" {
			return false, false, fmt.Errorf("stream ended before first token"), 0, 0, false
		}
		var obj map[string]any
		if jerr := json.Unmarshal([]byte(payload), &obj); jerr != nil {
			continue
		}
		if e, hasErr := obj["error"]; hasErr && e != nil {
			return false, false, fmt.Errorf("upstream stream error: %v", e), 0, 0, false
		}
		if ch, ok := obj["choices"].([]any); ok && len(ch) > 0 {
			firstPayload = payload
			firstObj = obj
			break
		}
		if _, ok := obj["usage"]; ok {
			firstPayload = payload
			firstObj = obj
			break
		}
	}

	// Commit headers and flush the first token immediately.
	for k, vals := range sResp.Header {
		lk := strings.ToLower(k)
		if lk == "content-type" || lk == "x-request-id" {
			for _, v := range vals {
				w.Header().Add(k, v)
			}
		}
	}
	if w.Header().Get("Content-Type") == "" {
		w.Header().Set("Content-Type", "text/event-stream")
	}
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Accel-Buffering", "no")
	w.Header().Set("X-Mesh-Node", node.ID)
	w.Header().Set("X-Mesh-Lane", laneName)
	w.Header().Set("X-Mesh-Local-Only", "true")
	w.Header().Set("X-Mesh-Queue-Ms", strconv.FormatInt(queueMs, 10))
	if cascadeDecision.UseCascade && cascadeDecision.Escalated {
		w.Header().Set("X-Mesh-Cascade", "escalated")
		w.Header().Set("X-Mesh-Cascade-From", originalCap)
		w.Header().Set("X-Mesh-Cascade-Reason", cascadeDecision.Reason)
	}
	w.WriteHeader(sResp.StatusCode)

	id := "chatcmpl-mesh"
	object := "chat.completion.chunk"
	if endpoint == "/v1/completions" {
		id = "cmpl-mesh"
		object = "text_completion"
	}
	hasUsage := false
	completionTokens := 0
	recordChunkMeta := func(obj map[string]any, rawChunk []byte) {
		if v, ok := obj["id"].(string); ok && v != "" {
			id = v
		}
		if v, ok := obj["object"].(string); ok && v != "" {
			object = v
		}
		if _, ok := obj["usage"].(map[string]any); ok {
			hasUsage = true
			pt, ct, hc := extractUsage(rawChunk)
			if pt > 0 {
				promptTokens = pt
			}
			if hc {
				cachedTokens = ct
				hasCached = true
			}
		}
		if ch, ok := obj["choices"].([]any); ok {
			for _, c := range ch {
				cm, _ := c.(map[string]any)
				if d, ok := cm["delta"].(map[string]any); ok {
					if txt, ok := d["content"].(string); ok {
						completionTokens += len(strings.Fields(txt))
					}
				}
				if txt, ok := cm["text"].(string); ok {
					completionTokens += len(strings.Fields(txt))
				}
			}
		}
	}

	writeEvent := func(payload string) {
		_, _ = io.WriteString(w, "data: "+payload+"\n\n")
		if flusher != nil {
			flusher.Flush()
		}
	}

	recordChunkMeta(firstObj, []byte(firstPayload))
	emittedAny = true
	writeEvent(firstPayload)

	for {
		payload, ok, err := readNextData()
		if err != nil || !ok {
			break
		}
		if payload == "[DONE]" {
			break
		}
		var obj map[string]any
		if json.Unmarshal([]byte(payload), &obj) == nil {
			recordChunkMeta(obj, []byte(payload))
		}
		writeEvent(payload)
	}

	if !hasUsage {
		pt := estimateTokensFromRequest(requestRaw)
		if completionTokens == 0 {
			completionTokens = 1
		}
		promptTokens = pt
		usageChunk := map[string]any{
			"id":      id,
			"object":  object,
			"model":   model,
			"choices": []any{},
			"usage": map[string]any{
				"prompt_tokens":     pt,
				"completion_tokens": completionTokens,
				"total_tokens":      pt + completionTokens,
			},
		}
		if ub, err := json.Marshal(usageChunk); err == nil {
			writeEvent(string(ub))
		}
	}
	writeEvent("[DONE]")
	return true, emittedAny, nil, promptTokens, cachedTokens, hasCached
}

// validatePreTokenBody rejects obviously failed upstream responses before any
// bytes are committed to the client, enabling transparent retry on a replica.
func validatePreTokenBody(resp UpstreamResponse, endpoint string) error {
	if resp.StatusCode >= 400 {
		return nil
	}
	if len(bytesTrimSpace(resp.Body)) == 0 {
		return fmt.Errorf("empty upstream response")
	}
	if isStreaming(resp.Header) || bytesHasPrefix(bytesTrimSpace(resp.Body), []byte("data:")) {
		events := parseSSEData(resp.Body)
		if len(events) == 0 {
			return fmt.Errorf("stream ended before first token")
		}
		sawJSON, sawError := false, ""
		for _, ev := range events {
			if ev == "[DONE]" {
				continue
			}
			var obj map[string]any
			if err := json.Unmarshal([]byte(ev), &obj); err != nil {
				continue
			}
			sawJSON = true
			if e, ok := obj["error"]; ok && e != nil {
				sawError = fmt.Sprintf("%v", e)
				break
			}
			if ch, ok := obj["choices"].([]any); ok && len(ch) > 0 {
				return nil
			}
			if _, ok := obj["usage"]; ok {
				return nil
			}
		}
		if sawError != "" {
			return fmt.Errorf("upstream stream error: %s", sawError)
		}
		if !sawJSON {
			return fmt.Errorf("stream contained no valid JSON chunks")
		}
		return fmt.Errorf("stream ended before first token")
	}
	return nil
}

func bytesTrimSpace(b []byte) []byte { return []byte(strings.TrimSpace(string(b))) }

func bytesHasPrefix(b, prefix []byte) bool {
	if len(b) < len(prefix) {
		return false
	}
	return string(b[:len(prefix)]) == string(prefix)
}

func parseSSEData(body []byte) []string {
	lines := strings.Split(strings.ReplaceAll(string(body), "\r\n", "\n"), "\n")
	out := make([]string, 0)
	for _, line := range lines {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if payload == "" {
			continue
		}
		out = append(out, payload)
	}
	return out
}

// normalizeSSE guarantees standard OpenAI streaming framing: every event is a
// `data: <json>` line, a final usage-bearing chunk is present, and the stream
// terminates with exactly one `data: [DONE]` marker.
func normalizeSSE(body []byte, endpoint, model string, requestRaw []byte) []byte {
	events := parseSSEData(body)
	cleaned := make([]string, 0, len(events)+2)
	hasUsage := false
	var lastChunk map[string]any
	id := "chatcmpl-mesh"
	object := "chat.completion.chunk"
	if endpoint == "/v1/completions" {
		id = "cmpl-mesh"
		object = "text_completion"
	}
	for _, ev := range events {
		if ev == "[DONE]" {
			continue
		}
		var obj map[string]any
		if err := json.Unmarshal([]byte(ev), &obj); err != nil {
			cleaned = append(cleaned, ev)
			continue
		}
		if v, ok := obj["id"].(string); ok && v != "" {
			id = v
		}
		if v, ok := obj["object"].(string); ok && v != "" {
			object = v
		}
		if _, ok := obj["usage"].(map[string]any); ok {
			hasUsage = true
		}
		lastChunk = obj
		cleaned = append(cleaned, ev)
	}
	if !hasUsage {
		promptTokens := estimateTokensFromRequest(requestRaw)
		completionTokens := 0
		for _, ev := range cleaned {
			var obj map[string]any
			if json.Unmarshal([]byte(ev), &obj) != nil {
				continue
			}
			if ch, ok := obj["choices"].([]any); ok {
				for _, c := range ch {
					cm, _ := c.(map[string]any)
					if d, ok := cm["delta"].(map[string]any); ok {
						if txt, ok := d["content"].(string); ok {
							completionTokens += len(strings.Fields(txt))
						}
					}
					if txt, ok := cm["text"].(string); ok {
						completionTokens += len(strings.Fields(txt))
					}
				}
			}
		}
		finalModel := model
		if lastChunk != nil {
			if v, ok := lastChunk["model"].(string); ok && v != "" {
				finalModel = v
			}
		}
		usageChunk := map[string]any{
			"id": id, "object": object, "created": time.Now().Unix(), "model": finalModel,
			"choices": []any{},
			"usage": map[string]any{
				"prompt_tokens": promptTokens, "completion_tokens": completionTokens,
				"total_tokens": promptTokens + completionTokens,
			},
		}
		if b, err := json.Marshal(usageChunk); err == nil {
			cleaned = append(cleaned, string(b))
		}
	}
	var out strings.Builder
	for _, ev := range cleaned {
		out.WriteString("data: ")
		out.WriteString(ev)
		out.WriteString("\n\n")
	}
	out.WriteString("data: [DONE]\n\n")
	return []byte(out.String())
}

func estimateTokensFromRequest(raw []byte) int {
	var req map[string]any
	if err := json.Unmarshal(raw, &req); err != nil {
		return 0
	}
	txt := extractPromptText(req, "/v1/chat/completions")
	n := len(strings.Fields(txt))
	if n == 0 {
		n = len(raw) / 4
	}
	return n
}

func writeSSEChunks(w http.ResponseWriter, body []byte) {
	flusher, _ := w.(http.Flusher)
	parts := strings.SplitAfter(string(body), "\n\n")
	for _, part := range parts {
		if part == "" {
			continue
		}
		_, _ = w.Write([]byte(part))
		if flusher != nil {
			flusher.Flush()
		}
	}
}

func isStreaming(h http.Header) bool {
	return strings.Contains(strings.ToLower(h.Get("Content-Type")), "text/event-stream")
}

func resolveDeadline(p *Policy, lane LanePolicy, header string) (int, error) {
	maxMs := p.Scheduler.MaxDeadlineMs
	if lane.MaxDeadlineMs > 0 && (maxMs <= 0 || lane.MaxDeadlineMs < maxMs) {
		maxMs = lane.MaxDeadlineMs
	}
	ms := lane.DefaultDeadlineMs
	if ms <= 0 {
		ms = int(p.Scheduler.DefaultTimeoutS * 1000)
	}
	if header != "" {
		v, err := strconv.Atoi(strings.TrimSpace(header))
		if err != nil || v <= 0 {
			return 0, fmt.Errorf("deadline header must be a positive integer, got %q", header)
		}
		ms = v
	}
	if maxMs > 0 && ms > maxMs {
		ms = maxMs
	}
	if ms <= 0 {
		ms = 300000
	}
	return ms, nil
}

func selectCandidates(p *Policy, snap FleetSnapshot, capability, model string, requireTags []string) ([]NodeView, []string) {
	cp := p.Capabilities[capability]
	var reasons []string
	var cands []NodeView
	runnableEligible := map[string]bool{}
	if model != "" && model != "auto" {
		found := false
		for _, m := range snap.Runnable {
			if m.ID == model {
				found = true
				if len(m.ReplicaGroups) > 0 {
					// Route to each replica group's primary entry node (e.g. a
					// standalone single-node replica AND a TP=2 island primary).
					for _, g := range m.ReplicaGroups {
						if g.PrimaryNode != "" {
							runnableEligible[g.PrimaryNode] = true
						}
					}
				} else {
					for _, id := range m.EligibleNodes {
						runnableEligible[id] = true
					}
				}
			}
		}
		if found && len(runnableEligible) == 0 {
			reasons = append(reasons, "model_not_runnable:"+model)
		}
	}
	for _, n := range snap.Nodes {
		if !n.Eligible() {
			switch {
			case n.Quarantined:
				reasons = append(reasons, n.ID+": quarantined")
			case n.State != "approved":
				reasons = append(reasons, n.ID+": state="+n.State)
			case n.OwnerBusy:
				reasons = append(reasons, n.ID+": owner_busy")
			case !n.Healthy:
				reasons = append(reasons, n.ID+": unhealthy")
			default:
				reasons = append(reasons, n.ID+": ineligible")
			}
			continue
		}
		if err := ValidateInferenceURL(n.URL); err != nil {
			reasons = append(reasons, n.ID+": non_local_url_rejected")
			continue
		}
		if !ContainsTags(n.Tags, requireTags) {
			reasons = append(reasons, n.ID+": missing_require_tags")
			continue
		}
		if capability != "auto" && !supportsCapability(n, capability) {
			reasons = append(reasons, n.ID+": capability_missing:"+capability)
			continue
		}
		if model != "" && model != "auto" {
			if len(runnableEligible) > 0 {
				if !runnableEligible[n.ID] {
					reasons = append(reasons, n.ID+": model_not_on_node")
					continue
				}
			} else if len(n.Models) > 0 && !containsString(n.Models, model) {
				reasons = append(reasons, n.ID+": model_not_on_node")
				continue
			}
		}
		if len(cp.AllowedModels) > 0 && model != "" && model != "auto" && !containsString(cp.AllowedModels, model) {
			reasons = append(reasons, n.ID+": model_not_allowed_for_capability")
			continue
		}
		cands = append(cands, n)
	}
	roleRank := map[string]int{}
	for i, role := range cp.PreferRoles {
		roleRank[role] = i
	}
	sort.SliceStable(cands, func(i, j int) bool {
		ri, rj := 1<<30, 1<<30
		for _, r := range cands[i].Roles {
			if v, ok := roleRank[r]; ok && v < ri {
				ri = v
			}
		}
		for _, r := range cands[j].Roles {
			if v, ok := roleRank[r]; ok && v < rj {
				rj = v
			}
		}
		if ri != rj {
			return ri < rj
		}
		li := cands[i].ActiveRequests*1000 + cands[i].QueueDepth
		lj := cands[j].ActiveRequests*1000 + cands[j].QueueDepth
		if li != lj {
			return li < lj
		}
		if cands[i].BandwidthGBs != cands[j].BandwidthGBs {
			return cands[i].BandwidthGBs > cands[j].BandwidthGBs
		}
		return cands[i].ID < cands[j].ID
	})
	return cands, reasons
}

func extractPromptText(body map[string]any, endpoint string) string {
	switch endpoint {
	case "/v1/chat/completions":
		msgs, _ := body["messages"].([]any)
		var sb strings.Builder
		for _, m := range msgs {
			mm, ok := m.(map[string]any)
			if !ok {
				continue
			}
			role, _ := mm["role"].(string)
			sb.WriteString(role)
			sb.WriteString(":")
			switch c := mm["content"].(type) {
			case string:
				sb.WriteString(c)
			case []any:
				for _, part := range c {
					if pm, ok := part.(map[string]any); ok {
						if txt, ok := pm["text"].(string); ok {
							sb.WriteString(txt)
						}
					}
				}
			}
			sb.WriteString("\n")
			if sb.Len() > 4096 {
				break
			}
		}
		return sb.String()
	case "/v1/completions":
		p, _ := body["prompt"].(string)
		return p
	case "/v1/embeddings":
		switch v := body["input"].(type) {
		case string:
			return v
		case []any:
			var sb strings.Builder
			for _, x := range v {
				if s, ok := x.(string); ok {
					sb.WriteString(s)
					sb.WriteString("\n")
				}
			}
			return sb.String()
		}
	}
	return ""
}

// extractUsage pulls prompt_tokens and cached_tokens from an OpenAI-compatible
// response body. hasCached is true only when the upstream explicitly reported
// cache accounting (so missing fields do not trigger spurious evictions).
func extractUsage(body []byte) (promptTokens, cachedTokens int, hasCached bool) {
	var obj map[string]any
	if err := json.Unmarshal(body, &obj); err != nil {
		return 0, 0, false
	}
	usage, ok := obj["usage"].(map[string]any)
	if !ok {
		return 0, 0, false
	}
	if v, ok := usage["prompt_tokens"].(float64); ok {
		promptTokens = int(v)
	}
	if details, ok := usage["prompt_tokens_details"].(map[string]any); ok {
		if v, ok := details["cached_tokens"].(float64); ok {
			return promptTokens, int(v), true
		}
	}
	if v, ok := usage["cached_tokens"].(float64); ok {
		return promptTokens, int(v), true
	}
	if v, ok := usage["prompt_cache_hit_tokens"].(float64); ok {
		return promptTokens, int(v), true
	}
	return promptTokens, 0, false
}
