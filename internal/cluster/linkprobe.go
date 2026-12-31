package cluster

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"time"

	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/policy"
)

const (
	// DefaultLinkProbeBurstBytes is the payload size for peer throughput probes.
	DefaultLinkProbeBurstBytes = 2 << 20 // 2 MiB
	// MaxLinkProbeBytes caps inbound /cluster/link-probe bodies to prevent OOM.
	MaxLinkProbeBytes = 4 << 20 // 4 MiB
)

// LinkProbeResult captures one measured peer link benchmark.
type LinkProbeResult struct {
	PeerID         string    `json:"peer_id"`
	Endpoint       string    `json:"endpoint"`
	Kind           string    `json:"kind"`
	ThroughputGbps float64   `json:"throughput_gbps"`
	RTTMs          float64   `json:"rtt_ms"`
	MeasuredAt     time.Time `json:"measured_at"`
	Error          string    `json:"error,omitempty"`
}

// ClassifyLink maps measured peer throughput (Gbps) and RTT (ms) into the
// planner's link classes. High-RTT WAN links (>15ms) always classify as
// "mesh_vpn" so the planner never attempts cross-WAN model splitting.
func ClassifyLink(throughputGbps, rttMs float64) string {
	switch {
	case rttMs > 15.0:
		return "mesh_vpn"
	case throughputGbps >= 20.0 && rttMs <= 1.2:
		return "rdma"
	case throughputGbps >= 8.0 && rttMs <= 2.5:
		return "10gbe"
	case throughputGbps >= 0.7 && rttMs <= 5.0:
		return "1gbe"
	default:
		return "wifi"
	}
}

// HandleLinkProbeHTTP serves authenticated POST /cluster/link-probe requests
// with bounded streaming discard (zero full-body buffering).
func HandleLinkProbeHTTP(w http.ResponseWriter, r *http.Request) {
	mode := r.URL.Query().Get("mode")
	if mode == "" {
		mode = "ping"
	}
	n, err := io.Copy(io.Discard, io.LimitReader(r.Body, MaxLinkProbeBytes+1))
	if err != nil {
		http.Error(w, "read probe failed", http.StatusBadRequest)
		return
	}
	if n > MaxLinkProbeBytes {
		http.Error(w, "probe payload too large", http.StatusRequestEntityTooLarge)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"ok":    true,
		"mode":  mode,
		"bytes": n,
	})
}

// ProbePeerLink measures median RTT (3 pings) and sustained burst throughput
// against a paired local/private/Tailscale peer's /cluster/link-probe endpoint.
func ProbePeerLink(ctx context.Context, peerID, peerEndpoint, clusterKey string, burstBytes int) (node.Link, error) {
	return ProbePeerLinkTLS(ctx, peerID, peerEndpoint, clusterKey, burstBytes, nil)
}

// ProbePeerLinkTLS measures peer links over mutual TLS when tlsConfig is
// supplied; when nil it keeps the loopback/plaintext probe behavior.
func ProbePeerLinkTLS(ctx context.Context, peerID, peerEndpoint, clusterKey string, burstBytes int, tlsConfig *tls.Config) (node.Link, error) {
	if err := policy.ValidateEndpoint(peerEndpoint); err != nil {
		return node.Link{}, fmt.Errorf("link probe endpoint rejected: %w", err)
	}
	if burstBytes <= 0 {
		burstBytes = DefaultLinkProbeBurstBytes
	}
	if burstBytes > MaxLinkProbeBytes {
		burstBytes = MaxLinkProbeBytes
	}
	client := NewTLSHTTPClient(15*time.Second, tlsConfig)
	base := strings.TrimRight(peerEndpoint, "/")
	if tlsConfig != nil && len(base) >= 7 && strings.EqualFold(base[:7], "http://") {
		base = "https://" + base[7:]
	}
	pingPayload := make([]byte, 64)
	rtts := make([]float64, 0, 3)
	for i := 0; i < 3; i++ {
		t0 := time.Now()
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/cluster/link-probe?mode=ping", bytes.NewReader(pingPayload))
		if err != nil {
			return node.Link{}, err
		}
		req.Header.Set("Content-Type", "application/octet-stream")
		if clusterKey != "" {
			req.Header.Set("X-Cluster-Key", clusterKey)
		}
		resp, err := client.Do(req)
		if err != nil {
			return node.Link{}, err
		}
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			return node.Link{}, fmt.Errorf("link probe ping HTTP %d", resp.StatusCode)
		}
		rtts = append(rtts, float64(time.Since(t0).Microseconds())/1000.0)
	}
	sort.Float64s(rtts)
	medianRTT := rtts[len(rtts)/2]

	// On high-RTT WAN/Tailscale links (>15ms), the link is already classified
	// as mesh_vpn (never eligible for model splitting). Downsize the burst to
	// 128 KiB so probing finishes quickly without saturating WAN heartbeats.
	if medianRTT > 15.0 && burstBytes > 128*1024 {
		burstBytes = 128 * 1024
	}

	burstPayload := make([]byte, burstBytes)
	t0 := time.Now()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/cluster/link-probe?mode=burst", bytes.NewReader(burstPayload))
	if err != nil {
		return node.Link{}, err
	}
	req.Header.Set("Content-Type", "application/octet-stream")
	if clusterKey != "" {
		req.Header.Set("X-Cluster-Key", clusterKey)
	}
	resp, err := client.Do(req)
	if err != nil {
		if medianRTT > 15.0 {
			// Preserve already-measured WAN RTT instead of discarding it on burst timeout.
			return node.Link{
				PeerID:         peerID,
				Kind:           "mesh_vpn",
				ThroughputGbps: 0,
				RTTMs:          roundLink2(medianRTT),
			}, nil
		}
		return node.Link{}, err
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return node.Link{}, fmt.Errorf("link probe burst HTTP %d", resp.StatusCode)
	}
	elapsed := time.Since(t0).Seconds()
	if elapsed <= 0 {
		elapsed = 1e-6
	}
	gbps := (float64(burstBytes) * 8.0) / elapsed / 1e9
	kind := ClassifyLink(gbps, medianRTT)
	return node.Link{
		PeerID:         peerID,
		Kind:           kind,
		ThroughputGbps: roundLink4(gbps),
		RTTMs:          roundLink2(medianRTT),
	}, nil
}

func roundLink2(v float64) float64 {
	return float64(int64(v*100+0.5)) / 100
}

func roundLink4(v float64) float64 {
	return float64(int64(v*10000+0.5)) / 10000
}
