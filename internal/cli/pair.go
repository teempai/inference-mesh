package cli

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"runtime"
	"strings"
	"time"

	"github.com/teempai/inference-mesh/internal/cluster"
	"github.com/teempai/inference-mesh/internal/discovery"
	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/policy"
)

func firewallHintForOS(goos, port string) string {
	if port == "" {
		port = "4000"
	}
	switch goos {
	case "linux":
		return fmt.Sprintf("If remote peers cannot reach port %s, allow inbound TCP %s only from your private LAN/Tailscale interface (e.g. `sudo ufw allow in on tailscale0 to any port %s proto tcp` or `sudo firewall-cmd --add-rich-rule='rule family=ipv4 source address=100.64.0.0/10 port port=%s protocol=tcp accept' --permanent && sudo firewall-cmd --reload`).", port, port, port, port)
	case "windows":
		return fmt.Sprintf("If remote peers cannot reach port %s, allow inbound TCP %s in Windows Defender Firewall (Admin PowerShell: `New-NetFirewallRule -DisplayName 'inference-mesh' -Direction Inbound -Protocol TCP -LocalPort %s -Profile Private -RemoteAddress LocalSubnet,100.64.0.0/10 -Action Allow`).", port, port, port)
	case "darwin":
		return fmt.Sprintf("If remote peers cannot reach port %s, allow incoming connections for `mesh` in macOS System Settings -> Network -> Firewall.", port)
	default:
		return fmt.Sprintf("Ensure your host firewall allows inbound TCP port %s on your private LAN or Tailscale interface.", port)
	}
}

func portFromEndpoint(ep string) string {
	if u, err := url.Parse(ep); err == nil {
		if p := u.Port(); p != "" {
			return p
		}
	}
	return "4000"
}
func defaultNodeIDForHost() string {
	hn, _ := os.Hostname()
	if hn == "" {
		return "mesh-node"
	}
	return sanitizeNodeIDFragment(hn)
}

func resolveClusterTLSEnabled(getenv func(string) string, cfg discovery.ClusterConfig) bool {
	if getenv != nil {
		raw := strings.TrimSpace(getenv("MESH_CLUSTER_TLS"))
		if raw != "" {
			if strings.EqualFold(raw, "0") || strings.EqualFold(raw, "false") {
				return false
			}
			return strings.EqualFold(raw, "1") || strings.EqualFold(raw, "true")
		}
	}
	return cfg.TLSEnabled
}

func cmdPair(args []string, streams IO) (int, any, *CLIError) {
	spec := commonSpec("advertise", "node-id", "ttl", "mesh-name", "port")
	spec.bools = append(spec.bools, "tls", "insecure-plaintext")
	p, cerr := parseFlags(args, spec)
	if cerr != nil {
		return 0, nil, cerr
	}
	if len(p.positional) > 0 {
		return 0, nil, usageErr("pair", "pair takes no positional arguments")
	}
	stateP := statePath(streams, p)
	cfgPath := discovery.ClusterConfigPath(stateP)
	cfg, _, err := discovery.LoadClusterConfig(cfgPath)
	if err != nil {
		return 0, nil, internalErr("pair", err)
	}

	clusterKey := strings.TrimSpace(streams.Getenv("MESH_CLUSTER_KEY"))
	if clusterKey == "" {
		clusterKey = strings.TrimSpace(cfg.ClusterKey)
	}
	if clusterKey == "" {
		k, gerr := discovery.GenerateClusterKey()
		if gerr != nil {
			return 0, nil, internalErr("pair", gerr)
		}
		clusterKey = k
	}

	nodeID := strings.TrimSpace(p.vals["node-id"])
	if nodeID == "" {
		nodeID = strings.TrimSpace(streams.Getenv("MESH_NODE_ID"))
	}
	if nodeID == "" {
		nodeID = strings.TrimSpace(cfg.NodeID)
	}
	if nodeID == "" {
		nodeID = defaultNodeIDForHost()
	}

	// Multi-device pairing enables mutual TLS by default unless explicitly
	// opted out with --insecure-plaintext or MESH_CLUSTER_TLS=0.
	tlsEnabled := true
	if p.bools["insecure-plaintext"] {
		tlsEnabled = false
	} else if raw := strings.TrimSpace(streams.Getenv("MESH_CLUSTER_TLS")); raw != "" {
		tlsEnabled = !strings.EqualFold(raw, "0") && !strings.EqualFold(raw, "false")
	}
	if p.bools["tls"] {
		tlsEnabled = true
	}
	scheme := "http"
	if tlsEnabled {
		scheme = "https"
	}

	port := strings.TrimSpace(p.vals["port"])
	if port == "" {
		port = "4000"
	}
	advertise := strings.TrimSpace(p.vals["advertise"])
	if advertise == "" {
		advertise = strings.TrimSpace(streams.Getenv("MESH_ADVERTISE_ENDPOINT"))
	}
	if advertise == "" {
		advertise = strings.TrimSpace(cfg.AdvertiseEndpoint)
	}
	if advertise == "" {
		advertise = fmt.Sprintf("%s://%s:%s", scheme, discovery.DetectBestLocalIP(), port)
	}
	if !strings.Contains(advertise, "://") {
		advertise = scheme + "://" + advertise
	} else if tlsEnabled && len(advertise) >= 7 && strings.EqualFold(advertise[:7], "http://") {
		advertise = "https://" + advertise[7:]
	}
	if err := policy.ValidateEndpoint(advertise); err != nil {
		return 0, nil, policyErr("pair", err)
	}

	meshName := strings.TrimSpace(p.vals["mesh-name"])
	if meshName == "" {
		meshName = strings.TrimSpace(streams.Getenv("MESH_MESH_NAME"))
	}
	if meshName == "" {
		meshName = strings.TrimSpace(cfg.MeshName)
	}
	if meshName == "" {
		meshName = cluster.DefaultMeshName
	}

	ttl := 10 * time.Minute
	if rawTTL := strings.TrimSpace(p.vals["ttl"]); rawTTL != "" {
		d, derr := time.ParseDuration(rawTTL)
		if derr != nil || d <= 0 || d > 24*time.Hour {
			return 0, nil, usageErr("pair", "ttl must be a valid Go duration between 1s and 24h (e.g. 10m)")
		}
		ttl = d
	}

	// Auto-bootstrap the cluster CA/mTLS identity so the pairing token pins
	// the exact CA fingerprint (ca_fp) peers must verify.
	ctls, tlsErr := cluster.EnsureClusterTLS(cluster.ClusterTLSDir(stateP), nodeID)
	if tlsErr != nil {
		return 0, nil, internalErr("pair", tlsErr)
	}
	clientKey := strings.TrimSpace(cfg.ClientKey)
	if clientKey == "" {
		ck, ckErr := discovery.GenerateClusterKey()
		if ckErr != nil {
			return 0, nil, internalErr("pair", ckErr)
		}
		clientKey = ck
	}
	cfg.NodeID = nodeID
	cfg.ClusterKey = clusterKey
	cfg.ClientKey = clientKey
	cfg.AdvertiseEndpoint = advertise
	cfg.MeshName = meshName
	cfg.CAFingerprint = ctls.CAFingerprint
	cfg.TLSEnabled = tlsEnabled
	if err := discovery.SaveClusterConfig(cfgPath, cfg); err != nil {
		return 0, nil, internalErr("pair", err)
	}

	exp := time.Now().UTC().Add(ttl)
	tok, err := discovery.EncodePairToken(discovery.PairToken{
		Version:       1,
		ClusterKey:    clusterKey,
		ClientKey:     clientKey,
		PeerID:        nodeID,
		PeerEndpoint:  advertise,
		MeshName:      meshName,
		CAFingerprint: ctls.CAFingerprint,
		TLSEnabled:    tlsEnabled,
		ExpiresAt:     exp.Unix(),
	})
	if err != nil {
		return 0, nil, policyErr("pair", err)
	}

	return ExitOK, map[string]any{
		"schema_version":     1,
		"local_only":         true,
		"node_id":            nodeID,
		"advertise_endpoint": advertise,
		"mesh_name":          meshName,
		"cluster_config":     cfgPath,
		"client_key":         clientKey,
		"ca_fp":              ctls.CAFingerprint,
		"tls_enabled":        tlsEnabled,
		"expires_at":         exp.Format(time.RFC3339),
		"token":              tok,
		"join_command":       "mesh join --token " + tok,
		"firewall_hint":      firewallHintForOS(runtime.GOOS, portFromEndpoint(advertise)),
	}, nil
}

// joinWithPairToken handles `mesh join --token <meshpair1_...>` for 1-command
// multi-device pairing.
func joinWithPairToken(ctx context.Context, p *parsed, streams IO) (int, any, *CLIError) {
	rawTok := strings.TrimSpace(p.vals["token"])
	tok, err := discovery.DecodePairToken(rawTok, time.Now().UTC())
	if err != nil {
		if strings.Contains(err.Error(), "rejected") {
			return 0, nil, policyErr("pair", err)
		}
		return 0, nil, usageErr("pair", err.Error())
	}

	stateP := statePath(streams, p)
	cfgPath := discovery.ClusterConfigPath(stateP)
	cfg, _, err := discovery.LoadClusterConfig(cfgPath)
	if err != nil {
		return 0, nil, internalErr("pair", err)
	}

	nodeID := strings.TrimSpace(p.vals["id"])
	if nodeID == "" {
		nodeID = strings.TrimSpace(streams.Getenv("MESH_NODE_ID"))
	}
	if nodeID == "" {
		nodeID = strings.TrimSpace(cfg.NodeID)
	}
	if nodeID == "" {
		nodeID = defaultNodeIDForHost()
	}
	if nodeID == tok.PeerID {
		nodeID = nodeID + "-2"
	}

	tlsOn := tok.TLSEnabled || resolveClusterTLSEnabled(streams.Getenv, cfg)
	joinScheme := "http"
	if tlsOn {
		joinScheme = "https"
	}
	advertise := strings.TrimSpace(p.vals["advertise"])
	if advertise == "" {
		advertise = strings.TrimSpace(p.vals["address"])
	}
	if advertise == "" {
		advertise = fmt.Sprintf("%s://%s:4000", joinScheme, discovery.DetectBestLocalIP())
	}
	if !strings.Contains(advertise, "://") {
		advertise = joinScheme + "://" + advertise
	} else if tlsOn && len(advertise) >= 7 && strings.EqualFold(advertise[:7], "http://") {
		advertise = "https://" + advertise[7:]
	}
	if err := policy.ValidateEndpoint(advertise); err != nil {
		return 0, nil, policyErr("pair", err)
	}

	cfg.NodeID = nodeID
	cfg.ClusterKey = tok.ClusterKey
	if strings.TrimSpace(tok.ClientKey) != "" {
		cfg.ClientKey = strings.TrimSpace(tok.ClientKey)
	}
	cfg.AdvertiseEndpoint = advertise
	if tok.CAFingerprint != "" {
		cfg.CAFingerprint = tok.CAFingerprint
	}
	if tok.TLSEnabled {
		cfg.TLSEnabled = true
	}
	if tok.MeshName != "" {
		cfg.MeshName = tok.MeshName
	}
	if cfg.Peers == nil {
		cfg.Peers = map[string]string{}
	}
	cfg.Peers[tok.PeerID] = tok.PeerEndpoint

	// Attempt live authenticated reciprocal handshake with the inviting peer
	// if its daemon is already running. When mTLS is enabled, send a local
	// PKCS#10 CSR so the inviting node signs our leaf cert under the shared
	// cluster CA without any private key ever leaving either host.
	peerHandshaked := false
	certEnrolled := false
	discoveredPeers := map[string]string{}
	var pairTLS *tls.Config
	var csrPEM, keyPEM []byte
	if tlsOn {
		cfg.TLSEnabled = true
		tlsDir := cluster.ClusterTLSDir(stateP)
		if existing, cerr := cluster.EnsureClusterTLS(tlsDir, nodeID); cerr == nil && tok.CAFingerprint != "" && existing.CAFingerprint == tok.CAFingerprint {
			pairTLS = existing.ClientTLSConfigForURL(tok.PeerEndpoint, tok.CAFingerprint)
			certEnrolled = true
		} else {
			if c, k, gerr := cluster.GenerateNodeCSR(nodeID); gerr == nil {
				csrPEM, keyPEM = c, k
			}
			serverHost := ""
			if u, uerr := url.Parse(tok.PeerEndpoint); uerr == nil {
				serverHost = u.Hostname()
			}
			pairTLS = cluster.BootstrapClientTLSConfig(serverHost, tok.CAFingerprint)
		}
	}
	if hres, ok := sendPairJoinHandshakeWithCSR(ctx, tok.PeerEndpoint, tok.ClusterKey, cluster.Member{
		ID:         nodeID,
		Endpoint:   advertise,
		GatewayURL: strings.TrimRight(advertise, "/") + "/v1",
		Eligible:   true,
	}, string(csrPEM), pairTLS); ok {
		peerHandshaked = true
		for pid, pep := range hres.Peers {
			if pid != "" && pid != nodeID && policy.ValidateEndpoint(pep) == nil {
				cfg.Peers[pid] = pep
				discoveredPeers[pid] = pep
			}
		}
		if tlsOn && len(keyPEM) > 0 && hres.CACertPEM != "" && hres.NodeCertPEM != "" {
			if _, serr := cluster.SaveJoinedClusterTLS(cluster.ClusterTLSDir(stateP), nodeID, tok.CAFingerprint, []byte(hres.CACertPEM), []byte(hres.NodeCertPEM), keyPEM); serr == nil {
				certEnrolled = true
			}
		}
	}

	if err := discovery.SaveClusterConfig(cfgPath, cfg); err != nil {
		return 0, nil, internalErr("pair", err)
	}

	// Auto-discover any local running engines on this newly paired machine
	// unless --no-auto is explicitly passed.
	pol, _, cerr := resolvePolicy(streams, p)
	if cerr != nil {
		return 0, nil, cerr
	}
	var enrolledLocal []string
	if !p.bools["no-auto"] {
		_ = node.WithStateFileLock(stateP, func() error {
			mgr, _, lerr := loadManager(stateP)
			if lerr != nil {
				return lerr
			}
			_, enrolled, aerr := autoEnrollLocalEngines(ctx, mgr, pol, true)
			if aerr == nil && len(enrolled) > 0 {
				enrolledLocal = enrolled
				return mgr.SaveState(stateP)
			}
			return nil
		})
	}

	out := map[string]any{
		"schema_version":     1,
		"local_only":         true,
		"paired":             true,
		"node_id":            nodeID,
		"advertise_endpoint": advertise,
		"mesh_name":          cfg.MeshName,
		"cluster_config":     cfgPath,
		"ca_fp":              cfg.CAFingerprint,
		"tls_enabled":        cfg.TLSEnabled,
		"mtls_cert_enrolled": certEnrolled,
		"peers":              cfg.Peers,
		"peer_handshaked":    peerHandshaked,
		"discovered_peers":   discoveredPeers,
		"enrolled_local":     enrolledLocal,
		"firewall_hint":      firewallHintForOS(runtime.GOOS, portFromEndpoint(advertise)),
		"next_step":          "Run `mesh up` on this device to join the live cluster automatically.",
	}
	if !peerHandshaked {
		out["handshake_hint"] = fmt.Sprintf("Could not reach %s right now (either the peer daemon is not running yet, or a host firewall is blocking TCP port %s). Pairing config was saved and `mesh up` will connect automatically once reachable.", tok.PeerEndpoint, portFromEndpoint(tok.PeerEndpoint))
	}
	return ExitOK, out, nil
}

type pairJoinResult struct {
	Peers       map[string]string
	CACertPEM   string
	NodeCertPEM string
}

func sendPairJoinHandshake(ctx context.Context, peerEndpoint, clusterKey string, self cluster.Member) (map[string]string, bool) {
	return sendPairJoinHandshakeTLS(ctx, peerEndpoint, clusterKey, self, nil)
}

func sendPairJoinHandshakeTLS(ctx context.Context, peerEndpoint, clusterKey string, self cluster.Member, tlsConfig *tls.Config) (map[string]string, bool) {
	res, ok := sendPairJoinHandshakeWithCSR(ctx, peerEndpoint, clusterKey, self, "", tlsConfig)
	return res.Peers, ok
}

func sendPairJoinHandshakeWithCSR(ctx context.Context, peerEndpoint, clusterKey string, self cluster.Member, csrPEM string, tlsConfig *tls.Config) (pairJoinResult, bool) {
	if err := policy.ValidateEndpoint(peerEndpoint); err != nil {
		return pairJoinResult{}, false
	}
	reqBody := map[string]any{"member": self}
	if strings.TrimSpace(csrPEM) != "" {
		reqBody["csr_pem"] = csrPEM
	}
	body, err := json.Marshal(reqBody)
	if err != nil {
		return pairJoinResult{}, false
	}
	hctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	endpoint := strings.TrimRight(peerEndpoint, "/")
	if tlsConfig != nil && len(endpoint) >= 7 && strings.EqualFold(endpoint[:7], "http://") {
		endpoint = "https://" + endpoint[7:]
	}
	req, err := http.NewRequestWithContext(hctx, http.MethodPost, endpoint+"/cluster/pair-join", bytes.NewReader(body))
	if err != nil {
		return pairJoinResult{}, false
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Cluster-Key", clusterKey)
	tr := &http.Transport{
		Proxy:       nil,
		DialContext: policy.LocalOnlyDialContext(&net.Dialer{Timeout: 2 * time.Second}),
	}
	if tlsConfig != nil {
		tr.TLSClientConfig = tlsConfig.Clone()
	}
	client := &http.Client{
		Timeout:   3 * time.Second,
		Transport: tr,
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
	resp, err := client.Do(req)
	if err != nil {
		return pairJoinResult{}, false
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return pairJoinResult{}, false
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 256*1024))
	if err != nil {
		return pairJoinResult{}, false
	}
	var payload struct {
		Peers       map[string]string `json:"peers"`
		CACertPEM   string            `json:"ca_cert_pem"`
		NodeCertPEM string            `json:"node_cert_pem"`
	}
	if json.Unmarshal(raw, &payload) != nil {
		return pairJoinResult{Peers: map[string]string{}}, true
	}
	if payload.Peers == nil {
		payload.Peers = map[string]string{}
	}
	return pairJoinResult{
		Peers:       payload.Peers,
		CACertPEM:   payload.CACertPEM,
		NodeCertPEM: payload.NodeCertPEM,
	}, true
}
