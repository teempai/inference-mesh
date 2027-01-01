package runtime

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/teempai/inference-mesh/internal/planner"
	"github.com/teempai/inference-mesh/internal/policy"
)

// ShardWorkerRequest is the authenticated control message sent by the cluster
// leader to a peer's /cluster/shard-worker endpoint to launch or stop a
// distributed inference worker (such as llama.cpp rpc-server, exo, or vllm-mlx).
type ShardWorkerRequest struct {
	Action      string   `json:"action"` // start, stop, status
	ModelID     string   `json:"model_id"`
	Runtime     string   `json:"runtime"`  // rpc-server, exo, vllm-mlx, vllm, sglang
	Strategy    string   `json:"strategy"` // pp, tp, ep
	Host        string   `json:"host,omitempty"`
	Port        int      `json:"port,omitempty"`
	Rank        int      `json:"rank,omitempty"`
	WorldSize   int      `json:"world_size,omitempty"`
	TPShards    int      `json:"tp_shards,omitempty"`
	PPStages    int      `json:"pp_stages,omitempty"`
	LayerSplits []int    `json:"layer_splits,omitempty"`
	Peers       []string `json:"peers,omitempty"`
}

// ShardWorkerResponse reports the peer's decision and worker bind address.
type ShardWorkerResponse struct {
	Accepted  bool   `json:"accepted"`
	NodeID    string `json:"node_id,omitempty"`
	ModelID   string `json:"model_id,omitempty"`
	Runtime   string `json:"runtime,omitempty"`
	Address   string `json:"address,omitempty"`
	HostPort  string `json:"host_port,omitempty"`
	PID       int    `json:"pid,omitempty"`
	Reconfig  bool   `json:"reconfigured,omitempty"`
	Error     string `json:"error,omitempty"`
	DryRunCmd string `json:"dry_run_command,omitempty"`
}

// ShardLaunchPlan summarizes the primary and peer shard launch steps for a
// distributed model placement (single, dp, tp, hybrid_dp_tp, ep, or pp).
type ShardLaunchPlan struct {
	ModelID     string             `json:"model_id"`
	NativeModel string             `json:"native_model"`
	Strategy    string             `json:"strategy"`
	Runtime     string             `json:"runtime"`
	PrimaryNode string             `json:"primary_node"`
	PrimarySpec LaunchSpec         `json:"primary_spec"`
	PrimaryCmd  string             `json:"primary_command"`
	PeerWorkers []PeerWorkerAction `json:"peer_workers,omitempty"`
	Executed    bool               `json:"executed"`
	RolledBack  bool               `json:"rolled_back,omitempty"`
}

// PeerWorkerAction records one peer shard worker step.
type PeerWorkerAction struct {
	NodeID       string             `json:"node_id"`
	PeerEndpoint string             `json:"peer_endpoint"`
	Request      ShardWorkerRequest `json:"request"`
	Command      string             `json:"command"`
	HostPort     string             `json:"host_port,omitempty"`
	Tunneled     bool               `json:"tunneled,omitempty"`
	TunnelAddr   string             `json:"tunnel_addr,omitempty"`
	Started      bool               `json:"started,omitempty"`
	Error        string             `json:"error,omitempty"`
}

// HandleShardWorker enforces the receiving node's own safety & privacy
// guardrails before starting or stopping a local shard worker process.
func HandleShardWorker(ctx context.Context, nodeID string, sup *Supervisor, pol *policy.Policy, req ShardWorkerRequest) ShardWorkerResponse {
	resp := ShardWorkerResponse{NodeID: nodeID, ModelID: req.ModelID, Runtime: req.Runtime}
	if sup == nil {
		resp.Error = "supervisor unavailable on peer"
		return resp
	}
	action := strings.ToLower(strings.TrimSpace(req.Action))
	switch action {
	case "status":
		rt := strings.ToLower(strings.TrimSpace(req.Runtime))
		if strings.TrimSpace(req.ModelID) == "" || !policy.IsShardWorkerRuntime(rt) {
			resp.Error = "status requires a valid shard worker runtime and model_id"
			return resp
		}
		if pol != nil {
			auto := pol.EffectiveAutomation()
			if !auto.AutoLaunchEngines {
				resp.Error = ErrAutoLaunchDisabled.Error()
				return resp
			}
			if !auto.AutoReconfigureShards {
				resp.Error = "auto_reconfigure_shards is disabled on this peer"
				return resp
			}
		}
		key := shardWorkerKey(req.ModelID, rt)
		st := sup.Status()
		for _, p := range st.Processes {
			if p.ModelID == key {
				resp.Accepted = true
				resp.Address = p.Address
				resp.PID = p.PID
				return resp
			}
		}
		resp.Accepted = true
		return resp

	case "stop":
		rt := strings.ToLower(strings.TrimSpace(req.Runtime))
		if strings.TrimSpace(req.ModelID) == "" || !policy.IsShardWorkerRuntime(rt) {
			resp.Error = "stop requires a valid shard worker runtime and model_id"
			return resp
		}
		if pol != nil {
			auto := pol.EffectiveAutomation()
			if !auto.AutoLaunchEngines {
				resp.Error = ErrAutoLaunchDisabled.Error()
				return resp
			}
			if !auto.AutoReconfigureShards {
				resp.Error = "auto_reconfigure_shards is disabled on this peer"
				return resp
			}
		}
		key := shardWorkerKey(req.ModelID, rt)
		_ = sup.StopModel(ctx, key)
		resp.Accepted = true
		return resp

	case "start":
		// Every peer retains full local veto power over remote shard launch requests.
		if pol != nil {
			auto := pol.EffectiveAutomation()
			if !auto.AutoLaunchEngines {
				resp.Error = ErrAutoLaunchDisabled.Error()
				return resp
			}
			if !auto.AutoReconfigureShards {
				resp.Error = ErrAutoReconfigureDisabled.Error()
				return resp
			}
		}
		rt := strings.ToLower(strings.TrimSpace(req.Runtime))
		if rt != "rpc-server" && rt != "exo" && rt != "vllm-mlx" && rt != "mlx-lm" && rt != "vllm" && rt != "sglang" {
			resp.Error = fmt.Sprintf("unsupported shard worker runtime %q", req.Runtime)
			return resp
		}
		host := strings.TrimSpace(req.Host)
		if host == "" {
			host = "127.0.0.1"
		}
		allowPrivate := pol != nil && pol.AllowPrivateShardBind(rt)
		validatedHost, berr := policy.ValidateShardBindHost(host, allowPrivate)
		if berr != nil {
			resp.Error = berr.Error()
			return resp
		}
		host = validatedHost
		port := req.Port
		if port <= 0 {
			port = defaultPortForRuntime(rt)
		}
		spec := LaunchSpec{
			ModelID:     shardWorkerKey(req.ModelID, rt),
			Runtime:     rt,
			Strategy:    req.Strategy,
			Host:        host,
			Port:        port,
			TPShards:    req.TPShards,
			PPStages:    req.PPStages,
			LayerSplits: req.LayerSplits,
			EPPeers:     req.Peers,
		}
		bin, args, _, err := BuildLaunchCommand(spec)
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		resp.DryRunCmd = bin + " " + strings.Join(args, " ")
		mp, reconf, err := sup.EnsureModel(ctx, spec)
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		resp.Accepted = true
		resp.Address = mp.Address
		resp.HostPort = net.JoinHostPort(host, strconv.Itoa(port))
		resp.PID = mp.PID
		resp.Reconfig = reconf
		return resp

	default:
		resp.Error = fmt.Sprintf("unknown shard worker action %q", req.Action)
		return resp
	}
}

func shardWorkerKey(modelID, runtimeName string) string {
	if strings.EqualFold(runtimeName, "rpc-server") {
		return "rpc-" + strings.TrimSpace(modelID)
	}
	return strings.TrimSpace(modelID)
}

// ShardCoordinator builds and optionally executes multi-node shard launch
// plans across authenticated local/LAN peers with automatic rollback on error.
type ShardCoordinator struct {
	ClusterKey    string
	PeerEndpoints map[string]string // nodeID -> peer control-plane URL (e.g. https://10.0.0.11:4000)
	HTTP          *http.Client
	// TLSClientConfig optionally enables cluster mTLS on outbound peer calls.
	TLSClientConfig *tls.Config
	// Policy optionally governs whether peer endpoints may advertise a
	// private-LAN/Tailscale shard bind address.
	Policy *policy.Policy
	// DirectRPC disables automatic loopback /cluster/rpc-proxy tunneling for
	// llama.cpp rpc-server workers (default false = secure tunneled loopback).
	DirectRPC bool

	tunnelsMu sync.Mutex
	tunnels   map[string][]*LocalRPCTunnel
}

func (sc *ShardCoordinator) useRPCTunnel(workerRuntime string) bool {
	return sc != nil && !sc.DirectRPC && strings.EqualFold(workerRuntime, "rpc-server") && strings.TrimSpace(sc.ClusterKey) != ""
}

// CloseModelTunnels stops all local loopback RPC forwarders opened for modelID.
func (sc *ShardCoordinator) CloseModelTunnels(modelID string) {
	if sc == nil {
		return
	}
	sc.tunnelsMu.Lock()
	list := sc.tunnels[modelID]
	delete(sc.tunnels, modelID)
	sc.tunnelsMu.Unlock()
	for _, t := range list {
		_ = t.Close()
	}
}

// CloseAllTunnels stops every active local loopback RPC forwarder.
func (sc *ShardCoordinator) CloseAllTunnels() {
	if sc == nil {
		return
	}
	sc.tunnelsMu.Lock()
	all := sc.tunnels
	sc.tunnels = nil
	sc.tunnelsMu.Unlock()
	for _, list := range all {
		for _, t := range list {
			_ = t.Close()
		}
	}
}

// NewShardCoordinator constructs a local-only coordinator.
func NewShardCoordinator(clusterKey string, peers map[string]string) *ShardCoordinator {
	cp := make(map[string]string, len(peers))
	for k, v := range peers {
		cp[k] = v
	}
	return &ShardCoordinator{
		ClusterKey:    clusterKey,
		PeerEndpoints: cp,
		HTTP: &http.Client{
			Timeout: 5 * time.Second,
			Transport: &http.Transport{
				Proxy:       nil,
				DialContext: policy.LocalOnlyDialContext(&net.Dialer{Timeout: 2 * time.Second}),
			},
			CheckRedirect: func(*http.Request, []*http.Request) error {
				return http.ErrUseLastResponse
			},
		},
	}
}

// BuildPlan produces an exact, injection-safe launch plan for placement (for
// dry-run preview or live execution). For heterogeneous `pp` with llama-server,
// non-primary peers run `rpc-server` and the primary runs `llama-server --rpc
// <peers> --tensor-split <splits>`. For `tp`/`ep` islands, peers run the island
// engine (`exo`, `vllm-mlx`, `vllm`, or `sglang`).
func (sc *ShardCoordinator) BuildPlan(pl planner.Placement, nativeModel, chosenRuntime string) (ShardLaunchPlan, error) {
	if pl.Strategy == "" || pl.Strategy == "none" {
		return ShardLaunchPlan{}, errors.New("cannot build shard launch plan for unplaced model")
	}
	rt := strings.ToLower(strings.TrimSpace(chosenRuntime))
	if rt == "" {
		rt = strings.ToLower(strings.TrimSpace(pl.Runtime))
	}
	if rt == "" || rt == "mock" {
		switch pl.Strategy {
		case "pp":
			rt = "llama-server"
		case "ep":
			rt = "exo"
		case "tp", "hybrid_dp_tp":
			rt = "vllm-mlx"
		default:
			rt = "llama-server"
		}
	}
	if nativeModel == "" {
		nativeModel = pl.ModelID
	}

	var splits []int
	for _, st := range pl.LayerSplits {
		splits = append(splits, st.Layers)
	}

	out := ShardLaunchPlan{
		ModelID:     pl.ModelID,
		NativeModel: nativeModel,
		Strategy:    pl.Strategy,
		Runtime:     rt,
		PrimaryNode: pl.PrimaryNode,
	}

	var rpcPeers []string
	var islandPeers []string
	workerRuntime := rt
	if pl.Strategy == "pp" && rt == "llama-server" {
		workerRuntime = "rpc-server"
	}

	for idx, nid := range pl.Nodes {
		if nid == pl.PrimaryNode {
			continue
		}
		ep := sc.PeerEndpoints[nid]
		tunneled := sc.useRPCTunnel(workerRuntime)
		host := "127.0.0.1"
		if !tunneled {
			if u, err := url.Parse(ep); err == nil && u.Hostname() != "" {
				host = u.Hostname()
			}
			allowPrivate := sc.Policy != nil && sc.Policy.AllowPrivateShardBind(workerRuntime)
			validatedHost, herr := policy.ValidateShardBindHostLiteral(host, allowPrivate)
			if herr != nil {
				return ShardLaunchPlan{}, fmt.Errorf("peer %s shard bind rejected: %w", nid, herr)
			}
			host = validatedHost
		}
		wPort := defaultPortForRuntime(workerRuntime)
		if workerRuntime == "rpc-server" {
			wPort = 50052 + idx
		}
		wReq := ShardWorkerRequest{
			Action:      "start",
			ModelID:     nativeModel,
			Runtime:     workerRuntime,
			Strategy:    pl.Strategy,
			Host:        host,
			Port:        wPort,
			Rank:        idx,
			WorldSize:   len(pl.Nodes),
			TPShards:    pl.TPShards,
			PPStages:    len(pl.LayerSplits),
			LayerSplits: splits,
		}
		spec := LaunchSpec{
			ModelID:     shardWorkerKey(nativeModel, workerRuntime),
			Runtime:     workerRuntime,
			Strategy:    pl.Strategy,
			Host:        host,
			Port:        wPort,
			TPShards:    pl.TPShards,
			PPStages:    len(pl.LayerSplits),
			LayerSplits: splits,
		}
		bin, args, _, err := BuildLaunchCommand(spec)
		if err != nil {
			return ShardLaunchPlan{}, fmt.Errorf("peer %s launch spec invalid: %w", nid, err)
		}
		hp := net.JoinHostPort(host, strconv.Itoa(wPort))
		if workerRuntime == "rpc-server" {
			rpcPeers = append(rpcPeers, hp)
		} else {
			islandPeers = append(islandPeers, hp)
		}
		out.PeerWorkers = append(out.PeerWorkers, PeerWorkerAction{
			NodeID:       nid,
			PeerEndpoint: ep,
			Request:      wReq,
			Command:      bin + " " + strings.Join(args, " "),
			HostPort:     hp,
			Tunneled:     tunneled,
		})
	}

	primarySpec := LaunchSpec{
		ModelID:     nativeModel,
		Runtime:     rt,
		Strategy:    pl.Strategy,
		Host:        "127.0.0.1",
		Port:        defaultPortForRuntime(rt),
		TPShards:    pl.TPShards,
		PPStages:    len(pl.LayerSplits),
		LayerSplits: splits,
		RPCPeers:    rpcPeers,
		EPPeers:     islandPeers,
	}
	bin, args, _, err := BuildLaunchCommand(primarySpec)
	if err != nil {
		return ShardLaunchPlan{}, fmt.Errorf("primary launch spec invalid: %w", err)
	}
	out.PrimarySpec = primarySpec
	out.PrimaryCmd = bin + " " + strings.Join(args, " ")
	return out, nil
}

// Execute starts peer shard workers via POST /cluster/shard-worker and then
// starts the primary engine via localSup. If any peer rejects or fails, every
// previously started peer worker is cleanly stopped (automatic rollback).
func (sc *ShardCoordinator) Execute(ctx context.Context, plan ShardLaunchPlan, localSup *Supervisor) (ShardLaunchPlan, error) {
	startedIdx := make([]int, 0, len(plan.PeerWorkers))
	var openedTunnels []*LocalRPCTunnel
	rollback := func() {
		for _, tun := range openedTunnels {
			_ = tun.Close()
		}
		openedTunnels = nil
		for _, idx := range startedIdx {
			pw := plan.PeerWorkers[idx]
			stopReq := pw.Request
			stopReq.Action = "stop"
			_, _ = sc.sendWorkerRPC(ctx, pw.PeerEndpoint, stopReq)
			plan.PeerWorkers[idx].Started = false
		}
		if len(startedIdx) > 0 {
			plan.RolledBack = true
		}
	}

	var resolvedRPCPeers []string
	for i := range plan.PeerWorkers {
		pw := &plan.PeerWorkers[i]
		if pw.PeerEndpoint == "" {
			pw.Error = "missing peer endpoint"
			rollback()
			return plan, fmt.Errorf("peer %s has no control-plane endpoint configured", pw.NodeID)
		}
		resp, err := sc.sendWorkerRPC(ctx, pw.PeerEndpoint, pw.Request)
		if err != nil {
			pw.Error = err.Error()
			rollback()
			return plan, fmt.Errorf("start shard worker on peer %s: %w", pw.NodeID, err)
		}
		if !resp.Accepted {
			pw.Error = resp.Error
			rollback()
			return plan, fmt.Errorf("peer %s rejected shard worker: %s", pw.NodeID, resp.Error)
		}
		pw.Started = true
		if resp.HostPort != "" {
			pw.HostPort = resp.HostPort
		}
		startedIdx = append(startedIdx, i)

		if strings.EqualFold(pw.Request.Runtime, "rpc-server") {
			if pw.Tunneled {
				proxyEP := pw.PeerEndpoint
				if sc.TLSClientConfig != nil && len(proxyEP) >= 7 && strings.EqualFold(proxyEP[:7], "http://") {
					proxyEP = "https://" + proxyEP[7:]
				}
				dialer := &RPCProxyDialer{
					ProxyEndpoint:   proxyEP,
					ClusterKey:      sc.ClusterKey,
					TLSClientConfig: sc.TLSClientConfig,
				}
				targetPort := pw.Request.Port
				if _, pStr, perr := net.SplitHostPort(pw.HostPort); perr == nil {
					if parsed, convErr := strconv.Atoi(pStr); convErr == nil && parsed >= 1024 && parsed <= 65535 {
						targetPort = parsed
					}
				}
				if targetPort < 1024 || targetPort > 65535 {
					targetPort = defaultPortForRuntime(pw.Request.Runtime)
				}
				tun, terr := StartLocalRPCTunnel(ctx, dialer, targetPort)
				if terr != nil {
					pw.Error = terr.Error()
					rollback()
					return plan, fmt.Errorf("open local rpc tunnel to peer %s: %w", pw.NodeID, terr)
				}
				openedTunnels = append(openedTunnels, tun)
				pw.TunnelAddr = tun.Addr()
				resolvedRPCPeers = append(resolvedRPCPeers, tun.Addr())
			} else {
				resolvedRPCPeers = append(resolvedRPCPeers, pw.HostPort)
			}
		}
	}
	if len(resolvedRPCPeers) > 0 {
		plan.PrimarySpec.RPCPeers = resolvedRPCPeers
		if bin, args, _, berr := BuildLaunchCommand(plan.PrimarySpec); berr == nil {
			plan.PrimaryCmd = bin + " " + strings.Join(args, " ")
		}
	}

	if localSup != nil {
		if _, _, err := localSup.EnsureModel(ctx, plan.PrimarySpec); err != nil {
			rollback()
			return plan, fmt.Errorf("start primary engine %s: %w", plan.PrimarySpec.Runtime, err)
		}
	}
	if len(openedTunnels) > 0 {
		sc.CloseModelTunnels(plan.ModelID)
		sc.tunnelsMu.Lock()
		if sc.tunnels == nil {
			sc.tunnels = map[string][]*LocalRPCTunnel{}
		}
		sc.tunnels[plan.ModelID] = openedTunnels
		sc.tunnelsMu.Unlock()
	}
	plan.Executed = true
	return plan, nil
}

// ExecuteShardPlan is the reconciler-facing entry point for executing a shard
// launch plan with automatic peer rollback on failure.
func (sc *ShardCoordinator) ExecuteShardPlan(ctx context.Context, plan ShardLaunchPlan, localSup *Supervisor) (ShardLaunchPlan, error) {
	return sc.Execute(ctx, plan, localSup)
}

// StopPeerWorker asks a peer to stop a previously launched shard worker so
// orphaned workers are cleaned up after re-sharding or node loss.
func (sc *ShardCoordinator) StopPeerWorker(ctx context.Context, peerEndpoint, modelID, runtimeName string) error {
	sc.CloseModelTunnels(modelID)
	req := ShardWorkerRequest{Action: "stop", ModelID: modelID, Runtime: runtimeName}
	resp, err := sc.sendWorkerRPC(ctx, peerEndpoint, req)
	if err != nil {
		return err
	}
	if !resp.Accepted && resp.Error != "" {
		return errors.New(resp.Error)
	}
	return nil
}

func (sc *ShardCoordinator) sendWorkerRPC(ctx context.Context, peerEndpoint string, req ShardWorkerRequest) (ShardWorkerResponse, error) {
	if err := policy.ValidateEndpoint(peerEndpoint); err != nil {
		return ShardWorkerResponse{}, err
	}
	if strings.TrimSpace(sc.ClusterKey) == "" {
		return ShardWorkerResponse{}, errors.New("cluster key is required for /cluster/shard-worker")
	}
	body, err := json.Marshal(req)
	if err != nil {
		return ShardWorkerResponse{}, err
	}
	endpoint := strings.TrimRight(strings.TrimSpace(peerEndpoint), "/")
	client := sc.HTTP
	if sc.TLSClientConfig != nil {
		if len(endpoint) >= 7 && strings.EqualFold(endpoint[:7], "http://") {
			endpoint = "https://" + endpoint[7:]
		}
		tr := &http.Transport{
			Proxy:           nil,
			DialContext:     policy.LocalOnlyDialContext(&net.Dialer{Timeout: 2 * time.Second}),
			TLSClientConfig: sc.TLSClientConfig.Clone(),
		}
		client = &http.Client{
			Timeout: 5 * time.Second, Transport: tr,
			CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
		}
	}
	if client == nil {
		return ShardWorkerResponse{}, errors.New("shard coordinator HTTP client unavailable")
	}
	hreq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint+"/cluster/shard-worker", bytes.NewReader(body))
	if err != nil {
		return ShardWorkerResponse{}, err
	}
	hreq.Header.Set("Content-Type", "application/json")
	hreq.Header.Set("X-Cluster-Key", sc.ClusterKey)
	resp, err := client.Do(hreq)
	if err != nil {
		return ShardWorkerResponse{}, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 256*1024))
	if err != nil {
		return ShardWorkerResponse{}, err
	}
	var out ShardWorkerResponse
	if err := json.Unmarshal(raw, &out); err != nil {
		return ShardWorkerResponse{}, fmt.Errorf("peer HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	if resp.StatusCode != http.StatusOK && out.Error == "" {
		out.Error = fmt.Sprintf("HTTP %d", resp.StatusCode)
	}
	return out, nil
}
