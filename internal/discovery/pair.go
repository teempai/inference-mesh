package discovery

import (
	"crypto/rand"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/teempai/inference-mesh/internal/policy"
)

const pairTokenPrefix = "meshpair1_"

// PairToken is a short-lived, self-contained cluster pairing token generated
// by `mesh pair` and consumed by `mesh join --token <token>`.
type PairToken struct {
	Version       int    `json:"v"`
	ClusterKey    string `json:"k"`
	ClientKey     string `json:"ck,omitempty"`
	PeerID        string `json:"p"`
	PeerEndpoint  string `json:"e"`
	MeshName      string `json:"m,omitempty"`
	CAFingerprint string `json:"ca_fp,omitempty"`
	TLSEnabled    bool   `json:"tls,omitempty"`
	ExpiresAt     int64  `json:"exp"`
}

func validCAFingerprint(fp string) bool {
	fp = strings.TrimSpace(fp)
	if fp == "" {
		return true
	}
	if len(fp) != 64 {
		return false
	}
	for _, r := range fp {
		if (r < '0' || r > '9') && (r < 'a' || r > 'f') && (r < 'A' || r > 'F') {
			return false
		}
	}
	return true
}

// GenerateClusterKey returns a 32-byte cryptographically random hex secret.
func GenerateClusterKey() (string, error) {
	var buf [32]byte
	if _, err := rand.Read(buf[:]); err != nil {
		return "", err
	}
	return hex.EncodeToString(buf[:]), nil
}

// EncodePairToken validates and encodes a PairToken into a compact copy-paste string.
func EncodePairToken(t PairToken) (string, error) {
	if t.Version == 0 {
		t.Version = 1
	}
	if t.Version != 1 {
		return "", fmt.Errorf("unsupported pair token version %d", t.Version)
	}
	if len(strings.TrimSpace(t.ClusterKey)) < 16 {
		return "", errors.New("cluster key must be at least 16 characters")
	}
	if strings.TrimSpace(t.PeerID) == "" {
		return "", errors.New("peer id is required")
	}
	if err := policy.ValidateEndpoint(t.PeerEndpoint); err != nil {
		return "", fmt.Errorf("peer endpoint rejected: %w", err)
	}
	if t.ExpiresAt <= 0 {
		return "", errors.New("expires_at must be positive")
	}
	if !validCAFingerprint(t.CAFingerprint) {
		return "", errors.New("ca_fp must be a 64-character hex SHA-256 fingerprint")
	}
	t.CAFingerprint = strings.ToLower(strings.TrimSpace(t.CAFingerprint))
	b, err := json.Marshal(t)
	if err != nil {
		return "", err
	}
	return pairTokenPrefix + base64.RawURLEncoding.EncodeToString(b), nil
}

// DecodePairToken decodes and strictly validates a PairToken (expiry + local-only endpoint).
func DecodePairToken(raw string, now time.Time) (PairToken, error) {
	raw = strings.TrimSpace(raw)
	if !strings.HasPrefix(raw, pairTokenPrefix) {
		return PairToken{}, errors.New("invalid pairing token format (expected meshpair1_...)")
	}
	b, err := base64.RawURLEncoding.DecodeString(strings.TrimPrefix(raw, pairTokenPrefix))
	if err != nil {
		return PairToken{}, fmt.Errorf("decode pairing token: %w", err)
	}
	var t PairToken
	if err := json.Unmarshal(b, &t); err != nil {
		return PairToken{}, fmt.Errorf("parse pairing token: %w", err)
	}
	if t.Version != 1 {
		return PairToken{}, fmt.Errorf("unsupported pairing token version %d", t.Version)
	}
	if len(strings.TrimSpace(t.ClusterKey)) < 16 || strings.TrimSpace(t.PeerID) == "" {
		return PairToken{}, errors.New("pairing token missing cluster key or peer id")
	}
	if err := policy.ValidateEndpoint(t.PeerEndpoint); err != nil {
		return PairToken{}, fmt.Errorf("pairing token endpoint rejected: %w", err)
	}
	if !validCAFingerprint(t.CAFingerprint) {
		return PairToken{}, errors.New("pairing token ca_fp must be a 64-character hex SHA-256 fingerprint")
	}
	t.CAFingerprint = strings.ToLower(strings.TrimSpace(t.CAFingerprint))
	if t.ExpiresAt <= 0 || now.Unix() > t.ExpiresAt {
		return PairToken{}, ErrTokenExpired
	}
	return t, nil
}

// ClusterConfig stores persisted 0600 multi-device cluster pairing credentials
// and peer endpoints next to state.json so `mesh up` connects automatically
// without requiring manual environment variables.
type ClusterConfig struct {
	NodeID            string            `json:"node_id,omitempty"`
	ClusterKey        string            `json:"cluster_key,omitempty"`
	ClientKey         string            `json:"client_key,omitempty"`
	AdvertiseEndpoint string            `json:"advertise_endpoint,omitempty"`
	MeshName          string            `json:"mesh_name,omitempty"`
	CAFingerprint     string            `json:"ca_fp,omitempty"`
	TLSEnabled        bool              `json:"tls_enabled,omitempty"`
	Peers             map[string]string `json:"peers,omitempty"`
}

// ClusterConfigPath returns the 0600 cluster pairing config path adjacent to statePath.
func ClusterConfigPath(statePath string) string {
	if strings.TrimSpace(statePath) == "" {
		return "cluster.json"
	}
	return filepath.Join(filepath.Dir(statePath), "cluster.json")
}

// LoadClusterConfig reads ClusterConfig if present (returns empty config if missing).
func LoadClusterConfig(path string) (ClusterConfig, bool, error) {
	var cfg ClusterConfig
	b, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return ClusterConfig{Peers: map[string]string{}}, false, nil
		}
		return cfg, false, err
	}
	if err := json.Unmarshal(b, &cfg); err != nil {
		return cfg, false, fmt.Errorf("parse cluster config: %w", err)
	}
	if cfg.Peers == nil {
		cfg.Peers = map[string]string{}
	}
	for pid, ep := range cfg.Peers {
		if err := policy.ValidateEndpoint(ep); err != nil {
			return ClusterConfig{}, false, fmt.Errorf("cluster config peer %q invalid: %w", pid, err)
		}
	}
	if cfg.AdvertiseEndpoint != "" {
		if err := policy.ValidateEndpoint(cfg.AdvertiseEndpoint); err != nil {
			return ClusterConfig{}, false, fmt.Errorf("cluster config advertise_endpoint invalid: %w", err)
		}
	}
	if !validCAFingerprint(cfg.CAFingerprint) {
		return ClusterConfig{}, false, errors.New("cluster config ca_fp must be a 64-character hex SHA-256 fingerprint")
	}
	cfg.CAFingerprint = strings.ToLower(strings.TrimSpace(cfg.CAFingerprint))
	return cfg, true, nil
}

// SaveClusterConfig atomically writes ClusterConfig with 0600 permissions.
func SaveClusterConfig(path string, cfg ClusterConfig) error {
	if cfg.Peers == nil {
		cfg.Peers = map[string]string{}
	}
	for pid, ep := range cfg.Peers {
		if err := policy.ValidateEndpoint(ep); err != nil {
			return fmt.Errorf("cluster config peer %q invalid: %w", pid, err)
		}
	}
	if cfg.AdvertiseEndpoint != "" {
		if err := policy.ValidateEndpoint(cfg.AdvertiseEndpoint); err != nil {
			return fmt.Errorf("cluster config advertise_endpoint invalid: %w", err)
		}
	}
	if !validCAFingerprint(cfg.CAFingerprint) {
		return errors.New("cluster config ca_fp must be a 64-character hex SHA-256 fingerprint")
	}
	cfg.CAFingerprint = strings.ToLower(strings.TrimSpace(cfg.CAFingerprint))
	dir := filepath.Dir(path)
	if dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o700); err != nil {
			return err
		}
	}
	b, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return err
	}
	b = append(b, '\n')
	f, err := os.CreateTemp(dir, ".cluster-*.tmp")
	if err != nil {
		return err
	}
	tmp := f.Name()
	cleanup := func() {
		_ = f.Close()
		_ = os.Remove(tmp)
	}
	if err := f.Chmod(0o600); err != nil {
		cleanup()
		return err
	}
	if _, err := f.Write(b); err != nil {
		cleanup()
		return err
	}
	if err := f.Sync(); err != nil {
		cleanup()
		return err
	}
	if err := f.Close(); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return nil
}

// DetectBestLocalIP returns the most useful non-loopback local/private/Tailscale
// IPv4 address for advertising this node to other devices on the mesh, falling
// back to 127.0.0.1 if no LAN/mesh interface is found.
func DetectBestLocalIP() string {
	ifaces, err := net.Interfaces()
	if err != nil {
		return "127.0.0.1"
	}
	var tailscaleIP, privateIP string
	for _, iface := range ifaces {
		if iface.Flags&net.FlagUp == 0 || iface.Flags&net.FlagLoopback != 0 {
			continue
		}
		addrs, err := iface.Addrs()
		if err != nil {
			continue
		}
		for _, a := range addrs {
			var ip net.IP
			switch v := a.(type) {
			case *net.IPNet:
				ip = v.IP
			case *net.IPAddr:
				ip = v.IP
			}
			v4 := ip.To4()
			if v4 == nil || !policy.IsLocalIP(v4) || v4.IsLoopback() || v4.IsLinkLocalUnicast() {
				continue
			}
			// Prefer Tailscale/CGNAT (100.64.0.0/10) if present, else RFC1918 LAN IP.
			if v4[0] == 100 && v4[1] >= 64 && v4[1] <= 127 {
				if tailscaleIP == "" {
					tailscaleIP = v4.String()
				}
			} else if v4.IsPrivate() && privateIP == "" {
				privateIP = v4.String()
			}
		}
	}
	if tailscaleIP != "" {
		return tailscaleIP
	}
	if privateIP != "" {
		return privateIP
	}
	return "127.0.0.1"
}
