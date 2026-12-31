package cluster

import (
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/hex"
	"encoding/pem"
	"errors"
	"fmt"
	"math/big"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/teempai/inference-mesh/internal/policy"
)

const (
	clusterCAFile       = "ca.crt"
	clusterCAKeyFile    = "ca.key"
	clusterNodeCertFile = "node.crt"
	clusterNodeKeyFile  = "node.key"
)

// ClusterTLS holds an auto-bootstrapped local cluster certificate authority and
// the local node's mTLS identity (certificate + key) signed by that CA. All
// private key material is persisted with 0600 permissions under a 0700 state
// directory and never leaves the local node.
type ClusterTLS struct {
	Dir           string
	NodeID        string
	CACert        *x509.Certificate
	CAKey         *ecdsa.PrivateKey
	CAPEM         []byte
	CAFingerprint string
	NodeCert      tls.Certificate
	RootPool      *x509.CertPool
	CreatedAt     time.Time
}

// ClusterTLSFingerprint returns the SHA-256 hex fingerprint of a DER cert.
func ClusterTLSFingerprint(cert *x509.Certificate) string {
	if cert == nil {
		return ""
	}
	sum := sha256.Sum256(cert.Raw)
	return hex.EncodeToString(sum[:])
}

// ClusterTLSDir returns the canonical per-state mTLS directory adjacent to a
// daemon state file (e.g. <state-dir>/tls).
func ClusterTLSDir(statePath string) string {
	dir := filepath.Dir(statePath)
	if dir == "" || dir == "." {
		return "tls"
	}
	return filepath.Join(dir, "tls")
}

func writePEM0600(path string, typ string, der []byte) error {
	blob := pem.EncodeToMemory(&pem.Block{Type: typ, Bytes: der})
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o600)
	if err != nil {
		return err
	}
	if err := f.Chmod(0o600); err != nil {
		_ = f.Close()
		return err
	}
	if _, err := f.Write(blob); err != nil {
		_ = f.Close()
		return err
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}

func ensureDir0700(dir string) error {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	// Best-effort tighten an existing directory created with looser perms.
	_ = os.Chmod(dir, 0o700)
	return nil
}

// EnsureClusterTLS auto-bootstraps a cluster CA (ECDSA P-256) and per-node
// mTLS certificate on first use, then reloads and validates them on subsequent
// calls. Existing credentials are never silently overwritten when corrupt or
// mismatched: fail-closed errors are returned instead.
func EnsureClusterTLS(dir, nodeID string) (*ClusterTLS, error) {
	if strings.TrimSpace(dir) == "" {
		return nil, errors.New("cluster tls dir is required")
	}
	if strings.TrimSpace(nodeID) == "" {
		nodeID = "node"
	}
	if err := ensureDir0700(dir); err != nil {
		return nil, fmt.Errorf("create cluster tls dir: %w", err)
	}
	caCertPath := filepath.Join(dir, clusterCAFile)
	caKeyPath := filepath.Join(dir, clusterCAKeyFile)
	nodeCertPath := filepath.Join(dir, clusterNodeCertFile)
	nodeKeyPath := filepath.Join(dir, clusterNodeKeyFile)

	var (
		caCert *x509.Certificate
		caKey  *ecdsa.PrivateKey
		caPEM  []byte
		caNew  bool
	)
	if b, err := os.ReadFile(caCertPath); err == nil {
		block, _ := pem.Decode(b)
		if block == nil || block.Type != "CERTIFICATE" {
			return nil, fmt.Errorf("cluster CA cert %s is not valid PEM", caCertPath)
		}
		caCert, err = x509.ParseCertificate(block.Bytes)
		if err != nil {
			return nil, fmt.Errorf("parse cluster CA cert: %w", err)
		}
		keyBlob, kerr := os.ReadFile(caKeyPath)
		if kerr != nil && !os.IsNotExist(kerr) {
			return nil, fmt.Errorf("read cluster CA key: %w", kerr)
		}
		if kerr == nil {
			kb, _ := pem.Decode(keyBlob)
			if kb == nil || kb.Type != "EC PRIVATE KEY" {
				return nil, fmt.Errorf("cluster CA key %s is not valid PEM", caKeyPath)
			}
			caKey, err = x509.ParseECPrivateKey(kb.Bytes)
			if err != nil {
				return nil, fmt.Errorf("parse cluster CA key: %w", err)
			}
		}
		if !caCert.IsCA {
			return nil, errors.New("cluster CA certificate is not a CA")
		}
		caPEM = pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: caCert.Raw})
	} else if os.IsNotExist(err) {
		caNew = true
		var cerr error
		caCert, caKey, caPEM, cerr = generateClusterCA(nodeID)
		if cerr != nil {
			return nil, cerr
		}
		keyDER, cerr := x509.MarshalECPrivateKey(caKey)
		if cerr != nil {
			return nil, cerr
		}
		if cerr := writePEM0600(caKeyPath, "EC PRIVATE KEY", keyDER); cerr != nil {
			return nil, fmt.Errorf("write cluster CA key: %w", cerr)
		}
		if cerr := writePEM0600(caCertPath, "CERTIFICATE", caCert.Raw); cerr != nil {
			return nil, fmt.Errorf("write cluster CA cert: %w", cerr)
		}
	} else {
		return nil, fmt.Errorf("read cluster CA cert: %w", err)
	}

	var nodeCert tls.Certificate
	regenNode := caNew
	if !regenNode {
		if cb, err := tls.LoadX509KeyPair(nodeCertPath, nodeKeyPath); err == nil {
			if len(cb.Certificate) > 0 {
				leaf, perr := x509.ParseCertificate(cb.Certificate[0])
				if perr == nil && leaf.CheckSignatureFrom(caCert) == nil && leaf.VerifyHostname("127.0.0.1") == nil {
					return finishClusterTLS(dir, nodeID, caCert, caKey, caPEM, cb)
				}
			}
		}
		// Missing, invalid, unsigned-by-this-CA, or lacking loopback SAN: regenerate.
		regenNode = true
	}
	if regenNode {
		if caKey == nil {
			return nil, errors.New("joined peer is missing valid node.crt/node.key for cluster CA (re-run `mesh join --token`)")
		}
		cb, err := generateNodeCert(caCert, caKey, nodeID)
		if err != nil {
			return nil, err
		}
		leaf, err := x509.ParseCertificate(cb.Certificate[0])
		if err != nil {
			return nil, err
		}
		keyDER, err := x509.MarshalECPrivateKey(cb.PrivateKey.(*ecdsa.PrivateKey))
		if err != nil {
			return nil, err
		}
		if err := writePEM0600(nodeKeyPath, "EC PRIVATE KEY", keyDER); err != nil {
			return nil, fmt.Errorf("write node key: %w", err)
		}
		if err := writePEM0600(nodeCertPath, "CERTIFICATE", leaf.Raw); err != nil {
			return nil, fmt.Errorf("write node cert: %w", err)
		}
		nodeCert = cb
	}
	return finishClusterTLS(dir, nodeID, caCert, caKey, caPEM, nodeCert)
}

func finishClusterTLS(dir, nodeID string, caCert *x509.Certificate, caKey *ecdsa.PrivateKey, caPEM []byte, nodeCert tls.Certificate) (*ClusterTLS, error) {
	pool := x509.NewCertPool()
	if !pool.AppendCertsFromPEM(caPEM) {
		return nil, errors.New("failed to build cluster CA pool")
	}
	// Ensure the server/client chain always includes the cluster CA cert after
	// reloading from disk so pinned ca_fp bootstrap verification works across restarts.
	if caCert != nil && len(nodeCert.Certificate) == 1 {
		nodeCert.Certificate = append(nodeCert.Certificate, caCert.Raw)
	}
	return &ClusterTLS{
		Dir:           dir,
		NodeID:        nodeID,
		CACert:        caCert,
		CAKey:         caKey,
		CAPEM:         caPEM,
		CAFingerprint: ClusterTLSFingerprint(caCert),
		NodeCert:      nodeCert,
		RootPool:      pool,
		CreatedAt:     time.Now().UTC(),
	}, nil
}

func generateClusterCA(nodeID string) (*x509.Certificate, *ecdsa.PrivateKey, []byte, error) {
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		return nil, nil, nil, err
	}
	serial, err := randomSerial()
	if err != nil {
		return nil, nil, nil, err
	}
	now := time.Now().UTC()
	cn := "inference-mesh-cluster-ca"
	tmpl := &x509.Certificate{
		SerialNumber:          serial,
		Subject:               pkix.Name{CommonName: cn, Organization: []string{"inference-mesh"}},
		NotBefore:             now.Add(-5 * time.Minute),
		NotAfter:              now.AddDate(10, 0, 0),
		KeyUsage:              x509.KeyUsageCertSign | x509.KeyUsageCRLSign | x509.KeyUsageDigitalSignature,
		BasicConstraintsValid: true,
		IsCA:                  true,
		MaxPathLen:            0,
		MaxPathLenZero:        true,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	if err != nil {
		return nil, nil, nil, err
	}
	cert, err := x509.ParseCertificate(der)
	if err != nil {
		return nil, nil, nil, err
	}
	pemBytes := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})
	return cert, key, pemBytes, nil
}

func randomSerial() (*big.Int, error) {
	limit := new(big.Int).Lsh(big.NewInt(1), 128)
	serial, err := rand.Int(rand.Reader, limit)
	if err != nil {
		return nil, err
	}
	if serial.Sign() == 0 {
		serial = big.NewInt(1)
	}
	return serial, nil
}

func localCertDNSNames(nodeID string) []string {
	names := []string{"localhost", "mesh.local"}
	if nodeID = strings.TrimSpace(nodeID); nodeID != "" && nodeID != "localhost" {
		names = append(names, nodeID)
	}
	return names
}

func localCertIPs() []net.IP {
	ips := []net.IP{net.ParseIP("127.0.0.1"), net.ParseIP("::1")}
	seen := map[string]bool{"127.0.0.1": true, "::1": true}
	if ifaces, err := net.Interfaces(); err == nil {
		for _, iface := range ifaces {
			addrs, aerr := iface.Addrs()
			if aerr != nil {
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
				if ip == nil || !policy.IsLocalIP(ip) || seen[ip.String()] {
					continue
				}
				seen[ip.String()] = true
				ips = append(ips, ip)
			}
		}
	}
	return ips
}

func generateNodeCert(caCert *x509.Certificate, caKey *ecdsa.PrivateKey, nodeID string) (tls.Certificate, error) {
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		return tls.Certificate{}, err
	}
	serial, err := randomSerial()
	if err != nil {
		return tls.Certificate{}, err
	}
	now := time.Now().UTC()
	tmpl := &x509.Certificate{
		SerialNumber: serial,
		Subject: pkix.Name{
			CommonName:   nodeID,
			Organization: []string{"inference-mesh"},
		},
		DNSNames:    localCertDNSNames(nodeID),
		IPAddresses: localCertIPs(),
		NotBefore:   now.Add(-5 * time.Minute),
		NotAfter:    now.AddDate(2, 0, 0),
		KeyUsage:    x509.KeyUsageDigitalSignature | x509.KeyUsageKeyEncipherment,
		ExtKeyUsage: []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth, x509.ExtKeyUsageClientAuth},
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, caCert, &key.PublicKey, caKey)
	if err != nil {
		return tls.Certificate{}, err
	}
	leaf, err := x509.ParseCertificate(der)
	if err != nil {
		return tls.Certificate{}, err
	}
	return tls.Certificate{
		Certificate: [][]byte{leaf.Raw, caCert.Raw},
		PrivateKey:  key,
		Leaf:        leaf,
	}, nil
}

// ServerTLSConfig builds a fail-closed server config that requires and
// verifies a client certificate signed by this cluster CA (mutual TLS).
func (c *ClusterTLS) ServerTLSConfig() *tls.Config {
	if c == nil {
		return nil
	}
	return &tls.Config{
		MinVersion:   tls.VersionTLS12,
		Certificates: []tls.Certificate{c.NodeCert},
		ClientAuth:   tls.RequireAndVerifyClientCert,
		ClientCAs:    c.RootPool,
		// Defense in depth: verify the presented client chain again and
		// require the leaf to carry the clientAuth EKU.
		VerifyConnection: func(state tls.ConnectionState) error {
			if len(state.PeerCertificates) == 0 {
				return errors.New("cluster mTLS: missing peer certificate")
			}
			leaf := state.PeerCertificates[0]
			if _, err := leaf.Verify(x509.VerifyOptions{
				Roots:     c.RootPool,
				KeyUsages: []x509.ExtKeyUsage{x509.ExtKeyUsageClientAuth},
			}); err != nil {
				return fmt.Errorf("cluster mTLS: client certificate rejected: %w", err)
			}
			return nil
		},
	}
}

// ClientTLSConfig builds a client config that pins the cluster CA via
// RootCAs and, when expectedCAFingerprint is non-empty, rejects servers whose
// verified chain does not terminate at that exact CA fingerprint (pair token
// ca_fp binding).
func (c *ClusterTLS) ClientTLSConfig(serverName, expectedCAFingerprint string) *tls.Config {
	if c == nil {
		return nil
	}
	expected := strings.ToLower(strings.TrimSpace(expectedCAFingerprint))
	cfg := &tls.Config{
		MinVersion:   tls.VersionTLS12,
		Certificates: []tls.Certificate{c.NodeCert},
		RootCAs:      c.RootPool,
		ServerName:   serverName,
	}
	if expected != "" {
		cfg.VerifyConnection = func(state tls.ConnectionState) error {
			if len(state.VerifiedChains) == 0 || len(state.VerifiedChains[0]) == 0 {
				return errors.New("cluster mTLS: peer chain not verified")
			}
			chain := state.VerifiedChains[0]
			root := chain[len(chain)-1]
			got := ClusterTLSFingerprint(root)
			if got != expected {
				return fmt.Errorf("cluster mTLS: CA fingerprint mismatch (got %s, want %s)", got, expected)
			}
			return nil
		}
	}
	return cfg
}

// ClientTLSConfigForURL derives the TLS server name from endpoint and pins the
// cluster CA fingerprint. Endpoints are local-only; hostnames fall back to
// standard TLS name verification.
func (c *ClusterTLS) ClientTLSConfigForURL(endpoint, expectedCAFingerprint string) *tls.Config {
	serverName := ""
	if host, _, err := net.SplitHostPort(strings.TrimPrefix(strings.TrimPrefix(endpoint, "https://"), "http://")); err == nil {
		serverName = host
	}
	return c.ClientTLSConfig(serverName, expectedCAFingerprint)
}

// VerifyPeerCertificateFingerprint performs explicit extra verification of a
// peer's presented certificate chain against the cluster CA and optional
// fingerprint pin. It never trusts a peer cert not signed by the CA.
func (c *ClusterTLS) VerifyPeerCertificateFingerprint(rawCerts [][]byte, expectedCAFingerprint string) error {
	if c == nil || c.RootPool == nil {
		return errors.New("cluster mTLS: CA not configured")
	}
	if len(rawCerts) == 0 {
		return errors.New("cluster mTLS: no peer certificate presented")
	}
	leaf, err := x509.ParseCertificate(rawCerts[0])
	if err != nil {
		return fmt.Errorf("cluster mTLS: parse peer certificate: %w", err)
	}
	inter := x509.NewCertPool()
	for _, raw := range rawCerts[1:] {
		if cert, perr := x509.ParseCertificate(raw); perr == nil {
			inter.AddCert(cert)
		}
	}
	chains, err := leaf.Verify(x509.VerifyOptions{
		Roots:         c.RootPool,
		Intermediates: inter,
		KeyUsages:     []x509.ExtKeyUsage{x509.ExtKeyUsageAny},
	})
	if err != nil {
		return fmt.Errorf("cluster mTLS: peer certificate verify failed: %w", err)
	}
	if strings.TrimSpace(expectedCAFingerprint) != "" {
		want := strings.ToLower(strings.TrimSpace(expectedCAFingerprint))
		for _, chain := range chains {
			if len(chain) > 0 && ClusterTLSFingerprint(chain[len(chain)-1]) == want {
				return nil
			}
		}
		return errors.New("cluster mTLS: peer chain CA fingerprint mismatch")
	}
	return nil
}

// ServerTLSConfigForGateway builds a TLS config for the unified daemon
// listener: browsers and OpenAI clients on /ui and /v1/* may connect over
// HTTPS without a client certificate, while any presented client certificate
// is verified against the cluster CA (enforced fail-closed on /cluster/*).
func (c *ClusterTLS) ServerTLSConfigForGateway() *tls.Config {
	if c == nil {
		return nil
	}
	return &tls.Config{
		MinVersion:   tls.VersionTLS12,
		Certificates: []tls.Certificate{c.NodeCert},
		ClientAuth:   tls.VerifyClientCertIfGiven,
		ClientCAs:    c.RootPool,
	}
}

// GenerateNodeCSR generates a fresh local ECDSA P-256 private key and PKCS#10
// CSR for zero-touch multi-host mTLS enrollment via /cluster/pair-join. The
// private key never leaves the joining node.
func GenerateNodeCSR(nodeID string) (csrPEM, keyPEM []byte, err error) {
	if strings.TrimSpace(nodeID) == "" {
		nodeID = "node"
	}
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		return nil, nil, err
	}
	tmpl := &x509.CertificateRequest{
		Subject: pkix.Name{
			CommonName:   nodeID,
			Organization: []string{"inference-mesh"},
		},
		DNSNames:    localCertDNSNames(nodeID),
		IPAddresses: localCertIPs(),
	}
	csrDER, err := x509.CreateCertificateRequest(rand.Reader, tmpl, key)
	if err != nil {
		return nil, nil, err
	}
	keyDER, err := x509.MarshalECPrivateKey(key)
	if err != nil {
		return nil, nil, err
	}
	csrPEM = pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE REQUEST", Bytes: csrDER})
	keyPEM = pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: keyDER})
	return csrPEM, keyPEM, nil
}

// SignPeerCSR validates a joining peer's PKCS#10 CSR and signs a 2-year leaf
// certificate with this cluster CA. Non-local IP SANs in the CSR are rejected
// fail-closed so a peer cannot mint certs for public internet addresses.
func (c *ClusterTLS) SignPeerCSR(csrPEM []byte, peerNodeID string, extraIPs []net.IP) ([]byte, error) {
	if c == nil || c.CACert == nil || c.CAKey == nil {
		return nil, errors.New("cluster CA signing key unavailable on this node")
	}
	blk, _ := pem.Decode(csrPEM)
	if blk == nil || blk.Type != "CERTIFICATE REQUEST" {
		return nil, errors.New("invalid PEM certificate signing request")
	}
	csr, err := x509.ParseCertificateRequest(blk.Bytes)
	if err != nil {
		return nil, fmt.Errorf("parse CSR: %w", err)
	}
	if err := csr.CheckSignature(); err != nil {
		return nil, fmt.Errorf("invalid CSR signature: %w", err)
	}
	if cn := strings.TrimSpace(csr.Subject.CommonName); cn != "" && peerNodeID != "" && cn != peerNodeID {
		return nil, fmt.Errorf("CSR CommonName %q does not match peer node ID %q", cn, peerNodeID)
	}
	ips := []net.IP{net.ParseIP("127.0.0.1"), net.ParseIP("::1")}
	seen := map[string]bool{"127.0.0.1": true, "::1": true}
	for _, ip := range append(append([]net.IP(nil), csr.IPAddresses...), extraIPs...) {
		if ip == nil {
			continue
		}
		if !policy.IsLocalIP(ip) {
			return nil, fmt.Errorf("CSR contains non-local IP SAN %q", ip.String())
		}
		if !seen[ip.String()] {
			seen[ip.String()] = true
			ips = append(ips, ip)
		}
	}
	if strings.TrimSpace(peerNodeID) == "" {
		peerNodeID = strings.TrimSpace(csr.Subject.CommonName)
	}
	if peerNodeID == "" {
		peerNodeID = "peer"
	}
	serial, err := randomSerial()
	if err != nil {
		return nil, err
	}
	now := time.Now().UTC()
	tmpl := &x509.Certificate{
		SerialNumber: serial,
		Subject: pkix.Name{
			CommonName:   peerNodeID,
			Organization: []string{"inference-mesh"},
		},
		DNSNames:    localCertDNSNames(peerNodeID),
		IPAddresses: ips,
		NotBefore:   now.Add(-5 * time.Minute),
		NotAfter:    now.AddDate(2, 0, 0),
		KeyUsage:    x509.KeyUsageDigitalSignature | x509.KeyUsageKeyEncipherment,
		ExtKeyUsage: []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth, x509.ExtKeyUsageClientAuth},
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, c.CACert, csr.PublicKey, c.CAKey)
	if err != nil {
		return nil, err
	}
	return pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}), nil
}

// SaveJoinedClusterTLS verifies a peer-signed leaf certificate and cluster CA
// against the pinned ca_fp from the pairing token and persists them with 0600
// permissions (never requiring ca.key on joined peers).
func SaveJoinedClusterTLS(dir, nodeID, expectedCAFingerprint string, caPEM, nodeCertPEM, nodeKeyPEM []byte) (*ClusterTLS, error) {
	if strings.TrimSpace(dir) == "" {
		return nil, errors.New("cluster tls dir is required")
	}
	caBlk, _ := pem.Decode(caPEM)
	if caBlk == nil || caBlk.Type != "CERTIFICATE" {
		return nil, errors.New("invalid cluster CA PEM")
	}
	caCert, err := x509.ParseCertificate(caBlk.Bytes)
	if err != nil || !caCert.IsCA {
		return nil, errors.New("invalid cluster CA certificate")
	}
	want := strings.ToLower(strings.TrimSpace(expectedCAFingerprint))
	if want != "" && ClusterTLSFingerprint(caCert) != want {
		return nil, fmt.Errorf("cluster CA fingerprint mismatch (got %s, want %s)", ClusterTLSFingerprint(caCert), want)
	}
	certPair, err := tls.X509KeyPair(nodeCertPEM, nodeKeyPEM)
	if err != nil || len(certPair.Certificate) == 0 {
		return nil, fmt.Errorf("invalid signed node cert/key pair: %w", err)
	}
	leaf, err := x509.ParseCertificate(certPair.Certificate[0])
	if err != nil {
		return nil, err
	}
	if err := leaf.CheckSignatureFrom(caCert); err != nil {
		return nil, fmt.Errorf("signed node cert not issued by cluster CA: %w", err)
	}
	if err := ensureDir0700(dir); err != nil {
		return nil, err
	}
	// Remove any stale local ca.key so joined peers remain leaf-only.
	_ = os.Remove(filepath.Join(dir, clusterCAKeyFile))
	if err := writePEM0600(filepath.Join(dir, clusterCAFile), "CERTIFICATE", caCert.Raw); err != nil {
		return nil, err
	}
	keyBlk, _ := pem.Decode(nodeKeyPEM)
	if keyBlk == nil {
		return nil, errors.New("invalid node key PEM")
	}
	if err := writePEM0600(filepath.Join(dir, clusterNodeKeyFile), keyBlk.Type, keyBlk.Bytes); err != nil {
		return nil, err
	}
	if err := writePEM0600(filepath.Join(dir, clusterNodeCertFile), "CERTIFICATE", leaf.Raw); err != nil {
		return nil, err
	}
	certPair.Leaf = leaf
	return finishClusterTLS(dir, nodeID, caCert, nil, caPEM, certPair)
}

// BootstrapClientTLSConfig returns a fail-closed TLS client config for the
// initial /cluster/pair-join CSR enrollment before the joining node possesses
// ca.crt. It pins the server chain strictly to expectedCAFingerprint.
func BootstrapClientTLSConfig(serverName, expectedCAFingerprint string) *tls.Config {
	want := strings.ToLower(strings.TrimSpace(expectedCAFingerprint))
	return &tls.Config{
		MinVersion:         tls.VersionTLS12,
		InsecureSkipVerify: true, // verified explicitly in VerifyPeerCertificate against pinned ca_fp
		ServerName:         serverName,
		VerifyPeerCertificate: func(rawCerts [][]byte, _ [][]*x509.Certificate) error {
			if want == "" {
				return errors.New("cluster mTLS bootstrap requires pinned ca_fp")
			}
			if len(rawCerts) == 0 {
				return errors.New("cluster mTLS bootstrap: server presented no certificate")
			}
			leaf, err := x509.ParseCertificate(rawCerts[0])
			if err != nil {
				return fmt.Errorf("cluster mTLS bootstrap: parse leaf: %w", err)
			}
			roots := x509.NewCertPool()
			inter := x509.NewCertPool()
			matchedCA := false
			for _, raw := range rawCerts {
				c, perr := x509.ParseCertificate(raw)
				if perr != nil {
					continue
				}
				if c.IsCA && ClusterTLSFingerprint(c) == want {
					roots.AddCert(c)
					matchedCA = true
				} else if c.IsCA {
					inter.AddCert(c)
				}
			}
			if !matchedCA {
				return errors.New("cluster mTLS bootstrap: server chain does not include pinned cluster CA fingerprint")
			}
			opts := x509.VerifyOptions{
				Roots:         roots,
				Intermediates: inter,
				KeyUsages:     []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
			}
			if serverName != "" {
				opts.DNSName = serverName
			}
			if _, err := leaf.Verify(opts); err != nil {
				return fmt.Errorf("cluster mTLS bootstrap: server cert rejected: %w", err)
			}
			return nil
		},
	}
}

// Valid reports whether cluster TLS material is configured and usable.
func (c *ClusterTLS) Valid() bool {
	return c != nil && c.CACert != nil && c.RootPool != nil && len(c.NodeCert.Certificate) > 0
}

// NewTLSHTTPClient returns a bounded local-only HTTP client using the given
// client TLS configuration. When tlsConfig is nil it remains plaintext for
// loopback-only/test deployments where TLS is intentionally unconfigured.
func NewTLSHTTPClient(timeout time.Duration, tlsConfig *tls.Config) *http.Client {
	tr := &http.Transport{
		Proxy:               nil,
		DialContext:         policy.LocalOnlyDialContext(&net.Dialer{Timeout: 2 * time.Second}),
		TLSClientConfig:     tlsConfig,
		MaxIdleConnsPerHost: 8,
	}
	return &http.Client{
		Timeout:   timeout,
		Transport: tr,
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
}
