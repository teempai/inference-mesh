package cluster

import (
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"io"
	"math/big"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestClusterTLSBootstrapsCAAndNodeCerts(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "tls")
	c, err := EnsureClusterTLS(dir, "node-a")
	if err != nil {
		t.Fatalf("bootstrap cluster TLS: %v", err)
	}
	if !c.Valid() || c.CAFingerprint == "" || len(c.CAFingerprint) != 64 {
		t.Fatalf("invalid ClusterTLS: %+v", c)
	}
	if !c.CACert.IsCA {
		t.Fatal("CA cert must have IsCA=true")
	}
	for _, name := range []string{clusterCAFile, clusterCAKeyFile, clusterNodeCertFile, clusterNodeKeyFile} {
		st, serr := os.Stat(filepath.Join(dir, name))
		if serr != nil {
			t.Fatalf("missing TLS file %s: %v", name, serr)
		}
		if st.Mode().Perm()&0o077 != 0 {
			t.Fatalf("TLS file %s has overly permissive mode %o", name, st.Mode().Perm())
		}
	}
	if st, _ := os.Stat(dir); st.Mode().Perm()&0o077 != 0 {
		t.Fatalf("TLS dir has overly permissive mode %o", st.Mode().Perm())
	}

	// Reload returns the same CA/identity (no silent overwrite).
	again, err := EnsureClusterTLS(dir, "node-a")
	if err != nil {
		t.Fatalf("reload cluster TLS: %v", err)
	}
	if again.CAFingerprint != c.CAFingerprint {
		t.Fatalf("CA fingerprint changed on reload: %s != %s", again.CAFingerprint, c.CAFingerprint)
	}
	if len(again.NodeCert.Certificate) == 0 || len(c.NodeCert.Certificate) == 0 ||
		string(again.NodeCert.Certificate[0]) != string(c.NodeCert.Certificate[0]) {
		t.Fatal("node certificate changed on reload")
	}

	// Corrupted CA cert fails closed rather than silently rotating trust.
	badDir := filepath.Join(t.TempDir(), "bad-tls")
	if err := os.MkdirAll(badDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(badDir, clusterCAFile), []byte("not-a-cert"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := EnsureClusterTLS(badDir, "node-a"); err == nil {
		t.Fatal("expected fail-closed error on corrupt CA cert")
	}
}

func TestClusterTLSMutualAuthAndPeerCertRejection(t *testing.T) {
	dirA := filepath.Join(t.TempDir(), "tls-a")
	dirB := filepath.Join(t.TempDir(), "tls-b")
	a, err := EnsureClusterTLS(dirA, "node-a")
	if err != nil {
		t.Fatal(err)
	}
	b, err := EnsureClusterTLS(dirB, "node-b")
	if err != nil {
		t.Fatal(err)
	}

	// Server A trusts only cluster CA A and requires client certs.
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.TLS == nil || len(r.TLS.PeerCertificates) == 0 {
			http.Error(w, "no peer cert", http.StatusForbidden)
			return
		}
		_, _ = io.WriteString(w, "ok:"+r.TLS.PeerCertificates[0].Subject.CommonName)
	}))
	srv.TLS = a.ServerTLSConfig()
	srv.StartTLS()
	defer srv.Close()

	// Node B signed by a different CA must be rejected by server A.
	badClient := NewTLSHTTPClient(2*time.Second, b.ClientTLSConfig("127.0.0.1", ""))
	if resp, rerr := badClient.Get(srv.URL); rerr == nil {
		resp.Body.Close()
		t.Fatalf("untrusted peer certificate unexpectedly accepted: status=%d", resp.StatusCode)
	}

	// A plain client without a client certificate must be rejected (mTLS).
	plain := NewTLSHTTPClient(2*time.Second, &tls.Config{InsecureSkipVerify: true}) //nolint:gosec // test-only
	if resp, rerr := plain.Get(srv.URL); rerr == nil {
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		t.Fatalf("missing client cert unexpectedly accepted: status=%d body=%s", resp.StatusCode, body)
	}

	// Same cluster CA (client cert from A) succeeds with CA fingerprint pin.
	goodClient := NewTLSHTTPClient(2*time.Second, a.ClientTLSConfig("127.0.0.1", a.CAFingerprint))
	resp, err := goodClient.Get(srv.URL)
	if err != nil {
		t.Fatalf("valid mTLS client rejected: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if string(body) != "ok:node-a" {
		t.Fatalf("unexpected mTLS response: %q", body)
	}

	// Wrong expected CA fingerprint (pin) rejects even a valid chain.
	wrongPin := make([]byte, 64)
	for i := range wrongPin {
		wrongPin[i] = '0'
	}
	badPinClient := NewTLSHTTPClient(2*time.Second, a.ClientTLSConfig("127.0.0.1", string(wrongPin)))
	if resp, rerr := badPinClient.Get(srv.URL); rerr == nil {
		resp.Body.Close()
		t.Fatal("CA fingerprint mismatch must be rejected")
	}

	// Explicit peer certificate verifier accepts CA-signed chain, rejects
	// cross-CA chain and empty chain.
	if err := a.VerifyPeerCertificateFingerprint(a.NodeCert.Certificate, a.CAFingerprint); err != nil {
		t.Fatalf("expected own peer cert chain to verify: %v", err)
	}
	if err := a.VerifyPeerCertificateFingerprint(b.NodeCert.Certificate, ""); err == nil {
		t.Fatal("cross-CA peer cert must fail verification")
	}
	if err := a.VerifyPeerCertificateFingerprint(nil, ""); err == nil {
		t.Fatal("empty peer cert chain must fail verification")
	}
	if err := a.VerifyPeerCertificateFingerprint(a.NodeCert.Certificate, b.CAFingerprint); err == nil {
		t.Fatal("mismatched CA fingerprint must fail verification")
	}
}

func TestClusterTLSPinningAndPlaintextLoopback(t *testing.T) {
	// Plaintext loopback mode remains available when TLS is intentionally
	// unconfigured (single-node loopback/test deployments).
	plainSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, "plaintext-ok")
	}))
	defer plainSrv.Close()
	client := NewTLSHTTPClient(2*time.Second, nil)
	resp, err := client.Get(plainSrv.URL)
	if err != nil {
		t.Fatalf("plaintext loopback failed: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if string(body) != "plaintext-ok" {
		t.Fatalf("unexpected plaintext body: %q", body)
	}

	// Self-signed cert not issued by cluster CA is rejected even when it is a
	// valid local server certificate.
	selfKey, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(7),
		Subject:      pkix.Name{CommonName: "rogue"},
		NotBefore:    time.Now().Add(-time.Minute),
		NotAfter:     time.Now().Add(time.Hour),
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
		IPAddresses:  []net.IP{net.ParseIP("127.0.0.1")},
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &selfKey.PublicKey, selfKey)
	if err != nil {
		t.Fatal(err)
	}
	rogue := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, "rogue")
	}))
	rogue.TLS = &tls.Config{
		Certificates: []tls.Certificate{{Certificate: [][]byte{der}, PrivateKey: selfKey}},
	}
	rogue.StartTLS()
	defer rogue.Close()

	a, err := EnsureClusterTLS(filepath.Join(t.TempDir(), "tls"), "node-a")
	if err != nil {
		t.Fatal(err)
	}
	pinned := NewTLSHTTPClient(2*time.Second, a.ClientTLSConfig("127.0.0.1", a.CAFingerprint))
	if resp, rerr := pinned.Get(rogue.URL); rerr == nil {
		resp.Body.Close()
		t.Fatal("rogue self-signed server must be rejected")
	}
}
