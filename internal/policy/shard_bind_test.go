package policy

import (
	"errors"
	"net"
	"strings"
	"testing"
)

func TestIsPrivateLANIP(t *testing.T) {
	allowed := []string{
		"10.0.0.5", "172.16.4.2", "172.31.255.1", "192.168.1.10",
		"100.64.0.1", "100.100.50.7", "100.127.255.254",
		"fd00::1", "fd12:3456::1", "fc00::1",
	}
	for _, s := range allowed {
		ip := net.ParseIP(s)
		if !IsPrivateLANIP(ip) {
			t.Errorf("expected private LAN/Tailscale IP accepted: %s", s)
		}
	}
	denied := []string{
		"0.0.0.0", "::", "127.0.0.1", "::1", "169.254.169.254", "169.254.1.1",
		"8.8.8.8", "1.1.1.1", "203.0.113.10", "100.63.0.1", "100.128.0.1",
		"172.15.0.1", "172.32.0.1", "100.100.100.200", "fd00:ec2::254",
		"224.0.0.1", "ff02::1", "fe80::1", "2001:4860:4860::8888",
	}
	for _, s := range denied {
		ip := net.ParseIP(s)
		if IsPrivateLANIP(ip) {
			t.Errorf("expected non-private-LAN IP rejected: %s", s)
		}
	}
	if IsPrivateLANIP(nil) {
		t.Fatal("nil IP must be rejected")
	}
}

func TestShardBindPolicyFailClosed(t *testing.T) {
	local := []net.IP{
		net.ParseIP("127.0.0.1"),
		net.ParseIP("10.0.0.5"),
		net.ParseIP("100.64.1.9"),
		net.ParseIP("fd00::10"),
	}

	// Loopback always allowed regardless of allowPrivate.
	for _, h := range []string{"", "localhost", "127.0.0.1", "::1"} {
		got, err := ValidateShardBindHostWithAddrs(h, false, local)
		if err != nil {
			t.Fatalf("loopback %q rejected: %v", h, err)
		}
		ip := net.ParseIP(got)
		if ip == nil || !ip.IsLoopback() {
			t.Fatalf("loopback %q normalized to non-loopback %q", h, got)
		}
	}

	// Private LAN rejected when shard auto-reconfigure is off (loopback-only).
	for _, h := range []string{"10.0.0.5", "100.64.1.9", "fd00::10"} {
		if _, err := ValidateShardBindHostWithAddrs(h, false, local); !errors.Is(err, ErrShardBindDenied) {
			t.Fatalf("private bind %q must be rejected when allowPrivate=false, got %v", h, err)
		}
	}

	// Private LAN/Tailscale/ULA allowed only when assigned to a local iface.
	for _, h := range []string{"10.0.0.5", "100.64.1.9", "fd00::10"} {
		got, err := ValidateShardBindHostWithAddrs(h, true, local)
		if err != nil {
			t.Fatalf("assigned private bind %q rejected: %v", h, err)
		}
		if net.ParseIP(got) == nil || !net.ParseIP(got).Equal(net.ParseIP(h)) {
			t.Fatalf("private bind %q normalized unexpectedly to %q", h, got)
		}
	}

	// Unassigned private IPs fail closed even when allowPrivate=true.
	for _, h := range []string{"10.9.9.9", "100.64.9.9", "fd00::99"} {
		if _, err := ValidateShardBindHostWithAddrs(h, true, local); !errors.Is(err, ErrShardBindDenied) {
			t.Fatalf("unassigned private bind %q must be rejected, got %v", h, err)
		}
	}

	// Unspecified, public, cloud metadata, and hostnames always rejected.
	for _, h := range []string{
		"0.0.0.0", "::", "8.8.8.8", "203.0.113.10", "169.254.169.254",
		"100.100.100.200", "example.com", "shard.lan", "224.0.0.1", "fe80::1%eth0",
	} {
		if _, err := ValidateShardBindHostWithAddrs(h, true, local); !errors.Is(err, ErrShardBindDenied) {
			t.Fatalf("unsafe bind host %q must be rejected fail-closed, got %v", h, err)
		}
	}
}

func TestValidateShardBindHostLiteralForPlannedRemoteBinds(t *testing.T) {
	// Planning on the leader validates range/syntax without requiring the
	// remote peer IP to be a local interface of the leader.
	if got, err := ValidateShardBindHostLiteral("10.20.30.40", true); err != nil || got != "10.20.30.40" {
		t.Fatalf("planned private bind rejected: got=%q err=%v", got, err)
	}
	if got, err := ValidateShardBindHostLiteral("", true); err != nil || got != "127.0.0.1" {
		t.Fatalf("empty planned bind should normalize to loopback: got=%q err=%v", got, err)
	}
	if _, err := ValidateShardBindHostLiteral("10.20.30.40", false); !errors.Is(err, ErrShardBindDenied) {
		t.Fatalf("planned private bind must require allowPrivate, got %v", err)
	}
	for _, h := range []string{"0.0.0.0", "::", "8.8.8.8", "169.254.169.254", "example.com"} {
		if _, err := ValidateShardBindHostLiteral(h, true); !errors.Is(err, ErrShardBindDenied) {
			t.Fatalf("planned unsafe bind %q must be rejected, got %v", h, err)
		}
	}
	p := DefaultPolicy()
	auto := p.EffectiveAutomation()
	auto.AutoReconfigureShards = true
	p.Automation = &auto
	if got, err := p.ValidateShardBindHostLiteral("192.168.50.7", "rpc-server"); err != nil || got != "192.168.50.7" {
		t.Fatalf("policy planned private shard bind rejected: got=%q err=%v", got, err)
	}
	if _, err := p.ValidateShardBindHostLiteral("192.168.50.7", "llama-server"); !errors.Is(err, ErrShardBindDenied) {
		t.Fatalf("non-shard runtime private planned bind must be rejected, got %v", err)
	}
}

func TestAllowPrivateShardBindRequiresAutoReconfigureAndShardRuntime(t *testing.T) {
	p := DefaultPolicy()
	if p.AllowPrivateShardBind("rpc-server") {
		t.Fatal("default policy must keep shard workers loopback-only")
	}
	auto := p.EffectiveAutomation()
	auto.AutoReconfigureShards = true
	p.Automation = &auto
	for _, rt := range []string{"rpc-server", "exo", "vllm-mlx", "mlx-lm", "vllm", "sglang", "RPC-Server"} {
		if !p.AllowPrivateShardBind(rt) {
			t.Errorf("expected runtime %q allowed private shard bind with auto_reconfigure_shards=true", rt)
		}
	}
	for _, rt := range []string{"llama-server", "ollama", "mock", ""} {
		if p.AllowPrivateShardBind(rt) {
			t.Errorf("runtime %q must remain loopback-only even with auto_reconfigure_shards=true", rt)
		}
	}
	if (*Policy)(nil).AllowPrivateShardBind("rpc-server") {
		t.Fatal("nil policy must fail closed")
	}
}

func TestPolicyValidateShardBindHostLiveInterfaces(t *testing.T) {
	p := DefaultPolicy()
	auto := p.EffectiveAutomation()
	auto.AutoReconfigureShards = true
	p.Automation = &auto

	// Loopback is safe on every host.
	if got, err := p.ValidateShardBindHost("127.0.0.1", "rpc-server"); err != nil || got != "127.0.0.1" {
		t.Fatalf("loopback rpc-server bind rejected: got=%q err=%v", got, err)
	}
	// Public and unspecified are always rejected.
	for _, h := range []string{"0.0.0.0", "::", "8.8.8.8"} {
		_, err := p.ValidateShardBindHost(h, "rpc-server")
		if err == nil || !strings.Contains(err.Error(), "rejected") {
			t.Fatalf("host %q must be rejected, got %v", h, err)
		}
	}
	// Non-shard runtime stays loopback-only.
	if _, err := p.ValidateShardBindHost("10.0.0.5", "llama-server"); err == nil {
		t.Fatal("llama-server private bind must be rejected")
	}
	// If the test host has an assigned private-LAN/Tailscale address, shard
	// workers may bind it; otherwise verify fail-closed rejection of unassigned.
	addrs, err := localInterfaceIPs()
	if err != nil {
		t.Skipf("cannot enumerate local interfaces: %v", err)
	}
	foundPrivate := false
	for _, ip := range addrs {
		if IsPrivateLANIP(ip) {
			if _, err := p.ValidateShardBindHost(ip.String(), "rpc-server"); err != nil {
				t.Fatalf("assigned private iface IP %s rejected: %v", ip, err)
			}
			foundPrivate = true
			break
		}
	}
	if !foundPrivate {
		if _, err := p.ValidateShardBindHost("10.0.0.5", "rpc-server"); err == nil {
			t.Fatal("unassigned private IP must be rejected when host has no private iface")
		}
	}
}
