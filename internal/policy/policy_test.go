package policy

import (
	"strings"
	"testing"
	"time"
)

func TestLocalOnlyAddressValidation(t *testing.T) {
	allowed := []string{
		"http://127.0.0.1:8081", "http://localhost:11434", "http://[::1]:8000",
		"http://10.0.0.5:8000", "http://172.16.4.2:8000", "http://172.31.255.1:8000",
		"http://192.168.1.10:8081", "http://100.64.0.1:8000", "http://100.127.255.254:8000",
		"http://[fd00::1]:8000", "http://[fe80::1%25eth0]:8000", "http://node1.local:8000",
		"http://mac.tail1234.ts.net:8000",
	}
	for _, u := range allowed {
		if !IsLocalURL(u) {
			t.Errorf("expected local URL allowed: %s (%v)", u, ValidateEndpoint(u))
		}
	}
	denied := []string{
		"https://8.8.8.8/v1", "http://1.1.1.1:80", "https://203.0.113.10:8000",
		"http://172.15.0.1:8000", "http://172.32.0.1:8000", "http://100.63.0.1:8000",
		"http://100.128.0.1:8000", "http://[2001:4860:4860::8888]:8000",
		"https://inference.example.com/v1", "http://public-host.net:8000",
		"ftp://127.0.0.1:21", "http://user:pass@127.0.0.1:8000", "not-a-url", "http://0.0.0.0:8000",
	}
	for _, u := range denied {
		if IsLocalURL(u) {
			t.Errorf("expected public/invalid URL rejected: %s", u)
		}
	}
}

func TestRejectPublicEndpointExplicitly(t *testing.T) {
	err := ValidateEndpoint("https://api.example.com/v1/chat/completions")
	if err == nil || !strings.Contains(err.Error(), "local-only") {
		t.Fatalf("expected local-only rejection, got %v", err)
	}
}

func TestParseExamplePolicy(t *testing.T) {
	p, err := LoadPolicy("../../policy.example.json")
	if err != nil {
		t.Fatalf("load example policy: %v", err)
	}
	if !p.LocalOnly || p.HeaderPrefix != "X-QoS" {
		t.Fatalf("unexpected policy header/local_only: %+v", p)
	}
	if p.Lanes["realtime"].Priority != 0 || !p.Lanes["realtime"].SupersedeEnabled {
		t.Errorf("realtime lane misconfigured: %+v", p.Lanes["realtime"])
	}
	if got := p.EnforcedParams("fast"); got["temperature"] != float64(0) {
		t.Errorf("expected enforced temperature 0, got %#v", got)
	}
	if tags := p.RequireTags("fast"); strings.Join(tags, ",") != "approved,local,low_latency" {
		t.Errorf("unexpected fast require tags: %v", tags)
	}
	if tags := p.RequireTags("unknown-cap"); strings.Join(tags, ",") != "approved,local" {
		t.Errorf("unknown capability must fail closed: %v", tags)
	}
}

func TestPolicyRejectsCloudOverflow(t *testing.T) {
	bad := []byte(`{"version":1,"local_only":false,"lanes":{"interactive":{"priority":1}}}`)
	if _, err := ParsePolicy(bad); err == nil || !strings.Contains(err.Error(), "cloud overflow") {
		t.Fatalf("expected local_only=false rejection, got %v", err)
	}
}

func TestPolicyRejectsEmbeddedSecrets(t *testing.T) {
	cases := []string{
		`{"version":1,"local_only":true,"api_key":"sk-test","lanes":{"interactive":{"priority":1}}}`,
		`{"version":1,"local_only":true,"join_secret":"abcdefgh","lanes":{"interactive":{"priority":1}}}`,
		`{"version":1,"local_only":true,"lanes":{"interactive":{"priority":1,"token":"abc"}}}`,
	}
	for _, c := range cases {
		if _, err := ParsePolicy([]byte(c)); err == nil {
			t.Errorf("expected embedded secret rejection for %s", c)
		}
	}
}

func TestPolicyDeadlineAndSchedulerDefaults(t *testing.T) {
	p := DefaultPolicy()
	d, err := p.EffectiveDeadline("realtime", 0)
	if err != nil || d != 1500*time.Millisecond {
		t.Fatalf("unexpected realtime default deadline: %v %v", d, err)
	}
	d, _ = p.EffectiveDeadline("realtime", 999999)
	if d != 4000*time.Millisecond {
		t.Fatalf("deadline should clamp to lane max, got %v", d)
	}
	if _, err := p.EffectiveDeadline("missing", 0); err == nil {
		t.Fatal("expected unknown lane error")
	}
	p.Scheduler.MaxDeadlineMs = 5000
	d, _ = p.EffectiveDeadline("interactive", 6000)
	if d != 5*time.Second {
		t.Fatalf("expected global max clamp, got %v", d)
	}
	if p.HeaderName("Deadline-Ms") != "X-QoS-Deadline-Ms" {
		t.Errorf("unexpected header name %s", p.HeaderName("Deadline-Ms"))
	}
}

func TestPolicyValidationErrors(t *testing.T) {
	p := DefaultPolicy()
	p.Lanes["bad"] = Lane{Priority: 9, DefaultCapability: "fast"}
	if err := p.Validate(); err == nil {
		t.Fatal("expected priority out of range error")
	}
	p = DefaultPolicy()
	p.Version = 2
	if err := p.Validate(); err == nil {
		t.Fatal("expected unsupported version error")
	}
	p = DefaultPolicy()
	p.Lanes["realtime"] = Lane{Priority: 0, DefaultDeadlineMs: 9000, MaxDeadlineMs: 1000}
	if err := p.Validate(); err == nil {
		t.Fatal("expected default > max deadline error")
	}
}

func TestValidateAddress(t *testing.T) {
	if err := ValidateAddress("127.0.0.1:18432"); err != nil {
		t.Fatalf("loopback address rejected: %v", err)
	}
	if err := ValidateAddress("[fd12::1]:8000"); err != nil {
		t.Fatalf("ULA address rejected: %v", err)
	}
	if err := ValidateAddress("8.8.8.8:8000"); err == nil {
		t.Fatal("public address must be rejected")
	}
	if err := ValidateAddress("127.0.0.1"); err == nil {
		t.Fatal("missing port must be rejected")
	}
}
