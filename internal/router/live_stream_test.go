package router

import (
	"bufio"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestLiveSSEStreamingFlushesIncrementalTokens(t *testing.T) {
	releaseSecond := make(chan struct{})
	upstreamSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fl, _ := w.(http.Flusher)
		_, _ = io.WriteString(w, "data: {\"id\":\"chatcmpl-live\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello \"}}]}\n\n")
		if fl != nil {
			fl.Flush()
		}
		<-releaseSecond
		_, _ = io.WriteString(w, "data: {\"id\":\"chatcmpl-live\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"world\"}}]}\n\n")
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
		if fl != nil {
			fl.Flush()
		}
	}))
	defer upstreamSrv.Close()

	snap := FleetSnapshot{
		Nodes: []NodeView{{
			ID: "live-node", URL: upstreamSrv.URL, State: "approved", Healthy: true,
			Tags: []string{"local", "approved", "low_latency"}, Capabilities: []string{"reasoning", "fast", "auto"},
		}},
		Runnable: []RunnableModel{{
			ID: "qwen-live", Capabilities: []string{"reasoning", "fast", "auto"},
			Strategy: "single", EligibleNodes: []string{"live-node"},
		}},
	}
	rs, err := NewServer(Config{
		Policy:   DefaultPolicy(),
		Provider: NewStaticProvider(snap),
		Upstream: NewHTTPUpstream(),
	})
	if err != nil {
		t.Fatal(err)
	}
	front := httptest.NewServer(rs)
	defer front.Close()

	resp, err := http.Post(front.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"model":"qwen-live","stream":true,"messages":[{"role":"user","content":"say hello"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200, got %d", resp.StatusCode)
	}

	// Verify the FIRST token arrives BEFORE we release the second token on the
	// upstream server — proving true incremental pass-through streaming!
	reader := bufio.NewReader(resp.Body)
	firstDone := make(chan string, 1)
	go func() {
		for {
			line, err := reader.ReadString('\n')
			if strings.HasPrefix(line, "data:") {
				firstDone <- strings.TrimSpace(line)
				return
			}
			if err != nil {
				firstDone <- "ERR:" + err.Error()
				return
			}
		}
	}()

	select {
	case first := <-firstDone:
		if !strings.Contains(first, "hello ") {
			t.Fatalf("expected first live token 'hello ', got %q", first)
		}
	case <-time.After(2 * time.Second):
		close(releaseSecond)
		t.Fatal("timed out waiting for first streamed token (response was buffered!)")
	}

	// Now release the second token and verify completion + usage + single [DONE].
	close(releaseSecond)
	rest, err := io.ReadAll(reader)
	if err != nil {
		t.Fatal(err)
	}
	full := string(rest)
	if !strings.Contains(full, "world") {
		t.Fatalf("missing second token in stream: %q", full)
	}
	if !strings.Contains(full, `"usage"`) {
		t.Fatalf("missing synthesized usage chunk in stream: %q", full)
	}
	if strings.Count(full, "data: [DONE]") != 1 {
		t.Fatalf("expected exactly one [DONE] marker, got %q", full)
	}
}

func TestLiveSSEPreTokenRetryFailsOverCleanly(t *testing.T) {
	badSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		// Closes immediately with zero tokens -> must trigger failover retry!
	}))
	defer badSrv.Close()

	goodSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"id\":\"chatcmpl-ok\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"recovered\"}}]}\n\n")
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	defer goodSrv.Close()

	snap := FleetSnapshot{
		Nodes: []NodeView{
			{ID: "bad-node", URL: badSrv.URL, State: "approved", Healthy: true, BandwidthGBs: 900, Tags: []string{"local", "approved"}, Capabilities: []string{"reasoning", "auto"}},
			{ID: "good-node", URL: goodSrv.URL, State: "approved", Healthy: true, BandwidthGBs: 500, Tags: []string{"local", "approved"}, Capabilities: []string{"reasoning", "auto"}},
		},
		Runnable: []RunnableModel{{
			ID: "qwen-live", Capabilities: []string{"reasoning", "auto"},
			Strategy: "dp", EligibleNodes: []string{"bad-node", "good-node"},
		}},
	}
	rs, err := NewServer(Config{
		Policy:   DefaultPolicy(),
		Provider: NewStaticProvider(snap),
		Upstream: NewHTTPUpstream(),
	})
	if err != nil {
		t.Fatal(err)
	}
	front := httptest.NewServer(rs)
	defer front.Close()

	resp, err := http.Post(front.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"model":"qwen-live","stream":true,"messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK || resp.Header.Get("X-Mesh-Node") != "good-node" || !strings.Contains(string(body), "recovered") {
		t.Fatalf("expected transparent failover to good-node, got code=%d node=%q body=%q", resp.StatusCode, resp.Header.Get("X-Mesh-Node"), string(body))
	}
}
