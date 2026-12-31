package router

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func retrySnapshot(nodes ...NodeView) FleetSnapshot {
	if len(nodes) == 0 {
		nodes = []NodeView{
			{ID: "node-a", URL: "http://127.0.0.1:18101", State: "approved", Healthy: true, BandwidthGBs: 900,
				Tags: []string{"local", "approved"}, Capabilities: []string{"reasoning", "fast", "auto"}},
			{ID: "node-b", URL: "http://127.0.0.1:18102", State: "approved", Healthy: true, BandwidthGBs: 500,
				Tags: []string{"local", "approved"}, Capabilities: []string{"reasoning", "fast", "auto"}},
		}
	}
	eligible := make([]string, 0, len(nodes))
	for _, n := range nodes {
		eligible = append(eligible, n.ID)
	}
	return FleetSnapshot{
		Nodes: nodes,
		Runnable: []RunnableModel{{
			ID: "qwen-retry", Capabilities: []string{"reasoning", "fast", "auto"},
			Strategy: "dp", EligibleNodes: eligible,
		}},
	}
}

func newRetryRouter(t *testing.T, snap FleetSnapshot, up Upstream, cfgFn func(*Config)) *Server {
	t.Helper()
	cfg := Config{Policy: DefaultPolicy(), Provider: NewStaticProvider(snap), Upstream: up}
	if cfgFn != nil {
		cfgFn(&cfg)
	}
	s, err := NewServer(cfg)
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	return s
}

func postChat(s *Server, body string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, req)
	return rec
}

func TestPreFirstTokenRetryNonStreamingStatuses(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
		err    error
	}{
		{name: "connect_error", err: errors.New("connection refused")},
		{name: "http_503", status: 503},
		{name: "http_500", status: 500},
		{name: "http_429", status: 429},
		{name: "http_408", status: 408},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			up := upstreamFunc(func(node NodeView, path string, body []byte, headers http.Header) (UpstreamResponse, error) {
				calls.Add(1)
				if node.ID == "node-a" {
					if tc.err != nil {
						return UpstreamResponse{}, tc.err
					}
					return UpstreamResponse{StatusCode: tc.status, Body: []byte(`{"error":"try next"}`), Header: http.Header{"Content-Type": []string{"application/json"}}}, nil
				}
				return UpstreamResponse{StatusCode: 200, Body: []byte(`{"id":"cmpl-ok","choices":[{"message":{"role":"assistant","content":"recovered"}}],"usage":{"prompt_tokens":3,"completion_tokens":1}}`), Header: http.Header{"Content-Type": []string{"application/json"}}}, nil
			})
			s := newRetryRouter(t, retrySnapshot(), up, nil)
			rec := postChat(s, `{"model":"qwen-retry","messages":[{"role":"user","content":"hi"}]}`)
			if rec.Code != http.StatusOK {
				t.Fatalf("expected retried 200, got %d body=%s", rec.Code, rec.Body.String())
			}
			if rec.Header().Get("X-Mesh-Node") != "node-b" {
				t.Fatalf("expected node-b after retry, got %q", rec.Header().Get("X-Mesh-Node"))
			}
			if calls.Load() != 2 {
				t.Fatalf("expected exactly 2 upstream attempts, got %d", calls.Load())
			}
			if !strings.Contains(rec.Body.String(), "recovered") {
				t.Fatalf("missing retried body: %s", rec.Body.String())
			}
			if got := s.ActiveStreams(); got != 0 {
				t.Fatalf("expected 0 active after completion, got %d", got)
			}
		})
	}
}

func TestPreFirstTokenRetryDoesNotRetryClientError(t *testing.T) {
	var calls atomic.Int32
	up := upstreamFunc(func(node NodeView, path string, body []byte, headers http.Header) (UpstreamResponse, error) {
		calls.Add(1)
		return UpstreamResponse{StatusCode: 400, Body: []byte(`{"error":{"message":"bad request"}}`), Header: http.Header{"Content-Type": []string{"application/json"}}}, nil
	})
	s := newRetryRouter(t, retrySnapshot(), up, nil)
	rec := postChat(s, `{"model":"qwen-retry","messages":[{"role":"user","content":"hi"}]}`)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("expected passthrough 400, got %d body=%s", rec.Code, rec.Body.String())
	}
	if calls.Load() != 1 {
		t.Fatalf("4xx client errors must not be retried, got %d calls", calls.Load())
	}
}

func TestPreFirstTokenRetryLiveSSEFailsOver(t *testing.T) {
	badSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		// Empty stream / immediate close before first token.
	}))
	defer badSrv.Close()
	goodSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"id\":\"chatcmpl-ok\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"recovered\"}}]}\n\n")
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	defer goodSrv.Close()

	snap := retrySnapshot(
		NodeView{ID: "bad-node", URL: badSrv.URL, State: "approved", Healthy: true, BandwidthGBs: 900, Tags: []string{"local", "approved"}, Capabilities: []string{"reasoning", "auto"}},
		NodeView{ID: "good-node", URL: goodSrv.URL, State: "approved", Healthy: true, BandwidthGBs: 500, Tags: []string{"local", "approved"}, Capabilities: []string{"reasoning", "auto"}},
	)
	s := newRetryRouter(t, snap, NewHTTPUpstream(), nil)
	front := httptest.NewServer(s)
	defer front.Close()

	resp, err := http.Post(front.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"model":"qwen-retry","stream":true,"messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK || resp.Header.Get("X-Mesh-Node") != "good-node" {
		t.Fatalf("expected failover to good-node, code=%d node=%q body=%q", resp.StatusCode, resp.Header.Get("X-Mesh-Node"), string(body))
	}
	if !strings.Contains(string(body), "recovered") || strings.Count(string(body), "data: [DONE]") != 1 {
		t.Fatalf("invalid retried stream: %q", string(body))
	}
}

func TestPreFirstTokenRetryNoRetryAfterFirstTokenFlushed(t *testing.T) {
	var secondNodeHits atomic.Int32
	firstSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hj, ok := w.(http.Hijacker)
		if !ok {
			http.Error(w, "no hijacker", http.StatusInternalServerError)
			return
		}
		conn, buf, err := hj.Hijack()
		if err != nil {
			return
		}
		chunk := "data: {\"id\":\"chatcmpl-mid\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"first-token\"}}]}\n\n"
		_, _ = buf.WriteString("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
		_, _ = fmt.Fprintf(buf, "%x\r\n%s\r\n", len(chunk), chunk)
		_ = buf.Flush()
		time.Sleep(20 * time.Millisecond)
		// Abruptly close mid-stream without terminating chunk or [DONE].
		_ = conn.Close()
	}))
	defer firstSrv.Close()
	secondSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		secondNodeHits.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"id\":\"chatcmpl-second\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"second-replica\"}}]}\n\n")
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	defer secondSrv.Close()

	snap := retrySnapshot(
		NodeView{ID: "first-node", URL: firstSrv.URL, State: "approved", Healthy: true, BandwidthGBs: 900, Tags: []string{"local", "approved"}, Capabilities: []string{"reasoning", "auto"}},
		NodeView{ID: "second-node", URL: secondSrv.URL, State: "approved", Healthy: true, BandwidthGBs: 500, Tags: []string{"local", "approved"}, Capabilities: []string{"reasoning", "auto"}},
	)
	s := newRetryRouter(t, snap, NewHTTPUpstream(), nil)
	front := httptest.NewServer(s)
	defer front.Close()

	resp, err := http.Post(front.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"model":"qwen-retry","stream":true,"messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK || resp.Header.Get("X-Mesh-Node") != "first-node" {
		t.Fatalf("expected first-node response, code=%d node=%q", resp.StatusCode, resp.Header.Get("X-Mesh-Node"))
	}
	out := string(body)
	if !strings.Contains(out, "first-token") {
		t.Fatalf("expected first token before failure, got %q", out)
	}
	if strings.Contains(out, "second-replica") {
		t.Fatalf("must never retry/double-write after first token: %q", out)
	}
	if secondNodeHits.Load() != 0 {
		t.Fatalf("second replica must not be contacted after first token was flushed, hits=%d", secondNodeHits.Load())
	}
	if strings.Count(out, "data: [DONE]") != 1 {
		t.Fatalf("expected exactly one terminal [DONE], got %q", out)
	}
}

func TestShouldRetryBeforeFirstTokenStrictGuard(t *testing.T) {
	if shouldRetryBeforeFirstToken(true, 500, errors.New("boom")) {
		t.Fatal("must never retry after bytes/tokens were emitted")
	}
	if !shouldRetryBeforeFirstToken(false, 503, nil) {
		t.Fatal("503 before first token should be retryable")
	}
	if shouldRetryBeforeFirstToken(false, 400, nil) {
		t.Fatal("400 client error should not be retried")
	}
}

type lifecycleCounters struct {
	mu      sync.Mutex
	begun   int
	ended   int
	marked  int
	begunBy map[string]int
}

func (c *lifecycleCounters) snapshot() (begun, ended, marked int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.begun, c.ended, c.marked
}

func (c *lifecycleCounters) hooks() RequestHooks {
	return RequestHooks{
		BeginRequest: func(modelID string) {
			c.mu.Lock()
			defer c.mu.Unlock()
			c.begun++
			if c.begunBy == nil {
				c.begunBy = map[string]int{}
			}
			c.begunBy[modelID]++
		},
		EndRequest: func(modelID string) {
			c.mu.Lock()
			defer c.mu.Unlock()
			c.ended++
		},
		MarkUsed: func(modelID string) {
			c.mu.Lock()
			defer c.mu.Unlock()
			c.marked++
		},
	}
}

func TestRequestLifecycleHooksOnSuccessErrorAndStreaming(t *testing.T) {
	// Success path.
	counters := &lifecycleCounters{}
	up := upstreamFunc(func(node NodeView, path string, body []byte, headers http.Header) (UpstreamResponse, error) {
		return UpstreamResponse{StatusCode: 200, Body: []byte(`{"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":1,"completion_tokens":1}}`), Header: http.Header{"Content-Type": []string{"application/json"}}}, nil
	})
	s := newRetryRouter(t, retrySnapshot(), up, func(c *Config) { c.RequestHooks = counters.hooks() })
	rec := postChat(s, `{"model":"qwen-retry","messages":[{"role":"user","content":"hi"}]}`)
	if rec.Code != http.StatusOK {
		t.Fatalf("status=%d", rec.Code)
	}
	b, e, m := counters.snapshot()
	if b != 1 || e != 1 || m < 1 {
		t.Fatalf("success lifecycle hooks wrong: begin=%d end=%d mark=%d", b, e, m)
	}
	if got := s.InFlight().ActiveForModel("qwen-retry"); got != 0 {
		t.Fatalf("model still active after success: %d", got)
	}

	// Error path (all upstream failures).
	countersErr := &lifecycleCounters{}
	upErr := upstreamFunc(func(node NodeView, path string, body []byte, headers http.Header) (UpstreamResponse, error) {
		return UpstreamResponse{}, errors.New("connect failed")
	})
	sErr := newRetryRouter(t, retrySnapshot(), upErr, func(c *Config) { c.RequestHooks = countersErr.hooks() })
	recErr := postChat(sErr, `{"model":"qwen-retry","messages":[{"role":"user","content":"hi"}]}`)
	if recErr.Code != http.StatusServiceUnavailable {
		t.Fatalf("expected 503, got %d", recErr.Code)
	}
	b, e, _ = countersErr.snapshot()
	if b != 1 || e != 1 {
		t.Fatalf("error lifecycle hooks wrong: begin=%d end=%d", b, e)
	}
	if got := sErr.ActiveStreams(); got != 0 {
		t.Fatalf("active after error path: %d", got)
	}
}

func TestActiveStreamInFlightLifecycleAndGracefulDrain(t *testing.T) {
	release := make(chan struct{})
	var releaseOnce sync.Once
	upstreamSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fl, _ := w.(http.Flusher)
		_, _ = io.WriteString(w, "data: {\"id\":\"chatcmpl-live\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"}}]}\n\n")
		if fl != nil {
			fl.Flush()
		}
		<-release
		_, _ = io.WriteString(w, "data: {\"id\":\"chatcmpl-live\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"world\"}}]}\n\n")
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
		if fl != nil {
			fl.Flush()
		}
	}))
	defer func() {
		releaseOnce.Do(func() { close(release) })
		upstreamSrv.Close()
	}()

	counters := &lifecycleCounters{}
	snap := retrySnapshot(NodeView{ID: "live-node", URL: upstreamSrv.URL, State: "approved", Healthy: true, BandwidthGBs: 900, Tags: []string{"local", "approved"}, Capabilities: []string{"reasoning", "fast", "auto"}})
	s := newRetryRouter(t, snap, NewHTTPUpstream(), func(c *Config) { c.RequestHooks = counters.hooks() })
	front := httptest.NewServer(s)
	defer front.Close()

	resp, err := http.Post(front.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"model":"qwen-retry","stream":true,"messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	reader := bufio.NewReader(resp.Body)
	firstLine := make(chan string, 1)
	go func() {
		for {
			line, rerr := reader.ReadString('\n')
			if strings.HasPrefix(line, "data:") {
				firstLine <- strings.TrimSpace(line)
				return
			}
			if rerr != nil {
				firstLine <- "ERR:" + rerr.Error()
				return
			}
		}
	}()
	select {
	case line := <-firstLine:
		if !strings.Contains(line, "hello") {
			t.Fatalf("expected first token, got %q", line)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for first streamed token")
	}
	// While the stream is open, the in-flight tracker and hooks must show it active.
	deadline := time.Now().Add(time.Second)
	for s.ActiveStreams() != 1 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if got := s.ActiveStreams(); got != 1 {
		t.Fatalf("expected 1 active stream while streaming, got %d", got)
	}
	if got := s.InFlight().ActiveForNode("live-node"); got != 1 {
		t.Fatalf("expected 1 active stream on live-node, got %d", got)
	}
	b, e, _ := counters.snapshot()
	if b != 1 || e != 0 {
		t.Fatalf("stream lifecycle mid-flight wrong: begin=%d end=%d", b, e)
	}

	// Graceful drain waits for the active stream rather than dropping it.
	drained := make(chan error, 1)
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		drained <- s.DrainGraceful(ctx, "live-node")
	}()
	select {
	case err := <-drained:
		t.Fatalf("drain returned before active stream completed: %v", err)
	case <-time.After(30 * time.Millisecond):
	}
	if !s.InFlight().IsDraining("live-node") {
		t.Fatal("node should be marked draining")
	}
	releaseOnce.Do(func() { close(release) })
	rest, _ := io.ReadAll(reader)
	if !strings.Contains(string(rest), "world") || strings.Count(string(rest), "data: [DONE]") != 1 {
		t.Fatalf("stream did not complete cleanly: %q", string(rest))
	}
	select {
	case err := <-drained:
		if err != nil {
			t.Fatalf("graceful drain should succeed after stream finishes: %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("graceful drain did not finish after stream completed")
	}
	deadline = time.Now().Add(time.Second)
	for s.ActiveStreams() != 0 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if got := s.ActiveStreams(); got != 0 {
		t.Fatalf("expected 0 active after stream finished, got %d", got)
	}
	b, e, _ = counters.snapshot()
	if b != 1 || e != 1 {
		t.Fatalf("stream lifecycle after completion wrong: begin=%d end=%d", b, e)
	}
}

func TestInFlightTrackerDrainGracefulTimeoutAndWait(t *testing.T) {
	tr := NewInFlightTracker()
	tr.Begin("m1", "node-a")
	tr.Begin("m1", "node-a")
	if tr.ActiveStreams() != 2 || tr.ActiveForNode("node-a") != 2 || tr.ActiveForModel("m1") != 2 {
		t.Fatalf("unexpected counts: %+v", tr.Snapshot())
	}
	ctx, cancel := context.WithTimeout(context.Background(), 25*time.Millisecond)
	defer cancel()
	if err := tr.DrainGraceful(ctx, "node-a"); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expected deadline exceeded while streams active, got %v", err)
	}
	if !tr.IsDraining("node-a") {
		t.Fatal("drain should keep node marked draining on timeout")
	}
	// Ending both streams lets a subsequent bounded wait succeed.
	tr.End("m1", "node-a")
	tr.End("m1", "node-a")
	ctx2, cancel2 := context.WithTimeout(context.Background(), time.Second)
	defer cancel2()
	if err := tr.WaitInFlight(ctx2); err != nil {
		t.Fatalf("WaitInFlight should succeed once drained: %v", err)
	}
	// Extra End must not drive counts negative.
	tr.End("m1", "node-a")
	if tr.Active() != 0 {
		t.Fatalf("active count went negative/clamped wrong: %d", tr.Active())
	}
	tr.SetDraining("node-a", false)
	if tr.IsDraining("node-a") {
		t.Fatal("undrain failed")
	}
}

func TestServerStopsRoutingToDrainingBackend(t *testing.T) {
	var calls atomic.Int32
	up := upstreamFunc(func(node NodeView, path string, body []byte, headers http.Header) (UpstreamResponse, error) {
		calls.Add(1)
		return UpstreamResponse{StatusCode: 200, Body: []byte(`{"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":1,"completion_tokens":1}}`), Header: http.Header{"Content-Type": []string{"application/json"}}}, nil
	})
	s := newRetryRouter(t, retrySnapshot(), up, nil)
	s.SetBackendDraining("node-a", true)
	rec := postChat(s, `{"model":"qwen-retry","messages":[{"role":"user","content":"hi"}]}`)
	if rec.Code != http.StatusOK || rec.Header().Get("X-Mesh-Node") != "node-b" {
		t.Fatalf("expected node-b while node-a draining, code=%d node=%q", rec.Code, rec.Header().Get("X-Mesh-Node"))
	}
	s.SetBackendDraining("node-b", true)
	rec2 := postChat(s, `{"model":"qwen-retry","messages":[{"role":"user","content":"hi"}]}`)
	if rec2.Code != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 when all backends draining, got %d", rec2.Code)
	}
	s.SetBackendDraining("node-a", false)
	s.SetBackendDraining("node-b", false)
	rec3 := postChat(s, `{"model":"qwen-retry","messages":[{"role":"user","content":"hi"}]}`)
	if rec3.Code != http.StatusOK {
		t.Fatalf("expected routing after undrain, got %d", rec3.Code)
	}
}

func TestPreFirstTokenRetryConcurrentRequestsRace(t *testing.T) {
	var failed atomic.Int32
	up := upstreamFunc(func(node NodeView, path string, body []byte, headers http.Header) (UpstreamResponse, error) {
		if node.ID == "node-a" {
			failed.Add(1)
			return UpstreamResponse{}, errors.New("simulated connect failure")
		}
		return UpstreamResponse{StatusCode: 200, Body: []byte(`{"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":1,"completion_tokens":1}}`), Header: http.Header{"Content-Type": []string{"application/json"}}}, nil
	})
	counters := &lifecycleCounters{}
	s := newRetryRouter(t, retrySnapshot(), up, func(c *Config) { c.RequestHooks = counters.hooks() })
	var wg sync.WaitGroup
	errs := make(chan error, 16)
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			rec := postChat(s, `{"model":"qwen-retry","messages":[{"role":"user","content":"hi"}]}`)
			if rec.Code != http.StatusOK {
				errs <- fmt.Errorf("status=%d body=%s", rec.Code, rec.Body.String())
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
	b, e, _ := counters.snapshot()
	if b != 16 || e != 16 {
		t.Fatalf("unbalanced lifecycle hooks under concurrency: begin=%d end=%d", b, e)
	}
	if got := s.ActiveStreams(); got != 0 {
		t.Fatalf("active count after concurrent requests: %d", got)
	}
}

type upstreamFunc func(node NodeView, path string, body []byte, headers http.Header) (UpstreamResponse, error)

func (f upstreamFunc) Do(ctx context.Context, node NodeView, path string, body []byte, headers http.Header) (UpstreamResponse, error) {
	return f(node, path, body, headers)
}
