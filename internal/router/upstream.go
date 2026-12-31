package router

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"time"

	"github.com/teempai/inference-mesh/internal/policy"
)

// UpstreamResponse is the raw response returned by a node inference server.
type UpstreamResponse struct {
	StatusCode int
	Body       []byte
	Header     http.Header
}

// UpstreamStreamResponse carries an open upstream HTTP response body for
// incremental pass-through SSE streaming.
type UpstreamStreamResponse struct {
	StatusCode int
	Header     http.Header
	Body       io.ReadCloser
}

// Upstream forwards an OpenAI-compatible request to an approved local node.
type Upstream interface {
	Do(ctx context.Context, node NodeView, path string, body []byte, headers http.Header) (UpstreamResponse, error)
}

// StreamingUpstream is optionally implemented by HTTP upstreams that support
// live token-by-token SSE pass-through without buffering the full reply.
type StreamingUpstream interface {
	DoStream(ctx context.Context, node NodeView, path string, body []byte, headers http.Header) (*UpstreamStreamResponse, error)
}

// HTTPUpstream is the default upstream that talks HTTP to local runtimes.
type HTTPUpstream struct {
	Client       *http.Client
	MaxRespBytes int64
}

// NewHTTPUpstream returns a local-only HTTP upstream with bounded timeouts,
// dial-time local-IP enforcement, and redirects disabled fail-closed.
func NewHTTPUpstream() *HTTPUpstream {
	return &HTTPUpstream{
		Client: &http.Client{
			Timeout: 10 * time.Minute,
			Transport: &http.Transport{
				Proxy:               nil, // never route through external proxies
				DialContext:         policy.LocalOnlyDialContext(&net.Dialer{Timeout: 5 * time.Second, KeepAlive: 30 * time.Second}),
				MaxIdleConns:        64,
				MaxIdleConnsPerHost: 16,
				IdleConnTimeout:     90 * time.Second,
				DisableCompression:  false,
			},
			CheckRedirect: func(*http.Request, []*http.Request) error {
				return http.ErrUseLastResponse
			},
		},
		MaxRespBytes: 32 << 20,
	}
}

func (u *HTTPUpstream) buildRequest(ctx context.Context, node NodeView, path string, body []byte, headers http.Header) (*http.Request, *http.Client, error) {
	if err := ValidateInferenceURL(node.URL); err != nil {
		return nil, nil, fmt.Errorf("local-only guard rejected node %s: %w", node.ID, err)
	}
	base := strings.TrimRight(node.URL, "/")
	target := base + path
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, target, bytes.NewReader(body))
	if err != nil {
		return nil, nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	for k, vals := range headers {
		lk := strings.ToLower(k)
		if lk == "authorization" || lk == "host" || lk == "content-length" {
			continue
		}
		for _, v := range vals {
			req.Header.Add(k, v)
		}
	}
	req.Header.Set("X-Mesh-Node", node.ID)
	client := u.Client
	if client == nil {
		client = NewHTTPUpstream().Client
	}
	return req, client, nil
}

// DoStream opens a live upstream HTTP stream after validating local-only reachability.
// The caller is responsible for closing Body.
func (u *HTTPUpstream) DoStream(ctx context.Context, node NodeView, path string, body []byte, headers http.Header) (*UpstreamStreamResponse, error) {
	req, client, err := u.buildRequest(ctx, node, path, body, headers)
	if err != nil {
		return nil, err
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	return &UpstreamStreamResponse{
		StatusCode: resp.StatusCode,
		Header:     resp.Header.Clone(),
		Body:       resp.Body,
	}, nil
}

// Do performs the upstream request after re-validating local-only reachability.
func (u *HTTPUpstream) Do(ctx context.Context, node NodeView, path string, body []byte, headers http.Header) (UpstreamResponse, error) {
	req, client, err := u.buildRequest(ctx, node, path, body, headers)
	if err != nil {
		return UpstreamResponse{}, err
	}
	resp, err := client.Do(req)
	if err != nil {
		return UpstreamResponse{}, err
	}
	defer resp.Body.Close()
	limit := u.MaxRespBytes
	if limit <= 0 {
		limit = 32 << 20
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, limit+1))
	if err != nil {
		return UpstreamResponse{}, err
	}
	if int64(len(data)) > limit {
		return UpstreamResponse{}, fmt.Errorf("upstream response exceeds %d bytes", limit)
	}
	return UpstreamResponse{StatusCode: resp.StatusCode, Body: data, Header: resp.Header.Clone()}, nil
}

// SafeRequestHeaders copies only non-sensitive routing headers upstream.
func SafeRequestHeaders(src http.Header, prefix string) http.Header {
	out := make(http.Header)
	for k, vals := range src {
		lk := strings.ToLower(k)
		if strings.HasPrefix(lk, strings.ToLower(prefix)+"-") ||
			lk == "accept" || lk == "x-mesh-trace-id" {
			for _, v := range vals {
				out.Add(k, v)
			}
		}
	}
	return out
}
