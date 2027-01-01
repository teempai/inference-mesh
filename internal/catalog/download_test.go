package catalog

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
)

func TestDownloadGGUFResumeValidationAndBudget(t *testing.T) {
	payload := append([]byte("GGUF"), bytes.Repeat([]byte("A"), 2048)...)
	var sawRange bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "bad.gguf") {
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte("NOT_A_GGUF_HTML_ERROR_PAGE"))
			return
		}
		if rng := r.Header.Get("Range"); strings.HasPrefix(rng, "bytes=") {
			sawRange = true
			startStr := strings.TrimSuffix(strings.TrimPrefix(rng, "bytes="), "-")
			start, _ := strconv.Atoi(startStr)
			if start < len(payload) {
				w.Header().Set("Content-Range", "bytes "+strconv.Itoa(start)+"-"+strconv.Itoa(len(payload)-1)+"/"+strconv.Itoa(len(payload)))
				w.Header().Set("Content-Length", strconv.Itoa(len(payload)-start))
				w.WriteHeader(http.StatusPartialContent)
				_, _ = w.Write(payload[start:])
				return
			}
		}
		w.Header().Set("Content-Length", strconv.Itoa(len(payload)))
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(payload)
	}))
	defer srv.Close()

	modelsDir := t.TempDir()
	art, err := ResolveArtifactPath("qwen2.5-0.5b-instruct", "llama-server", modelsDir)
	if err != nil {
		t.Fatal(err)
	}
	mockSum := sha256.Sum256(payload)
	art.SHA256 = hex.EncodeToString(mockSum[:])
	art.ExpectedBytes = int64(len(payload))

	// Pre-seed a partial .part file to test Range resume.
	if err := os.MkdirAll(filepath.Dir(art.LocalPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(art.LocalPath+".part", payload[:512], 0o644); err != nil {
		t.Fatal(err)
	}

	tracker := NewPullProgressTracker()
	err = DownloadArtifact(context.Background(), art, DownloadOptions{
		GGUFBaseURL: srv.URL,
		MaxBytes:    int64(len(payload) + 1024),
		HTTPClient:  srv.Client(),
		OnProgress:  tracker.Update,
	})
	if err != nil {
		t.Fatalf("DownloadArtifact GGUF failed: %v", err)
	}
	if !sawRange {
		t.Fatal("expected HTTP Range resume header when .part exists")
	}
	got, err := os.ReadFile(art.LocalPath)
	if err != nil || !bytes.Equal(got, payload) {
		t.Fatalf("downloaded file mismatch: err=%v len=%d want=%d", err, len(got), len(payload))
	}
	if _, err := os.Stat(art.LocalPath + ".part"); !os.IsNotExist(err) {
		t.Fatal("expected .part file removed after atomic rename")
	}
	if snaps := tracker.Snapshot(); len(snaps) != 1 || snaps[0].BytesDone != int64(len(payload)) {
		t.Fatalf("unexpected progress tracker snapshot: %+v", snaps)
	}

	// Exceeding MaxBytes must fail closed with ErrDiskBudgetExceeded.
	art2 := art
	art2.LocalPath = filepath.Join(modelsDir, "overbudget.gguf")
	err = DownloadArtifact(context.Background(), art2, DownloadOptions{
		GGUFBaseURL: srv.URL,
		MaxBytes:    100,
		HTTPClient:  srv.Client(),
	})
	if !errors.Is(err, ErrDiskBudgetExceeded) {
		t.Fatalf("expected ErrDiskBudgetExceeded, got %v", err)
	}

	// Invalid GGUF magic header must fail closed and delete .part.
	artBad := art
	artBad.File = "bad.gguf"
	artBad.LocalPath = filepath.Join(modelsDir, "bad.gguf")
	err = DownloadArtifact(context.Background(), artBad, DownloadOptions{
		GGUFBaseURL: srv.URL,
		MaxBytes:    1024 * 1024,
		HTTPClient:  srv.Client(),
	})
	if !errors.Is(err, ErrInvalidArtifact) {
		t.Fatalf("expected ErrInvalidArtifact for non-GGUF payload, got %v", err)
	}
}

func TestDownloadOllamaNDJSONProgress(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/pull" {
			w.Header().Set("Content-Type", "application/x-ndjson")
			_, _ = w.Write([]byte("{\"status\":\"downloading\",\"completed\":50,\"total\":100}\n{\"status\":\"success\",\"completed\":100,\"total\":100}\n"))
			return
		}
		if r.URL.Path == "/api/generate" {
			_, _ = w.Write([]byte(`{"done":true}`))
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	art, err := ResolveArtifactPath("qwen2.5-0.5b-instruct", "ollama", t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	var mu sync.Mutex
	var events []PullProgress
	err = DownloadArtifact(context.Background(), art, DownloadOptions{
		OllamaURL: srv.URL,
		OnProgress: func(p PullProgress) {
			mu.Lock()
			events = append(events, p)
			mu.Unlock()
		},
	})
	if err != nil {
		t.Fatalf("Ollama download failed: %v", err)
	}
	if len(events) < 2 {
		t.Fatalf("expected streamed progress events, got %+v", events)
	}
	if err := WarmOllamaModel(context.Background(), srv.URL, art.NativeRef); err != nil {
		t.Fatalf("WarmOllamaModel failed: %v", err)
	}
}

func TestDownloadGGUF416RecoveryBad206AndOllamaEOF(t *testing.T) {
	payload := append([]byte("GGUF"), bytes.Repeat([]byte("Z"), 1024)...)
	var reqCount int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		reqCount++
		if r.URL.Path == "/api/pull" {
			// Truncated Ollama stream with no "success" status must fail!
			_, _ = w.Write([]byte("{\"status\":\"downloading\",\"completed\":10,\"total\":100}\n"))
			return
		}
		if r.Header.Get("Range") != "" && strings.HasSuffix(r.URL.Path, "wedge416.gguf") {
			w.WriteHeader(http.StatusRequestedRangeNotSatisfiable)
			return
		}
		if r.Header.Get("Range") != "" && strings.HasSuffix(r.URL.Path, "bad206.gguf") {
			w.Header().Set("Content-Range", "bytes 0-100/1028") // wrong offset!
			w.WriteHeader(http.StatusPartialContent)
			_, _ = w.Write(payload[:101])
			return
		}
		w.Header().Set("Content-Length", strconv.Itoa(len(payload)))
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(payload)
	}))
	defer srv.Close()

	td := t.TempDir()
	// 1. Stale .part hitting HTTP 416 must discard .part and succeed on retry.
	art416 := ResolvedArtifactPath{ModelID: "m", Runtime: "llama-server", Kind: ArtifactKindGGUFFile, Repo: "r/m", File: "wedge416.gguf", LocalPath: filepath.Join(td, "wedge416.gguf"), Resolved: true}
	_ = os.WriteFile(art416.LocalPath+".part", bytes.Repeat([]byte("X"), 9999), 0o644)
	if err := DownloadArtifact(context.Background(), art416, DownloadOptions{GGUFBaseURL: srv.URL, HTTPClient: srv.Client()}); err != nil {
		t.Fatalf("expected HTTP 416 stale .part recovery, got %v", err)
	}
	// 2. Mismatched HTTP 206 Content-Range must NOT append corrupt bytes; retries cleanly from 0.
	art206 := ResolvedArtifactPath{ModelID: "m", Runtime: "llama-server", Kind: ArtifactKindGGUFFile, Repo: "r/m", File: "bad206.gguf", LocalPath: filepath.Join(td, "bad206.gguf"), Resolved: true}
	_ = os.WriteFile(art206.LocalPath+".part", payload[:256], 0o644)
	if err := DownloadArtifact(context.Background(), art206, DownloadOptions{GGUFBaseURL: srv.URL, HTTPClient: srv.Client()}); err != nil {
		t.Fatalf("expected mismatched 206 retry recovery, got %v", err)
	}
	got, _ := os.ReadFile(art206.LocalPath)
	if !bytes.Equal(got, payload) {
		t.Fatalf("mismatched 206 produced corrupt file len=%d want=%d", len(got), len(payload))
	}
	// 3. Truncated Ollama pull stream without status=success must fail.
	artOl := ResolvedArtifactPath{ModelID: "m", Runtime: "ollama", Kind: ArtifactKindOllamaTag, NativeRef: "m:latest"}
	if err := DownloadArtifact(context.Background(), artOl, DownloadOptions{OllamaURL: srv.URL}); err == nil {
		t.Fatal("expected truncated Ollama pull stream without success event to fail")
	}
}
