package catalog

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/teempai/inference-mesh/internal/policy"
)

// ErrInvalidArtifact is returned when a downloaded model artifact fails basic
// structural validation (such as missing the GGUF magic header) or exceeds its
// allowed disk budget.
var ErrInvalidArtifact = errors.New("downloaded model artifact failed validation")

// ErrChecksumMismatch is returned when a downloaded model artifact does not
// match its pinned SHA-256 digest or expected byte size.
var ErrChecksumMismatch = errors.New("downloaded model artifact SHA-256 checksum mismatch")

// PullProgress describes live download/load progress for a model, surfaced in
// /ui/data.json and /v1/introspect.
type PullProgress struct {
	ModelID    string    `json:"model_id"`
	Runtime    string    `json:"runtime"`
	Phase      string    `json:"phase"` // pulling, loading, ready, failed
	BytesDone  int64     `json:"bytes_done,omitempty"`
	BytesTotal int64     `json:"bytes_total,omitempty"`
	Percent    float64   `json:"percent,omitempty"`
	Message    string    `json:"message,omitempty"`
	UpdatedAt  time.Time `json:"updated_at"`
}

// PullProgressTracker tracks active and recently completed model pulls/loads
// safely across concurrent requests.
type PullProgressTracker struct {
	mu    sync.RWMutex
	items map[string]PullProgress
}

// NewPullProgressTracker creates an empty progress tracker.
func NewPullProgressTracker() *PullProgressTracker {
	return &PullProgressTracker{items: map[string]PullProgress{}}
}

// Update records the latest phase/byte progress for a model.
func (t *PullProgressTracker) Update(p PullProgress) {
	if t == nil || strings.TrimSpace(p.ModelID) == "" {
		return
	}
	if p.UpdatedAt.IsZero() {
		p.UpdatedAt = time.Now().UTC()
	}
	if p.BytesTotal > 0 && p.Percent == 0 {
		pct := (float64(p.BytesDone) / float64(p.BytesTotal)) * 100.0
		if pct > 100 {
			pct = 100
		}
		p.Percent = float64(int64(pct*10+0.5)) / 10
	}
	t.mu.Lock()
	if t.items == nil {
		t.items = map[string]PullProgress{}
	}
	t.items[p.ModelID] = p
	t.mu.Unlock()
}

// Remove clears a tracked model entry.
func (t *PullProgressTracker) Remove(modelID string) {
	if t == nil {
		return
	}
	t.mu.Lock()
	delete(t.items, modelID)
	t.mu.Unlock()
}

// Snapshot returns active loads plus recently finished entries (within 60s),
// sorted deterministically by ModelID.
func (t *PullProgressTracker) Snapshot() []PullProgress {
	if t == nil {
		return nil
	}
	cutoff := time.Now().UTC().Add(-60 * time.Second)
	t.mu.RLock()
	out := make([]PullProgress, 0, len(t.items))
	for _, p := range t.items {
		if (p.Phase == "ready" || p.Phase == "failed") && p.UpdatedAt.Before(cutoff) {
			continue
		}
		out = append(out, p)
	}
	t.mu.RUnlock()
	sort.Slice(out, func(i, j int) bool { return out[i].ModelID < out[j].ModelID })
	return out
}

// DownloadOptions configures real engine-native model weight downloads.
type DownloadOptions struct {
	// OllamaURL defaults to http://127.0.0.1:11434 and is strictly local-only.
	OllamaURL string
	// GGUFBaseURL overrides https://huggingface.co for mirrors or offline tests.
	GGUFBaseURL string
	// MaxBytes hard-caps download size to protect the node's disk budget.
	MaxBytes int64
	// HTTPClient optionally overrides the HTTP client used for GGUF downloads.
	HTTPClient *http.Client
	// OnProgress receives throttled download progress updates.
	OnProgress func(PullProgress)
}

// DownloadArtifact downloads real model weights for art according to its
// runtime:
//   - ollama: streams POST /api/pull against the local Ollama daemon
//   - llama-server / rpc-server: streams the GGUF file with Range resume,
//     disk-budget enforcement, GGUF magic header verification, and atomic rename
//   - omlx / vllm-mlx / mlx-lm / exo / vllm / sglang: invokes local hf /
//     huggingface-cli snapshot download into art.LocalPath
func DownloadArtifact(ctx context.Context, art ResolvedArtifactPath, opts DownloadOptions) error {
	emit := func(phase string, done, total int64, msg string) {
		if opts.OnProgress != nil {
			opts.OnProgress(PullProgress{
				ModelID: art.ModelID, Runtime: art.Runtime, Phase: phase,
				BytesDone: done, BytesTotal: total, Message: msg, UpdatedAt: time.Now().UTC(),
			})
		}
	}

	switch art.Kind {
	case ArtifactKindOllamaTag:
		return downloadOllamaTag(ctx, art, opts, emit)
	case ArtifactKindGGUFFile:
		return downloadGGUFFile(ctx, art, opts, emit)
	case ArtifactKindMLXSnapshot, ArtifactKindHFSnapshotDir:
		return downloadHFSnapshot(ctx, art, opts, emit)
	default:
		return fmt.Errorf("%w: unsupported artifact kind %q for runtime %q", ErrNoLocalArtifactPath, art.Kind, art.Runtime)
	}
}

func downloadOllamaTag(ctx context.Context, art ResolvedArtifactPath, opts DownloadOptions, emit func(string, int64, int64, string)) error {
	ollamaURL := strings.TrimSpace(opts.OllamaURL)
	if ollamaURL == "" {
		ollamaURL = "http://127.0.0.1:11434"
	}
	if err := policy.ValidateEndpoint(ollamaURL); err != nil {
		return err
	}
	tag := strings.TrimSpace(art.NativeRef)
	if tag == "" {
		tag = art.ModelID
	}
	body, _ := json.Marshal(map[string]any{"name": tag, "stream": true})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(ollamaURL, "/")+"/api/pull", bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	client := &http.Client{
		Timeout: 0, // bounded by ctx
		Transport: &http.Transport{
			Proxy:       nil,
			DialContext: policy.LocalOnlyDialContext(&net.Dialer{Timeout: 5 * time.Second}),
		},
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}
	emit("pulling", 0, 0, "pulling "+tag+" via local Ollama")
	resp, err := client.Do(req)
	if err != nil {
		return fmt.Errorf("local Ollama pull unreachable at %s: %w", ollamaURL, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, 16*1024))
		return fmt.Errorf("local Ollama pull HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	sc := bufio.NewScanner(io.LimitReader(resp.Body, 64<<20))
	sc.Buffer(make([]byte, 64*1024), 1024*1024)
	var lastErr string
	sawSuccess := false
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var ev struct {
			Status    string `json:"status"`
			Error     string `json:"error"`
			Completed int64  `json:"completed"`
			Total     int64  `json:"total"`
		}
		if json.Unmarshal([]byte(line), &ev) != nil {
			continue
		}
		if ev.Error != "" {
			lastErr = ev.Error
			break
		}
		if strings.EqualFold(strings.TrimSpace(ev.Status), "success") {
			sawSuccess = true
		}
		emit("pulling", ev.Completed, ev.Total, ev.Status)
	}
	if lastErr != "" {
		return fmt.Errorf("local Ollama pull failed: %s", lastErr)
	}
	if err := sc.Err(); err != nil {
		return err
	}
	if !sawSuccess {
		return fmt.Errorf("local Ollama pull stream ended before completion (no success event)")
	}
	return nil
}

// WarmOllamaModel asks a local Ollama instance to load nativeRef into memory
// (with a default keep_alive) so the first chat request streams immediately.
func WarmOllamaModel(ctx context.Context, ollamaURL, nativeRef string) error {
	if strings.TrimSpace(ollamaURL) == "" {
		ollamaURL = "http://127.0.0.1:11434"
	}
	if err := policy.ValidateEndpoint(ollamaURL); err != nil {
		return err
	}
	body, _ := json.Marshal(map[string]any{"model": nativeRef, "prompt": "", "stream": false, "keep_alive": "10m"})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(ollamaURL, "/")+"/api/generate", bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	client := &http.Client{
		Transport: &http.Transport{
			Proxy:       nil,
			DialContext: policy.LocalOnlyDialContext(&net.Dialer{Timeout: 5 * time.Second}),
		},
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return fmt.Errorf("ollama warm HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 64*1024))
	return nil
}

var ggufDownloadLocks sync.Map // clean LocalPath -> *sync.Mutex

func lockGGUFPath(path string) func() {
	v, _ := ggufDownloadLocks.LoadOrStore(filepath.Clean(path), &sync.Mutex{})
	mu := v.(*sync.Mutex)
	mu.Lock()
	return mu.Unlock
}

func contentRangeStartsAt(hdr string, want int64) bool {
	// Expected format: "bytes <start>-<end>/<total>" (or "bytes <start>-<end>/*")
	hdr = strings.TrimSpace(hdr)
	if !strings.HasPrefix(strings.ToLower(hdr), "bytes ") {
		return false
	}
	rest := strings.TrimSpace(hdr[6:])
	dash := strings.IndexByte(rest, '-')
	if dash <= 0 {
		return false
	}
	var got int64
	if _, err := fmt.Sscanf(rest[:dash], "%d", &got); err != nil {
		return false
	}
	return got == want
}

func downloadGGUFFile(ctx context.Context, art ResolvedArtifactPath, opts DownloadOptions, emit func(string, int64, int64, string)) error {
	if !art.Resolved || art.LocalPath == "" {
		return fmt.Errorf("%w: no resolved local path for %s", ErrNoLocalArtifactPath, art.ModelID)
	}
	if art.Repo == "" || art.File == "" {
		return fmt.Errorf("%w: model %q has no GGUF repo/file mapping", ErrNoLocalArtifactPath, art.ModelID)
	}
	if strings.Contains(art.Repo, "..") || strings.Contains(art.File, "..") || strings.ContainsAny(art.File, `/\`) {
		return fmt.Errorf("%w: unsafe GGUF artifact coordinates", ErrInvalidArtifact)
	}
	unlock := lockGGUFPath(art.LocalPath)
	defer unlock()

	if err := os.MkdirAll(filepath.Dir(art.LocalPath), 0o755); err != nil {
		return err
	}

	baseURL := strings.TrimRight(strings.TrimSpace(opts.GGUFBaseURL), "/")
	if baseURL == "" {
		baseURL = "https://huggingface.co"
	}
	rev := strings.TrimSpace(art.Revision)
	if rev == "" {
		rev = "main"
	}
	if strings.Contains(rev, "..") || strings.ContainsAny(rev, `/\`) {
		return fmt.Errorf("%w: unsafe GGUF revision %q", ErrInvalidArtifact, rev)
	}
	dlURL := fmt.Sprintf("%s/%s/resolve/%s/%s", baseURL, art.Repo, rev, art.File)

	partPath := art.LocalPath + ".part"
	client := opts.HTTPClient
	if client == nil {
		client = &http.Client{Timeout: 0} // bounded by ctx; follows HF CDN redirects
	}

	for attempt := 0; attempt < 2; attempt++ {
		var existing int64
		if st, err := os.Stat(partPath); err == nil && st.Mode().IsRegular() {
			existing = st.Size()
		}
		if opts.MaxBytes > 0 && existing > opts.MaxBytes {
			_ = os.Remove(partPath)
			existing = 0
		}

		req, err := http.NewRequestWithContext(ctx, http.MethodGet, dlURL, nil)
		if err != nil {
			return err
		}
		req.Header.Set("User-Agent", "inference-mesh/0.5.2")
		if existing > 0 {
			req.Header.Set("Range", fmt.Sprintf("bytes=%d-", existing))
		}

		emit("pulling", existing, 0, "downloading "+art.File)
		resp, err := client.Do(req)
		if err != nil {
			return fmt.Errorf("download %s: %w", art.File, err)
		}

		// Handle stale/complete .part wedged by HTTP 416 or mismatched HTTP 206 Content-Range:
		// discard the stale .part file and retry cleanly from byte 0 once.
		if resp.StatusCode == http.StatusRequestedRangeNotSatisfiable && existing > 0 && attempt == 0 {
			_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
			_ = resp.Body.Close()
			_ = os.Remove(partPath)
			continue
		}
		resumed := resp.StatusCode == http.StatusPartialContent && existing > 0
		if resumed && !contentRangeStartsAt(resp.Header.Get("Content-Range"), existing) {
			_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
			_ = resp.Body.Close()
			_ = os.Remove(partPath)
			if attempt == 0 {
				continue
			}
			return fmt.Errorf("%w: HTTP 206 Content-Range %q did not match resume offset %d", ErrInvalidArtifact, resp.Header.Get("Content-Range"), existing)
		}
		if resp.StatusCode != http.StatusOK && !resumed {
			_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
			_ = resp.Body.Close()
			return fmt.Errorf("download %s failed with HTTP %d", art.File, resp.StatusCode)
		}

		flags := os.O_CREATE | os.O_WRONLY
		var written int64
		if resumed {
			flags |= os.O_APPEND
			written = existing
		} else {
			flags |= os.O_TRUNC
			written = 0
		}
		total := resp.ContentLength
		if total > 0 && resumed {
			total += existing
		}
		if opts.MaxBytes > 0 && total > opts.MaxBytes {
			_ = resp.Body.Close()
			return fmt.Errorf("%w: artifact size %d bytes exceeds disk budget limit %d bytes", ErrDiskBudgetExceeded, total, opts.MaxBytes)
		}

		f, err := os.OpenFile(partPath, flags, 0o644)
		if err != nil {
			_ = resp.Body.Close()
			return err
		}
		buf := make([]byte, 128*1024)
		lastEmit := time.Now()
		var readErr error
		for {
			n, rerr := resp.Body.Read(buf)
			if n > 0 {
				written += int64(n)
				if opts.MaxBytes > 0 && written > opts.MaxBytes {
					_ = f.Close()
					_ = resp.Body.Close()
					_ = os.Remove(partPath)
					return fmt.Errorf("%w: download exceeded disk budget limit (%d bytes)", ErrDiskBudgetExceeded, opts.MaxBytes)
				}
				if _, werr := f.Write(buf[:n]); werr != nil {
					_ = f.Close()
					_ = resp.Body.Close()
					return werr
				}
				if time.Since(lastEmit) >= 250*time.Millisecond {
					emit("pulling", written, total, "downloading "+art.File)
					lastEmit = time.Now()
				}
			}
			if rerr == io.EOF {
				break
			}
			if rerr != nil {
				readErr = rerr
				break
			}
		}
		_ = resp.Body.Close()
		if readErr != nil {
			_ = f.Close()
			return readErr
		}
		if err := f.Sync(); err != nil {
			_ = f.Close()
			return err
		}
		if err := f.Close(); err != nil {
			return err
		}

		// Verify GGUF magic header ("GGUF") and pinned SHA-256/size (covering
		// both fresh and resumed downloads) before atomically committing.
		if err := verifyGGUFMagic(partPath); err != nil {
			_ = os.Remove(partPath)
			return err
		}
		if art.ExpectedBytes > 0 || strings.TrimSpace(art.SHA256) != "" {
			if err := verifyFileDigest(partPath, art.SHA256, art.ExpectedBytes); err != nil {
				_ = os.Remove(partPath)
				return err
			}
		}
		if err := os.Rename(partPath, art.LocalPath); err != nil {
			return err
		}
		emit("pulling", written, written, "downloaded "+art.File)
		return nil
	}
	return fmt.Errorf("download %s failed after resume retry", art.File)
}

func verifyFileDigest(path, expectedSHA256 string, expectedBytes int64) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	if expectedBytes > 0 {
		if st, serr := f.Stat(); serr != nil {
			return serr
		} else if st.Size() != expectedBytes {
			return fmt.Errorf("%w: size mismatch (got %d bytes, expected %d bytes)", ErrChecksumMismatch, st.Size(), expectedBytes)
		}
	}
	want := strings.ToLower(strings.TrimSpace(expectedSHA256))
	if want == "" {
		return nil
	}
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return err
	}
	got := hex.EncodeToString(h.Sum(nil))
	if subtle.ConstantTimeCompare([]byte(got), []byte(want)) != 1 {
		return fmt.Errorf("%w: got sha256=%s, expected %s", ErrChecksumMismatch, got, want)
	}
	return nil
}

func verifyGGUFMagic(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	var hdr [4]byte
	if _, err := io.ReadFull(f, hdr[:]); err != nil {
		return fmt.Errorf("%w: GGUF file too small (%v)", ErrInvalidArtifact, err)
	}
	if string(hdr[:]) != "GGUF" {
		return fmt.Errorf("%w: invalid GGUF magic header %q", ErrInvalidArtifact, string(hdr[:]))
	}
	return nil
}

func downloadHFSnapshot(ctx context.Context, art ResolvedArtifactPath, opts DownloadOptions, emit func(string, int64, int64, string)) error {
	if !art.Resolved || art.LocalPath == "" || art.Repo == "" {
		return fmt.Errorf("%w: missing HF/MLX repo or local path", ErrNoLocalArtifactPath)
	}
	if strings.Contains(art.Repo, "..") || strings.HasPrefix(art.Repo, "-") {
		return fmt.Errorf("%w: unsafe HF repo identifier %q", ErrInvalidArtifact, art.Repo)
	}
	parentDir := filepath.Dir(art.LocalPath)
	if err := os.MkdirAll(parentDir, 0o755); err != nil {
		return err
	}
	stageDir, err := os.MkdirTemp(parentDir, ".snapshot-stage-*")
	if err != nil {
		return err
	}
	defer func() {
		if stageDir != "" {
			_ = os.RemoveAll(stageDir)
		}
	}()
	emit("pulling", 0, 0, "downloading snapshot "+art.Repo)

	var cmd *exec.Cmd
	if bin, err := exec.LookPath("hf"); err == nil {
		cmd = exec.CommandContext(ctx, bin, "download", art.Repo, "--local-dir", stageDir)
	} else if bin, err := exec.LookPath("huggingface-cli"); err == nil {
		cmd = exec.CommandContext(ctx, bin, "download", art.Repo, "--local-dir", stageDir)
	} else if py, err := exec.LookPath("python3"); err == nil {
		cmd = exec.CommandContext(ctx, py, "-c",
			"import sys; from huggingface_hub import snapshot_download; snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2])",
			art.Repo, stageDir)
	} else {
		return fmt.Errorf("no HuggingFace downloader found (install `hf` / `huggingface-cli` or `pip install huggingface_hub`)")
	}
	out, err := cmd.CombinedOutput()
	if err != nil {
		return fmt.Errorf("snapshot download %s failed: %v (%s)", art.Repo, err, strings.TrimSpace(string(out)))
	}
	if opts.MaxBytes > 0 {
		totalBytes := directorySizeBytes(stageDir)
		if totalBytes > opts.MaxBytes {
			return fmt.Errorf("%w: snapshot %s (%d bytes) exceeds disk budget limit (%d bytes)", ErrDiskBudgetExceeded, art.Repo, totalBytes, opts.MaxBytes)
		}
	}
	// Atomically replace any existing snapshot only after budget verification succeeds.
	backupDir := ""
	if _, statErr := os.Stat(art.LocalPath); statErr == nil {
		backupDir = art.LocalPath + ".bak-" + filepath.Base(stageDir)
		if rerr := os.Rename(art.LocalPath, backupDir); rerr != nil {
			return fmt.Errorf("stage existing snapshot backup: %w", rerr)
		}
	}
	if rerr := os.Rename(stageDir, art.LocalPath); rerr != nil {
		if backupDir != "" {
			_ = os.Rename(backupDir, art.LocalPath)
		}
		return fmt.Errorf("commit snapshot directory: %w", rerr)
	}
	stageDir = ""
	if backupDir != "" {
		_ = os.RemoveAll(backupDir)
	}
	emit("pulling", 1, 1, "downloaded snapshot "+art.Repo)
	return nil
}

func directorySizeBytes(root string) int64 {
	var total int64
	_ = filepath.WalkDir(root, func(_ string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		if info, ierr := d.Info(); ierr == nil {
			total += info.Size()
		}
		return nil
	})
	return total
}
