package catalog

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestCuratedGGUFRevisionAndSHA256Verification(t *testing.T) {
	// 1. Verify curated catalog entries carry real pinned revision & SHA-256.
	rp, err := ResolveArtifactPath("qwen2.5-0.5b-instruct", "llama-server", t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if len(rp.Revision) != 40 || len(rp.SHA256) != 64 || rp.ExpectedBytes != 491400032 || rp.VerificationStatus != "pinned_sha256" {
		t.Fatalf("expected pinned provenance metadata on qwen2.5-0.5b-instruct, got %+v", rp)
	}

	payload := append([]byte("GGUF"), []byte("verified-model-weight-bytes-0123456789")...)
	sum := sha256.Sum256(payload)
	wantSHA := hex.EncodeToString(sum[:])
	wantRev := "9217f5db79a29953eb74d5343926648285ec7e67"

	var seenPath string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seenPath = r.URL.Path
		if rng := r.Header.Get("Range"); strings.HasPrefix(rng, "bytes=") {
			var off int
			_, _ = fmt.Sscanf(rng, "bytes=%d-", &off)
			if off > 0 && off < len(payload) {
				w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", off, len(payload)-1, len(payload)))
				w.WriteHeader(http.StatusPartialContent)
				_, _ = w.Write(payload[off:])
				return
			}
		}
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(payload)
	}))
	defer srv.Close()

	// 2. Resumed download with pinned revision & matching SHA-256 succeeds.
	dir := t.TempDir()
	dst := filepath.Join(dir, "model.gguf")
	if err := os.WriteFile(dst+".part", payload[:10], 0o644); err != nil {
		t.Fatal(err)
	}
	art := ResolvedArtifactPath{
		ModelID: "test-model", Runtime: "llama-server", Kind: ArtifactKindGGUFFile,
		Repo: "Org/Repo", File: "model.gguf", Revision: wantRev,
		SHA256: wantSHA, ExpectedBytes: int64(len(payload)),
		LocalPath: dst, Resolved: true, VerificationStatus: "pinned_sha256",
	}
	if err := DownloadArtifact(context.Background(), art, DownloadOptions{GGUFBaseURL: srv.URL}); err != nil {
		t.Fatalf("resumed verified download failed: %v", err)
	}
	if !strings.Contains(seenPath, "/resolve/"+wantRev+"/") {
		t.Fatalf("expected pinned revision in URL path, got %q", seenPath)
	}

	// 3. Corrupted .part file fails closed with ErrChecksumMismatch and never installs dst.
	dirBad := t.TempDir()
	dstBad := filepath.Join(dirBad, "model.gguf")
	if err := os.WriteFile(dstBad+".part", []byte("GGUFXXXXXX"), 0o644); err != nil {
		t.Fatal(err)
	}
	artBad := art
	artBad.LocalPath = dstBad
	err = DownloadArtifact(context.Background(), artBad, DownloadOptions{GGUFBaseURL: srv.URL})
	if !errors.Is(err, ErrChecksumMismatch) {
		t.Fatalf("expected ErrChecksumMismatch on corrupted resumed download, got %v", err)
	}
	if _, statErr := os.Stat(dstBad); statErr == nil {
		t.Fatal("corrupted artifact must not be committed to final path")
	}
	if _, statErr := os.Stat(dstBad + ".part"); statErr == nil {
		t.Fatal("corrupted .part file must be removed on checksum mismatch")
	}
}
