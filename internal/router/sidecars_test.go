package router

import (
	"bytes"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/teempai/inference-mesh/internal/policy"
)

func TestSidecarEndpointsFailClosedWhenDisabledAndProxyWhenEnabled(t *testing.T) {
	// Mock local sidecar backend serving TTS audio, STT multipart transcription, and ImageGen JSON.
	sidecarBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/audio/speech":
			w.Header().Set("Content-Type", "audio/mpeg")
			_, _ = w.Write([]byte("ID3-MOCK-MP3-AUDIO-BYTES"))
		case "/v1/audio/transcriptions":
			if !strings.HasPrefix(r.Header.Get("Content-Type"), "multipart/form-data") {
				http.Error(w, "missing multipart", http.StatusBadRequest)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"text":"hello local mesh"}`))
		case "/v1/images/generations":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"data":[{"b64_json":"iVBORw0KGgo="}]}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer sidecarBackend.Close()

	prov := NewStaticProvider(FleetSnapshot{
		Nodes: []NodeView{
			{
				ID: "sidecar-box", URL: sidecarBackend.URL, State: "approved", Healthy: true,
				Tags: []string{"local", "approved", "tts", "stt", "image"}, Runtime: "speaches",
				BandwidthGBs: 900,
			},
		},
	})

	// 1. Disabled by default -> 503 sidecar_disabled with actionable remediation.
	srvOff, err := NewServer(Config{Policy: DefaultPolicy(), Provider: prov})
	if err != nil {
		t.Fatal(err)
	}
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/v1/audio/speech", strings.NewReader(`{"model":"kokoro-82m","input":"hi"}`))
	req.Header.Set("Content-Type", "application/json")
	srvOff.ServeHTTP(rec, req)
	if rec.Code != http.StatusServiceUnavailable || !strings.Contains(rec.Body.String(), "sidecar_disabled") {
		t.Fatalf("expected 503 sidecar_disabled when disabled, got %d %s", rec.Code, rec.Body.String())
	}

	// 2. Enabled -> TTS, STT (multipart), and ImageGen all proxy cleanly.
	polOn := DefaultPolicy()
	sc := policy.DefaultSidecars()
	sc.Enabled, sc.TTS, sc.STT, sc.Image = true, true, true, true
	polOn.Sidecars = &sc
	srvOn, err := NewServer(Config{Policy: polOn, Provider: prov})
	if err != nil {
		t.Fatal(err)
	}

	// TTS binary audio passthrough
	recTTS := httptest.NewRecorder()
	reqTTS := httptest.NewRequest(http.MethodPost, "/v1/audio/speech", strings.NewReader(`{"model":"kokoro-82m","input":"hello"}`))
	reqTTS.Header.Set("Content-Type", "application/json")
	srvOn.ServeHTTP(recTTS, reqTTS)
	if recTTS.Code != http.StatusOK || recTTS.Header().Get("Content-Type") != "audio/mpeg" || recTTS.Body.String() != "ID3-MOCK-MP3-AUDIO-BYTES" {
		t.Fatalf("TTS proxy failed: code=%d ct=%q body=%q", recTTS.Code, recTTS.Header().Get("Content-Type"), recTTS.Body.String())
	}

	// STT multipart passthrough
	var mpBuf bytes.Buffer
	mw := multipart.NewWriter(&mpBuf)
	fw, _ := mw.CreateFormFile("file", "clip.wav")
	_, _ = io.WriteString(fw, "RIFF-FAKE-WAV")
	_ = mw.WriteField("model", "whisper-large-v3-turbo")
	_ = mw.Close()
	recSTT := httptest.NewRecorder()
	reqSTT := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", &mpBuf)
	reqSTT.Header.Set("Content-Type", mw.FormDataContentType())
	srvOn.ServeHTTP(recSTT, reqSTT)
	if recSTT.Code != http.StatusOK || !strings.Contains(recSTT.Body.String(), "hello local mesh") {
		t.Fatalf("STT proxy failed: code=%d body=%q", recSTT.Code, recSTT.Body.String())
	}

	// ImageGen JSON passthrough
	recImg := httptest.NewRecorder()
	reqImg := httptest.NewRequest(http.MethodPost, "/v1/images/generations", strings.NewReader(`{"model":"flux-schnell-4bit","prompt":"sunset over mountains"}`))
	reqImg.Header.Set("Content-Type", "application/json")
	srvOn.ServeHTTP(recImg, reqImg)
	if recImg.Code != http.StatusOK || !strings.Contains(recImg.Body.String(), "b64_json") || recImg.Header().Get("X-Mesh-Sidecar") != "image" {
		t.Fatalf("ImageGen proxy failed: code=%d hdr=%q body=%q", recImg.Code, recImg.Header().Get("X-Mesh-Sidecar"), recImg.Body.String())
	}
}
