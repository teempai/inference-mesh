// Package ui serves the embedded local-only web dashboard at /ui. The page
// uses no external CDNs, fonts, telemetry, or network requests: all assets are
// inline and data is polled from the same local origin only.
package ui

import (
	"crypto/subtle"
	"encoding/json"
	"net/http"
	"strings"
	"sync"
	"time"
)

// Data is the dashboard snapshot rendered by the UI.
type Data struct {
	SchemaVersion      int            `json:"schema_version"`
	Version            string         `json:"version"`
	LocalOnly          bool           `json:"local_only"`
	ClientAuthRequired bool           `json:"client_auth_required,omitempty"`
	GeneratedAt        time.Time      `json:"generated_at"`
	Nodes              []NodeCard     `json:"nodes"`
	Runnable           []ModelCard    `json:"runnable"`
	Placements         []PlacementRow `json:"placements"`
	ActiveLoads        []LoadProgress `json:"active_loads,omitempty"`
	Metrics            MetricsCard    `json:"metrics"`
	// Leader and cluster view for zero-SPOF visibility.
	MeshName       string `json:"mesh_name"`
	Leader         string `json:"leader"`
	LeaderEndpoint string `json:"leader_endpoint,omitempty"`
	IsLeader       bool   `json:"is_leader"`
	LeaderHealthy  bool   `json:"leader_healthy"`
	Term           uint64 `json:"term,omitempty"`
	GatewayURL     string `json:"gateway_url,omitempty"`
}

// NodeCard is one fleet row.
type NodeCard struct {
	ID          string   `json:"id"`
	Role        string   `json:"role"`
	State       string   `json:"state"`
	OwnerBusy   bool     `json:"owner_busy"`
	MemoryGB    float64  `json:"memory_gb"`
	Bandwidth   float64  `json:"bandwidth_gbs"`
	Tags        []string `json:"tags"`
	Runtimes    []string `json:"runtimes"`
	DrainReason string   `json:"drain_reason,omitempty"`
	OnBattery   bool     `json:"on_battery,omitempty"`
	Transient   bool     `json:"transient,omitempty"`
}

// LoadProgress mirrors live download/load progress in the UI.
type LoadProgress struct {
	ModelID    string  `json:"model_id"`
	Runtime    string  `json:"runtime"`
	Phase      string  `json:"phase"`
	BytesDone  int64   `json:"bytes_done,omitempty"`
	BytesTotal int64   `json:"bytes_total,omitempty"`
	Percent    float64 `json:"percent,omitempty"`
	Message    string  `json:"message,omitempty"`
}

// ModelCard is one runnable model row.
type ModelCard struct {
	ID                string   `json:"id"`
	Strategy          string   `json:"strategy"`
	RequiredMemoryGB  float64  `json:"required_memory_gb"`
	DiskRequirementGB float64  `json:"disk_requirement_gb,omitempty"`
	EstimatedTokPerS  float64  `json:"estimated_tok_per_sec"`
	EligibleNodes     []string `json:"eligible_nodes"`
	Downloaded        bool     `json:"downloaded"`
	Loaded            bool     `json:"loaded"`
	Capabilities      []string `json:"capabilities"`
}

// PlacementRow shows active placement state.
type PlacementRow struct {
	ModelID  string   `json:"model_id"`
	Strategy string   `json:"strategy"`
	Nodes    []string `json:"nodes"`
	Primary  string   `json:"primary_node,omitempty"`
}

// MetricsCard holds live router counters rendered in the dashboard.
type MetricsCard struct {
	Requests        int64   `json:"requests"`
	QueueDepth      int     `json:"queue_depth"`
	ActiveRequests  int     `json:"active_requests"`
	QueueLatencyMs  int64   `json:"queue_latency_ms"`
	PrefixHitRate   float64 `json:"prefix_cache_hit_rate"`
	TokensPerSecond float64 `json:"tokens_per_second"`
}

// Provider supplies live dashboard data.
type Provider interface {
	DashboardData() Data
}

// ProviderFunc adapts a function to Provider.
type ProviderFunc func() Data

// DashboardData implements Provider.
func (f ProviderFunc) DashboardData() Data { return f() }

// Dashboard is an http.Handler serving the embedded UI and its local JSON feed.
type Dashboard struct {
	mu         sync.RWMutex
	provider   Provider
	title      string
	clientKeys []string
}

// SetClientKeys configures client credentials required before /ui/data.json
// returns full fleet topology and model metadata. When empty (default on
// loopback), /ui/data.json returns full data directly.
func (d *Dashboard) SetClientKeys(keys []string) {
	clean := make([]string, 0, len(keys))
	for _, k := range keys {
		if t := strings.TrimSpace(k); t != "" {
			clean = append(clean, t)
		}
	}
	d.mu.Lock()
	d.clientKeys = clean
	d.mu.Unlock()
}

func (d *Dashboard) hasClientAuth(r *http.Request) (required bool, authorized bool) {
	d.mu.RLock()
	keys := d.clientKeys
	d.mu.RUnlock()
	if len(keys) == 0 {
		return false, true
	}
	token := strings.TrimSpace(r.Header.Get("X-API-Key"))
	if token == "" {
		auth := strings.TrimSpace(r.Header.Get("Authorization"))
		if len(auth) > 7 && strings.EqualFold(auth[:7], "Bearer ") {
			token = strings.TrimSpace(auth[7:])
		}
	}
	if token == "" {
		return true, false
	}
	for _, k := range keys {
		if subtle.ConstantTimeCompare([]byte(token), []byte(k)) == 1 {
			return true, true
		}
	}
	return true, false
}

// NewDashboard creates a dashboard handler.
func NewDashboard(provider Provider) *Dashboard {
	if provider == nil {
		provider = ProviderFunc(func() Data {
			return Data{SchemaVersion: 1, LocalOnly: true, GeneratedAt: time.Now().UTC()}
		})
	}
	return &Dashboard{provider: provider, title: "inference-mesh dashboard"}
}

// SetProvider swaps the live data provider safely.
func (d *Dashboard) SetProvider(p Provider) {
	if p == nil {
		return
	}
	d.mu.Lock()
	d.provider = p
	d.mu.Unlock()
}

func (d *Dashboard) data() Data {
	d.mu.RLock()
	p := d.provider
	d.mu.RUnlock()
	out := p.DashboardData()
	out.SchemaVersion = 1
	out.LocalOnly = true
	if out.GeneratedAt.IsZero() {
		out.GeneratedAt = time.Now().UTC()
	}
	return out
}

// ServeHTTP serves /ui (HTML), /ui/ (HTML), and /ui/data.json (JSON).
func (d *Dashboard) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusMethodNotAllowed)
		_, _ = w.Write([]byte(`{"error":{"code":"method_not_allowed","message":"UI supports GET only","component":"ui","remediation":["GET /ui"]}}`))
		return
	}
	path := strings.TrimSuffix(r.URL.Path, "/")
	switch path {
	case "/ui", "":
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Header().Set("Cache-Control", "no-store")
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("X-Mesh-Local-Only", "true")
		w.Header().Set("Content-Security-Policy", "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(indexHTML))
	case "/ui/data.json":
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Cache-Control", "no-store")
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("X-Mesh-Local-Only", "true")
		full := d.data()
		if reqAuth, ok := d.hasClientAuth(r); reqAuth && !ok {
			// Return only minimal bootstrap flags so unauthenticated LAN
			// callers cannot scrape node IDs, topology, or model inventory.
			w.WriteHeader(http.StatusOK)
			_ = json.NewEncoder(w).Encode(Data{
				SchemaVersion:      1,
				Version:            full.Version,
				LocalOnly:          true,
				ClientAuthRequired: true,
				GeneratedAt:        full.GeneratedAt,
			})
			return
		}
		w.WriteHeader(http.StatusOK)
		_ = json.NewEncoder(w).Encode(full)
	default:
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusNotFound)
		_, _ = w.Write([]byte(`{"error":{"code":"unknown_route","message":"unknown UI route","component":"ui","remediation":["GET /ui","GET /ui/data.json"]}}`))
	}
}

const indexHTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>inference-mesh — local fleet dashboard &amp; chat</title>
<style>
:root { color-scheme: dark; }
* { box-sizing: border-box; }
body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: #0b1020; color: #e6edf7; }
header { padding: 16px 24px; border-bottom: 1px solid #1e2a44; display: flex; gap: 14px; justify-content: space-between; align-items: center; flex-wrap: wrap; }
h1 { font-size: 20px; margin: 0; }
.badges { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
.badge { background: #12351f; color: #7ef0a1; border: 1px solid #1f6b3a; border-radius: 999px; padding: 4px 10px; font-size: 12px; }
.badge.leader { background: #1b2a55; color: #9dbcff; border-color: #3156a8; }
.badge.warn { background: #3a2a12; color: #ffd58a; border-color: #7a571d; }
nav { display: flex; gap: 6px; padding: 10px 24px 0; }
nav button { background: #111a30; color: #b9c8e3; border: 1px solid #1e2a44; border-radius: 8px 8px 0 0; padding: 9px 16px; cursor: pointer; font-size: 13px; }
nav button.active { background: #182544; color: #fff; border-color: #3156a8; }
main { padding: 18px 24px 28px; display: grid; gap: 18px; }
.panel { display: none; gap: 18px; }
.panel.active { display: grid; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; }
.card { background: #111a30; border: 1px solid #1e2a44; border-radius: 12px; padding: 14px 16px; }
.card h2 { font-size: 13px; text-transform: uppercase; letter-spacing: .06em; color: #8ea3c6; margin: 0 0 8px; }
.metric { font-size: 24px; font-weight: 650; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #1b2740; }
th { color: #8ea3c6; font-weight: 600; }
.pill { padding: 2px 8px; border-radius: 999px; background: #1a2a4a; font-size: 11px; display: inline-block; }
.pill.loaded { background: #12351f; color: #7ef0a1; border: 1px solid #1f6b3a; }
.pill.downloaded { background: #1b2a55; color: #9dbcff; border: 1px solid #3156a8; }
.pill.available { background: #1e2438; color: #b9c8e3; border: 1px solid #2e3b5c; }
.pill.busy { background: #3a2a12; color: #ffd58a; }
.pill.drain { background: #3a1620; color: #ff9eb5; }
.progress-wrap { background: #0c1427; border: 1px solid #23345a; border-radius: 8px; height: 8px; overflow: hidden; margin-top: 6px; }
.progress-bar { height: 100%; background: linear-gradient(90deg, #2b64e8, #63d49b); transition: width .25s ease; }
.load-item { padding: 8px 10px; border: 1px solid #1e2a44; border-radius: 8px; background: #0f172b; margin-bottom: 8px; font-size: 13px; }
footer { padding: 16px 24px; color: #7d90b3; font-size: 12px; }
.chat-layout { display: grid; grid-template-columns: 240px minmax(0, 1fr); gap: 16px; min-height: 520px; }
.conv-list { display: grid; gap: 8px; align-content: start; min-width: 0; overflow: hidden; }
.conv-list > * { min-width: 0; max-width: 100%; }
#conversations { display: grid; gap: 6px; min-width: 0; }
.conv-item { padding: 9px 10px; border: 1px solid #1e2a44; border-radius: 8px; background: #0f172b; cursor: pointer; font-size: 12px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 100%; }
.conv-item.active { border-color: #3156a8; background: #182544; }
.chat-box { display: flex; flex-direction: column; gap: 10px; min-height: 0; min-width: 0; }
.chat-toolbar { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
select, input[type=text], input[type=password], textarea, button.primary { background: #0f172b; color: #e6edf7; border: 1px solid #263659; border-radius: 8px; padding: 8px 10px; font: inherit; font-size: 13px; }
button.primary { background: #2453b8; border-color: #3c6fe0; cursor: pointer; }
button.secondary { background: #131e38; color: #d5e1f6; border: 1px solid #263659; border-radius: 8px; padding: 8px 10px; cursor: pointer; font-size: 13px; }
button:disabled { opacity: .55; cursor: not-allowed; }
.messages { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 10px; padding: 12px; border: 1px solid #1e2a44; border-radius: 10px; background: #0c1427; min-height: 340px; max-height: 60vh; }
.msg { max-width: 85%; padding: 10px 12px; border-radius: 10px; white-space: pre-wrap; overflow-wrap: anywhere; font-size: 14px; line-height: 1.45; }
.msg.user { align-self: flex-end; background: #1c3d86; }
.msg.assistant { align-self: flex-start; background: #16223d; border: 1px solid #23345a; }
.msg.system { align-self: center; font-size: 12px; color: #8ea3c6; background: transparent; }
.composer { display: flex; gap: 8px; }
.composer textarea { flex: 1; min-height: 56px; max-height: 180px; resize: vertical; }
.status { font-size: 12px; color: #8ea3c6; }
@media (max-width: 760px) { .chat-layout { grid-template-columns: 1fr; } .conv-list { grid-auto-flow: column; overflow-x: auto; } }
</style>
</head>
<body>
<header>
  <h1>inference-mesh <span id="ver"></span></h1>
  <div class="badges">
    <span class="badge leader" id="leader-badge">leader: connecting…</span>
    <span class="badge">strictly local-only · zero cloud overflow</span>
  </div>
</header>
<nav>
  <button id="tab-dashboard" class="active" type="button">Dashboard</button>
  <button id="tab-chat" type="button">Built-in Chat</button>
</nav>
<main>
  <div id="panel-dashboard" class="panel active">
    <section class="grid" id="metrics"></section>
    <section class="card" id="loads-card" style="display:none">
      <h2>Active downloads &amp; model loads</h2>
      <div id="loads"></div>
    </section>
    <section class="card">
      <h2>Fleet topology</h2>
      <table><thead><tr><th>Node</th><th>Role</th><th>State</th><th>Owner</th><th>Drain</th><th>Memory</th><th>Bandwidth</th><th>Tags</th><th>Runtimes</th></tr></thead><tbody id="nodes"></tbody></table>
    </section>
    <section class="card">
      <h2>Runnable model catalog</h2>
      <table><thead><tr><th>Model</th><th>Status</th><th>Strategy</th><th>Memory GB</th><th>Est tok/s</th><th>Eligible nodes</th></tr></thead><tbody id="models"></tbody></table>
    </section>
    <section class="card">
      <h2>Active placements</h2>
      <table><thead><tr><th>Model</th><th>Strategy</th><th>Nodes</th><th>Primary</th></tr></thead><tbody id="placements"></tbody></table>
    </section>
  </div>

  <div id="panel-chat" class="panel">
    <div class="chat-layout">
      <aside class="card conv-list">
        <h2>Conversations <span class="pill" id="storage-pill">localStorage</span></h2>
        <button class="primary" id="new-chat" type="button">New conversation</button>
        <div id="conversations"></div>
        <label class="status" style="display:flex;gap:6px;align-items:center;cursor:pointer"><input type="checkbox" id="ephemeral-mode"> Ephemeral session (don't save)</label>
        <div class="status" id="chat-status">Ready · history stays in this browser</div>
      </aside>
      <section class="card chat-box">
        <div class="chat-toolbar">
          <label class="status" for="model-select">Model</label>
          <select id="model-select"><option value="auto">auto</option></select>
          <label class="status" for="cap-select">Capability</label>
          <select id="cap-select"><option value="auto">auto</option></select>
          <input type="password" id="client-key" placeholder="Client API key (session only)" autocomplete="off" style="display:none;min-width:190px">
          <button class="secondary" id="clear-chat" type="button">Clear stored chat</button>
        </div>
        <div class="messages" id="messages"></div>
        <div class="composer">
          <textarea id="prompt" placeholder="Message the local mesh (streams over /v1/chat/completions)"></textarea>
          <button class="primary" id="send" type="button">Send</button>
        </div>
      </section>
    </div>
  </div>
</main>
<footer>Data refreshes from local /ui/data.json every 3s. Chat streams from /v1/chat/completions with SSE and auto-reconnects across leader failover. Conversation history is stored only in browser localStorage. No external requests.</footer>
<script>
const esc = (v) => String(v ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const $ = (id) => document.getElementById(id);

// ---------- Tabs ----------
function showTab(tab) {
  const isChat = tab === 'chat';
  $('panel-dashboard').classList.toggle('active', !isChat);
  $('panel-chat').classList.toggle('active', isChat);
  $('tab-dashboard').classList.toggle('active', !isChat);
  $('tab-chat').classList.toggle('active', isChat);
}
$('tab-dashboard').addEventListener('click', () => showTab('dashboard'));
$('tab-chat').addEventListener('click', () => showTab('chat'));

// ---------- Dashboard ----------
function renderLeader(d) {
  const badge = $('leader-badge');
  const leader = d.leader || (d.leader_id || '');
  if (leader) {
    badge.textContent = (d.is_leader ? 'leader (this node): ' : 'leader: ') + leader + (d.leader_endpoint ? ' · ' + d.leader_endpoint : '');
    badge.className = 'badge leader';
  } else {
    badge.textContent = 'leader: electing / unavailable';
    badge.className = 'badge warn';
  }
}
async function refresh() {
  try {
    const res = await fetch('/ui/data.json', {cache: 'no-store', headers: authHeaders()});
    const d = await res.json();
    $('ver').textContent = d.version || '';
    renderLeader(d);
    const m = d.metrics || {};
    $('metrics').innerHTML = [
      ['Requests', m.requests ?? 0], ['Queue depth', m.queue_depth ?? 0],
      ['Active', m.active_requests ?? 0], ['Queue latency ms', m.queue_latency_ms ?? 0],
      ['Prefix cache hit %', ((m.prefix_cache_hit_rate || 0) * 100).toFixed(1)],
      ['tok/s', (m.tokens_per_second || 0).toFixed(1)]
    ].map(([k,v]) => '<div class="card"><h2>' + esc(k) + '</h2><div class="metric">' + esc(v) + '</div></div>').join('');
    const loads = d.active_loads || [];
    const loadsCard = $('loads-card');
    if (loads.length) {
      loadsCard.style.display = 'block';
      $('loads').innerHTML = loads.map(l => {
        const pct = Math.max(0, Math.min(100, Number(l.percent || 0)));
        const bytes = l.bytes_total ? (' · ' + (l.bytes_done / 1e9).toFixed(2) + '/' + (l.bytes_total / 1e9).toFixed(2) + ' GB') : '';
        return '<div class="load-item"><strong>' + esc(l.model_id) + '</strong> <span class="pill">' + esc(l.phase) + '</span> ' +
          '<span class="status">' + esc(l.message || l.runtime) + esc(bytes) + ' (' + pct.toFixed(0) + '%)</span>' +
          '<div class="progress-wrap"><div class="progress-bar" style="width:' + pct.toFixed(1) + '%"></div></div></div>';
      }).join('');
    } else {
      loadsCard.style.display = 'none';
    }
    $('nodes').innerHTML = (d.nodes || []).map(n =>
      '<tr><td>' + esc(n.id) + '</td><td>' + esc(n.role) + '</td><td><span class="pill">' + esc(n.state) + '</span></td><td>' +
      (n.owner_busy ? '<span class="pill busy">busy</span>' : 'free') + '</td><td>' +
      (n.drain_reason ? '<span class="pill drain">' + esc(n.drain_reason) + '</span>' : '—') + '</td><td>' + (n.memory_gb || 0).toFixed(1) + ' GB</td><td>' +
      (n.bandwidth_gbs || 0).toFixed(0) + ' GB/s</td><td>' + esc((n.tags || []).join(', ')) + '</td><td>' + esc((n.runtimes || []).join(', ')) + '</td></tr>').join('');
    $('models').innerHTML = (d.runnable || []).map(x => {
      let st = '<span class="pill available">Available' + (x.disk_requirement_gb ? ' (~' + x.disk_requirement_gb.toFixed(1) + ' GB)' : '') + '</span>';
      if (x.loaded) st = '<span class="pill loaded">Loaded</span>';
      else if (x.downloaded) st = '<span class="pill downloaded">On disk</span>';
      return '<tr><td>' + esc(x.id) + '</td><td>' + st + '</td><td>' + esc(x.strategy) + '</td><td>' + (x.required_memory_gb || 0).toFixed(1) + '</td><td>' +
      (x.estimated_tok_per_sec || 0).toFixed(1) + '</td><td>' + esc((x.eligible_nodes || []).join(', ')) + '</td></tr>';
    }).join('');
    $('placements').innerHTML = (d.placements || []).map(p =>
      '<tr><td>' + esc(p.model_id) + '</td><td>' + esc(p.strategy) + '</td><td>' + esc((p.nodes || []).join(', ')) + '</td><td>' + esc(p.primary_node) + '</td></tr>').join('');
    if (d.client_auth_required) {
      $('client-key').style.display = 'inline-block';
    }
  } catch (e) { /* local daemon unavailable during leader failover; retry on next interval */ }
}

// ---------- Stateless built-in chat (localStorage or ephemeral in-memory; API key in sessionStorage only) ----------
const CHAT_STORAGE_NAME = 'inference-mesh-conversations-v1';
const SESSION_KEY_STORAGE = 'inference-mesh-client-key-session';
let ephemeralMode = false;
let store = { conversations: [], activeId: null };
function getClientKey() {
  try { return (sessionStorage.getItem(SESSION_KEY_STORAGE) || '').trim(); } catch (e) { return ''; }
}
function authHeaders(extra) {
  const h = Object.assign({}, extra || {});
  const k = getClientKey();
  if (k) h['Authorization'] = 'Bearer ' + k;
  return h;
}
function loadStore() {
  if (ephemeralMode) {
    if (!store.conversations.length) newConversation();
    return;
  }
  try {
    const raw = localStorage.getItem(CHAT_STORAGE_NAME);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed && Array.isArray(parsed.conversations)) store = parsed;
    }
  } catch (e) { store = { conversations: [], activeId: null }; }
  if (!store.conversations.length) newConversation();
  if (!store.activeId || !store.conversations.find(c => c.id === store.activeId)) store.activeId = store.conversations[0].id;
}
function saveStore() {
  if (ephemeralMode) return;
  try { localStorage.setItem(CHAT_STORAGE_NAME, JSON.stringify(store)); } catch (e) { /* storage disabled */ }
}
function activeConversation() {
  return store.conversations.find(c => c.id === store.activeId);
}
function newConversation() {
  const id = 'c-' + Date.now() + '-' + Math.random().toString(36).slice(2, 8);
  const conv = { id, title: 'New chat', createdAt: Date.now(), messages: [] };
  store.conversations.unshift(conv);
  store.activeId = id;
  saveStore();
  return conv;
}
function renderConversations() {
  $('conversations').innerHTML = store.conversations.map(c =>
    '<div class="conv-item ' + (c.id === store.activeId ? 'active' : '') + '" data-id="' + esc(c.id) + '">' + esc(c.title || 'Chat') + '</div>').join('');
  $('conversations').querySelectorAll('.conv-item').forEach(el => el.addEventListener('click', () => {
    store.activeId = el.getAttribute('data-id');
    saveStore();
    renderConversations();
    renderMessages();
  }));
}
function renderMessages() {
  const conv = activeConversation();
  const box = $('messages');
  if (!conv) { box.innerHTML = ''; return; }
  box.innerHTML = conv.messages.map(m =>
    '<div class="msg ' + esc(m.role) + '">' + esc(m.content || '') + '</div>').join('');
  box.scrollTop = box.scrollHeight;
}
function persistAndRender() { saveStore(); renderConversations(); renderMessages(); }

async function loadModels() {
  try {
    const res = await fetch('/v1/models', {cache: 'no-store', headers: authHeaders()});
    if (res.status === 401) {
      $('client-key').style.display = 'inline-block';
      $('chat-status').textContent = 'Client API key required (paste key from cluster.json or MESH_CLIENT_KEYS)';
      return;
    }
    const data = await res.json();
    const select = $('model-select');
    const seen = new Set();
    select.innerHTML = '';
    const add = (value, label) => {
      if (!value || seen.has(value)) return;
      seen.add(value);
      const opt = document.createElement('option');
      opt.value = value; opt.textContent = label || value;
      select.appendChild(opt);
    };
    add('auto', 'auto (best ready / fast starter)');
    (data.data || []).forEach(m => {
      const tag = m.loaded ? ' [Loaded]' : (m.downloaded ? ' [On disk]' : ' [Available]');
      add(m.id, m.id + tag);
    });
    Object.keys(data.aliases || {}).forEach(alias => {
      if (alias === 'auto' || alias === 'default' || alias === 'chat' || alias.startsWith('model:')) return;
      add(alias, alias + ' → ' + data.aliases[alias]);
    });
    const capSelect = $('cap-select');
    capSelect.innerHTML = '<option value="auto">auto</option>';
    try {
      const cres = await fetch('/v1/capabilities', {cache: 'no-store', headers: authHeaders()});
      const cdata = await cres.json();
      (cdata.data || []).forEach(c => {
        if (!c || !c.name || !c.available) return;
        const opt = document.createElement('option');
        opt.value = c.name; opt.textContent = c.name;
        capSelect.appendChild(opt);
      });
    } catch (e) { /* models remain usable with auto capability */ }
  } catch (e) { setTimeout(loadModels, 3000); }
}

function parseSSELine(line) {
  if (!line.startsWith('data:')) return null;
  const payload = line.slice(5).trim();
  if (!payload) return null;
  if (payload === '[DONE]') return { done: true };
  try { return { obj: JSON.parse(payload) }; } catch (e) { return null; }
}

async function streamChat(conv, requestPayload, capability, assistantMsg, onDelta) {
  let receivedToken = false;
  for (let attempt = 0; attempt < 4; attempt++) {
    const controller = new AbortController();
    try {
      $('chat-status').textContent = attempt === 0 ? 'Streaming…' : 'Reconnecting across leader failover (attempt ' + (attempt + 1) + ')…';
      const headers = authHeaders({'Content-Type': 'application/json', 'Accept': 'text/event-stream'});
      if (capability && capability !== 'auto') headers['X-QoS-Capability'] = capability;
      const res = await fetch('/v1/chat/completions', {
        method: 'POST',
        headers: headers,
        body: JSON.stringify(requestPayload),
        signal: controller.signal,
        cache: 'no-store'
      });
      if (!res.ok) {
        if (res.status === 401) {
          $('client-key').style.display = 'inline-block';
          throw new Error('401 Unauthorized — enter client API key from cluster.json or MESH_CLIENT_KEYS');
        }
        if (res.status >= 500 && !receivedToken) throw new Error('HTTP ' + res.status);
        const txt = await res.text();
        throw new Error(txt || ('HTTP ' + res.status));
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let sawDone = false;
      while (true) {
        const {done, value} = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, {stream: true});
        let idx;
        while ((idx = buffer.indexOf('\n')) >= 0) {
          const line = buffer.slice(0, idx).trim();
          buffer = buffer.slice(idx + 1);
          const parsed = parseSSELine(line);
          if (!parsed) continue;
          if (parsed.done) { sawDone = true; break; }
          const obj = parsed.obj;
          if (obj && obj.error) throw new Error(typeof obj.error === 'string' ? obj.error : (obj.error.message || 'stream error'));
          if (obj && Array.isArray(obj.choices) && obj.choices.length) {
            const c = obj.choices[0] || {};
            const delta = c.delta || c.message || {};
            let piece = delta.content;
            if (typeof piece !== 'string' && typeof c.text === 'string') piece = c.text;
            if (typeof piece === 'string' && piece.length) {
              receivedToken = true;
              assistantMsg.content += piece;
              onDelta();
            }
          }
        }
        if (sawDone) break;
      }
      if (sawDone || receivedToken) {
        $('chat-status').textContent = 'Ready · history stays in this browser';
        return;
      }
      throw new Error('stream ended before first token');
    } catch (err) {
      if (receivedToken) {
        $('chat-status').textContent = 'Stream interrupted after partial response; retry send to continue';
        return;
      }
      if (attempt === 3) {
        $('chat-status').textContent = 'Reconnect failed: ' + (err && err.message ? err.message : err);
        assistantMsg.content = '[local mesh unavailable: ' + (err && err.message ? err.message : 'connection failed') + ']';
        onDelta();
        return;
      }
      await new Promise(r => setTimeout(r, 350 * (attempt + 1)));
    }
  }
}

async function sendMessage() {
  const input = $('prompt');
  const text = input.value.trim();
  if (!text) return;
  const conv = activeConversation();
  const model = $('model-select').value || 'auto';
  const capability = $('cap-select').value || 'auto';
  if (conv.messages.length === 0) conv.title = text.slice(0, 40);
  conv.messages.push({role: 'user', content: text});
  const assistantMsg = {role: 'assistant', content: ''};
  conv.messages.push(assistantMsg);
  input.value = '';
  persistAndRender();
  const payload = {
    model: model,
    stream: true,
    messages: conv.messages.filter(m => m !== assistantMsg).map(m => ({role: m.role, content: m.content}))
  };
  $('send').disabled = true;
  try {
    await streamChat(conv, payload, capability, assistantMsg, () => { saveStore(); renderMessages(); });
  } finally {
    $('send').disabled = false;
    persistAndRender();
  }
}

$('send').addEventListener('click', sendMessage);
$('prompt').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
});
$('new-chat').addEventListener('click', () => { newConversation(); persistAndRender(); });
$('clear-chat').addEventListener('click', () => {
  try { localStorage.removeItem(CHAT_STORAGE_NAME); } catch (e) {}
  store = { conversations: [], activeId: null };
  loadStore();
  persistAndRender();
});
$('ephemeral-mode').addEventListener('change', (e) => {
  ephemeralMode = !!e.target.checked;
  $('storage-pill').textContent = ephemeralMode ? 'ephemeral' : 'localStorage';
  $('chat-status').textContent = ephemeralMode ? 'Ephemeral session · messages stay in memory only' : 'Ready · history stays in this browser';
  if (ephemeralMode) {
    store = { conversations: [], activeId: null };
    newConversation();
    renderConversations();
    renderMessages();
  } else {
    loadStore();
    renderConversations();
    renderMessages();
  }
});
$('client-key').value = getClientKey();
$('client-key').addEventListener('change', (e) => {
  const v = (e.target.value || '').trim();
  try {
    if (v) sessionStorage.setItem(SESSION_KEY_STORAGE, v);
    else sessionStorage.removeItem(SESSION_KEY_STORAGE);
  } catch (err) {}
  loadModels();
  refresh();
});

loadStore();
renderConversations();
renderMessages();
loadModels();
refresh(); setInterval(refresh, 3000);
</script>
</body>
</html>
`
