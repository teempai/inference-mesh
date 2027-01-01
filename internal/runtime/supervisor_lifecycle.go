package runtime

import (
	"context"
	"errors"
	"fmt"
	"math/rand"
	"sort"
	"strings"
	"time"
)

// crashState tracks rapid crash history and restart backoff for one model.
type crashState struct {
	crashes        []time.Time
	lastError      string
	restarts       int
	lastBackoffMs  int64
	pendingRestart bool
	circuitOpenAt  time.Time
}

func memoryForSpec(spec LaunchSpec) (vramGB, ramGB float64) {
	vram := spec.EstimatedVRAMGB
	if vram <= 0 {
		vram = spec.EstimatedMemoryGB
	}
	ram := spec.EstimatedRAMGB
	if ram <= 0 {
		ram = spec.EstimatedMemoryGB
	}
	return vram, ram
}

func isP0Priority(p string) bool {
	p = strings.ToLower(strings.TrimSpace(p))
	return p == "p0" || p == "0"
}

// computeBackoffLocked computes exponential backoff with jitter for the given
// 1-based rapid crash attempt. Caller holds s.mu.
func (s *Supervisor) computeBackoffLocked(attempt int) time.Duration {
	if attempt < 1 {
		attempt = 1
	}
	base := s.cfg.CrashBackoffBase
	max := s.cfg.CrashBackoffMax
	delay := base
	for i := 1; i < attempt; i++ {
		if delay >= max/2 {
			delay = max
			break
		}
		delay *= 2
	}
	if delay > max {
		delay = max
	}
	// Add +/-20% jitter so thundering herds of crashing engines desynchronize.
	jitter := 0.8 + rand.Float64()*0.4
	d := time.Duration(float64(delay) * jitter)
	if d < 1 {
		d = 1
	}
	return d
}

// watchProcess blocks on the process exit status. A non-nil error (or a clean
// exit when RestartOnCleanExit is enabled) triggers crash handling; expected
// stops invalidate the generation/epoch and are ignored.
func (s *Supervisor) watchProcess(modelID string, gen uint64, handle ProcessHandle) {
	defer s.wg.Done()
	if handle == nil {
		return
	}
	err := handle.Wait()
	if err == nil && !s.cfg.RestartOnCleanExit {
		s.mu.Lock()
		if mp, ok := s.procs[modelID]; ok && mp.gen == gen {
			delete(s.procs, modelID)
			delete(s.health, modelID)
			delete(s.healthFailures, modelID)
			s.notifyActiveChangedLocked()
		}
		s.mu.Unlock()
		return
	}
	s.mu.Lock()
	mp, ok := s.procs[modelID]
	if !ok || mp.gen != gen {
		s.mu.Unlock()
		return
	}
	spec := mp.Spec
	restarts := mp.Restarts
	delete(s.procs, modelID)
	delete(s.health, modelID)
	delete(s.healthFailures, modelID)
	delay, epoch, shouldRestart, ev := s.scheduleCrashRestartLocked(modelID, spec, restarts, err)
	s.mu.Unlock()
	if ev != nil {
		s.notifyReplan(*ev)
	}
	if shouldRestart {
		s.wg.Add(1)
		go s.restartAfterBackoff(modelID, epoch, spec, restarts, delay)
	}
}

// scheduleCrashRestartLocked records a crash and opens the circuit breaker
// once the rapid-crash threshold is reached. Caller holds s.mu.
func (s *Supervisor) scheduleCrashRestartLocked(modelID string, spec LaunchSpec, restarts int, exitErr error) (time.Duration, uint64, bool, *ReplanEvent) {
	now := time.Now().UTC()
	st := s.crashStates[modelID]
	if st == nil {
		st = &crashState{}
		s.crashStates[modelID] = st
	}
	cutoff := now.Add(-s.cfg.CrashLoopWindow)
	kept := st.crashes[:0]
	for _, t := range st.crashes {
		if !t.Before(cutoff) {
			kept = append(kept, t)
		}
	}
	st.crashes = append(kept, now)
	st.lastError = ""
	if exitErr != nil {
		st.lastError = exitErr.Error()
	}
	st.restarts = restarts
	st.pendingRestart = false
	st.lastBackoffMs = 0

	if len(st.crashes) >= s.cfg.CrashLoopThreshold {
		st.circuitOpenAt = now
		s.circuitOpen[modelID] = now
		ev := &ReplanEvent{
			ModelID:  modelID,
			Reason:   "crash_loop_circuit_open",
			Error:    st.lastError,
			Restarts: restarts,
			At:       now,
		}
		return 0, 0, false, ev
	}
	attempt := len(st.crashes)
	delay := s.computeBackoffLocked(attempt)
	st.lastBackoffMs = delay.Milliseconds()
	st.pendingRestart = true
	// Epoch is intentionally not bumped here: the restart proceeds unless a
	// manual StopModel/EnsureModel supersedes it.
	return delay, s.epochs[modelID], true, nil
}

func (s *Supervisor) notifyReplan(ev ReplanEvent) {
	select {
	case s.replanCh <- ev:
	default:
	}
	if s.cfg.OnReplan != nil {
		s.cfg.OnReplan(ev)
	}
}

// ReplanEvents returns a buffered channel of crash-loop re-planning requests.
// The cluster leader can consume it to re-run shard reconciliation onto
// surviving nodes.
func (s *Supervisor) ReplanEvents() <-chan ReplanEvent { return s.replanCh }

// DrainReplanEvents returns all queued re-planning events without blocking.
func (s *Supervisor) DrainReplanEvents() []ReplanEvent {
	var out []ReplanEvent
	for {
		select {
		case ev := <-s.replanCh:
			out = append(out, ev)
		default:
			return out
		}
	}
}

func (s *Supervisor) restartAfterBackoff(modelID string, epoch uint64, spec LaunchSpec, restarts int, delay time.Duration) {
	defer s.wg.Done()
	timer := time.NewTimer(delay)
	defer timer.Stop()
	select {
	case <-timer.C:
	case <-s.stopCh:
		return
	}

	s.mu.Lock()
	if s.epochs[modelID] != epoch {
		s.mu.Unlock()
		return
	}
	if _, exists := s.procs[modelID]; exists {
		s.mu.Unlock()
		return
	}
	if _, open := s.circuitOpen[modelID]; open {
		s.mu.Unlock()
		return
	}
	if len(s.procs)+len(s.starting) >= s.cfg.MaxProcesses && !s.hasIdleEvictableLocked(modelID) {
		s.mu.Unlock()
		s.recordRestartFailure(modelID, spec, restarts, fmt.Errorf("%w: limit=%d", ErrMaxProcessesReached, s.cfg.MaxProcesses))
		return
	}
	_, evictedProcs, memErr := s.prepareMemoryLocked(spec)
	if memErr != nil {
		s.mu.Unlock()
		s.recordRestartFailure(modelID, spec, restarts, memErr)
		return
	}
	if len(s.procs)+len(s.starting) >= s.cfg.MaxProcesses {
		if slotVictim := s.evictOneIdleLocked(modelID); slotVictim != nil {
			evictedProcs = append(evictedProcs, slotVictim)
		} else {
			s.mu.Unlock()
			for _, ep := range evictedProcs {
				stopManagedProcess(context.Background(), ep)
			}
			s.recordRestartFailure(modelID, spec, restarts, fmt.Errorf("%w: limit=%d", ErrMaxProcessesReached, s.cfg.MaxProcesses))
			return
		}
	}
	s.starting[modelID] = true
	s.epochs[modelID]++
	newEpoch := s.epochs[modelID]
	if st := s.crashStates[modelID]; st != nil {
		st.pendingRestart = false
	}
	s.mu.Unlock()
	for _, ep := range evictedProcs {
		stopManagedProcess(context.Background(), ep)
	}

	binary, args, extraEnv, err := BuildLaunchCommand(spec)
	if err != nil {
		s.mu.Lock()
		delete(s.starting, modelID)
		s.mu.Unlock()
		s.recordRestartFailure(modelID, spec, restarts, err)
		return
	}
	pctx, cancel := context.WithCancel(context.Background())
	handle, err := s.cfg.Runner.Start(pctx, binary, args, ScrubbedEnv(extraEnv))
	if err != nil {
		cancel()
		s.mu.Lock()
		delete(s.starting, modelID)
		s.mu.Unlock()
		s.recordRestartFailure(modelID, spec, restarts, err)
		return
	}
	now := time.Now().UTC()
	vram, _ := memoryForSpec(spec)
	mp := &ManagedProcess{
		ModelID:           spec.ModelID,
		Runtime:           strings.ToLower(strings.TrimSpace(spec.Runtime)),
		Strategy:          strings.ToLower(strings.TrimSpace(spec.Strategy)),
		Address:           "http://" + hostPortForSpec(spec),
		PID:               handle.PID(),
		StartedAt:         now,
		Restarts:          restarts + 1,
		Spec:              spec,
		LastUsed:          now,
		Pinned:            spec.Pinned,
		Priority:          spec.Priority,
		EstimatedMemoryGB: vram,
		State:             "running",
		signature:         spec.signature(),
		handle:            handle,
		cancel:            cancel,
		gen:               newEpoch,
	}
	s.mu.Lock()
	delete(s.starting, modelID)
	if s.epochs[modelID] != newEpoch {
		s.mu.Unlock()
		_ = handle.Stop(context.Background())
		cancel()
		return
	}
	s.procs[modelID] = mp
	delete(s.health, modelID)
	delete(s.healthFailures, modelID)
	s.totalRestarts++
	s.mu.Unlock()
	s.wg.Add(1)
	go s.watchProcess(modelID, newEpoch, handle)
}

func hostPortForSpec(spec LaunchSpec) string {
	host := strings.TrimSpace(spec.Host)
	if host == "" {
		host = "127.0.0.1"
	}
	port := spec.Port
	if port <= 0 {
		port = defaultPortForRuntime(strings.ToLower(strings.TrimSpace(spec.Runtime)))
	}
	return fmt.Sprintf("%s:%d", host, port)
}

func (s *Supervisor) recordRestartFailure(modelID string, spec LaunchSpec, restarts int, err error) {
	s.mu.Lock()
	delay, epoch, shouldRestart, ev := s.scheduleCrashRestartLocked(modelID, spec, restarts, err)
	s.mu.Unlock()
	if ev != nil {
		s.notifyReplan(*ev)
	}
	if shouldRestart {
		s.wg.Add(1)
		go s.restartAfterBackoff(modelID, epoch, spec, restarts, delay)
	}
}

// ResetCrashLoop clears a model's crash-loop circuit breaker and history so
// an operator or leader can retry placement.
func (s *Supervisor) ResetCrashLoop(modelID string) {
	s.mu.Lock()
	delete(s.circuitOpen, modelID)
	delete(s.crashStates, modelID)
	s.mu.Unlock()
}

func mpDrainingLocked(mp *ManagedProcess, h EngineHealth) bool {
	if mp == nil {
		return false
	}
	if mp.Draining || mp.State == "draining" || mp.State == "unhealthy" {
		return true
	}
	return !h.Healthy && h.State != "" && h.State != string(HealthStateHealthy)
}

// MarkUsed records recent use of a managed model for LRU eviction ordering.
func (s *Supervisor) MarkUsed(modelID string) {
	s.mu.Lock()
	if mp, ok := s.procs[modelID]; ok {
		mp.LastUsed = time.Now().UTC()
	}
	s.mu.Unlock()
}

// TouchModel is an alias for MarkUsed.
func (s *Supervisor) TouchModel(modelID string) { s.MarkUsed(modelID) }

// BeginRequest marks an active in-flight request/stream for a model so it is
// protected from eviction until EndRequest is called.
func (s *Supervisor) BeginRequest(modelID string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	mp, ok := s.procs[modelID]
	if !ok {
		return false
	}
	// Draining/unhealthy engines stop receiving new traffic while existing
	// in-flight streams finish protected by ActiveRequests.
	if mpDrainingLocked(mp, s.health[modelID]) {
		return false
	}
	mp.ActiveRequests++
	mp.LastUsed = time.Now().UTC()
	s.notifyActiveChangedLocked()
	return true
}

// EndRequest decrements the active request count for a model.
func (s *Supervisor) EndRequest(modelID string) {
	s.mu.Lock()
	if mp, ok := s.procs[modelID]; ok {
		if mp.ActiveRequests > 0 {
			mp.ActiveRequests--
		}
		mp.LastUsed = time.Now().UTC()
		s.notifyActiveChangedLocked()
	} else {
		// Notify waiters even if the process was already removed so a
		// concurrent drain does not wait for a stale count.
		s.notifyActiveChangedLocked()
	}
	s.mu.Unlock()
}

// SetModelPinned marks a managed model as pinned (non-evictable).
func (s *Supervisor) SetModelPinned(modelID string, pinned bool) {
	s.mu.Lock()
	if mp, ok := s.procs[modelID]; ok {
		mp.Pinned = pinned
	}
	s.mu.Unlock()
}

// SetModelPriority sets the priority tag (e.g. "p0") for a managed model.
func (s *Supervisor) SetModelPriority(modelID, priority string) {
	s.mu.Lock()
	if mp, ok := s.procs[modelID]; ok {
		mp.Priority = priority
	}
	s.mu.Unlock()
}

// PinP0Override marks a model as a pinned P0 override that is never evicted.
func (s *Supervisor) PinP0Override(modelID string) {
	s.mu.Lock()
	if mp, ok := s.procs[modelID]; ok {
		mp.Pinned = true
		mp.Priority = "p0"
	}
	s.mu.Unlock()
}

// ModelUsage returns a model's LastUsed timestamp and active request count.
func (s *Supervisor) ModelUsage(modelID string) (time.Time, int, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	mp, ok := s.procs[modelID]
	if !ok {
		return time.Time{}, 0, false
	}
	return mp.LastUsed, mp.ActiveRequests, true
}

func fitsBudget(used, budget float64) bool {
	if budget <= 0 {
		return true
	}
	return used <= budget+1e-9
}

// prepareMemoryLocked plans and removes LRU idle models so spec fits within
// VRAM/RAM budgets. Returns stopped processes to be stopped outside the lock.
// Caller holds s.mu.
func (s *Supervisor) prepareMemoryLocked(spec LaunchSpec) ([]string, []*ManagedProcess, error) {
	if s.cfg.VRAMBudgetGB <= 0 && s.cfg.RAMBudgetGB <= 0 {
		return nil, nil, nil
	}
	target := spec.ModelID
	needV, needR := memoryForSpec(spec)
	if !fitsBudget(needV, s.cfg.VRAMBudgetGB) || !fitsBudget(needR, s.cfg.RAMBudgetGB) {
		return nil, nil, fmt.Errorf("%w: model %q requires %.2fGB VRAM / %.2fGB RAM but node budgets are %.2fGB / %.2fGB",
			ErrMemoryBudgetExceeded, target, needV, needR, s.cfg.VRAMBudgetGB, s.cfg.RAMBudgetGB)
	}
	usedV, usedR := 0.0, 0.0
	var candidates []*ManagedProcess
	for id, mp := range s.procs {
		if id == target {
			continue
		}
		v, r := memoryForSpec(mp.Spec)
		usedV += v
		usedR += r
		if mp.ActiveRequests == 0 && !mp.Pinned && !isP0Priority(mp.Priority) && mp.State != "crash_loop" {
			candidates = append(candidates, mp)
		}
	}
	sort.Slice(candidates, func(i, j int) bool {
		a, b := candidates[i], candidates[j]
		if !a.LastUsed.Equal(b.LastUsed) {
			return a.LastUsed.Before(b.LastUsed)
		}
		if !a.StartedAt.Equal(b.StartedAt) {
			return a.StartedAt.Before(b.StartedAt)
		}
		return a.ModelID < b.ModelID
	})
	var selected []*ManagedProcess
	for _, mp := range candidates {
		if fitsBudget(usedV+needV, s.cfg.VRAMBudgetGB) && fitsBudget(usedR+needR, s.cfg.RAMBudgetGB) {
			break
		}
		v, r := memoryForSpec(mp.Spec)
		usedV -= v
		usedR -= r
		selected = append(selected, mp)
	}
	if !fitsBudget(usedV+needV, s.cfg.VRAMBudgetGB) || !fitsBudget(usedR+needR, s.cfg.RAMBudgetGB) {
		return nil, nil, fmt.Errorf("%w: model %q needs %.2fGB VRAM / %.2fGB RAM; only %.2fGB / %.2fGB free after protecting active/pinned workloads (node budgets %.2fGB / %.2fGB)",
			ErrMemoryBudgetExceeded, target, needV, needR, usedV, usedR, s.cfg.VRAMBudgetGB, s.cfg.RAMBudgetGB)
	}
	ids := make([]string, 0, len(selected))
	for _, mp := range selected {
		delete(s.procs, mp.ModelID)
		delete(s.health, mp.ModelID)
		delete(s.healthFailures, mp.ModelID)
		s.epochs[mp.ModelID]++
		ids = append(ids, mp.ModelID)
	}
	s.evictions += len(selected)
	return ids, selected, nil
}

func (s *Supervisor) hasIdleEvictableLocked(excludeModelID string) bool {
	for id, mp := range s.procs {
		if id == excludeModelID || mp.ActiveRequests > 0 || mp.Pinned || isP0Priority(mp.Priority) || mp.State == "crash_loop" {
			continue
		}
		return true
	}
	return false
}

// evictOneIdleLocked evicts the single oldest idle non-pinned process to free
// a process slot when MaxProcesses would otherwise be exceeded. Caller holds s.mu.
func (s *Supervisor) evictOneIdleLocked(excludeModelID string) *ManagedProcess {
	var best *ManagedProcess
	for id, mp := range s.procs {
		if id == excludeModelID || mp.ActiveRequests > 0 || mp.Pinned || isP0Priority(mp.Priority) || mp.State == "crash_loop" {
			continue
		}
		if best == nil || mp.LastUsed.Before(best.LastUsed) || (mp.LastUsed.Equal(best.LastUsed) && mp.ModelID < best.ModelID) {
			best = mp
		}
	}
	if best == nil {
		return nil
	}
	delete(s.procs, best.ModelID)
	delete(s.health, best.ModelID)
	delete(s.healthFailures, best.ModelID)
	s.epochs[best.ModelID]++
	s.evictions++
	return best
}

// EvictForMemory evicts idle LRU models until the configured VRAM/RAM budgets
// can accommodate neededGB additional memory. Active streams and pinned/P0
// models are never evicted; if they cannot yield enough space it fails closed.
func (s *Supervisor) EvictForMemory(neededGB float64) ([]string, error) {
	s.mu.Lock()
	if s.cfg.VRAMBudgetGB <= 0 && s.cfg.RAMBudgetGB <= 0 {
		s.mu.Unlock()
		return nil, nil
	}
	usedV, usedR := 0.0, 0.0
	var candidates []*ManagedProcess
	for _, mp := range s.procs {
		v, r := memoryForSpec(mp.Spec)
		usedV += v
		usedR += r
		if mp.ActiveRequests == 0 && !mp.Pinned && !isP0Priority(mp.Priority) && mp.State != "crash_loop" {
			candidates = append(candidates, mp)
		}
	}
	sort.Slice(candidates, func(i, j int) bool {
		a, b := candidates[i], candidates[j]
		if !a.LastUsed.Equal(b.LastUsed) {
			return a.LastUsed.Before(b.LastUsed)
		}
		if !a.StartedAt.Equal(b.StartedAt) {
			return a.StartedAt.Before(b.StartedAt)
		}
		return a.ModelID < b.ModelID
	})
	var selected []*ManagedProcess
	for _, mp := range candidates {
		if fitsBudget(usedV+neededGB, s.cfg.VRAMBudgetGB) && fitsBudget(usedR+neededGB, s.cfg.RAMBudgetGB) {
			break
		}
		v, r := memoryForSpec(mp.Spec)
		usedV -= v
		usedR -= r
		selected = append(selected, mp)
	}
	if !fitsBudget(usedV+neededGB, s.cfg.VRAMBudgetGB) || !fitsBudget(usedR+neededGB, s.cfg.RAMBudgetGB) {
		s.mu.Unlock()
		return nil, fmt.Errorf("%w: need %.2fGB but only %.2fGB / %.2fGB available after protecting active/pinned workloads",
			ErrMemoryBudgetExceeded, neededGB, usedV, usedR)
	}
	ids := make([]string, 0, len(selected))
	for _, mp := range selected {
		delete(s.procs, mp.ModelID)
		delete(s.health, mp.ModelID)
		s.epochs[mp.ModelID]++
		ids = append(ids, mp.ModelID)
	}
	s.evictions += len(selected)
	s.mu.Unlock()
	for _, mp := range selected {
		stopManagedProcess(context.Background(), mp)
	}
	return ids, nil
}

// CrashLoopError reports whether err is a crash-loop circuit breaker error.
func CrashLoopError(err error) bool { return errors.Is(err, ErrCrashLoopOpen) }
