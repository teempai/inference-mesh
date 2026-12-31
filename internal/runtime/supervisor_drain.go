package runtime

import (
	"context"
	"fmt"
	"time"
)

// ActiveStreams returns the number of in-flight requests/streams for a model.
func (s *Supervisor) ActiveStreams(modelID string) int {
	s.mu.Lock()
	defer s.mu.Unlock()
	if mp, ok := s.procs[modelID]; ok {
		return mp.ActiveRequests
	}
	return 0
}

// InFlightTotal returns the total number of in-flight requests/streams across
// all managed engines.
func (s *Supervisor) InFlightTotal() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	total := 0
	for _, mp := range s.procs {
		total += mp.ActiveRequests
	}
	return total
}

func (s *Supervisor) defaultDrainGrace() time.Duration {
	if s.cfg.DrainGraceTimeout > 0 {
		return s.cfg.DrainGraceTimeout
	}
	return 2 * time.Second
}

// WaitInFlight waits until all in-flight requests for modelID complete, or
// until the bounded grace period (or context) expires. It never blocks on
// models that have already stopped. Callers should mark the model draining
// first so no new requests begin while waiting.
func (s *Supervisor) WaitInFlight(ctx context.Context, modelID string, grace time.Duration) error {
	if grace <= 0 {
		grace = s.defaultDrainGrace()
	}
	timer := time.NewTimer(grace)
	defer timer.Stop()
	for {
		s.mu.Lock()
		mp, ok := s.procs[modelID]
		if !ok {
			s.mu.Unlock()
			return nil
		}
		active := mp.ActiveRequests
		if active == 0 {
			s.mu.Unlock()
			return nil
		}
		changed := s.activeChanged
		s.mu.Unlock()
		select {
		case <-changed:
		case <-timer.C:
			return fmt.Errorf("%w: model %q still has %d active request(s) after %s", ErrDrainTimeout, modelID, active, grace)
		case <-ctx.Done():
			return ctx.Err()
		case <-s.stopCh:
			return fmt.Errorf("%w: supervisor stopped while model %q still had %d active request(s)", ErrDrainTimeout, modelID, active)
		}
	}
}

// DrainGraceful marks a managed engine draining (stopping new traffic), waits
// up to grace for active in-flight streams to finish, and then stops the
// process. After the bounded grace it force-stops the worker.
func (s *Supervisor) DrainGraceful(ctx context.Context, modelID string, grace time.Duration) error {
	s.MarkDraining(modelID, "graceful_drain")
	if grace <= 0 {
		grace = s.defaultDrainGrace()
	}
	waitErr := s.WaitInFlight(ctx, modelID, grace)
	stopErr := s.StopModel(ctx, modelID)
	if waitErr != nil {
		return waitErr
	}
	return stopErr
}

// StopModelGraceful is an alias for DrainGraceful used when re-sharding or
// shutting down a model with active streams.
func (s *Supervisor) StopModelGraceful(ctx context.Context, modelID string, grace time.Duration) error {
	return s.DrainGraceful(ctx, modelID, grace)
}

// DrainAllGraceful marks every managed engine draining, waits a single bounded
// grace period for all in-flight work to finish, then stops all workers.
func (s *Supervisor) DrainAllGraceful(ctx context.Context, grace time.Duration) error {
	if grace <= 0 {
		grace = s.defaultDrainGrace()
	}
	s.mu.Lock()
	for id, mp := range s.procs {
		mp.Draining = true
		mp.State = "draining"
		mp.DrainReason = "daemon_shutdown"
		h := s.health[id]
		h.ModelID = id
		h.Healthy = false
		h.State = string(HealthStateDraining)
		h.Reason = "daemon_shutdown"
		h.ManualDrain = true
		h.CheckedAt = time.Now().UTC()
		s.health[id] = h
	}
	s.notifyActiveChangedLocked()
	s.mu.Unlock()
	deadline, cancel := context.WithTimeout(ctx, grace)
	defer cancel()
	var firstErr error
	for {
		s.mu.Lock()
		active, changed := 0, s.activeChanged
		for _, mp := range s.procs {
			active += mp.ActiveRequests
		}
		s.mu.Unlock()
		if active == 0 {
			break
		}
		select {
		case <-changed:
		case <-deadline.Done():
			firstErr = fmt.Errorf("%w: %d active request(s) remain after %s", ErrDrainTimeout, active, grace)
			goto stopAll
		}
	}
stopAll:
	s.mu.Lock()
	ids := make([]string, 0, len(s.procs))
	for id := range s.procs {
		ids = append(ids, id)
	}
	s.mu.Unlock()
	for _, id := range ids {
		if err := s.StopModel(context.Background(), id); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}
