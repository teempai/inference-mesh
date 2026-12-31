package router

// maxPreFirstTokenAttempts bounds transparent failover across healthy replicas
// for a single client request. Retries only happen before any response byte or
// first SSE token has been committed to the client.
const maxPreFirstTokenAttempts = 3

// isRetryablePreFirstTokenStatus reports whether an upstream HTTP status may
// be retried on another healthy local replica before any client bytes are
// written. Client errors (4xx other than timeout/rate-limit) are passed through
// unchanged; server and transient overload statuses are retried.
func isRetryablePreFirstTokenStatus(status int) bool {
	switch status {
	case 408, 425, 429:
		return true
	}
	return status >= 500
}

// shouldRetryBeforeFirstToken enforces the strict no-retry-after-first-byte
// guarantee: once any response byte or first SSE token has been emitted
// (emittedAny=true), the request is never retried or double-written.
func shouldRetryBeforeFirstToken(emittedAny bool, status int, err error) bool {
	if emittedAny {
		return false
	}
	if err != nil {
		return true
	}
	return isRetryablePreFirstTokenStatus(status)
}

// retryBeforeFirstToken is a semantic marker used by the request path: an
// upstream attempt may fail over to the next healthy candidate replica only
// while emittedAny is false and the failure happened before the first token was
// flushed to the client.
func retryBeforeFirstToken(emittedAny bool, status int, err error) bool {
	return shouldRetryBeforeFirstToken(emittedAny, status, err)
}
