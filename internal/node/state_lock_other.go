//go:build !unix

package node

import (
	"sync"
)

var nonUnixStateLocks sync.Map

// WithStateFileLock serializes in-process read-modify-write cycles on platforms
// without POSIX flock (such as Windows).
func WithStateFileLock(path string, fn func() error) error {
	if path == "" {
		return fn()
	}
	muAny, _ := nonUnixStateLocks.LoadOrStore(path, &sync.Mutex{})
	mu := muAny.(*sync.Mutex)
	mu.Lock()
	defer mu.Unlock()
	return fn()
}
