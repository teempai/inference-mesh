//go:build unix

package cli

import (
	"fmt"
	"os"
	"syscall"
)

func stateFileSignature(path string) string {
	info, err := os.Stat(path)
	if err != nil {
		return ""
	}
	var ino uint64
	if st, ok := info.Sys().(*syscall.Stat_t); ok {
		ino = st.Ino
	}
	return fmt.Sprintf("%d:%d:%d", info.ModTime().UnixNano(), info.Size(), ino)
}
