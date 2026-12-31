package cluster

import (
	"context"
	"encoding/json"
	"net"
	"net/http"
	"time"
)

func decodeJSON(r *http.Request, v any) error {
	return json.NewDecoder(r.Body).Decode(v)
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(v)
}

type fakeConn struct {
	write func([]byte) (int, error)
}

func (c fakeConn) Read(b []byte) (int, error)       { return 0, nil }
func (c fakeConn) Write(b []byte) (int, error)      { return c.write(b) }
func (c fakeConn) Close() error                     { return nil }
func (c fakeConn) LocalAddr() net.Addr              { return fakeAddr("local") }
func (c fakeConn) RemoteAddr() net.Addr             { return fakeAddr("remote") }
func (c fakeConn) SetDeadline(time.Time) error      { return nil }
func (c fakeConn) SetReadDeadline(time.Time) error  { return nil }
func (c fakeConn) SetWriteDeadline(time.Time) error { return nil }

type fakeAddr string

func (a fakeAddr) Network() string { return "udp" }
func (a fakeAddr) String() string  { return string(a) }

var _ = context.Background
