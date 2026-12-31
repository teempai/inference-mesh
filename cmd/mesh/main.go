// Command mesh is the single-binary entrypoint for inference-mesh, a strictly
// local-only heterogeneous AI inference mesh.
package main

import (
	"os"

	"github.com/teempai/inference-mesh/internal/cli"
)

func main() {
	os.Exit(cli.Run(nil, os.Args[1:], cli.IO{
		Stdin:  os.Stdin,
		Stdout: os.Stdout,
		Stderr: os.Stderr,
		Getenv: os.Getenv,
	}))
}
