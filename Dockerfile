# syntax=docker/dockerfile:1
FROM golang:1.23-alpine AS build
WORKDIR /src
COPY go.mod ./
COPY . .
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/mesh ./cmd/mesh

FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=build /out/mesh /usr/local/bin/mesh
COPY policy.example.json /etc/inference-mesh/policy.json
EXPOSE 4000
ENTRYPOINT ["/usr/local/bin/mesh"]
CMD ["up", "--listen", "127.0.0.1:4000", "--state", "/tmp/mesh-state.json", "--policy", "/etc/inference-mesh/policy.json"]
