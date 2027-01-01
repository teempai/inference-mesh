# syntax=docker/dockerfile:1
FROM golang:1.26-alpine@sha256:4d2cf55d41880773be5cf6ad35fbdd53d3555d44e476a7892594482eac973bbe AS build
WORKDIR /src
COPY go.mod ./
COPY . .
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/mesh ./cmd/mesh

FROM gcr.io/distroless/static-debian12:nonroot@sha256:afa5c872c891853ca7fcf1f12c3edb23f7eeef36189728842dd51042ff57f7ab
COPY --from=build /out/mesh /usr/local/bin/mesh
COPY policy.example.json /etc/inference-mesh/policy.json
EXPOSE 4000
ENTRYPOINT ["/usr/local/bin/mesh"]
CMD ["up", "--listen", "127.0.0.1:4000", "--state", "/tmp/mesh-state.json", "--policy", "/etc/inference-mesh/policy.json"]
