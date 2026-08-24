# Uranus L40S direct-P2P audit

Date: 2026-08-23  
Node: `uranus`  
Status: **DIRECT P2P CONTENT VERIFIED**

## Decision

The Phase 3B-Extended main comparison uses `DIRECT_P2P`. Uranus passed a
content-verified `cudaMemcpyPeerAsync` test for all 12 directed pairs among its
four visible L40S GPUs. The Neptune `STAGED_D2H_H2D` measurements remain a
separate baseline and are not mixed into the Uranus main result.

No IOMMU, GRUB, driver, or other system configuration was changed.

## Devices

| CUDA logical ID | PCI bus ID | GPU UUID |
|---:|---|---|
| 0 | `0000:4A:00.0` | `GPU-6755bd3b-01b2-2c3d-ffd4-0bd39bfa5cbf` |
| 1 | `0000:61:00.0` | `GPU-f86d44b5-2a98-9fec-5dfa-846305de5c6e` |
| 2 | `0000:CA:00.0` | `GPU-486e3468-ebed-0ab2-d394-075b52e54509` |
| 3 | `0000:E1:00.0` | `GPU-cf1b5b7d-8763-6525-9981-6475b78f93ef` |

All four devices are NVIDIA L40S with 46068 MiB, driver 595.71.05. CUDA 12.4
was used to compile the audit.

## Topology

`nvidia-smi topo -m` reports GPU0↔GPU1 and GPU2↔GPU3 as `NODE` paths within
one NUMA domain. Cross-group paths are `SYS`. `nvidia-smi topo -p2p r` and
`-p2p w` report `OK` for every non-diagonal pair. Two-GPU candidates use GPU0
and GPU1, the same-NUMA pair; four-GPU candidates additionally exercise the
content-verified cross-group paths to GPU2 and GPU3.

These topology/API indications were treated only as prerequisites, not as
proof of data movement.

## Content-verification procedure

For each directed source/destination pair, the audit:

1. queried `cudaDeviceCanAccessPeer(destination, source)`;
2. allocated an 8 MiB source and destination on their respective devices;
3. initialized every source `uint32_t` with an index- and pair-dependent
   nontrivial pattern and the destination with a different pattern;
4. enabled destination access to the source;
5. issued `cudaMemcpyPeerAsync` on a destination-device nonblocking stream;
6. synchronized the stream;
7. copied the complete destination payload to the host and compared every
   value.

Every pair returned `cudaSuccess`, reported peer accessibility, and produced
zero mismatches:

| Directed pairs | Bytes per test | Passing pairs | Failing pairs | Mismatches |
|---:|---:|---:|---:|---:|
| 12 | 8,388,608 | 12 | 0 | 0 |

The raw topology, device map, program output, and per-pair CSV are retained in
`extended/uranus_p2p_audit/`.

## Runtime confirmation

After enabling the explicit direct transport in the experimental planned
CUDASTF path, a two-GPU, 10-region 4×4/tile1024 Cholesky verification run also
passed:

- transport: `DIRECT_P2P`;
- deferred peer copies: 6, totaling 50,331,648 bytes;
- sampled scaled Cholesky residual: `1.7347234759768071e-18`;
- graph execution handles reused: true;
- clocks reset: true.

This end-to-end check matters because it validates the actual logical-data,
region-event, and direct-copy integration rather than only the standalone copy
primitive.
