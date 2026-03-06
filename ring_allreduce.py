"""
Ring AllReduce = Ring Reduce-Scatter + Ring AllGather

Educational implementation using only point-to-point send/recv.
Demonstrates how all_reduce can be decomposed into two ring phases.

Topology (4 ranks):
    Rank 0 -> Rank 1 -> Rank 2 -> Rank 3 -> Rank 0  (ring)

=== Phase 1: Ring Reduce-Scatter (N-1 steps) ===
Each rank's data is split into N chunks (one per rank).
In each step, every rank sends one chunk to the next rank in the ring,
and receives one chunk from the previous rank, accumulating (SUM) into
its local chunk. After N-1 steps, rank i holds the fully-reduced chunk i.

=== Phase 2: Ring AllGather (N-1 steps) ===
Each rank already holds one fully-reduced chunk.
In each step, every rank sends its latest received chunk to the next rank
and receives a new chunk from the previous rank. After N-1 steps,
every rank holds all N fully-reduced chunks — the complete all_reduce result.

Example with 4 ranks, each holding [a0 a1 a2 a3] (split into 4 chunks):

  Rank 0: [1, 2, 3, 4, 5, 6, 7, 8]     -> chunks: [1,2] [3,4] [5,6] [7,8]
  Rank 1: [3, 4, 5, 6, 7, 8, 9, 10]     -> chunks: [3,4] [5,6] [7,8] [9,10]
  Rank 2: [5, 6, 7, 8, 9, 10, 11, 12]   -> chunks: [5,6] [7,8] [9,10] [11,12]
  Rank 3: [7, 8, 9, 10, 11, 12, 13, 14] -> chunks: [7,8] [9,10] [11,12] [13,14]

  Expected all_reduce SUM result (same on all ranks):
    [1+3+5+7, 2+4+6+8, 3+5+7+9, 4+6+8+10, 5+7+9+11, 6+8+10+12, 7+9+11+13, 8+10+12+14]
  = [16, 20, 24, 28, 32, 36, 40, 44]
"""

import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def ring_allreduce(rank, world_size, tensor):
    """
    Perform AllReduce (SUM) using Ring Reduce-Scatter + Ring AllGather.

    Args:
        rank: current rank id
        world_size: total number of ranks
        tensor: 1-D tensor of size divisible by world_size (modified in-place)
    """
    N = world_size
    assert tensor.dim() == 1
    assert tensor.size(0) % N == 0, \
        f"Tensor size {tensor.size(0)} must be divisible by world_size {N}"

    # Split tensor into N independent chunks (clone to avoid shared-storage issues)
    chunk_size = tensor.size(0) // N
    chunks = [t.clone() for t in tensor.chunk(N)]

    # Neighbors in the ring: data flows   left -> me -> right
    left = (rank - 1) % N
    right = (rank + 1) % N

    # =========================================================
    # Phase 1: Ring Reduce-Scatter  (N-1 steps)
    # =========================================================
    #   In each step, every rank:
    #     - SENDS   chunks[send_idx] to the right neighbor
    #     - RECEIVES from the left neighbor INTO chunks[recv_idx]
    #       and accumulates (+=) the received data
    #
    #   Index formula:
    #     send_idx = (rank - step)     % N
    #     recv_idx = (rank - step - 1) % N
    #
    #   After N-1 steps, the fully-reduced chunk c lives on
    #   rank (c - 1) % N, i.e. rank r owns chunk[(r+1)%N].
    # =========================================================
    print(f"  [Rank {rank}] --- Phase 1: Ring Reduce-Scatter ---")

    for step in range(N - 1):
        send_idx = (rank - step) % N
        recv_idx = (rank - step - 1) % N

        send_buf = chunks[send_idx].clone()
        recv_buf = torch.zeros(chunk_size, dtype=tensor.dtype)

        # Alternate send/recv order by parity to avoid deadlock
        if rank % 2 == 0:
            dist.send(send_buf, dst=right)
            dist.recv(recv_buf, src=left)
        else:
            dist.recv(recv_buf, src=left)
            dist.send(send_buf, dst=right)

        # Accumulate received data
        chunks[recv_idx] += recv_buf

        print(f"  [Rank {rank}] RS step {step}: "
              f"sent chunk[{send_idx}] -> Rank {right}, "
              f"recv chunk[{recv_idx}] <- Rank {left}, "
              f"chunk[{recv_idx}] = {chunks[recv_idx].tolist()}")

    # After reduce-scatter, rank r owns the fully-reduced chunk[(r+1)%N]
    own_chunk = (rank + 1) % N
    print(f"  [Rank {rank}] After Reduce-Scatter: "
          f"owns fully-reduced chunk[{own_chunk}] = {chunks[own_chunk].tolist()}")

    # =========================================================
    # Phase 2: Ring AllGather  (N-1 steps)
    # =========================================================
    #   Each rank starts by holding ONE fully-reduced chunk and
    #   propagates it around the ring until every rank has all N.
    #
    #   Index formula (shifted by 1 vs reduce-scatter):
    #     send_idx = (rank - step + 1) % N   (= own_chunk at step 0)
    #     recv_idx = (rank - step)     % N
    # =========================================================
    print(f"  [Rank {rank}] --- Phase 2: Ring AllGather ---")

    for step in range(N - 1):
        send_idx = (rank - step + 1) % N
        recv_idx = (rank - step) % N

        send_buf = chunks[send_idx].clone()
        recv_buf = torch.zeros(chunk_size, dtype=tensor.dtype)

        if rank % 2 == 0:
            dist.send(send_buf, dst=right)
            dist.recv(recv_buf, src=left)
        else:
            dist.recv(recv_buf, src=left)
            dist.send(send_buf, dst=right)

        # Overwrite — no accumulation, just place the reduced chunk
        chunks[recv_idx] = recv_buf

        print(f"  [Rank {rank}] AG step {step}: "
              f"sent chunk[{send_idx}] -> Rank {right}, "
              f"recv chunk[{recv_idx}] <- Rank {left}, "
              f"chunk[{recv_idx}] = {chunks[recv_idx].tolist()}")

    # Reassemble all chunks back into the original tensor
    tensor.copy_(torch.cat(chunks))


def run(rank_id, size):
    # Each rank holds a tensor of length (size * 2) = 8
    tensor = torch.arange(2 * size, dtype=torch.int64) + 1 + 2 * rank_id

    print(f"[Rank {rank_id}] BEFORE ring_allreduce: {tensor.tolist()}")

    ring_allreduce(rank_id, size, tensor)

    print(f"[Rank {rank_id}] AFTER  ring_allreduce: {tensor.tolist()}")

    # Verify against expected result
    expected = sum(
        torch.arange(2 * size, dtype=torch.int64) + 1 + 2 * r
        for r in range(size)
    )
    assert torch.equal(tensor, expected), \
        f"Rank {rank_id}: mismatch! got {tensor.tolist()}, expected {expected.tolist()}"
    print(f"[Rank {rank_id}] ✓ Verified: matches torch all_reduce expected result!")


def init_process(rank_id, size, fn, backend='gloo'):
    """Initialize the distributed environment."""
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29500'
    dist.init_process_group(backend, rank=rank_id, world_size=size)
    fn(rank_id, size)
    dist.destroy_process_group()


if __name__ == "__main__":
    size = 4
    processes = []
    mp.set_start_method("spawn")
    for rank in range(size):
        p = mp.Process(target=init_process, args=(rank, size, run))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()
